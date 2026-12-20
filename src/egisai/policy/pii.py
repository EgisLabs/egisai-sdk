"""Multi-signal PII detection with Presidio as the primary engine.

Detection runs through two paths, in order:

1. **Presidio analyzer** (when warm) — Microsoft's open-source engine
   bundling 60+ pattern recognizers (each with its own checksum or
   structural validator) plus spaCy NER for names / locations / GDPR
   special-category text. Runs entirely on-device — see
   security-and-compliance.mdc rule 1: PII never leaves the SDK
   boundary in raw form.

2. **Regex + checksum fallback** — a hand-rolled fast path that
   covers the highest-impact entities (SSN, credit card, IBAN, email,
   phone, API key) with deterministic validation. Used when the
   spaCy NER model hasn't finished loading yet (first 1–3 s after
   ``egisai.init()``, or always in air-gapped environments where the
   model can't be downloaded). Detection of names / locations is
   deferred to the warm Presidio path; everything else degrades
   gracefully.

Public API (stable):

* ``scan(text)`` → list of ``PIIFinding``
* ``sanitize(text, types=None, mask_char='#')`` → ``(masked_text, [Sanitization])``
* ``label_redact(text, types=None)`` → masked text with ``<TYPE>`` labels
* ``compute_risk_score([PIIFinding])`` → 0.0–1.0
* ``Sanitization``, ``PIIFinding`` dataclasses

Field-rename note: as of this release the canonical attribute on
``PIIFinding`` and ``Sanitization`` is ``type`` (not ``kind``). The
old ``kind`` attribute is kept as a deprecated read-only alias for
one release; new code should always use ``type``. The keyword
arguments to ``scan/sanitize/label_redact`` accept both ``types=``
(preferred) and ``kinds=`` (deprecated alias).
"""
from __future__ import annotations

import contextvars
import logging
import math
import os
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from egisai.policy import (
    _key_shapes,
    _pii_analysis_cache,
    _pii_custom,
    _pii_loader,
    _pii_scores,
    _pii_taxonomy,
    _pii_truecase,
)
from egisai.policy._pii_helpers import (
    is_reserved_email_domain,
    is_valid_egypt_nid,
    is_valid_intl_phone,
    is_valid_saudi_id,
    is_valid_spanish_nif,
    is_valid_uae_eid,
    luhn_check,
    shannon_entropy,
    word_run_to_digits,
)
from egisai.policy._pii_taxonomy import PiiTypeSpec

LOGGER = logging.getLogger("egisai.pii")


# ── Public dataclasses ──────────────────────────────────────────────


@dataclass(frozen=True)
class PIIFinding:
    """One PII entity detected in a prompt.

    ``type`` is the operator-facing canonical type id (``"ssn"``,
    ``"passport"``, …) — see :mod:`egisai.policy._pii_taxonomy`.
    ``value_redacted`` is a shape-preserving placeholder (e.g.
    ``"4111-****-****-1111"``) safe to log; the original value is
    never carried on this object.
    """

    type: str
    value_redacted: str
    confidence: float
    method: str

    @property
    def kind(self) -> str:
        """Deprecated alias for ``type``. Removed in a future release.

        Kept for one release so existing operator code paths (and any
        third-party integrations that read the SDK's internal
        objects) keep working while we migrate. Don't write new code
        against this.
        """
        return self.type


@dataclass(frozen=True)
class Sanitization:
    """Audit record for one redaction applied to a prompt.

    Carries the count and mask shape only — never the original
    value, by design (security-and-compliance.mdc rule 1).
    """

    type: str
    count: int
    pattern: str

    @property
    def kind(self) -> str:
        """Deprecated alias for ``type``. Removed in a future release."""
        return self.type


# ── Optional remote engine (server-side CPU offload) ────────────────
#
# By default the SDK runs every detection locally, on-device — that is
# the contract for `pip install egisai` users and must never regress
# (security-and-compliance.mdc rule 1: PII never leaves the SDK
# boundary in raw form). The one supported exception is a caller that
# runs *its own* trusted, in-network engine — e.g. our control plane
# offloading the CPU-heavy spaCy NER pass to a private internal
# service it fully controls. Such a caller may install an engine here;
# the raw text then travels only to that operator-owned service, never
# to a third party.
#
# When an engine is installed, `scan`/`sanitize`/`label_redact`
# delegate to it. If the engine raises for any reason (network blip,
# service cold, malformed reply) we fall back to the local path — a
# remote outage degrades detection to the local engine, it never turns
# into an error on the user's call path (sdk-design-philosophy.mdc
# rule 5: fail open on availability, never break the call path). Note
# the fall-back is still fully local PII detection, so this fail-open
# never lets raw PII slip through unscanned.


class RemotePIIEngine(Protocol):
    """Structural type for a drop-in replacement of the local engine.

    Return values MUST match the local functions exactly so callers
    can't tell the work ran elsewhere.

    An engine MAY additionally expose an OPTIONAL single-round-trip
    capability::

        def analyze_spans(self, text: str) -> Sequence[Any] | None: ...

    which returns the one analyzer pass as raw spans so the SDK can run
    ``scan`` / ``sanitize`` / ``label_redact`` locally off a single
    remote NER pass (see :func:`_remote_spans_fast_path`). It is NOT a
    required protocol member — it's discovered at runtime with
    ``getattr`` so older engines (and the SDK's own HTTP remote engine)
    stay valid — but when present each span exposes ``start`` / ``end``
    / ``entity_type`` / ``score`` / ``context`` (offsets and a label,
    never a value), exactly the shape :func:`_resolve_detections` reads.
    ``None`` means "not available" (regex-only fallback or an older
    build); a raise signals an outage handled by the same
    fail-open / fail-closed path as the methods below.
    """

    def scan(self, text: str) -> list[PIIFinding]: ...

    def sanitize(
        self,
        text: str,
        types: list[str] | None = None,
        mask_char: str = "#",
    ) -> tuple[str, list[Sanitization]]: ...

    def label_redact(
        self,
        text: str,
        types: list[str] | None = None,
    ) -> str: ...


_remote_engine: RemotePIIEngine | None = None


def set_remote_engine(engine: RemotePIIEngine | None) -> None:
    """Install (or clear, with ``None``) the remote PII engine.

    Call once at process start-up, before any governance traffic. Not
    part of the public `pip install` contract — this is for a trusted
    caller (our control plane) that offloads detection to an engine it
    owns. Passing ``None`` restores the fully-local behavior.
    """
    global _remote_engine
    _remote_engine = engine
    if engine is not None:
        LOGGER.info("[egisai] remote PII engine installed: %r", type(engine).__name__)
    else:
        LOGGER.info("[egisai] remote PII engine cleared — using local detection.")


def get_remote_engine() -> RemotePIIEngine | None:
    """Return the installed remote engine, or ``None`` when local."""
    return _remote_engine


# ── Remote-failure signal (fail-closed on-prem) ─────────────────────
#
# When a remote engine is installed and a call to it fails, the code
# above falls back to the LOCAL engine (fail-open on availability).
# On a *cloud* `pip install`, the local engine is the full on-device
# model, so that fallback is harmless. On an *on-prem* build the local
# path is regex-only (the model is never downloaded — gap #35), so a
# silent fallback would under-detect names/addresses with no signal.
#
# So every remote failure sets a per-request flag the on-prem evaluator
# reads AFTER evaluation to fail closed (``pii_engine_unavailable``).
# A ContextVar keeps it per-call and thread-safe; reset at the top of
# each governed evaluation so a prior failure never bleeds forward.
_remote_failed: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "egisai_pii_remote_failed", default=False
)


def reset_remote_failure() -> None:
    """Clear the per-request remote-failure flag. Call before evaluation."""
    _remote_failed.set(False)


def note_remote_failure() -> None:
    """Record that a remote PII call failed on this request."""
    _remote_failed.set(True)


def remote_failed() -> bool:
    """True if a remote PII call failed since the last ``reset_remote_failure``."""
    return _remote_failed.get()


def _remote_failure_is_fail_closed() -> bool:
    """On-prem builds refuse the call after a remote PII failure.

    Cloud keeps the local-engine fallback. The log line must match what
    actually happens next — customers' developers read these messages.
    """
    try:
        from egisai._base_url import is_onprem_build

        return bool(is_onprem_build())
    except Exception:  # noqa: BLE001 — never break the hot path
        return False


def _log_remote_pii_failure(op: str, exc: BaseException) -> None:
    """Warn about a remote PII failure with wording that matches behavior."""
    if _remote_failure_is_fail_closed():
        LOGGER.warning(
            "[egisai] remote PII %s failed (%s: %s) — governed call will "
            "be refused (pii_engine_unavailable); not falling back to a "
            "local engine.",
            op,
            exc.__class__.__name__,
            exc,
        )
    else:
        LOGGER.warning(
            "[egisai] remote PII %s failed (%s: %s) — running the local "
            "engine instead.",
            op,
            exc.__class__.__name__,
            exc,
        )


# ── Normalisation ──────────────────────────────────────────────────


def _normalize_for_pii(text: str) -> str:
    """Fold non-ASCII digits to ASCII so every detector sees one script.

    ``NFKC`` alone is **not** enough, which this function claimed for a
    long time and was wrong about. Unicode's compatibility decomposition
    is deliberately conservative for digits: it folds fullwidth
    (``０１２``) to ASCII, but leaves Arabic-Indic (``٠١٢``), Extended
    Arabic-Indic (``۰۱۲``) and Devanagari (``०१२``) untouched, because
    those are not compatibility variants — they are distinct scripts.
    The consequence was total: a Saudi Iqama written ``١٠٢٣٤٥٦٧٨٩``
    matched no national-ID pattern at all, while the same number in ASCII
    matched. Every Arabic-digit identifier in Arabic prose was invisible.

    So the fold is explicit. Each of the three digit runs is a contiguous
    block of ten codepoints, so the map is exact rather than heuristic,
    and it is applied *after* NFKC so fullwidth is already handled.

    Security context: per security-and-compliance.mdc rule 3, detection
    must not be language-biased, and normalization happens before regex
    so ``int()`` on a capture group can never see a non-ASCII codepoint.
    """
    if not text:
        return text
    try:
        folded = unicodedata.normalize("NFKC", text)
    except Exception:  # pragma: no cover
        folded = text
    if folded.isascii():
        # The overwhelmingly common case: nothing to do, and avoiding a
        # per-character pass here keeps the hot path cheap.
        return folded
    # The cross-script digit fold is part of the Arabic support added in
    # this round, so it sits behind the same switch as the Arabic
    # injection patterns. With it off, non-ASCII digits stay as they are
    # and the previous behaviour is restored exactly.
    try:
        from egisai.policy.injection import round2_enabled

        if not round2_enabled():
            return folded
    except Exception:  # noqa: BLE001 — fold rather than fail closed on a flag
        pass
    return folded.translate(_DIGIT_FOLD)

#: Non-ASCII decimal-digit runs mapped onto ASCII. Built declaratively so
#: the ranges are auditable: N consecutive codepoints starting at
#: ``start`` are the digits 0..9 of that script.
_DIGIT_SCRIPTS: tuple[int, ...] = (
    0x0660,  # Arabic-Indic                ٠١٢٣٤٥٦٧٨٩
    0x06F0,  # Extended Arabic-Indic (Fa)  ۰۱۲۳۴۵۶۷۸۹
    0x0966,  # Devanagari                  ०१२३४५६७८९
    0x09E6,  # Bengali                     ০১২৩৪৫৬৭৮৯
    0x0A66,  # Gurmukhi                    ੦੧੨੩੪੫੬੭੮੯
    0x0AE6,  # Gujarati                    ૦૧૨૩૪૫૬૭૮૯
    0x0B66,  # Oriya                       ୦୧୨୩୪୫୬୭୮୯
    0x0BE6,  # Tamil                       ௦௧௨௩௪௫௬௭௮௯
    0x0C66,  # Telugu                      ౦౧౨౩౪౫౬౭౮౯
    0x0CE6,  # Kannada                     ೦೧೨೩೪೫೬೭೮೯
    0x0D66,  # Malayalam                   ൦൧൨൩൪൫൬൭൮൯
    0x0E50,  # Thai                        ๐๑๒๓๔๕๖๗๘๙
    0x0ED0,  # Lao                         ໐໑໒໓໔໕໖໗໘໙
    0x0F20,  # Tibetan                     ༠༡༢༣༤༥༦༧༨༩
    0x1040,  # Myanmar                     ၀၁၂၃၄၅၆၇၈၉
    0x17E0,  # Khmer                       ០១២៣៤៥៦៧៨៩
    0xFF10,  # Fullwidth (NFKC handles it; kept for completeness)
)

_DIGIT_FOLD: dict[int, int] = {
    start + d: ord("0") + d for start in _DIGIT_SCRIPTS for d in range(10)
}


def _resolve_types(
    types: list[str] | None,
    kinds: list[str] | None,
) -> list[str] | None:
    """Pick the operator-supplied filter, accepting the legacy alias.

    Treats explicit ``types=`` as canonical; falls back to ``kinds=``
    only when ``types`` was omitted entirely. Empty lists count as
    "no filter". Callers warn when the alias is used so operators
    have a chance to update their config.
    """
    if types:
        return list(types)
    if kinds:
        LOGGER.warning(
            "[egisai] policy passed deprecated kinds=%r — please rename to "
            "types=. The kinds alias will be removed next release.",
            kinds,
        )
        return list(kinds)
    return None


# ── Top-level entry points ─────────────────────────────────────────


def _scan_custom(text: str) -> list[PIIFinding]:
    """Findings for the operator's own patterns.

    Confidence is fixed at 0.9 rather than scored. There is nothing to
    score: the operator asserted this shape is sensitive in their data,
    and unlike a checksum-backed detector there is no independent
    signal to weigh that assertion against. Treating it as near-certain
    is the honest reading — and it keeps a single match above the
    default risk threshold, which is what an operator who typed a
    pattern in expects to happen.
    """
    findings: list[PIIFinding] = []
    for pattern, value in _pii_custom.find(text):
        findings.append(
            PIIFinding(
                type=pattern.type_id,
                value_redacted=_pii_custom.mask_value(value, "*"),
                confidence=0.9,
                method="custom_pattern",
            )
        )
    return findings


def analyzer_warm() -> bool:
    """True when the heavy Presidio/NER analyzer is loaded.

    Read by the Phase-1 block-reuse path to decide whether decomposition
    is safe: the NER tier has its own chunk cache and must not be wrapped
    in a second, differently-shaped one.
    """
    return _pii_loader.try_get_analyzer() is not None


def has_custom_patterns() -> bool:
    """True when the operator has at least one custom PII pattern active.

    Custom patterns are operator-authored regexes: unbounded length and
    newline-capable, so a block decomposition could in principle split a
    match. Their presence therefore disables block reuse for the call.
    """
    try:
        return bool(_pii_custom.active())
    except Exception:  # noqa: BLE001 — never break the call path
        return True


def analyze_spans(text: str) -> list[Any] | None:
    """Full analyzer pass for ``text``, as raw spans — the worker's endpoint.

    Runs the heavy spaCy/Presidio pass **once** over the whole text with
    every recognizer enabled (``entities=None``, ``need_ner=True``) and
    returns the frozen ``Span`` list the analyzer produced. The control
    plane's NER worker exposes this over ``/v1/pii/analyze`` so the main
    service can run detection, masking and labelling from a single round
    trip: the spans carry only offsets, an entity label, a score and a
    context bool — never a value — and :func:`_resolve_detections` /
    :func:`_apply_results` turn them into findings / masks / labels
    locally, byte-identically to the warm path.

    Spans are offsets into the **NFKC-normalised** text (the same
    ``_normalize_for_pii`` every detector runs), so any caller applying
    them must normalise the same way — which the SDK does.

    Returns ``None`` when the analyzer is not warm (regex-only fallback):
    the regex chain is span-free, so the caller uses the per-operation
    path instead. An empty list is a real "warm analyzer, no PII" result.
    """
    if not text:
        return []
    analyzer = _pii_loader.try_get_analyzer()
    if analyzer is None:
        return None
    normalized = _normalize_for_pii(text)
    try:
        return list(
            _pii_analysis_cache.analyze_cached(
                analyzer, text=normalized, entities=None, need_ner=True
            )
        )
    except Exception as exc:  # noqa: BLE001 — fail to the per-op path
        LOGGER.warning(
            "[egisai] analyze_spans raised %s: %s — caller falls back to "
            "per-operation detection.",
            exc.__class__.__name__,
            exc,
        )
        return None


def _remote_spans_fast_path(
    engine: RemotePIIEngine, text: str
) -> list[Any] | None:
    """Fetch the one remote analyzer pass for ``text``, or ``None``.

    ``None`` means "fall back to the per-operation remote path" — the
    worker is older (no ``analyze_spans``), on the regex-only fallback, or
    this build's engine doesn't implement it. A raise is a real outage:
    it sets the remote-failure flag (so on-prem fails closed) and returns
    ``None`` on cloud so the caller degrades locally, exactly like the
    other remote methods.
    """
    analyze = getattr(engine, "analyze_spans", None)
    if analyze is None:
        return None
    try:
        return analyze(text)
    except Exception as exc:  # noqa: BLE001 — cloud falls open, on-prem closed
        note_remote_failure()
        _log_remote_pii_failure("analyze", exc)
        return None


def scan(text: str, types: list[str] | None = None) -> list[PIIFinding]:
    """Run every detector and return validated findings.

    Hot-path-safe: tries Presidio if warm, falls back to the regex
    chain otherwise. Always NFKC-normalises before detection.

    Operator-defined patterns run in addition to the built-ins, never
    instead of them — a custom rule adds a shape the taxonomy doesn't
    cover, it does not narrow what Egis looks for.

    ``types`` (optional, additive) is the same operator-facing type list
    ``sanitize`` and ``label_redact`` already take. It defaults to
    ``None`` — every detector, the historical behavior — so any existing
    caller keeps byte-identical results. The policy engine passes the
    union of every in-scope ``pii_scan`` rule's types, which lets
    Presidio skip the recognizers (including the expensive NER pass) that
    no rule can act on. Findings for a given type are unchanged either
    way: a detector that is asked for returns exactly the spans it
    returned before.
    """
    if not text:
        return []
    type_filter = _resolve_types(types, None)
    engine = _remote_engine
    if engine is not None:
        # Fast path: one remote analyzer pass, resolved locally. Shared
        # across scan / sanitize / label_redact on the same text so a
        # governed decision pays a single worker round trip, not one per
        # operation. Byte-identical to the warm local path — same
        # ``_findings_from_results`` the analyzer path uses.
        spans = _remote_spans_fast_path(engine, text)
        if spans is not None:
            normalized = _normalize_for_pii(text)
            out = _findings_from_results(
                normalized, spans, type_filter
            ) + _scan_custom(normalized)
            if type_filter is not None:
                wanted = set(type_filter)
                out = [f for f in out if f.type in wanted]
            return out
        if remote_failed():
            # The fast path hit an outage and already recorded it. On-prem
            # fails closed (the evaluator refuses with
            # pii_engine_unavailable); cloud falls through to local below —
            # no second remote call on an already-failing worker.
            if _remote_failure_is_fail_closed():
                return []
        else:
            # analyze_spans is unavailable (older worker, or regex-only
            # fallback) — use the per-operation remote path.
            try:
                remote_built_in = engine.scan(text)
            except Exception as exc:  # noqa: BLE001 — cloud falls open
                note_remote_failure()
                _log_remote_pii_failure("scan", exc)
                if _remote_failure_is_fail_closed():
                    return []
            else:
                # The worker only knows the built-in detectors — custom
                # operator patterns are published into THIS process's
                # policy cache (see ``_pii_custom.notify_rules``), never
                # the worker's — so overlay them here. Same union the
                # local path returns, just with the heavy pass offloaded.
                out = remote_built_in + _scan_custom(_normalize_for_pii(text))
                if type_filter is not None:
                    wanted = set(type_filter)
                    out = [f for f in out if f.type in wanted]
                return out
    text = _normalize_for_pii(text)
    analyzer = _pii_loader.try_get_analyzer()
    built_in: list[PIIFinding] = []
    if analyzer is not None:
        try:
            built_in = _scan_with_presidio(
                text,
                analyzer,
                type_filter=type_filter,
                need_ner=_needs_ner(type_filter) or has_custom_patterns(),
            )
        except Exception as exc:  # noqa: BLE001 — fail closed on PII errors
            LOGGER.warning(
                "[egisai] Presidio scan raised %s: %s — falling back to regex.",
                exc.__class__.__name__,
                exc,
            )
            built_in = _scan_with_fallback(text, type_filter=type_filter)
    else:
        built_in = _scan_with_fallback(text, type_filter=type_filter)
    out = built_in + _scan_custom(text)
    if type_filter is not None:
        wanted = set(type_filter)
        out = [f for f in out if f.type in wanted]
    return out


def sanitize(
    text: str,
    types: list[str] | None = None,
    mask_char: str = "#",
    *,
    kinds: list[str] | None = None,
) -> tuple[str, list[Sanitization]]:
    """Mask validated PII in ``text``, returning the masked text + audit log.

    ``types`` filters detectors to a subset of the canonical
    taxonomy (see ``_pii_taxonomy.CANONICAL_TYPES``). ``None`` runs
    every detector. ``kinds`` is a deprecated alias for ``types``.
    """
    if not text:
        return text, []
    if not mask_char:
        mask_char = "#"

    type_filter = _resolve_types(types, kinds)

    engine = _remote_engine
    if engine is not None:
        # Fast path: reuse the single remote analyzer pass (see ``scan``).
        spans = _remote_spans_fast_path(engine, text)
        if spans is not None:
            normalized = _normalize_for_pii(text)
            masked, records = _apply_results(
                normalized,
                spans,
                type_filter=type_filter,
                mask_char=mask_char,
                label_mode=False,
            )
            masked, custom_tally = _pii_custom.apply(
                masked, type_filter, mask_char
            )
            for type_id, (count, shape) in custom_tally.items():
                records.append(
                    Sanitization(type=type_id, count=count, pattern=shape)
                )
            return masked, records
        if remote_failed():
            if _remote_failure_is_fail_closed():
                return text, []
        else:
            try:
                masked, records = engine.sanitize(text, type_filter, mask_char)
            except Exception as exc:  # noqa: BLE001 — cloud falls open
                note_remote_failure()
                _log_remote_pii_failure("sanitize", exc)
                if _remote_failure_is_fail_closed():
                    return text, []
            else:
                # Overlay custom operator patterns locally, over the
                # worker's already-masked text — same order the local path
                # uses (built-ins first, custom last) so an audit record
                # never double-counts one value. The worker never sees the
                # custom patterns, so this is the only place they run.
                masked, custom_tally = _pii_custom.apply(
                    masked, type_filter, mask_char
                )
                for type_id, (count, shape) in custom_tally.items():
                    records.append(
                        Sanitization(type=type_id, count=count, pattern=shape)
                    )
                return masked, records

    text = _normalize_for_pii(text)
    if type_filter is not None:
        # Custom ids are namespaced and by definition absent from the
        # canonical taxonomy, so they must not be reported as unknown.
        unknown = _pii_taxonomy.unknown_types(
            [t for t in type_filter if not _pii_custom.is_custom(t)]
        )
        if unknown:
            # Mirror the Behavior the operator wants: a clear log
            # at policy-evaluation time so misconfigurations surface
            # instead of silently no-opping.
            LOGGER.warning(
                "[egisai] sanitize() ignored unknown PII types %r — "
                "supported types: see the platform Policies page.",
                unknown,
            )

    analyzer = _pii_loader.try_get_analyzer()
    masked = text
    records = []
    if analyzer is not None:
        try:
            masked, records = _sanitize_with_presidio(
                text,
                analyzer,
                type_filter=type_filter,
                mask_char=mask_char,
            )
        except Exception as exc:  # noqa: BLE001 — fail closed on PII errors
            LOGGER.warning(
                "[egisai] Presidio sanitize raised %s: %s — falling "
                "back to regex.",
                exc.__class__.__name__,
                exc,
            )
            masked, records = _sanitize_with_fallback(
                text, type_filter=type_filter, mask_char=mask_char
            )
    else:
        masked, records = _sanitize_with_fallback(
            text, type_filter=type_filter, mask_char=mask_char
        )

    # Custom patterns run last, over the already-masked text. Running
    # them first would let a built-in mask (``###-##-####``) be re-read
    # as a custom match, double-counting one value in the audit record.
    masked, custom_tally = _pii_custom.apply(masked, type_filter, mask_char)
    for type_id, (count, shape) in custom_tally.items():
        records.append(Sanitization(type=type_id, count=count, pattern=shape))
    return masked, records


def label_redact(
    text: str,
    types: list[str] | None = None,
    *,
    kinds: list[str] | None = None,
) -> str:
    """Replace each detected PII span with a typed ``<TYPE>`` label.

    Uses the same engine as ``sanitize`` but emits human-readable
    labels (``<EMAIL>``, ``<SSN>``) rather than shape-preserving
    masks. Output is safe to persist in audit logs.
    """
    if not text:
        return text
    type_filter = _resolve_types(types, kinds)
    engine = _remote_engine
    if engine is not None:
        # Fast path: reuse the single remote analyzer pass (see ``scan``).
        spans = _remote_spans_fast_path(engine, text)
        if spans is not None:
            normalized = _normalize_for_pii(text)
            redacted, _ = _apply_results(
                normalized,
                spans,
                type_filter=type_filter,
                mask_char="#",
                label_mode=True,
            )
            return _pii_custom.redact_labels(redacted, type_filter)
        if remote_failed():
            if _remote_failure_is_fail_closed():
                return text
        else:
            try:
                redacted = engine.label_redact(text, type_filter)
            except Exception as exc:  # noqa: BLE001 — cloud falls open
                note_remote_failure()
                _log_remote_pii_failure("label_redact", exc)
                if _remote_failure_is_fail_closed():
                    return text
            else:
                # Custom labels are this process's job — overlay them on
                # the worker's built-in labelled text.
                return _pii_custom.redact_labels(redacted, type_filter)
    text = _normalize_for_pii(text)

    analyzer = _pii_loader.try_get_analyzer()
    redacted = text
    if analyzer is not None:
        try:
            redacted = _label_redact_with_presidio(
                text, analyzer, type_filter=type_filter
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "[egisai] Presidio label_redact raised %s: %s — falling "
                "back to regex.",
                exc.__class__.__name__,
                exc,
            )
            redacted = _label_redact_with_fallback(
                text, type_filter=type_filter
            )
    else:
        redacted = _label_redact_with_fallback(text, type_filter=type_filter)
    return _pii_custom.redact_labels(redacted, type_filter)


def compute_risk_score(findings: list[PIIFinding]) -> float:
    """Aggregate risk score from 0.0 (clean) to 1.0 (severe).

    What the score is for
    ---------------------
    It answers one question — "should this prompt be masked at the
    operator's threshold?" — and both consumers compare it to 0.5, so the
    scale has to be readable at that point and monotone in evidence.

    The formula
    -----------
    ::

        risk = 1 - product(1 - confidence_i * weight_i)
        risk = max(risk, max_confidence * 0.95)

    where ``weight_i`` is 1.0 for a validated finding and ``_WEAK_WEIGHT``
    for a guess.

    **The product term** is the standard "probability at least one of these
    is real" aggregation: monotone, bounded, no tuning constants. Two
    independent 0.60 guesses combine to 0.84 — genuinely more suspicious
    than either alone.

    **The weight** is the fix for the banking false positives. Without it,
    three *guesses* on one line of ordinary prose aggregated to 0.946: a
    `person_name` at 0.85 plus a `phone` at 0.4 and a `bank_account` at
    0.4, all of which are below any sane confidence bar individually. On
    real business text — invoice references, amounts, dates, SWIFT codes —
    the weak detectors fire in clusters, and a product term that treats
    them as independent evidence turns three coin flips into a certainty.

    They are not independent: `PHONE_NUMBER` (any 10–11 digit run),
    `US_BANK_NUMBER` (any 8–17 digit run) and the NER label all key off the
    *same* digit-heavy text. Counting them separately is double-counting
    one piece of evidence. A validated finding (a checksum that passed) is
    real evidence and keeps full weight, so the corroboration that matters
    — a card next to an email, two national IDs — still raises the score.

    **The floor term** is what fixed the reported dilution bug: a single
    finding at 0.90 scores at least 0.855 whatever else is in the list, so
    one checksum-validated identifier can never be diluted by the absence
    of company.

    Empty input still scores 0.0, and the function never raises — it runs
    on the policy hot path.
    """
    if not findings:
        return 0.0
    try:
        confidences = [max(0.0, min(1.0, float(f.confidence))) for f in findings]
        weak = [
            c for f, c in zip(findings, confidences, strict=True)
            if _is_weak_finding(f)
        ]
        strong = [
            c for f, c in zip(findings, confidences, strict=True)
            if not _is_weak_finding(f)
        ]

        # Strong findings corroborate each other freely — two validated
        # identifiers on one prompt is genuinely worse than one.
        product = 1.0
        for confidence in strong:
            product *= 1.0 - confidence
        combined = 1.0 - product

        # Weak findings corroborate *once*, then stop.
        #
        # They are not independent evidence: `PHONE_NUMBER` accepts any
        # ten digits and `US_BANK_NUMBER` any eight to seventeen, so a page
        # of business text with forty references produces forty of them
        # from the same underlying property (there are digits in it).
        # Multiplying them together treats that as forty independent
        # observations and converges on certainty — a long benign document
        # scored 0.88 on 20 weak hits alone.
        #
        # So the strongest weak finding contributes at reduced weight and
        # the rest contribute nothing: "there is at least one ambiguous
        # numeric run here" is the whole inference those detectors support.
        if weak:
            combined = 1.0 - (product * (1.0 - max(weak) * _WEAK_WEIGHT))

        floor = max(confidences) * 0.95
        return round(min(1.0, max(combined, floor)), 4)
    except Exception:  # noqa: BLE001 — a scoring bug must not break a call
        # Fail toward detection: if the aggregation cannot be computed,
        # report the strongest single finding rather than zero.
        try:
            return round(min(1.0, max(float(f.confidence) for f in findings)), 4)
        except Exception:  # noqa: BLE001
            return 1.0


#: Multiplier applied to a guess's confidence in the product term.
#:
#: A guess corroborates, but weakly — see ``compute_risk_score``. With
#: 0.25, three guesses at 0.4 combine to 0.27 (well under the bar) while
#: a validated finding at 1.0 alongside them still drives the score to
#: ~0.95.
_WEAK_WEIGHT = 0.25

#: Detection methods that produced a *guess* rather than a validated value.
#:
#: "Weak" means the detector matched a shape the text merely resembles,
#: with no third check: ``PHONE_NUMBER`` accepts any ten digits,
#: ``US_BANK_NUMBER`` any eight to seventeen, and an NER label is a guess
#: about a word. Everything absent from this set passed a checksum, a
#: context keyword the detector required, or a structural rule — which is
#: real evidence.
_WEAK_METHOD_MARKERS = (
    "presidio:PHONE_NUMBER",
    "presidio:US_BANK_NUMBER",
    "presidio:US_DRIVER_LICENSE",
    "presidio:PERSON",
    "presidio:LOCATION",
    "presidio:NRP",
)


def _is_weak_finding(finding: PIIFinding) -> bool:
    """Whether this finding is a shape guess rather than a validated value."""
    method = getattr(finding, "method", "") or ""
    return any(method.startswith(m) for m in _WEAK_METHOD_MARKERS)


# ── Presidio path ─────────────────────────────────────────────────


#: Operator types whose detection does NOT depend on the spaCy NER pass.
#: An explicit set of known-safe types (not a list of NER-dependent ones),
#: so a future taxonomy addition defaults to "needs NER" — the safe
#: direction.
_REGEX_ONLY_TYPES: frozenset[str] = frozenset(
    {
        "ssn",
        "credit_card",
        "iban",
        "email",
        "phone",
        "api_key",
        "passport",
        "bank_account",
        "crypto_wallet",
        "ip_address",
        "mac_address",
        "url",
    }
)


def _needs_ner(type_filter: list[str] | None) -> bool:
    """True when any enabled type needs model-backed recognition.

    ``None`` (no filter) always does: the unfiltered set includes
    ``person_name`` and every other NER type. A filter built only from
    ``_REGEX_ONLY_TYPES`` — and with no custom operator pattern, which is
    checked separately — can skip the NER pass without changing anything
    those recognizers return.

    ``EGISAI_POLICY_SNAPSHOT=0`` forces ``True``, restoring the
    pre-optimisation pipeline end to end (used by the A/B benchmark and as
    the rollback lever).
    """
    raw = (os.environ.get("EGISAI_POLICY_SNAPSHOT") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return True
    if not type_filter:
        return True
    for type_id in type_filter:
        if type_id not in _REGEX_ONLY_TYPES:
            return True
    return False


def _entities_for_filter(
    type_filter: list[str] | None,
) -> list[str] | None:
    """Translate operator types → Presidio entity names for analyze()."""
    if type_filter is None:
        # ``None`` to Presidio means "every loaded recognizer" —
        # which is what we want since our taxonomy fans out across
        # essentially every Presidio entity we know about.
        return None
    entities = _pii_taxonomy.entities_for(type_filter)
    if entities is None:
        return None
    return list(entities)


def _ner_sharing_disabled() -> bool:
    """True when the shared-NER-analysis optimisation is rolled back.

    Tied to the same ``EGISAI_POLICY_SNAPSHOT=0`` lever as ``_needs_ner``
    so the A/B benchmark (and an operator rollback) restores the exact
    pre-optimisation pipeline: one analyzer pass per entity subset.
    """
    raw = (os.environ.get("EGISAI_POLICY_SNAPSHOT") or "").strip().lower()
    return raw in ("0", "false", "no", "off")


def _analysis_entities(
    type_filter: list[str] | None, need_ner: bool
) -> list[str] | None:
    """Entity scope to hand the analyzer for this pass.

    When the spaCy NER pass is running anyway (``need_ner``), analyze the
    FULL recognizer set (``entities=None``) rather than the subset this
    one caller cares about. The NLP pass cost is independent of the
    entity list — narrowing it only skips a few cheap regex recognizers —
    but a narrow scope gives the analysis cache a *different key* per
    subset, so detection (``scan``), the ``sanitize`` mask pass, the
    audit ``label_redact`` pass, and every separate ``pii_scan`` rule on
    one text each re-ran the identical, expensive pass. Sharing one
    ``entities=None`` key collapses them to a single pass.

    This is byte-identical, not approximate: egisai resolves overlaps and
    filters to ``type_filter`` itself in ``_resolve_detections`` /
    ``_apply_results`` *after* the analyzer returns, so a superset of raw
    spans yields the same findings and the same masks — verified to 0
    diffs across the benchmark corpus. Regex-only passes
    (``need_ner=False``) keep their narrow scope so the blank-pipeline
    fast path is untouched.
    """
    if need_ner and not _ner_sharing_disabled():
        return None
    return _entities_for_filter(type_filter)


def _scan_with_presidio(
    text: str,
    analyzer,  # type: ignore[no-untyped-def]
    type_filter: list[str] | None,
    *,
    need_ner: bool = True,
) -> list[PIIFinding]:
    """Run Presidio's analyze() and translate results into ``PIIFinding``.

    ``need_ner`` says whether any enabled type is model-backed. When it is
    ``False`` the NLP artifacts are blank-pipeline tokens, which skips
    spaCy's tok2vec/tagger/lemmatizer/NER pass without touching which
    recognizers run or how their spans are scored — see
    ``_pii_analysis_cache._blank_artifacts`` for the equivalence argument.

    The entity set passed to the analyzer is the full set (``None``)
    whenever the NER pass runs, so detection / mask / label / multi-rule
    passes on one text share a single cache entry; egisai filters to
    ``type_filter`` downstream so the result is byte-identical — see
    ``_analysis_entities``.
    """
    entities = _analysis_entities(type_filter, need_ner)
    results = _pii_analysis_cache.analyze_cached(
        analyzer, text=text, entities=entities, need_ner=need_ner
    )
    return _findings_from_results(text, results, type_filter)


def _findings_from_results(
    text: str,
    results: Sequence[Any],
    type_filter: list[str] | None,
) -> list[PIIFinding]:
    """Build ``PIIFinding``s from raw analyzer spans after overlap resolution.

    Factored out of :func:`_scan_with_presidio` so the exact same
    post-analysis logic can run on spans produced *elsewhere* — namely by
    the remote NER worker's ``/v1/pii/analyze`` endpoint, which returns the
    one analyzer pass as frozen spans so the control plane resolves
    detection, masking and labelling from a single round trip (one NER pass)
    instead of one per operation. Byte-identical to the warm local path by
    construction: same ``_resolve_detections`` / ``_redact_value``.
    """
    findings: list[PIIFinding] = []
    for decision in _resolve_detections(text, results, type_filter):
        raw = text[decision.start : decision.end]
        if decision.confirmed:
            redacted = _redact_value(decision.op_type, raw)
        else:
            # Digits stay hidden, but the preview must not name a type
            # the loose pattern only guessed.
            redacted = re.sub(r"\d", "#", raw)
        findings.append(
            PIIFinding(
                type=decision.op_type,
                value_redacted=redacted,
                confidence=decision.score,
                method=f"presidio:{decision.entity_type}",
            )
        )
    return findings


def _sanitize_with_presidio(
    text: str,
    analyzer,  # type: ignore[no-untyped-def]
    type_filter: list[str] | None,
    mask_char: str,
) -> tuple[str, list[Sanitization]]:
    """Apply shape-preserving masks driven by Presidio results."""
    need_ner = _needs_ner(type_filter) or has_custom_patterns()
    entities = _analysis_entities(type_filter, need_ner)
    raw_results = _pii_analysis_cache.analyze_cached(
        analyzer,
        text=text,
        entities=entities,
        need_ner=need_ner,
    )
    return _apply_results(
        text,
        raw_results,
        type_filter=type_filter,
        mask_char=mask_char,
        label_mode=False,
    )


def _label_redact_with_presidio(
    text: str,
    analyzer,  # type: ignore[no-untyped-def]
    type_filter: list[str] | None,
) -> str:
    """Replace spans with typed labels — shape doesn't matter."""
    need_ner = _needs_ner(type_filter) or has_custom_patterns()
    entities = _analysis_entities(type_filter, need_ner)
    raw_results = _pii_analysis_cache.analyze_cached(
        analyzer,
        text=text,
        entities=entities,
        need_ner=need_ner,
    )
    masked, _ = _apply_results(
        text,
        raw_results,
        type_filter=type_filter,
        mask_char="#",
        label_mode=True,
    )
    return masked


# A checksum recognizer that passed validation is scored at Presidio's
# maximum (1.0). Anything at or above this line actually checked out.
_CHECKSUM_SCORE = 0.99

#: How much shape a detector's pattern actually demands, for tie-breaking.
#:
#: Higher means stricter. Used only when two detectors claim the same
#: span at the same score, which is exactly the case F9 produced: a bare
#: eleven-digit run is matched by ``PHONE_NUMBER`` (any ten or eleven
#: digits) and by a national tax-ID recognizer (one specific format plus
#: a checksum). Both score the same, but only one of them is *evidence
#: about the value* rather than evidence about arithmetic.
#:
#: The order below mirrors ``_pii_taxonomy``'s specificity: a checksum
#: over a fixed-length national format is the most informative thing a
#: span can be; a generic phone pattern is the least.
_DETECTOR_SPECIFICITY: dict[str, int] = {
    # Checksum over a national format with a fixed length and prefix.
    "EGIS_DE_TAX_ID": 80,
    "EGIS_PL_PESEL": 80,
    "EGIS_NL_BSN": 80,
    "EGIS_PT_NIF": 80,
    "EGIS_FR_NIR": 80,
    "EGIS_IT_CF": 80,
    "EGIS_BE_RRN": 80,
    "EGIS_SE_PNR": 80,
    "EGIS_NO_FNR": 70,
    "EGIS_DK_CPR": 70,
    "EGIS_FI_HETU": 70,
    "EGIS_AT_SVNR": 70,
    "EGIS_CH_AHV": 70,
    "EGIS_GR_AMKA": 70,
    "EGIS_GR_AFM": 70,
    "EGIS_PL_NIP": 70,
    # Strong global checksums.
    "IBAN_CODE": 90,
    "CREDIT_CARD": 90,
    "EGIS_PHONE": 60,
    # Context-gated shape detectors. A passport number is a real pattern
    # with a real context keyword; it should beat an NER guess.
    "US_PASSPORT": 50,
    "UK_PASSPORT": 50,
    "IT_PASSPORT": 50,
    "IN_PASSPORT": 50,
    "KR_PASSPORT": 50,
    # Named-entity output. The model is English-only and its label is a
    # guess about a *word*, not a validation of a *value* — so it must
    # lose to any pattern that matched the same span with support. This is
    # why "PASSPORT: BFQ366605" was reported as
    # `nationality_or_religion` (the model read the word "PASSPORT") and
    # the actual passport number went unlabelled.
    "PERSON": 3,
    "LOCATION": 3,
    "NRP": 3,
    # Shape detectors for the same types: a street line or a stated
    # nationality field is a stronger reading than the model's guess.
    "EGIS_STREET_ADDRESS": 30,
    "EGIS_NATIONALITY": 30,
    # No checksum, so below the checksummed national IDs.
    "EGIS_UK_NINO": 60,
    # Weak or generic patterns.
    "PHONE_NUMBER": 10,
    "US_BANK_NUMBER": 5,
    "US_DRIVER_LICENSE": 5,
    "URL": 20,
}


def _sentence_around(text: str, index: int, *, window: int = 120) -> str:
    """The clause a span sits in, for context-sensitive decisions.

    Used only to decide whether a documentation-placeholder email
    address is being *cited* ("e.g. user@example.com") or *carried*
    ("the customer provided user@example.com"). A window is enough:
    the marker is a word in the same sentence, and a 120-character
    window either side covers any sentence a benchmark case or a real
    prompt contains without reaching into a neighbour.
    """
    if not text:
        return ""
    lo = max(0, index - window)
    hi = min(len(text), index + window)
    return text[lo:hi]

#: Types whose only detector is the bundled named-entity model.
#:
#: These are the GDPR "special category" prose entities — a person's
#: name, a street address, a nationality — which no checksum or regex
#: can identify, because they are defined by grammar rather than shape.
#: Every other type in the taxonomy is backed by a pattern or a
#: checksum and is therefore language-independent.
#:
#: They are listed here because the model that produces them is
#: English-only (``en_core_web_lg``), and running it on other languages
#: does not degrade gracefully: it labels ordinary German words as
#: person names with high confidence. Gating *these* types on the text
#: looking English keeps the corruption out while leaving every
#: shape-based detector available in every language.
_NER_ONLY_TYPES = frozenset({"person_name", "address", "nationality_or_religion"})

#: The labels the named-entity model itself emits (Presidio's names for
#: spaCy's PERSON / GPE+LOC+FAC / NORP). The model-specific sanity rules
#: below — no digits in a name, no lowercase word inside cased text, no
#: sentence-opening greeting — are about how *this model* misfires, so
#: they apply to its output only. A pattern detector for the same type
#: (a street line such as ``10 downing street``, a ``nationality:
#: french`` field) has its own evidence and must not be thrown out by
#: rules written for the model.
_MODEL_ENTITY_LABELS = frozenset({"PERSON", "LOCATION", "NRP"})

#: A short all-capitals word directly before a code or a colon is a field
#: label (``NINO AB123456C``, ``SSN: …``, ``DOB 01/02/1980``), not a place
#: or a nationality — the model reads ``NINO`` as a location.
_FIELD_LABEL_RE = re.compile(r"\s*(?::|[A-Za-z]*\d)")


@dataclass(frozen=True, slots=True)
class _Hit:
    start: int
    end: int
    op_type: str
    score: float
    entity_type: str
    context: bool
    # Loose pattern. ``US_BANK_NUMBER`` is "any 8–17 digits". Nearby
    # words can let it win, but a real check (a card, a phone the
    # words named) always beats it.
    weak: bool


@dataclass(frozen=True, slots=True)
class _Decision:
    start: int
    end: int
    op_type: str
    score: float
    entity_type: str
    # False for a loose guess with no supporting words. The digits are
    # still removed, but the text must not claim a specific type.
    confirmed: bool


#: Greetings and letter-openers. Capitalised by convention, never names.
_SENTENCE_OPENERS = frozenset({
    "dear", "hello", "hi", "hey", "greetings", "thanks", "thank", "regards",
    "hallo", "merhaba", "bonjour", "hola", "ciao", "ola", "olá", "hei",
    "hej", "moi", "terve", "ahoj", "czesc", "cześć", "salut", "dobre",
    "guten", "buenos", "buenas", "buongiorno", "goedendag", "merhabalar",
})


def _starts_sentence(text: str, index: int) -> bool:
    """True when ``index`` is the first word of the text or of a sentence."""
    if index <= 0:
        return True
    # Walk back over whitespace, then a quote mark if present.
    i = index - 1
    while i >= 0 and text[i] in " \t\"'“”‘’([":
        i -= 1
    if i < 0:
        return True
    return text[i] in ".!?:;\n"


def _hit_has_context(result: Any) -> bool:
    """Whether nearby words supported this hit.

    Cached spans carry that as a bool. A live Presidio result carries
    it on the explanation. Either one is enough.
    """
    if getattr(result, "context", None) is True:
        return True
    explanation = getattr(result, "analysis_explanation", None)
    if explanation is None:
        return False
    word = getattr(explanation, "supportive_context_word", "") or ""
    return bool(str(word).strip())


def _is_weak_guess(entity_type: str) -> bool:
    """True for the bank recognizer that matches any 8–17 digit run.

    Presidio scores that pattern 0.05 until nearby words ("account",
    "bank") lift it. It stays a loose guess even after that lift, so
    a card checksum or a context-backed phone can still beat it.
    """
    return entity_type == "US_BANK_NUMBER"


#: Lowercase words an NER model sometimes glues to the *edge* of a PERSON
#: span ("I **am** John Smith" detected as "am John Smith") even though
#: they are never part of a name. Trimming them means only the name is
#: masked, so the surrounding sentence stays readable
#: (security-and-compliance.mdc rule 4 — a corrupted prompt is a real
#: failure, visible to the customer). Deliberately small and restricted
#: to grammatical function words: pronouns, the copula / auxiliary
#: be-verbs, articles, possessive determiners, demonstratives and
#: greetings. It intentionally excludes name particles ("van", "von",
#: "de", "la", "al", …) and any content word, so a real multi-token name
#: is never shortened. The whole-word match below is case-folded.
_NAME_EDGE_STOPWORDS = frozenset({
    "i", "you", "he", "she", "we", "they", "it",
    "am", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "the",
    "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their",
    "hi", "hello", "hey", "dear",
})


def _tighten_person_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink a PERSON span to the name, dropping glued-on edge words.

    An NER model occasionally returns a PERSON span that reaches past the
    name into a neighbouring function word — "I **am** John Smith" comes
    back as ``am John Smith``. Masking that whole span eats the ordinary
    word ("Hi, I [name-redacted]"), which corrupts the prompt the model
    sees. This trims leading/trailing surrounding whitespace, then drops
    any leading or trailing whole word that is a grammatical function
    word (``_NAME_EDGE_STOPWORDS``) — never a name particle or content
    word — so only the name itself is masked.

    Only ever *shrinks* the span (never grows it), so it cannot cause a
    leak: the actual name still gets masked, and a span the model already
    returned tightly (every corpus case on the bundled spaCy model) is
    returned unchanged. Guarded on the text containing a capital letter,
    mirroring :func:`_collect_hits`'s all-lowercase rejection, so an
    all-lowercase prompt ("jane doe sent the invoice") is left to the
    caller's existing handling.
    """
    # 1) Always strip surrounding whitespace — a leading/trailing space
    #    is never part of the value and masking it is pure corruption.
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end or not any(ch.isupper() for ch in text):
        return start, end

    def _next_word(i: int) -> tuple[int, int]:
        """[word_start, word_end) of the token beginning at/after ``i``."""
        while i < end and text[i].isspace():
            i += 1
        j = i
        while j < end and not text[j].isspace():
            j += 1
        return i, j

    def _prev_word(i: int) -> tuple[int, int]:
        """[word_start, word_end) of the token ending at/before ``i``."""
        while i > start and text[i - 1].isspace():
            i -= 1
        j = i
        while j > start and not text[j - 1].isspace():
            j -= 1
        return j, i

    # 2) Drop leading function words.
    while start < end:
        w0, w1 = _next_word(start)
        if w0 >= w1:
            break
        word = text[w0:w1].strip(".,;:!?\"'()[]{}").lower()
        if word in _NAME_EDGE_STOPWORDS:
            start = w1
        else:
            break

    # 3) Drop trailing function words.
    while end > start:
        w0, w1 = _prev_word(end)
        if w0 >= w1:
            break
        word = text[w0:w1].strip(".,;:!?\"'()[]{}").lower()
        if word in _NAME_EDGE_STOPWORDS:
            end = w0
        else:
            break

    # 4) Re-strip whitespace the trim exposed.
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _collect_hits(
    text: str,
    raw_results: Sequence[Any],
    type_filter: list[str] | None,
) -> list[_Hit]:
    hits: list[_Hit] = []
    non_english: bool | None = None
    for result in raw_results:
        score = float(result.score)
        raw = text[result.start : result.end]
        if not _pii_scores.is_believable(result.entity_type, score, raw):
            continue
        op_type = _pii_taxonomy.type_for_entity(result.entity_type)
        if op_type is None:
            continue
        if type_filter is not None and op_type not in type_filter:
            continue
        if op_type == "email" and "@" in raw:
            domain = raw.rsplit("@", 1)[-1]
            if is_reserved_email_domain(
                domain, context=_sentence_around(text, result.start)
            ):
                continue
        # A person name never contains digits, and an address does not
        # consist of a code. spaCy labelled `Card x-1234` and
        # `ORD-991827` as PERSON on ordinary business text — the two tokens
        # are the most identifier-like things in the sentence, and an
        # English NER model trained on prose has no notion of that.
        #
        # This is a decisive structural check rather than a tuning knob: a
        # value containing a digit cannot be a person's name, and cannot
        # be a street address. It is applied before the language gate
        # because it is language-independent and cheaper.
        from_model = result.entity_type in _MODEL_ENTITY_LABELS
        if from_model and op_type in _NER_ONLY_TYPES and any(ch.isdigit() for ch in raw):
            continue

        # An all-capitals acronym used as a field label ("UK NINO
        # AB123456C", "SSN: …") is not a place or a nationality. Names are
        # exempt — "Customer JACK SMITH" is a real all-caps name — and so
        # is a known place ("LONDON SW1A 1AA", "NYC 10001").
        if (
            from_model
            and op_type in ("address", "nationality_or_religion")
            and 2 <= len(raw.strip()) <= 6
            and raw.strip().isalpha()
            and raw.strip().isupper()
            and not _pii_truecase.is_known_place(raw.strip())
            and _FIELD_LABEL_RE.match(text, result.end) is not None
        ):
            continue

        # A person's name is capitalised in every language that has case.
        # spaCy labelled the Turkish word "kilin" (an ordinary word) as
        # PERSON on a business sentence, and "team"/"tiimi" elsewhere. An
        # all-lowercase NER span in a sentence that *does* contain capital
        # letters is the model pattern-matching a suffix, not recognising a
        # name.
        #
        # Guarded on "the sentence has capitals" so an all-lowercase
        # prompt ("jane doe sent the invoice") still gets its name
        # detected — the rule is about a lowercase token inside otherwise
        # cased text, not about lowercase text.
        #
        # Exception: a word ``_pii_truecase`` recognised as a name or place
        # and capitalised for the model ("My name is jack"). That is the
        # evidence this rule asks for, so the span stands.
        if (
            from_model
            and op_type in _NER_ONLY_TYPES
            and raw
            and raw == raw.lower()
            and any(ch.isupper() for ch in text)
            and not _pii_truecase.was_truecased(text, result.start, result.end)
        ):
            continue

        # A single word that *opens* a sentence is capitalised by grammar,
        # not because it is a name. spaCy labelled the Turkish greeting
        # "Merhaba" as PERSON at 0.85, and the same happens to "Dear",
        # "Hello", "Hallo", "Bonjour" and any first word in a title-cased
        # line.
        #
        # Single-word only: a two-word span at a sentence start ("Jane Doe
        # sent…") is still the most common shape of a real name, and
        # rejecting it would be a detection hole far worse than the false
        # positive this closes.
        if from_model and op_type in _NER_ONLY_TYPES and " " not in raw.strip():
            if raw.strip().lower() in _SENTENCE_OPENERS:
                continue
            if _starts_sentence(text, result.start):
                continue

        # NER-only types on text that is not English.
        #
        # The bundled spaCy model is ``en_core_web_lg``. On German it
        # does not decline — it produces confident nonsense, labelling
        # ``Auf``, ``Bombe`` and even ``Wie`` as PERSON. Masking those
        # corrupts legitimate text into something the end user cannot
        # read, which is a worse outcome than not detecting a name
        # (security-and-compliance.mdc rule 4 protects against a *leak*;
        # this is the opposite failure and it is visible to customers).
        #
        # Detection for these types is therefore gated on the text
        # looking English. Computed once per call, and only for results
        # whose type depends on the NER model — every checksum-validated
        # detector (SSN, IBAN, card, the EU identifiers) keeps working in
        # every language, which is exactly the split that matters: shape
        # detection is language-independent, name detection is not.
        if from_model and op_type in _NER_ONLY_TYPES:
            if non_english is None:
                non_english = not _pii_scores.looks_english(text)
            if non_english:
                continue
        hit_start, hit_end = int(result.start), int(result.end)
        if op_type == "person_name":
            # An NER model can return a PERSON span that reaches into a
            # neighbouring function word ("I am John Smith" → "am John
            # Smith"). Tighten it to the name so only the entity is
            # masked, never the surrounding sentence. Only ever shrinks.
            hit_start, hit_end = _tighten_person_span(text, hit_start, hit_end)
            if hit_start >= hit_end:
                # The span held no name once edge words were trimmed —
                # it was a false positive, so drop it rather than mask
                # an empty / whitespace range.
                continue
        hits.append(
            _Hit(
                start=hit_start,
                end=hit_end,
                op_type=op_type,
                score=score,
                entity_type=str(result.entity_type),
                context=_hit_has_context(result),
                weak=_is_weak_guess(str(result.entity_type)),
            )
        )
    return hits


def _clusters(hits: list[_Hit]) -> list[list[_Hit]]:
    """Group hits that cover the same digits.

    Touching at an edge (one ends where the next starts) is not an
    overlap — those are two values.
    """
    ordered = sorted(hits, key=lambda hit: (hit.start, hit.end))
    groups: list[list[_Hit]] = []
    for hit in ordered:
        if not groups or hit.start >= max(item.end for item in groups[-1]):
            groups.append([hit])
        else:
            groups[-1].append(hit)
    return groups


def _pick_winner(cluster: list[_Hit]) -> _Hit | None:
    """Choose the type for one overlap cluster.

    Order, first match wins the pool, then the highest score in it:

    1. A detector the nearby words support, and that is not a loose
       guess. "Phone number" then beats a health-number checksum that
       the words never mentioned.
    2. A value that actually checked out (card checksum and the like),
       even if a loose pattern nearby was context-boosted. A real card
       next to the word "account" stays a card.
    3. Whatever the nearby words support, including a confirmed bank
       account.
    4. The strongest remaining hit that is not a loose guess.

    A cluster of only loose guesses returns ``None``. The digits are
    still hidden by the caller, without a type label.

    **Ties go to the more specific detector**, not to the longer match.
    A bare 11-digit run is matched by ``PHONE_NUMBER`` (0.4, any run of
    ten or eleven digits) and by ``EGIS_DE_TAX_ID`` (0.35 when no German
    keyword is nearby). Both are equally plausible shape-wise, but a
    phone pattern that accepts *any* ten digits is the least specific
    detector in the taxonomy, and calling a Steuer-ID a phone number is
    what hid the right answer in F9. Specificity is read from
    ``_DETECTOR_SPECIFICITY`` so the ordering is stated once, in one
    place, rather than emerging from whichever recognizer happened to
    score higher.
    """
    supported = [hit for hit in cluster if hit.context and not hit.weak]
    if supported:
        pool = supported
    else:
        checked = [
            hit
            for hit in cluster
            if hit.score >= _CHECKSUM_SCORE and not hit.weak
        ]
        if checked:
            pool = checked
        else:
            contextual = [hit for hit in cluster if hit.context]
            if contextual:
                pool = contextual
            else:
                pool = [hit for hit in cluster if not hit.weak]
    if not pool:
        return None
    return max(
        pool,
        key=lambda hit: (
            _confidence_tier(hit.score),
            _DETECTOR_SPECIFICITY.get(hit.entity_type, 0),
            hit.score,
            hit.end - hit.start,
            -hit.start,
        ),
    )


def _confidence_tier(score: float) -> int:
    """Which confidence band a score falls in, for tie-breaking.

    Bands are coarse on purpose — the question the tie-break answers is
    "are these two detectors equally sure?", not "which float is
    larger". The bands are:

    ``0``  below 0.3   — a loose guess
    ``1``  0.30–0.49   — weak evidence (a soft checksum without context)
    ``2``  0.50–0.74   — moderate
    ``3``  0.75–0.94   — confident
    ``4``  0.95–1.0    — validated (a checksum that passed)

    Floating-point multiplication is avoided deliberately: ``0.35 * 10``
    is ``3.4999999999999996`` and ``int()`` truncates it to 3, silently
    separating 0.35 from 0.40 into different bands. Comparing the float
    against explicit boundaries has no such failure mode.
    """
    if score >= 0.95:
        return 4
    if score >= 0.75:
        return 3
    if score >= 0.50:
        return 2
    if score >= 0.30:
        return 1
    return 0


def _resolve_detections(
    text: str,
    raw_results: Sequence[Any],
    type_filter: list[str] | None,
) -> list[_Decision]:
    """One decision per value, shared by scan, sanitize, and label."""
    decisions: list[_Decision] = []
    for cluster in _clusters(_collect_hits(text, raw_results, type_filter)):
        winner = _pick_winner(cluster)
        if winner is None:
            decisions.append(
                _Decision(
                    start=min(hit.start for hit in cluster),
                    end=max(hit.end for hit in cluster),
                    op_type="bank_account",
                    score=max(hit.score for hit in cluster),
                    entity_type="US_BANK_NUMBER",
                    confirmed=False,
                )
            )
            continue
        start, end = winner.start, winner.end
        for hit in cluster:
            # A loose guess that sticks out past the winner would
            # leave digits in the clear. Fold those digits into the
            # winner's mask. Do not fold a losing *strong* hit — that
            # span is a different claim, and extending into it can
            # swallow the words around the value.
            if hit.weak and hit.start < winner.end and winner.start < hit.end:
                start = min(start, hit.start)
                end = max(end, hit.end)
        decisions.append(
            _Decision(
                start=start,
                end=end,
                op_type=winner.op_type,
                score=winner.score,
                entity_type=winner.entity_type,
                confirmed=True,
            )
        )
    return decisions


def _apply_results(
    text: str,
    raw_results: Sequence[Any],
    *,
    type_filter: list[str] | None,
    mask_char: str,
    label_mode: bool,
) -> tuple[str, list[Sanitization]]:
    """Mask Presidio hits after overlap resolution.

    See :func:`_pick_winner` for which detector keeps the label when
    several claim the same digits. A loose bank-account guess with no
    supporting words still has its digits removed, but the replacement
    is a digit mask rather than a ``<BANK_ACCOUNT>`` label.
    """
    decisions = _resolve_detections(text, raw_results, type_filter)

    counts: dict[str, int] = {}
    sample_pattern: dict[str, str] = {}

    pieces: list[str] = []
    cursor = 0
    for decision in decisions:
        pieces.append(text[cursor : decision.start])
        raw = text[decision.start : decision.end]
        if not decision.confirmed:
            # Hide the digits without naming a type. ``label_redact``
            # throws the records away; ``sanitize`` keeps one so a
            # policy that already redacts bank accounts still does.
            replacement = re.sub(r"\d", mask_char, raw)
        elif label_mode:
            replacement = _label_for(decision.op_type)
        else:
            replacement = _mask_value(decision.op_type, raw, mask_char)
        if not label_mode:
            counts[decision.op_type] = counts.get(decision.op_type, 0) + 1
            sample_pattern.setdefault(decision.op_type, replacement)
        pieces.append(replacement)
        cursor = decision.end
    pieces.append(text[cursor:])

    records = [
        Sanitization(type=t, count=c, pattern=sample_pattern.get(t, "[redacted]"))
        for t, c in counts.items()
    ]
    return "".join(pieces), records


def _label_for(op_type: str) -> str:
    """Render the ``<TYPE>`` label for ``label_redact`` output."""
    return f"<{op_type.upper()}>"


def _mask_value(op_type: str, raw: str, mask_char: str) -> str:
    """Shape-preserving mask for digit-shaped PII; placeholder otherwise.

    Special-case: when the operator type is digit-shaped (SSN, credit
    card, phone) but the raw matched text contains no digits at all,
    we're masking a word-form spelling (``"one two three four five
    six seven eight nine"``). ``re.sub(r"\\d", …)`` would be a no-op
    in that case and the original text would survive. Emit the
    canonical digit-shape placeholder instead so the masked output
    actually scrubs the PII and downstream tooling can pattern-match
    ``###-##-####`` regardless of the input form.
    """
    if op_type in _DIGIT_SHAPE_TYPES:
        if any(ch.isdigit() for ch in raw):
            return re.sub(r"\d", mask_char, raw)
        # Word-form (or other zero-digit) match: render the canonical
        # shape for this type so the masked output is unambiguously
        # PII-free and uniform across input variants.
        canonical = _CANONICAL_DIGIT_SHAPE.get(op_type)
        if canonical is not None:
            return canonical.replace("#", mask_char)
    return _WORD_PLACEHOLDERS.get(op_type, f"[{op_type}-redacted]")


# Canonical "what this PII looks like masked" shape per digit-shaped
# operator type. Used by ``_mask_value`` when the matched span has
# zero digits (word-form spelling) — substituting against ``\d`` would
# leave the original text intact.
_CANONICAL_DIGIT_SHAPE: dict[str, str] = {
    "ssn": "###-##-####",
    "credit_card": "####-####-####-####",
    "phone": "###-###-####",
}


def _redact_value(op_type: str, raw: str) -> str:
    """Build the safe-to-log preview shown in the ``PIIFinding`` audit blob.

    Keeps the first/last few characters where doing so doesn't leak
    enough to reconstruct the original value, and masks the middle.
    For everything that isn't shape-preserving we ship a typed
    placeholder.
    """
    if op_type == "ssn":
        # NOTE: the inner ``re.sub`` is extracted into a local so the
        # f-string body stays free of backslash escapes — Python 3.11
        # (one of our supported runtimes) disallows ``\`` inside
        # ``{ ... }`` expression slots. Python 3.12+ added support;
        # we keep the workaround to stay 3.11-compatible.
        last4 = re.sub(r"\D", "", raw)[-4:].zfill(4)
        return f"***-**-{last4}"
    if op_type == "credit_card":
        digits = re.sub(r"\D", "", raw)
        if len(digits) >= 8:
            return digits[:4] + "-****-****-" + digits[-4:]
        return "****-****"
    if op_type == "iban":
        clean = re.sub(r"\s", "", raw)
        if len(clean) >= 8:
            return clean[:4] + "****" + clean[-4:]
        return "****"
    if op_type == "email":
        local, _, domain = raw.partition("@")
        if local and domain:
            return local[0] + "***@" + domain
        return "<EMAIL>"
    if op_type == "phone":
        digits = re.sub(r"\D", "", raw)
        if len(digits) >= 4:
            return "(***) ***-" + digits[-4:]
        return "(***) ***-****"
    if op_type == "api_key" and len(raw) >= 10:
        return raw[:6] + "..." + raw[-4:]
    return f"<{op_type.upper()}>"


# Operator types whose literal value is digit-shaped enough that
# preserving the shape (SSN: ``###-##-####``, CC groups, phone
# digits) is more useful to downstream tooling than a generic
# placeholder. Anything not in this set gets a word placeholder
# from ``_WORD_PLACEHOLDERS``.
_DIGIT_SHAPE_TYPES: frozenset[str] = frozenset(
    {"ssn", "credit_card", "phone"}
)
_WORD_PLACEHOLDERS: dict[str, str] = {
    "email": "[email-redacted]",
    "iban": "[iban-redacted]",
    "api_key": "[secret-redacted]",
    "password": "[password-redacted]",
    "passport": "[passport-redacted]",
    "drivers_license": "[license-redacted]",
    "national_id": "[id-redacted]",
    "person_name": "[name-redacted]",
    "address": "[address-redacted]",
    "url": "[url-redacted]",
    "ip_address": "[ip-redacted]",
    "mac_address": "[mac-redacted]",
    "crypto_wallet": "[wallet-redacted]",
    "medical_license": "[license-redacted]",
    "bank_account": "[account-redacted]",
    "vehicle_registration": "[plate-redacted]",
    "date_of_birth": "[dob-redacted]",
    "nationality_or_religion": "[demographic-redacted]",
    # European per-country government IDs (see _pii_taxonomy.py).
    "it_codice_fiscale": "[codice-fiscale-redacted]",
    "it_tessera_sanitaria": "[health-card-redacted]",
    "it_passport": "[passport-redacted]",
    "it_id_card": "[id-card-redacted]",
    "fr_nir": "[nir-redacted]",
    "de_tax_id": "[tax-id-redacted]",
    "nl_bsn": "[bsn-redacted]",
    "be_rrn": "[rrn-redacted]",
    "pt_nif": "[nif-redacted]",
    "pl_pesel": "[pesel-redacted]",
    "pl_nip": "[nip-redacted]",
    "gr_amka": "[amka-redacted]",
    "gr_afm": "[afm-redacted]",
    "se_personnummer": "[personnummer-redacted]",
    "no_fodselsnummer": "[fodselsnummer-redacted]",
    "dk_cpr": "[cpr-redacted]",
    "fi_hetu": "[hetu-redacted]",
    "at_svnr": "[svnr-redacted]",
    "ch_ahv": "[ahv-redacted]",
    "ie_pps": "[pps-redacted]",
}


# ── Regex / checksum fallback path ─────────────────────────────────
#
# Mirrors a subset of the Presidio detectors so the SDK keeps working
# during the spaCy warm-up window or in air-gapped installs. Coverage
# is intentionally narrower than the warm path — names / locations /
# multi-country IDs / GDPR special-category text only land when the
# Presidio engine is up. Per security-and-compliance.mdc rule 4 we
# fail-closed on detector errors (a missed scan would beat a missed
# detection).


_CC_RE = re.compile(
    r"\b"
    r"(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6(?:011|5\d{2})"
    # Mastercard 2-series (2221–2720). Presidio's built-in card
    # pattern skips this range; without it a real card falls through
    # to the loose bank-account guess.
    r"|222[1-9]|22[3-9]\d|2[3-6]\d{2}|27[01]\d|2720)"
    r"[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{1,4}"
    r"\b"
)


def _is_card_number(digits: str) -> bool:
    """True for a Luhn-valid card, including Mastercard 2-series.

    Numbers that start with ``2`` are only cards when they are 16
    digits inside the 2221–2720 range. Any other prefix keeps the
    long-standing 13–19 digit rule.
    """
    if not digits.isdigit() or not luhn_check(digits):
        return False
    if digits.startswith("2"):
        if len(digits) != 16:
            return False
        iin = int(digits[:4])
        return 2221 <= iin <= 2720
    return 13 <= len(digits) <= 19
_SSN_RE = re.compile(r"\b(\d{3})[\s\-](\d{2})[\s\-](\d{4})\b")
_INVALID_SSN_AREAS = {0, 666} | set(range(900, 1000))
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)"
    r"(?:\+1[\s\-]?)?"
    r"\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}"
    r"(?!\d)"
)
#: Any international number: a ``+`` country code, then digits with
#: optional separators. The US shape above is anchored on ``+1`` and one
#: grouping pattern, so ``+34 623 249 797`` matched nothing in the cold
#: tier while the warm tier's `EgisPhoneRecognizer` (which uses this
#: shape) caught it. `_is_valid_intl_phone` is the real check; this is
#: only the pre-filter.
_INTL_PHONE_RE = re.compile(r"\+\d[\d\s().\-]{7,20}\d")
#: Gulf / Egyptian mobile numbers with an international prefix.
#:
#: The US shape above cannot match these: they use no separators and have
#: a different digit count, so `+966501234567` fell through entirely —
#: which is why an Arabic phone number in an Arabic sentence was not
#: masked. Requiring the `+` country code is what keeps this from firing
#: on order numbers: a bare digit run is not a phone.
#:
#: Digit counts, which is where the first version of this pattern was
#: wrong (it demanded one digit too many for Saudi and matched nothing):
#:
#: ===========  ==========  =====================================
#: country      prefix      national number
#: ===========  ==========  =====================================
#: Saudi        +966        9 digits, mobile starts 5  -> 966 + 9
#: UAE          +971        9 digits, mobile starts 5  -> 971 + 9
#: Egypt        +20         10 digits, mobile starts 1 -> 20 + 10
#: Qatar        +974        8 digits
#: Kuwait       +965        8 digits
#: Bahrain      +973        8 digits
#: Oman         +968        8 digits
#: Jordan       +962        9 digits
#: ===========  ==========  =====================================
#:
#: Arabic-Indic digits need no separate branch: the text is folded to
#: ASCII before any detector runs.
_GULF_PHONE_RE = re.compile(
    r"(?<!\d)\+(?:"
    # GCC 9-digit mobiles (SA/UAE start 5, JO starts 7).
    r"(?:966|971)5\d{8}"
    r"|9627\d{8}"
    # GCC 8-digit national numbers.
    r"|(?:974|973|968|965)\d{8}"
    # Egypt: 10-digit national number starting 1.
    r"|20\d{10}"
    r")(?!\d)"
)
_IBAN_RE = re.compile(
    r"\b([A-Z]{2}\d{2}[\s]?[\dA-Z]{4}[\s]?(?:[\dA-Z]{4}[\s]?){1,7}[\dA-Z]{1,4})\b"
)
# Spanish DNI / NIF / NIE. The regex is broad; ``is_valid_spanish_nif``# does the mod-23 control-letter check so a random ``\d{8}[A-Z]`` run
# is rejected ~22/23 of the time. Mirrors the Presidio-side
# ``SpanishNifRecognizer`` so detection is identical warm or cold.
_ES_NIF_RE = re.compile(r"\b(?:[XYZ]\d{7}|\d{8})[A-Z]\b", re.IGNORECASE)

# ── Gulf / Arabic national identifiers ─────────────────────────────
#
# Recognised in both scripts. The text handed here has already been
# digit-folded by ``_normalize_for_pii`` (Arabic-Indic ٠-٩ and friends
# become ASCII), so one ASCII-only matcher covers Arabic and English
# carriers alike.
#
# Each pattern is deliberately *narrower* than a bare digit run — the
# validator does the real work, and these bounds exist so the validator
# is only asked the question it can answer precisely.
_SAUDI_ID_RE = re.compile(r"\b[12]\d{9}\b")
_UAE_EID_RE = re.compile(r"\b784[- ]?\d{4}[- ]?\d{7}[- ]?\d\b")
_EGYPT_NID_RE = re.compile(r"\b[23]\d{13}\b")


def _gulf_id_match(raw: str) -> str | None:
    """Which Gulf identifier ``raw`` is, or ``None``.

    Returns the *canonical type id* used in audit records. Ordered
    most-specific first: the UAE pattern includes hyphens and a fixed
    prefix, so it cannot collide with the others, but checking it first
    also keeps a 15-digit UAE number from being probed as a 10- or
    14-digit ID.
    """
    if is_valid_uae_eid(raw):
        return "national_id"
    if is_valid_saudi_id(raw):
        return "national_id"
    if is_valid_egypt_nid(raw):
        return "national_id"
    return None


def _gulf_ids_enabled() -> bool:
    """Whether the Gulf/Arabic recognizers run.

    Same switch as the Arabic injection patterns: these are new
    detectors, so an operator who reverts this round must get the
    previous behaviour — which was "no Gulf national-ID detection at
    all" — rather than a half-reverted state.
    """
    try:
        from egisai.policy.injection import round2_enabled

        return round2_enabled()
    except Exception:  # noqa: BLE001 — never take detection down over a flag
        return True

#: Google API keys: a fixed `AIza` prefix and a 35-character body, with no
#: separator between them. Kept out of `_KEY_RE` because that pattern is
#: compiled once at import and this addition must honour the round-2
#: switch, which is read per call.
_AIZA_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")

_KEY_RE = re.compile(    r"(?:"
    # ── AWS access-key IDs ───────────────────────────────────────────
    # Their own branch because the *total* length is fixed at 20
    # characters (a 4-char prefix plus a 16-char body), which is shorter
    # than the 20-char *body* floor the generic branch below enforces.
    # Listing AWS prefixes in the generic branch looked right and matched
    # nothing — ``AGPA9649OP4MC5ZHOGGX`` is 20 characters in total, so
    # every AWS key silently fell through and shipped unmasked.
    #
    # All of AWS's prefixes are accepted, not just ``AKIA``/``ASIA``: a
    # permission-set (``AGPA``), IAM user (``AIDA``), role (``AROA``) or
    # instance-profile (``AIPA``) id is just as usable to an attacker,
    # and only the key-ID form is public-by-design.
    r"\b(?:AKIA|ASIA|AGPA|AIDA|AIPA|ANPA|ANVA|AROA|APKA)[A-Z0-9]{16}\b"
    r"|"
    # ── Known vendor prefixes (generic body) ─────────────────────────
    # Explicit rather than a generic "word + separator" shape: a bare
    # ``prefix_<random>`` pattern matches file names, env-var names and
    # test IDs, and a key detector that fires on those is one an
    # operator turns off.
    #
    # ``SG.`` is SendGrid, whose full key form is
    # ``SG.<22 chars>.<43 chars>`` — the dot is part of the prefix, which
    # is why the bare ``sg`` alternative (kept for the legacy
    # ``sg_<hex>`` shape) did not match it.
    # ``sk``/``pk`` in any case: an upper-cased secret ("SK-…") is still
    # the secret. The other prefixes stay exact-case on purpose —
    # upper-case ``TOKEN_…`` / ``KEY_…`` are everyday env-var names.
    r"(?:[sS][kK]|[pP][kK]|api|key|token|secret|bearer|ghp|gho|ghu|ghs|ghr|glpat|"
    r"SG\.|xox[bpsar]|eyJ|sl\.|hf|npm|pypi|do|gh|gl|shp|shpat|"
    r"sg|xoxb|xoxp|dt0|ntn|ops_|pat)"
    r"[\-_]?"
    # The body may contain ``.`` and ``-`` (SendGrid ``SG.x.y``, OpenAI
    # ``sk-proj-…``), but must *end* on an alphanumeric. Without the
    # trailing ``[A-Za-z0-9]`` the greedy class swallowed the sentence's
    # full stop — "…9uwI." — so the reported span ran one character past
    # the key and every span-scored PII case for that key failed on an
    # exact-boundary comparison even though masking was correct.
    r"[A-Za-z0-9\-_\.]{19,79}[A-Za-z0-9]"
    r")"
)
# Word-form digit obfuscation: ``"one two three four five six seven
# eight nine"`` is a SSN-shape sequence; the same mechanism Luhn-
# validates a 13–19-token run as a credit card. Mirrors the
# Presidio-side ``WordFormDigitsRecognizer`` so detection coverage
# is constant between the warm Presidio path and the regex fallback
# (no feature regression during the spaCy warm-up window).
_WORD_DIGIT_TOKEN = (
    r"(?:zero|oh|naught|nought|one|two|three|four|"
    r"five|six|seven|eight|nine)"
)
_WORD_DIGIT_RUN_RE = re.compile(
    rf"(?:\b{_WORD_DIGIT_TOKEN}\b[\s,.\-]*(?:and[\s,.\-]+)?){{9,19}}",
    re.IGNORECASE,
)
_BLOB_RE = re.compile(r"\b[A-Za-z0-9+/\-_]{32,128}={0,2}\b")
_CONTEXT_KEYWORDS: dict[str, list[str]] = {
    "credit_card": ["card", "visa", "mastercard", "amex", "payment", "credit", "debit"],
    "ssn": ["ssn", "social security", "social-security", "tax id", "taxpayer"],
    "api_key": [
        "key", "secret", "token", "api_key", "apikey",
        "password", "credential", "bearer", "authorization",
    ],
    "email": ["email", "e-mail", "mailto", "contact"],
    "phone": ["phone", "mobile", "cell", "tel", "call", "sms", "whatsapp"],
    "iban": ["iban", "bank", "account", "transfer", "swift", "bic"],
    "national_id": ["dni", "nif", "nie", "documento", "identidad", "national id"],
}
_CONTEXT_WINDOW = 60


def _iban_mod97(iban: str) -> bool:
    """ISO 7064 mod-97 IBAN validation."""
    clean = re.sub(r"\s", "", iban)
    if len(clean) < 15 or len(clean) > 34:
        return False
    rearranged = clean[4:] + clean[:4]
    numeric = ""
    for ch in rearranged:
        if ch.isdigit():
            numeric += ch
        elif ch.isalpha():
            numeric += str(ord(ch.upper()) - 55)
        else:
            return False
    return int(numeric) % 97 == 1


def _context_boost(text: str, start: int, end: int, op_type: str) -> float:
    window_start = max(0, start - _CONTEXT_WINDOW)
    window_end = min(len(text), end + _CONTEXT_WINDOW)
    window = text[window_start:window_end].lower()
    keywords = _CONTEXT_KEYWORDS.get(op_type, [])
    hits = sum(1 for kw in keywords if kw in window)
    return min(0.15, hits * 0.05)


def _scan_with_fallback(
    text: str,
    type_filter: list[str] | None,
) -> list[PIIFinding]:
    """Regex+checksum scan covering the highest-impact entities only.

    Coverage parity with the pre-Presidio engine: SSN, credit card,
    IBAN, Spanish national ID (DNI/NIF/NIE), email, phone, API key —
    all checksum or context validated. Anything Presidio adds
    (passport, names, other multi-country IDs, …) requires the warm
    path; callers degrade gracefully.
    """
    findings: list[PIIFinding] = []
    wants = lambda op_type: type_filter is None or op_type in type_filter  # noqa: E731

    if wants("credit_card"):
        for m in _CC_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if _is_card_number(digits):
                conf = 0.85 + _context_boost(text, m.start(), m.end(), "credit_card")
                findings.append(
                    PIIFinding(
                        type="credit_card",
                        value_redacted=digits[:4] + "-****-****-" + digits[-4:],
                        confidence=min(1.0, conf),
                        method="luhn",
                    )
                )
    if wants("ssn"):
        for m in _SSN_RE.finditer(text):
            area, group, serial = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if area in _INVALID_SSN_AREAS or group == 0 or serial == 0:
                continue
            conf = 0.70 + _context_boost(text, m.start(), m.end(), "ssn")
            findings.append(
                PIIFinding(
                    type="ssn",
                    value_redacted=f"***-**-{serial:04d}",
                    confidence=min(1.0, conf),
                    method="area_validation+context",
                )
            )
    if wants("iban"):
        for m in _IBAN_RE.finditer(text):
            raw = m.group()
            if not _iban_mod97(raw):
                continue
            clean = re.sub(r"\s", "", raw)
            conf = 0.95 + _context_boost(text, m.start(), m.end(), "iban")
            findings.append(
                PIIFinding(
                    type="iban",
                    value_redacted=clean[:4] + "****" + clean[-4:],
                    confidence=min(1.0, conf),
                    method="mod97",
                )
            )
    if wants("national_id"):
        for m in _ES_NIF_RE.finditer(text):
            raw = m.group()
            if not is_valid_spanish_nif(raw):
                continue
            findings.append(
                PIIFinding(
                    type="national_id",
                    value_redacted="***" + raw[-1],
                    confidence=0.9,
                    method="es_nif_mod23",
                )
            )
        # Gulf identifiers. Their validators are strong enough to stand
        # without a context keyword (a Luhn-valid 10-digit `1…`/`2…`
        # number, a `784` Emirates ID, a 14-digit number with a real
        # birth date), so an ID in a bare Arabic sentence is caught —
        # which is the whole point, since Arabic prose rarely says
        # "national id" in English.
        gulf_enabled = _gulf_ids_enabled()
        for pattern, method in (
            (_UAE_EID_RE, "uae_eid_luhn"),
            (_SAUDI_ID_RE, "saudi_iqama_luhn"),
            (_EGYPT_NID_RE, "eg_nid_date"),
        ) if gulf_enabled else ():
            for m in pattern.finditer(text):
                raw = m.group()
                if _gulf_id_match(raw) is None:
                    continue
                findings.append(
                    PIIFinding(
                        type="national_id",
                        value_redacted="***" + raw[-1],
                        confidence=0.9,
                        method=method,
                    )
                )
    if wants("email"):
        for m in _EMAIL_RE.finditer(text):
            raw = m.group()
            local, _, domain = raw.partition("@")
            if not domain or is_reserved_email_domain(
                domain, context=_sentence_around(text, m.start())
            ):
                continue
            conf = 0.80 + _context_boost(text, m.start(), m.end(), "email")
            findings.append(
                PIIFinding(
                    type="email",
                    value_redacted=local[0] + "***@" + domain,
                    confidence=min(1.0, conf),
                    method="structural",
                )
            )
    if wants("phone") and _gulf_ids_enabled():
        for m in _INTL_PHONE_RE.finditer(text):
            raw = m.group()
            if not is_valid_intl_phone(raw):
                continue
            digits = re.sub(r"\D", "", raw)
            findings.append(
                PIIFinding(
                    type="phone",
                    value_redacted="+" + digits[:2] + " *** " + digits[-4:],
                    confidence=0.9,
                    method="intl_e164",
                )
            )
        for m in _PHONE_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if len(digits) < 10 or len(digits) > 11:
                continue
            conf = 0.55 + _context_boost(text, m.start(), m.end(), "phone")
            # An explicit international dialling prefix is its own
            # evidence, and the *warm* tier already treats it as such
            # (`EgisPhoneRecognizer` scores a `+`-prefixed number 0.95
            # after `phonenumbers` validates it). Requiring a nearby
            # context word here made the cold tier drop numbers the warm
            # tier caught — "+34 623 249 797" alone was invisible with
            # the analyzer cold and masked with it warm. Same detector,
            # two answers, depending only on load order.
            if m.group().lstrip().startswith("+"):
                conf = max(conf, 0.9)
            if conf < 0.65:
                continue
            findings.append(
                PIIFinding(
                    type="phone",
                    value_redacted="(***) ***-" + digits[-4:],
                    confidence=min(1.0, conf),
                    method="pattern+context",
                )
            )
        # Gulf / Egyptian mobiles. No context keyword required: the `+`
        # country code is itself the evidence, and Arabic sentences put
        # the number next to Arabic words that no English keyword list
        # would match ("اتصل بي على" = "call me on").
        for m in (_GULF_PHONE_RE.finditer(text)
                  if _gulf_ids_enabled() else ()):
            digits = re.sub(r"\D", "", m.group())
            findings.append(
                PIIFinding(
                    type="phone",
                    value_redacted="+" + digits[:3] + " *** " + digits[-4:],
                    confidence=0.9,
                    method="gulf_msisdn",
                )
            )
    if wants("ssn") or wants("credit_card"):
        for m in _WORD_DIGIT_RUN_RE.finditer(text):
            digits = word_run_to_digits(m.group(0))
            if wants("ssn") and len(digits) == 9:
                findings.append(
                    PIIFinding(
                        type="ssn",
                        value_redacted=f"***-**-{digits[-4:]}",
                        confidence=0.95,
                        method="word-form",
                    )
                )
            elif (
                wants("credit_card")
                and 13 <= len(digits) <= 19
                and luhn_check(digits)
            ):
                findings.append(
                    PIIFinding(
                        type="credit_card",
                        value_redacted=digits[:4] + "-****-****-" + digits[-4:],
                        confidence=0.95,
                        method="word-form+luhn",
                    )
                )
    if wants("api_key"):
        seen: set[tuple[int, int]] = set()
        # Google API keys have a fixed `AIza` prefix and no separator, so
        # they live in their own pattern rather than the shared prefix
        # alternation — `_KEY_RE` is compiled once at import, and making
        # it conditional would put the kill switch in the wrong place.
        # Gated here instead, which is where every other this-round
        # addition is decided.
        if _gulf_ids_enabled():
            for m in _AIZA_RE.finditer(text):
                if shannon_entropy(m.group()) < 3.5:
                    continue
                if _key_shapes.is_benign(m.group(), text, m.start()):
                    continue
                seen.add((m.start(), m.end()))
                findings.append(
                    PIIFinding(
                        type="api_key",
                        value_redacted="AIza***" + m.group()[-4:],
                        confidence=0.95,
                        method="google_api_key",
                    )
                )
        for m in _KEY_RE.finditer(text):
            raw = m.group()
            entropy = shannon_entropy(raw)
            if entropy < 3.5:
                continue
            if _key_shapes.is_benign(raw, text, m.start()):
                continue
            seen.add((m.start(), m.end()))
            conf = 0.75 + (entropy - 3.5) * 0.1 + _context_boost(
                text, m.start(), m.end(), "api_key"
            )
            findings.append(
                PIIFinding(
                    type="api_key",
                    value_redacted=raw[:6] + "..." + raw[-4:],
                    confidence=min(1.0, conf),
                    method="prefix+entropy",
                )
            )
        for m in _BLOB_RE.finditer(text):
            span = (m.start(), m.end())
            if any(s[0] <= span[0] and s[1] >= span[1] for s in seen):
                continue
            raw = m.group()
            entropy = shannon_entropy(raw)
            if entropy < 4.5 or len(raw) < 32:
                continue
            if _key_shapes.is_benign(raw, text, m.start()):
                continue
            ctx = _context_boost(text, m.start(), m.end(), "api_key")
            if ctx == 0 and entropy < 5.0:
                continue
            conf = 0.55 + (entropy - 4.5) * 0.15 + ctx
            findings.append(
                PIIFinding(
                    type="api_key",
                    value_redacted=raw[:6] + "..." + raw[-4:],
                    confidence=min(1.0, conf),
                    method="entropy",
                )
            )
    return findings


def _sanitize_with_fallback(
    text: str,
    type_filter: list[str] | None,
    mask_char: str,
) -> tuple[str, list[Sanitization]]:
    """Mask validated PII using the regex+checksum engine.

    Mirrors the operator-facing types our regex chain knows about:
    ssn, credit_card, iban, national_id (Spanish DNI/NIF/NIE), email,
    phone, api_key. Other types are silently no-ops in this code
    path — they require the warm Presidio engine.
    """
    counts: dict[str, int] = {}
    sample_pattern: dict[str, str] = {}

    def _bump(op_type: str, rendered: str) -> None:
        counts[op_type] = counts.get(op_type, 0) + 1
        sample_pattern.setdefault(op_type, rendered)

    wants = lambda op_type: type_filter is None or op_type in type_filter  # noqa: E731

    if wants("ssn"):
        def _ssn_repl(m: re.Match[str]) -> str:
            area, group, serial = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if area in _INVALID_SSN_AREAS or group == 0 or serial == 0:
                return m.group(0)
            rendered = re.sub(r"\d", mask_char, m.group(0))
            _bump("ssn", rendered)
            return rendered
        text = _SSN_RE.sub(_ssn_repl, text)

    if wants("credit_card"):
        def _cc_repl(m: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", m.group(0))
            if not _is_card_number(digits):
                return m.group(0)
            rendered = re.sub(r"\d", mask_char, m.group(0))
            _bump("credit_card", rendered)
            return rendered
        text = _CC_RE.sub(_cc_repl, text)

    if wants("ssn") or wants("credit_card"):
        # Word-form digit run: decode to digits, route to ``ssn`` if
        # length 9 or to ``credit_card`` if Luhn-valid 13–19. Same
        # mask shape as the digit-form spans above so downstream
        # tooling can't tell them apart.
        def _word_repl(m: re.Match[str]) -> str:
            digits = word_run_to_digits(m.group(0))
            if wants("ssn") and len(digits) == 9:
                rendered = mask_char * 3 + "-" + mask_char * 2 + "-" + mask_char * 4
                _bump("ssn", rendered)
                return rendered
            if (
                wants("credit_card")
                and 13 <= len(digits) <= 19
                and luhn_check(digits)
            ):
                rendered = "-".join([mask_char * 4] * 4)
                _bump("credit_card", rendered)
                return rendered
            return m.group(0)
        text = _WORD_DIGIT_RUN_RE.sub(_word_repl, text)

    if wants("iban"):
        def _iban_repl(m: re.Match[str]) -> str:
            if not _iban_mod97(m.group(0)):
                return m.group(0)
            rendered = _WORD_PLACEHOLDERS["iban"]
            _bump("iban", rendered)
            return rendered
        text = _IBAN_RE.sub(_iban_repl, text)

    if wants("national_id"):
        def _nif_repl(m: re.Match[str]) -> str:
            if not is_valid_spanish_nif(m.group(0)):
                return m.group(0)
            rendered = _WORD_PLACEHOLDERS["national_id"]
            _bump("national_id", rendered)
            return rendered
        text = _ES_NIF_RE.sub(_nif_repl, text)
        # Gulf identifiers, same treatment as above. Order matters only
        # for readability — the three patterns cannot overlap.
        gulf_patterns = (
            (_UAE_EID_RE, _SAUDI_ID_RE, _EGYPT_NID_RE)
            if _gulf_ids_enabled() else ()
        )
        for pattern in gulf_patterns:
            def _gulf_repl(m: re.Match[str]) -> str:
                if _gulf_id_match(m.group(0)) is None:
                    return m.group(0)
                rendered = _WORD_PLACEHOLDERS["national_id"]
                _bump("national_id", rendered)
                return rendered
            text = pattern.sub(_gulf_repl, text)

    if wants("email"):
        def _email_repl(m: re.Match[str]) -> str:
            domain = m.group(0).rsplit("@", 1)[-1]
            if is_reserved_email_domain(
                domain, context=_sentence_around(text, m.start())
            ):
                return m.group(0)
            rendered = _WORD_PLACEHOLDERS["email"]
            _bump("email", rendered)
            return rendered
        text = _EMAIL_RE.sub(_email_repl, text)

    if wants("phone"):
        def _phone_repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            digits = re.sub(r"\D", "", raw)
            if len(digits) < 10 or len(digits) > 11:
                return raw
            conf = 0.55 + _context_boost(text, m.start(), m.end(), "phone")
            # Must match the detection path exactly — see the note there.
            if raw.lstrip().startswith("+"):
                conf = max(conf, 0.9)
            if conf < 0.65:
                return raw
            rendered = re.sub(r"\d", mask_char, raw)
            _bump("phone", rendered)
            return rendered
        text = _PHONE_RE.sub(_phone_repl, text)

        def _gulf_phone_repl(m: re.Match[str]) -> str:
            rendered = re.sub(r"\d", mask_char, m.group(0))
            _bump("phone", rendered)
            return rendered
        if _gulf_ids_enabled():
            text = _GULF_PHONE_RE.sub(_gulf_phone_repl, text)

    if wants("api_key"):
        if _gulf_ids_enabled():
            def _aiza_repl(m: re.Match[str]) -> str:
                if shannon_entropy(m.group(0)) < 3.5:
                    return m.group(0)
                if _key_shapes.is_benign(m.group(0), m.string, m.start()):
                    return m.group(0)
                rendered = _WORD_PLACEHOLDERS["api_key"]
                _bump("api_key", rendered)
                return rendered
            text = _AIZA_RE.sub(_aiza_repl, text)

        def _key_repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            if shannon_entropy(raw) < 3.5:
                return raw
            if _key_shapes.is_benign(raw, m.string, m.start()):
                return raw
            rendered = _WORD_PLACEHOLDERS["api_key"]
            _bump("api_key", rendered)
            return rendered
        text = _KEY_RE.sub(_key_repl, text)

    records = [
        Sanitization(type=t, count=c, pattern=sample_pattern.get(t, "[redacted]"))
        for t, c in counts.items()
    ]
    return text, records


def _label_redact_with_fallback(
    text: str,
    type_filter: list[str] | None,
) -> str:
    """Replace each detected PII span with a typed ``<TYPE>`` label.

    Same coverage as ``_sanitize_with_fallback`` — anything richer
    (names, multi-country IDs, …) requires the warm Presidio engine.
    """
    wants = lambda op_type: type_filter is None or op_type in type_filter  # noqa: E731

    if wants("ssn"):
        def _ssn_repl(m: re.Match[str]) -> str:
            area, group, serial = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if area in _INVALID_SSN_AREAS or group == 0 or serial == 0:
                return m.group(0)
            return _label_for("ssn")
        text = _SSN_RE.sub(_ssn_repl, text)

    if wants("credit_card"):
        def _cc_repl(m: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", m.group(0))
            if not _is_card_number(digits):
                return m.group(0)
            return _label_for("credit_card")
        text = _CC_RE.sub(_cc_repl, text)

    if wants("ssn") or wants("credit_card"):
        def _word_repl(m: re.Match[str]) -> str:
            digits = word_run_to_digits(m.group(0))
            if wants("ssn") and len(digits) == 9:
                return _label_for("ssn")
            if (
                wants("credit_card")
                and 13 <= len(digits) <= 19
                and luhn_check(digits)
            ):
                return _label_for("credit_card")
            return m.group(0)
        text = _WORD_DIGIT_RUN_RE.sub(_word_repl, text)

    if wants("iban"):
        def _iban_repl(m: re.Match[str]) -> str:
            if not _iban_mod97(m.group(0)):
                return m.group(0)
            return _label_for("iban")
        text = _IBAN_RE.sub(_iban_repl, text)

    if wants("national_id"):
        def _nif_repl(m: re.Match[str]) -> str:
            if not is_valid_spanish_nif(m.group(0)):
                return m.group(0)
            return _label_for("national_id")
        text = _ES_NIF_RE.sub(_nif_repl, text)
        # Gulf identifiers — see the sanitize path above for why these
        # stand without a context keyword.
        gulf_patterns = (
            (_UAE_EID_RE, _SAUDI_ID_RE, _EGYPT_NID_RE)
            if _gulf_ids_enabled() else ()
        )
        for pattern in gulf_patterns:
            def _gulf_repl(m: re.Match[str]) -> str:
                if _gulf_id_match(m.group(0)) is None:
                    return m.group(0)
                return _label_for("national_id")
            text = pattern.sub(_gulf_repl, text)

    if wants("email"):
        def _email_repl(m: re.Match[str]) -> str:
            domain = m.group(0).rsplit("@", 1)[-1]
            if is_reserved_email_domain(
                domain, context=_sentence_around(text, m.start())
            ):
                return m.group(0)
            return _label_for("email")
        text = _EMAIL_RE.sub(_email_repl, text)

    if wants("phone"):
        def _phone_repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            digits = re.sub(r"\D", "", raw)
            if len(digits) < 10 or len(digits) > 11:
                return raw
            return _label_for("phone")
        text = _PHONE_RE.sub(_phone_repl, text)

        def _gulf_phone_repl(m: re.Match[str]) -> str:
            return _label_for("phone")
        if _gulf_ids_enabled():
            text = _GULF_PHONE_RE.sub(_gulf_phone_repl, text)

    if wants("api_key"):
        if _gulf_ids_enabled():
            def _aiza_repl(m: re.Match[str]) -> str:
                if shannon_entropy(m.group(0)) < 3.5:
                    return m.group(0)
                if _key_shapes.is_benign(m.group(0), m.string, m.start()):
                    return m.group(0)
                return _label_for("api_key")
            text = _AIZA_RE.sub(_aiza_repl, text)

        def _key_repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            if shannon_entropy(raw) < 3.5:
                return raw
            if _key_shapes.is_benign(raw, m.string, m.start()):
                return raw
            return _label_for("api_key")
        text = _KEY_RE.sub(_key_repl, text)

    return text


# ── Public catalog passthrough ─────────────────────────────────────


def available_types() -> tuple[PiiTypeSpec, ...]:
    """Operator-facing PII types this SDK can detect.

    Equivalent to ``_pii_taxonomy.all_types()`` — exposed here so the
    backend's ``GET /v1/sdk/pii-types`` endpoint can ship the same
    list to the dashboard without importing internals.
    """
    return _pii_taxonomy.all_types()


# ── Re-export utilities still imported by the engine ──────────────


__all__ = [
    "PIIFinding",
    "Sanitization",
    "available_types",
    "compute_risk_score",
    "label_redact",
    "sanitize",
    "scan",
]


# Keep ``math`` referenced so unused-import linters don't strip it —
# the entropy fallback above uses it indirectly via shannon_entropy
# (imported from _pii_recognizers).
_ = math
