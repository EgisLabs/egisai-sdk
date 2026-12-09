"""Adapter: turn a captured framework call into PolicyContext + decision.

Each patched function calls ``evaluate()`` with a structured view of
the call. We translate it into a ``PolicyContext`` and run the
cached rules. Output-side rules run on the response via
``evaluate_output()``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from egisai._config import get_config_optional
from egisai._context import get_context
from egisai._policy_cache import (
    get_paused_agent_ids,
    get_rules,
    get_ungoverned_agent_ids,
    has_synced,
)
from egisai.policy import (
    OutputPolicyContext,
    PolicyContext,
    PolicyDecision,
    _pii_loader,
    evaluate_output_policies,
    evaluate_policies,
)
from egisai.policy.injection_client import InjectionBlocker
from egisai.policy.semantic import SemanticBlocker

LOGGER = logging.getLogger("egisai.evaluator")

_blocker_lock = threading.Lock()
_blocker: SemanticBlocker | None = None

_injection_blocker_lock = threading.Lock()
_injection_blocker: InjectionBlocker | None = None

# ── PII analyzer first-call gate ────────────────────────────────────
#
# The Presidio + spaCy analyzer is warmed in a daemon thread from
# ``egisai.init()`` (see ``policy/_pii_loader.py``). It takes ~1–3 s
# on a warm machine and up to ~90 s the first time the SDK is ever
# installed (one-time ~750 MB model download). The hot path falls
# back to regex+checksum detection while the analyzer is cold, which
# means **names / addresses / GDPR special-category text are not
# masked on call #1 of a fresh process**.
#
# For long-running services (FastAPI backends, agent harnesses) the
# analyzer is warm by the time the first request lands and this is a
# non-issue. For test harnesses, demo scripts, and serverless cold
# starts that fire a model call within ~1 s of ``init()``, that first
# call slips through with regex-only coverage — silently.
#
# The gate below closes that window WITHOUT regressing init() back to
# blocking I/O. On the first ``evaluate()`` (or ``evaluate_output()``)
# of the process, IF the current rule set has an active ``pii_scan``
# rule scoped to this call AND the analyzer is still loading, we block
# briefly (cap 2.0 s by default) waiting for warm-up. Subsequent calls
# never wait — the one-shot flag is set regardless of outcome.
#
# Env knobs (no kwarg on init() — keeping that surface non-blocking
# by contract):
#   * ``EGISAI_PII_WARMUP_TIMEOUT_SECS`` — cap in seconds, default
#     ``2.0``. Set to ``0`` (or negative) to opt out entirely; the
#     SDK then behaves exactly as pre-0.25 (silent regex fallback on
#     call #1 if you race the loader). Recommended for AWS Lambda
#     and any environment where a 2 s cold-start blip in the first
#     request's tail latency is unacceptable.
_WARMUP_DEFAULT_SECS = 2.0
_warmup_lock = threading.Lock()
_warmup_done = False


def _warmup_timeout_secs() -> float:
    """Resolve the per-call-#1 cap from the env var, defaulting to 2 s.

    Re-read on every gate invocation so operators can flip it without
    restarting. The gate is one-shot per process so the cost of re-
    reading is paid at most once.
    """
    raw = os.getenv("EGISAI_PII_WARMUP_TIMEOUT_SECS")
    if not raw:
        return _WARMUP_DEFAULT_SECS
    try:
        return float(raw)
    except ValueError:
        return _WARMUP_DEFAULT_SECS


def _has_active_pii_rule(rules: list) -> bool:
    """Does this call's scoped rule set actually need the NER analyzer?

    If the org has only ``semantic_guard`` / ``deny_regex`` / etc.
    rules active for this agent, blocking on the PII engine is just
    wasted latency on call #1. Skip the gate in that case.
    """
    return any(getattr(r, "type", None) == "pii_scan" for r in rules)


def _maybe_wait_for_pii_analyzer(rules: list) -> None:
    """One-shot pre-evaluation gate. Idempotent across both phases.

    Conditions for the wait to actually fire:
      * we haven't waited yet in this process;
      * the org has at least one active ``pii_scan`` rule scoped to
        this call;
      * the analyzer is still loading (settled implies either warm
        or permanently failed — neither benefits from waiting).

    Logs one stderr line when it fires so operators can see "egisai
    paid X ms on the first call to warm the PII engine" — important
    observability for tuning ``EGISAI_PII_WARMUP_TIMEOUT_SECS``.
    """
    global _warmup_done
    if _warmup_done:
        return
    with _warmup_lock:
        if _warmup_done:
            return
        timeout = _warmup_timeout_secs()
        if timeout <= 0:
            # Operator opt-out (Lambda etc). Don't wait, don't log —
            # they chose this path explicitly.
            _warmup_done = True
            return
        if _pii_loader.is_settled():
            # Warm (or permanently failed). Either way, no wait helps.
            _warmup_done = True
            return
        if not _has_active_pii_rule(rules):
            # No PII rule in scope. NER warm-up wouldn't change the
            # decision on this call — skip to keep call #1 fast.
            # Don't flip the one-shot: a later call from a different
            # agent (with different scoping) might need the analyzer.
            return
        started = time.monotonic()
        warm = _pii_loader.wait_for_warm(timeout)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        _warmup_done = True
        # Per-call accounting: book this one-shot wait under the
        # init-latency contextvar so the gate's surrounding policy
        # timer can subtract it before stamping ``policy_latency_ms``
        # on the audit event. Without this the dashboard's
        # "policy enforcement latency" column for call #1 of every
        # fresh process bundles the spaCy/Presidio model load
        # (~2 s typical, up to ~90 s on first install) into what
        # operators read as governance time. The actual cold-start
        # cost is still visible — it just lands on
        # ``ev["init_latency_ms"]`` instead of being silently
        # attributed to per-call policy work.
        from egisai._context import add_init_latency
        add_init_latency(elapsed_ms)
        # Both branches go through the ``egisai.evaluator`` logger
        # rather than ``sys.stderr`` directly. Default Python logging
        # config is WARNING+, so SUCCESS (.info) is silent unless the
        # operator opts in; TIMEOUT (.warning) is visible by default
        # to surface the rare honest degradation (NER coverage missed
        # call #1, regex fallback is in effect). Either way the line
        # is observable at ``logging.getLogger("egisai.evaluator")``
        # for ops who want to track cold-start cost in a structured
        # log pipeline (Datadog, CloudWatch, Loki).
        if warm:
            LOGGER.info(
                "[egisai] waited %d ms on first call to warm PII NER "
                "analyzer (Presidio + spaCy). Subsequent calls add "
                "zero overhead. Set EGISAI_PII_WARMUP_TIMEOUT_SECS=0 "
                "to disable.",
                elapsed_ms,
            )
        else:
            LOGGER.warning(
                "[egisai] PII NER analyzer not warm after %d ms — "
                "proceeding with regex+checksum fallback for THIS "
                "call. Names / addresses / GDPR special-category text "
                "will not be flagged until the daemon thread finishes "
                "loading (typical: 1–3 s warm machine, up to ~90 s on "
                "first install with model download). Raise "
                "EGISAI_PII_WARMUP_TIMEOUT_SECS if your environment "
                "needs more headroom on call #1.",
                elapsed_ms,
            )


def _reset_warmup_gate_for_tests() -> None:
    """Wipe the one-shot flag so tests can drive multiple gate scenarios.

    Production callers must not use this — the gate is intentionally
    one-shot per process. Mirrors ``_pii_loader.reset_for_tests`` in
    intent.
    """
    global _warmup_done
    with _warmup_lock:
        _warmup_done = False


def _has_semantic_rule(rules: list) -> bool:
    return any(getattr(r, "type", None) == "semantic_guard" for r in rules)


def _has_injection_rule(rules: list) -> bool:
    return any(getattr(r, "type", None) == "injection_scan" for r in rules)


def _active_agent_id() -> str:
    """Return the agent UUID this call should be attributed to.

    ``set_context`` overrides the per-process default from ``init()``.
    """
    ctx = get_context()
    cfg = get_config_optional()
    aid = ctx.agent_id or (cfg.agent_id if cfg is not None else None)
    return (aid or "").strip().lower()


def _scope_filter(rules: list, agent_id: str) -> list:
    """Drop rules whose ``agent_ids`` excludes us.

    Empty / missing ``agent_ids`` means "applies to all". When
    ``agent_id`` is unknown, targeted rules are skipped to avoid
    enforcing a rule on the wrong agent.

    Human-targeted rules are dropped here unconditionally. The platform
    does not send them (they are server-only in v1), but an older
    platform or a hand-rolled wire payload could, and the local
    evaluator has no reliable view of who is calling: ``end_user_id`` is
    by convention a hash, and most callers set nothing. Enforcing one
    here would apply a single person's rule to every caller in the
    customer's process — the exact failure this whole feature is built
    to avoid.
    """
    out = []
    for r in rules:
        if getattr(r, "person_emails", ()) or getattr(
            r, "people_group_ids", ()
        ):
            continue
        # A rule the platform narrowed but whose targets have all gone
        # matches nobody. Without this, an emptied rule would read as
        # "no agent_ids ⇒ applies to all" and silently widen.
        if getattr(r, "target_scoped", False) and not (
            getattr(r, "agent_ids", ())
            or getattr(r, "mcp_server_ids", ())
        ):
            continue
        targets = tuple(getattr(r, "agent_ids", ()) or ())
        if not targets:
            out.append(r)
            continue
        if agent_id and agent_id in targets:
            out.append(r)
    return out


def _get_semantic_blocker() -> SemanticBlocker | None:
    """Lazy-construct a process-wide ``SemanticBlocker``.

    Returns ``None`` until ``egisai.init()`` has run.
    """
    global _blocker

    if _blocker is not None:
        return _blocker

    cfg = get_config_optional()
    if cfg is None:
        return None

    with _blocker_lock:
        if _blocker is None:
            _blocker = SemanticBlocker(
                platform_api_key=cfg.api_key,
                platform_base_url=cfg.base_url,
                on_outage=cfg.semantic_on_outage,
            )
    return _blocker


def _close_semantic_blocker() -> None:
    """Called from shutdown(). Idempotent.

    Also closes the injection smart-tier client — both network clients
    share the SDK lifecycle, so one shutdown hook tears both down.
    """
    global _blocker
    if _blocker is not None:
        try:
            _blocker.close()
        except Exception:  # noqa: BLE001
            pass
        _blocker = None
    _close_injection_blocker()


def _get_injection_blocker() -> InjectionBlocker | None:
    """Lazy-construct a process-wide ``InjectionBlocker``.

    Returns ``None`` until ``egisai.init()`` has run, in which case the
    engine runs the local injection pre-filter alone (offline posture).
    """
    global _injection_blocker

    if _injection_blocker is not None:
        return _injection_blocker

    cfg = get_config_optional()
    if cfg is None:
        return None

    with _injection_blocker_lock:
        if _injection_blocker is None:
            _injection_blocker = InjectionBlocker(
                platform_api_key=cfg.api_key,
                platform_base_url=cfg.base_url,
                on_outage=cfg.semantic_on_outage,
            )
    return _injection_blocker


def _close_injection_blocker() -> None:
    """Idempotent teardown for the injection client."""
    global _injection_blocker
    if _injection_blocker is None:
        return
    try:
        _injection_blocker.close()
    except Exception:  # noqa: BLE001
        pass
    _injection_blocker = None


# ── Remote governance (0.94.0) ──────────────────────────────────────
#
# In the default ``governance="remote"`` posture the SDK ships each
# captured call to ``POST /v1/sdk/decision`` and enforces the control
# plane's verdict. Policy logic is always the latest version and the
# NER model is not downloaded locally. The SDK still makes the provider
# call itself and still owns audit shipping. On any outage the SDK falls
# back to the local-cache engine — loudly, never silently — and a
# ``pii_scan`` rule in scope fails CLOSED when the local NER model is
# absent (the default remote posture). ``local_pii=True`` keeps
# ``pii_scan`` fully in-process so raw PII never leaves the process.
_remote_governor: Any = None
_remote_governor_lock = threading.Lock()
_decision_fallbacks = 0
_decision_fallback_lock = threading.Lock()
#: Wall-clock of the last fallback telemetry we shipped, and how many
#: fallbacks that report covered, so a sustained outage refreshes the
#: dashboard signal (instead of going stale after the first event)
#: without a per-call network flood.
_decision_fallback_last_sent = 0.0
_decision_fallback_last_count = 0
#: Minimum gap between fallback telemetry posts (seconds). Overridable
#: for tests via ``EGISAI_FALLBACK_TELEMETRY_SECONDS``.
_FALLBACK_TELEMETRY_MIN_GAP = 60.0


def decision_fallback_total() -> int:
    """How many governed calls fell back to local after a remote outage."""
    with _decision_fallback_lock:
        return _decision_fallbacks


def _note_decision_fallback(detail: str) -> None:
    global _decision_fallbacks
    with _decision_fallback_lock:
        _decision_fallbacks += 1
        total = _decision_fallbacks
    # Loud by design (sdk-design-philosophy rule 5): the call is being
    # served, but governed by the local cache rather than the control
    # plane. An operator must see this without debug logging.
    LOGGER.warning(
        "[egisai] remote governance unreachable (%s) — governing this call "
        "in-process from the local policy cache (fallbacks=%d). A pii_scan "
        "rule in scope fails CLOSED when the local NER model is absent.",
        detail,
        total,
    )
    # Surface the fallback on the dashboard (Admin → SDK warnings AND
    # Admin Health) so degradation is never silent. Fire-and-forget on a
    # daemon thread so the governance hot path never pays the telemetry
    # round-trip. We report the FIRST fallback immediately, then at most
    # once per ``_FALLBACK_TELEMETRY_MIN_GAP`` while the outage persists —
    # so a sustained outage keeps the signal fresh (it no longer goes
    # stale after one event) without flooding the channel on a hot loop.
    _maybe_dispatch_fallback_telemetry(detail, total)


def _maybe_dispatch_fallback_telemetry(detail: str, total: int) -> None:
    global _decision_fallback_last_sent, _decision_fallback_last_count
    gap = _FALLBACK_TELEMETRY_MIN_GAP
    env = os.getenv("EGISAI_FALLBACK_TELEMETRY_SECONDS")
    if env:
        try:
            gap = max(0.0, float(env))
        except ValueError:
            pass
    now = time.time()
    with _decision_fallback_lock:
        due = (
            _decision_fallback_last_sent == 0.0
            or (now - _decision_fallback_last_sent) >= gap
        )
        if not due:
            return
        since_last = total - _decision_fallback_last_count
        _decision_fallback_last_sent = now
        _decision_fallback_last_count = total
    _dispatch_fallback_telemetry(detail, total=total, since_last=since_last)


def _dispatch_fallback_telemetry(
    detail: str, *, total: int = 1, since_last: int = 1
) -> None:
    def _send() -> None:
        try:
            from egisai._backend import post_startup_warning
            from egisai._remote_governance import RemoteOutage

            # Carry the cumulative count + how many calls this report
            # covers so the dashboard can show the true blast radius of a
            # sustained outage, not just "it happened once".
            summary = (
                f"{detail} (fallbacks={total}, +{since_last} since last report)"
            )
            post_startup_warning(
                "remote_governance_fallback", RemoteOutage(summary)
            )
        except Exception:  # noqa: BLE001
            pass

    try:
        threading.Thread(
            target=_send,
            name="egisai-decision-fallback-telemetry",
            daemon=True,
        ).start()
    except Exception:  # noqa: BLE001
        pass


def _remote_active() -> bool:
    """True when this process should route decisions to the control plane."""
    cfg = get_config_optional()
    return (
        cfg is not None
        and cfg.governance == "remote"
        and cfg.remote_governance_supported
    )


def _get_remote_governor() -> Any:
    """Lazy process-wide ``RemoteGovernor``. ``None`` until init() ran."""
    global _remote_governor
    if _remote_governor is not None:
        return _remote_governor
    cfg = get_config_optional()
    if cfg is None:
        return None
    with _remote_governor_lock:
        if _remote_governor is None:
            from egisai._remote_governance import RemoteGovernor

            _remote_governor = RemoteGovernor(
                platform_api_key=cfg.api_key,
                platform_base_url=cfg.base_url,
                org_id=cfg.org_id,
                timeout_secs=cfg.decision_timeout_seconds,
            )
    return _remote_governor


def _close_remote_governor() -> None:
    """Called from shutdown(). Idempotent."""
    global _remote_governor
    if _remote_governor is not None:
        try:
            _remote_governor.close()
        except Exception:  # noqa: BLE001
            pass
        _remote_governor = None


def _local_ner_available() -> bool:
    """True when local PII NER can run (warm model, or a remote NER engine)."""
    try:
        from egisai.policy import _pii_loader
        from egisai.policy.pii import get_remote_engine

        if get_remote_engine() is not None:
            return True
        return _pii_loader.is_settled() and _pii_loader.last_error() is None
    except Exception:  # noqa: BLE001
        return False


def _fallback_pii_fail_closed(rules: list) -> bool:
    """On a remote outage, a ``pii_scan`` rule with no local NER blocks.

    The default remote posture does not download the NER model, so an
    outage must refuse the call rather than run PII detection regex-only
    and silently miss names / addresses / GDPR special-category text.
    """
    return _has_active_pii_rule(rules) and not _local_ner_available()


def _mask_text_local(text: str, types: tuple[str, ...] | list[str]) -> str:
    """Best-effort local PII mask of ``text`` for ``local_pii`` pre-pass."""
    try:
        from egisai.policy.pii import sanitize as pii_sanitize

        masked, _ = pii_sanitize(text, types=list(types) or None)
        return masked
    except Exception:  # noqa: BLE001
        return text


def _guard_remote_sanitize(decision: PolicyDecision) -> PolicyDecision:
    """Keep default-remote sanitize leak-free.

    In the default remote posture (no ``local_pii``) the NER model is
    not present locally. But the control plane ran its own model and
    returned the fully masked prompt in ``decision.sanitized_text`` — the
    patch layer applies exactly that masking to the outbound payload (see
    ``_patches._common._apply_sanitization``), so model-backed types
    (``person_name`` / ``address`` / …) are masked even without a local
    model. In that case we KEEP the sanitize verdict and mask+forward.

    Only when the control plane gave us no masked text to apply AND the
    types need model-backed detection do we fail CLOSED — there is then
    no safe way to mask locally, so refuse rather than forward under-
    masked PII. Deterministic types (SSN / card / IBAN / email / phone /
    api_key) always mask locally with regex and pass through.
    """
    if decision.verdict != "sanitize":
        return decision
    cfg = get_config_optional()
    if cfg is not None and cfg.local_pii:
        return decision
    # The control plane already masked the prompt — the patch layer can
    # replay that masking on the payload without a local NER model.
    server_masked = getattr(decision, "sanitized_text", None)
    if isinstance(server_masked, str) and server_masked:
        return decision
    try:
        from egisai.policy import pii as _pii

        needs_ner = _pii._needs_ner(list(decision.sanitize_types) or None)
    except Exception:  # noqa: BLE001
        needs_ner = True
    if not needs_ner:
        return decision
    from egisai.policy.engine import MatchedPolicyRecord

    message = (
        "PII sanitize needs model-backed detection that is not available "
        "locally and the control plane returned no masked prompt to apply. "
        "Enable local_pii=True (downloads the NER model) or set the policy "
        "action to 'block'. This call was refused rather than forwarded with "
        "unmasked PII."
    )
    rec = MatchedPolicyRecord(
        name=decision.matched_policy or "PII sanitize",
        type="pii_scan",
        verdict="block",
        reason_code="pii_sanitize_requires_local_ner",
        message=message,
    )
    return PolicyDecision.deny(
        reason_code="pii_sanitize_requires_local_ner",
        message=message,
        matched_policy=rec.name,
        matched_policies=(rec,),
    )


_VERDICT_ORDER = {
    "allow": 0,
    "flag": 1,
    "sanitize": 2,
    "pending_approval": 3,
    "block": 4,
}


def _merge_remote_decision(
    pii_decision: PolicyDecision | None, remote: PolicyDecision
) -> PolicyDecision:
    """Merge a local ``local_pii`` sanitize decision with the remote one.

    Precedence ``block > pending_approval > sanitize > flag > allow``.
    The PII sanitize types from the local pass are preserved so the
    patch masks the provider payload for PII even though the control
    plane only saw the already-masked text.
    """
    if pii_decision is None or pii_decision.verdict == "allow":
        return remote
    if remote.verdict == "block":
        return remote
    primary = (
        remote
        if _VERDICT_ORDER.get(remote.verdict, 0)
        >= _VERDICT_ORDER.get(pii_decision.verdict, 0)
        else pii_decision
    )
    types = list(pii_decision.sanitize_types)
    for t in remote.sanitize_types:
        if t not in types:
            types.append(t)
    matched = tuple(pii_decision.matched_policies) + tuple(
        remote.matched_policies
    )
    return PolicyDecision(
        verdict=primary.verdict,
        reason_code=primary.reason_code,
        message=primary.message,
        matched_policy=(
            primary.matched_policy or (matched[0].name if matched else None)
        ),
        matched_policies=matched,
        sanitize_types=types,
        sanitize_mask_char=pii_decision.sanitize_mask_char,
    )


def _evaluate_remote_input(
    call: InputCall, rules: list, agent_id: str
) -> PolicyDecision:
    """Input-side remote evaluation. Raises ``RemoteOutage`` on outage."""
    from egisai._policy_cache import get_etag
    from egisai._remote_governance import DecisionRequest, RemoteOutage

    governor = _get_remote_governor()
    if governor is None:
        raise RemoteOutage("no-governor")
    cfg = get_config_optional()
    identity = get_context()
    text = call.prompt_text
    pii_decision: PolicyDecision | None = None
    pii_rules = [r for r in rules if getattr(r, "type", None) == "pii_scan"]
    if cfg is not None and cfg.local_pii and pii_rules:
        ctx = PolicyContext(
            tenant=call.tenant or "",
            model=call.model,
            prompt_text=call.prompt_text,
            prompt_chars=len(call.prompt_text),
            stream=call.stream,
            agent_id=agent_id,
            hook=call.hook,
            attachments=tuple(call.attachments),
        )
        try:
            pii_decision = evaluate_policies(
                pii_rules, ctx, surfaces=call.surfaces
            )
        except Exception:  # noqa: BLE001
            pii_decision = None
        if pii_decision is not None and pii_decision.verdict == "block":
            _record_limits_usage(call.surfaces, agent_id, "block")
            return pii_decision
        if pii_decision is not None and pii_decision.verdict == "sanitize":
            text = _mask_text_local(
                call.prompt_text, pii_decision.sanitize_types
            )
    req = DecisionRequest(
        phase="input",
        model=call.model,
        text=text,
        surfaces=tuple(call.surfaces),
        hook=call.hook,
        policy_etag=get_etag(),
        agent_id=agent_id,
        user_role=identity.user_role or "",
        end_user_id=identity.end_user_id or "",
        stream=call.stream,
    )
    decision = _guard_remote_sanitize(governor.decide(req))
    merged = _merge_remote_decision(pii_decision, decision)
    _record_limits_usage(call.surfaces, agent_id, merged.verdict)
    return merged


def _evaluate_remote_output(
    call: OutputCall, rules: list, agent_id: str
) -> PolicyDecision:
    """Output-side remote evaluation. Raises ``RemoteOutage`` on outage."""
    from egisai._policy_cache import get_etag
    from egisai._remote_governance import DecisionRequest, RemoteOutage

    governor = _get_remote_governor()
    if governor is None:
        raise RemoteOutage("no-governor")
    cfg = get_config_optional()
    identity = get_context()
    text = call.text
    pii_decision: PolicyDecision | None = None
    pii_rules = [r for r in rules if getattr(r, "type", None) == "pii_scan"]
    if cfg is not None and cfg.local_pii and pii_rules:
        ctx = OutputPolicyContext(
            tenant=call.tenant or "",
            model=call.model,
            text=call.text,
            tool_names=list(call.tool_names),
            tool_calls=list(call.tool_calls),
            mcp_targets=list(call.mcp_targets),
            stream=call.stream,
            allow_sanitize=call.allow_sanitize,
            user_role=identity.user_role or "",
            end_user_id=identity.end_user_id or "",
            user_id=identity.user_id or "",
            hook=call.hook,
            attachments=tuple(call.attachments),
        )
        try:
            pii_decision = evaluate_output_policies(
                pii_rules, ctx, surfaces=call.surfaces
            )
        except Exception:  # noqa: BLE001
            pii_decision = None
        if pii_decision is not None and pii_decision.verdict == "block":
            return pii_decision
        if pii_decision is not None and pii_decision.verdict == "sanitize":
            text = _mask_text_local(call.text, pii_decision.sanitize_types)
    req = DecisionRequest(
        phase="output",
        model=call.model,
        text=text,
        surfaces=tuple(call.surfaces),
        hook=call.hook,
        policy_etag=get_etag(),
        agent_id=agent_id,
        tool_calls=tuple(call.tool_calls),
        tool_names=tuple(call.tool_names),
        mcp_targets=tuple(call.mcp_targets),
        user_role=identity.user_role or "",
        end_user_id=identity.end_user_id or "",
        stream=call.stream,
    )
    decision = _guard_remote_sanitize(governor.decide(req))
    return _merge_remote_decision(pii_decision, decision)


@dataclass(frozen=True)
class InputCall:
    """Captures the input side of a model call before it goes upstream."""

    source: str           # openai|anthropic|genai|httpx
    target: str           # e.g. "openai.chat.completions.create"
    model: str
    prompt_text: str
    stream: bool = False
    tenant: str | None = None
    # Call surfaces this evaluation covers, matched against each
    # rule's ``applies_to`` scope. The default is a model-call
    # prompt; per-tool and MCP gates narrow it.
    surfaces: tuple[str, ...] = ("model",)
    # Call-site label copied onto ``PolicyContext.hook`` and the
    # per-rule timing rows. Default matches the common auto-patch
    # model-call path. Optional so every existing constructor keeps
    # compiling.
    hook: str = "model"
    # File/attachment metadata (+ optional bytes) carried on the call,
    # copied onto ``PolicyContext.attachments`` for the ``file_scan``
    # kind. Empty by default so every existing constructor keeps
    # compiling.
    attachments: tuple[Any, ...] = ()


@dataclass(frozen=True)
class OutputCall:
    source: str
    target: str
    model: str
    text: str
    tool_names: list[str]
    tool_calls: list[dict]
    mcp_targets: list[str]
    stream: bool = False
    tenant: str | None = None
    # ``allow_sanitize`` flips ``pii_scan`` from "always block on the
    # output side" to "honour the operator's action='sanitize'". Only
    # set by output paths that have an atomic mutation point after
    # the model produced bytes — today that's the ``claude_agent_sdk``
    # PostToolUse hook, which can swap the tool result via
    # ``updatedToolOutput`` / ``updatedMCPToolOutput`` before Claude
    # is shown it. See ``OutputPolicyContext`` for the full
    # rationale. Default ``False`` keeps every existing caller's
    # behavior identical.
    allow_sanitize: bool = False
    # Call surfaces this evaluation covers, matched against each
    # rule's ``applies_to`` scope. The default is deliberately wide:
    # the output phase of a model call sees the completion text
    # (model surface) AND the model's tool-call requests (tool +
    # mcp surfaces). Single-surface gates narrow it — the
    # claude_agent_sdk per-tool hooks pass ``("tool",)`` /
    # ``("mcp",)`` and the MCP-server gate passes ``("mcp",)``.
    surfaces: tuple[str, ...] = ("model", "tool", "mcp")
    # Same contract as ``InputCall.hook``. Default is the post-model
    # response path; tool / MCP gates override (``PreToolUse``,
    # ``PostToolUse``, ``mcp``).
    hook: str = "response"
    # File/attachment metadata (+ optional bytes) carried on the
    # response, copied onto ``OutputPolicyContext.attachments`` for the
    # ``file_scan`` kind. Empty by default.
    attachments: tuple[Any, ...] = ()


# ── Phase 0: operator pause / resume gate ───────────────────────────
#
# A paused agent never reaches the policy phases. The kill switch is
# enforced HERE, before Phase 1's deterministic checks fire, before
# any LLM token is spent on a semantic-guard judge, and before any
# raw prompt is even reasoned about. The check is a single O(1) set
# membership lookup against the in-process snapshot the refresher
# keeps in lockstep with the platform — flipping pause on the
# dashboard takes effect SDK-side within ~50 ms via the SSE
# ``agent.changed`` event (or one ``refresh_interval_seconds``
# poll cycle as a fallback).
#
# Returns a ``PolicyDecision`` carrying a synthetic ``MatchedPolicyRecord``
# so the audit row carries the same shape every other block carries:
# the dashboard renders it under the agent's normal block-history
# panel with ``matched_policy = "Agent paused"``, ``reason_code =
# "agent_paused"``. No real policy fired — but the audit pipeline
# stays uniform.
#
# Fail-open: an empty agent_id (no identity could be resolved for
# this call) means we cannot match against the paused set, so the
# call is allowed through to the policy phases. This is the
# correct posture — pausing is a per-agent verb; if we don't know
# which agent we'd be enforcing on, we have to fall through and
# let policies do their normal allow/block work. The platform
# audit will still show the call against whatever agent the
# backend's ingest pipeline ends up attributing it to.


def _agent_paused_decision() -> PolicyDecision:
    """Build the synthetic ``block`` decision for a paused agent."""
    from egisai.policy.engine import MatchedPolicyRecord

    record = MatchedPolicyRecord(
        name="Agent paused",
        type="agent_paused",
        verdict="block",
        reason_code="agent_paused",
        message=(
            "Agent is paused by an operator. Resume it from the "
            "dashboard's Agents page to re-enable governed traffic."
        ),
    )
    return PolicyDecision.deny(
        reason_code="agent_paused",
        message=(
            "Agent is paused by an operator. Resume it from the "
            "dashboard's Agents page to re-enable governed traffic."
        ),
        matched_policy="Agent paused",
        matched_policies=(record,),
    )


def _outage_block_decision() -> PolicyDecision:
    """Build the fail-closed ``block`` decision for ``on_outage="block"``.

    Returned in place of the default allow when there are no rules to
    enforce *and* the SDK has never confirmed policy from the control
    plane. It is an availability refusal, not a policy match — the
    ``egis_unavailable`` reason mirrors the Gateway's degraded-mode
    503 so downstream handling reads identically in both modes.
    """
    from egisai.policy.engine import MatchedPolicyRecord

    message = (
        "Egis could not load this organization's policies and is "
        "configured to fail closed (on_outage='block'). This is an "
        "availability failure, not a policy decision — the call was "
        "refused rather than run ungoverned. It will clear once the "
        "SDK reaches the control plane; set on_outage='allow' to fail "
        "open instead."
    )
    record = MatchedPolicyRecord(
        name="Egis unavailable",
        type="egis_unavailable",
        verdict="block",
        reason_code="egis_unavailable",
        message=message,
    )
    return PolicyDecision.deny(
        reason_code="egis_unavailable",
        message=message,
        matched_policy="Egis unavailable",
        matched_policies=(record,),
    )


def _pii_engine_unavailable_decision() -> PolicyDecision:
    """Fail-closed ``block`` when on-prem PII NER is permanently unavailable.

    On-prem the SDK must not silently degrade to regex-only when the NER
    engine can't load (gap #35): names / addresses / GDPR special-category
    text would go undetected without any signal to the operator. This mirrors
    the PII fail-closed contract (security-and-compliance.mdc rule 4) —
    refuse the call rather than run it with a known coverage gap.
    """
    from egisai.policy.engine import MatchedPolicyRecord

    message = (
        "Egis could not load the PII NER engine and is configured to fail "
        "closed on-prem. The on-prem SDK does not download models from the "
        "internet — ship the model in the offline bundle or configure the "
        "remote NER engine (EGISAI_BASE_URL). This call was refused rather "
        "than run with regex-only PII detection. To accept regex-only "
        "detection instead, set EGISAI_ONPREM_PII_REGEX_ONLY=1."
    )
    record = MatchedPolicyRecord(
        name="PII engine unavailable",
        type="pii_engine_unavailable",
        verdict="block",
        reason_code="pii_engine_unavailable",
        message=message,
    )
    return PolicyDecision.deny(
        reason_code="pii_engine_unavailable",
        message=message,
        matched_policy="PII engine unavailable",
        matched_policies=(record,),
    )


def _onprem_pii_fail_closed(rules: list) -> bool:
    """True when an on-prem call must be refused for lack of PII NER.

    All of these must hold:
      * this is an on-prem build;
      * a ``pii_scan`` rule is scoped to this call (otherwise NER is
        irrelevant — allow);
      * the operator has NOT opted into regex-only on-prem detection;
      * no remote PII engine is installed (a remote engine fully covers
        NER, so the local model being absent is fine);
      * the local analyzer has settled with a failure — i.e. the model is
        permanently unavailable, not merely still warming. During warm-up
        the existing one-shot gate waits; we only fail closed once we know
        NER will never come up in this process.
    """
    from egisai._base_url import is_onprem_build

    if not is_onprem_build():
        return False
    if not _has_active_pii_rule(rules):
        return False
    if os.getenv("EGISAI_ONPREM_PII_REGEX_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return False
    from egisai.policy.pii import get_remote_engine

    if get_remote_engine() is not None:
        return False
    return _pii_loader.is_settled() and _pii_loader.last_error() is not None


def _onprem_pii_remote_degraded(rules: list) -> bool:
    """True when the on-prem remote PII engine failed on THIS request.

    The pre-eval ``_onprem_pii_fail_closed`` gate defers whenever a remote
    engine is installed (it fully covers NER) — but it can't know the remote
    call will fail. This POST-eval gate closes that gap: if a remote engine is
    installed and the call to it raised during this evaluation, the SDK fell
    back to the local (regex-only, on-prem) engine, a silent under-detection.
    On-prem that must fail closed (``pii_engine_unavailable``).

    All of these must hold:
      * this is an on-prem build;
      * a ``pii_scan`` rule is scoped to this call;
      * the operator has NOT opted into regex-only on-prem detection;
      * a remote PII engine is installed;
      * a remote PII call failed during this request
        (``pii.remote_failed()`` — reset before evaluation).
    """
    from egisai._base_url import is_onprem_build

    if not is_onprem_build():
        return False
    if not _has_active_pii_rule(rules):
        return False
    if os.getenv("EGISAI_ONPREM_PII_REGEX_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return False
    from egisai.policy import pii as _pii

    if _pii.get_remote_engine() is None:
        return False
    return _pii.remote_failed()


def _no_rules_decision() -> PolicyDecision:
    """Decide what to do when the cache holds no rules for this call.

    Default is fail-open (``allow``) — a genuinely policy-free org and
    the SDK's core availability contract both land here. Only when the
    operator opted into ``on_outage="block"`` AND the SDK has never
    synced policy from the control plane do we fail closed: that is the
    "running blind, refuse rather than run ungoverned" case. A healthy
    org with zero policies has ``has_synced()`` True and still allows.
    """
    cfg = get_config_optional()
    if cfg is not None and cfg.on_outage == "block" and not has_synced():
        return _outage_block_decision()
    return PolicyDecision.allow()


def _is_agent_paused(agent_id: str) -> bool:
    """Quick lookup against the cached paused-agent set.

    Returns ``False`` whenever ``agent_id`` is empty (we can't
    enforce a per-agent pause without an identity) so callers
    fall through to the regular policy phases unchanged.
    """
    if not agent_id:
        return False
    return agent_id in get_paused_agent_ids()


# ── Phase 0.5: governance opt-out gate ──────────────────────────────
#
# An *ungoverned* agent is the inverse of a paused one: instead of
# refusing its traffic, we let it flow COMPLETELY untouched — no
# Phase 1 deterministic checks, no Phase 2 LLM judge, no
# sanitization. The operator has explicitly opted this agent out of
# policy enforcement from the dashboard ("monitor only"). Event
# logging is unaffected: the framework patches build + ship their
# audit events regardless of the decision, so the Requests page
# keeps full visibility over the agent's traffic.
#
# Ordering: the pause gate wins. A paused agent is refused even if
# it is also ungoverned — the kill switch is the emergency control
# and must never be maskable by the (softer) governance opt-out.
#
# Same fail-safe posture as the pause gate for missing identities:
# an empty agent_id can't be matched against the set, so the call
# falls through to the regular policy phases (the enforcing
# direction — we never skip governance for traffic we can't
# attribute).


def _is_agent_ungoverned(agent_id: str) -> bool:
    """Quick lookup against the cached ungoverned-agent set.

    Returns ``False`` whenever ``agent_id`` is empty so unknown
    traffic stays fully governed.
    """
    if not agent_id:
        return False
    return agent_id in get_ungoverned_agent_ids()


def _record_limits_usage(
    surfaces: tuple[str, ...], agent_id: str, verdict: str
) -> None:
    """Feed the rate-limit counters after an input-side evaluation.

    Only *model-surface* evaluations count — a model call is the unit
    both ``rate_limit`` and the backend's usage aggregation meter.
    Tool / MCP gates re-enter ``evaluate`` with narrowed surfaces and
    must not double-count their parent turn. Blocked calls don't
    count either: the limit meters calls that actually go out, so a
    blocked agent drains back under its limit as the window slides
    (counting refusals would let a retry loop extend its own lockout
    forever). Exception-proof — never breaks the call path.
    """
    if surfaces != ("model",) or verdict == "block":
        return
    try:
        from egisai.policy import limits

        limits.record_model_call(agent_id)
    except Exception:  # noqa: BLE001
        LOGGER.debug("limits usage recording failed", exc_info=True)


def evaluate(call: InputCall) -> PolicyDecision:
    """Run the cached input rules against an in-flight call.

    Phase 0 first: if the active agent is paused, refuse the call
    immediately — Phase 1 / Phase 2 never see the prompt and the
    LLM judge never gets called. Then fall through to the normal
    policy phases.
    """
    agent_id = _active_agent_id()
    if _is_agent_paused(agent_id):
        return _agent_paused_decision()
    if _is_agent_ungoverned(agent_id):
        # Governance opt-out: skip every policy phase. The plain
        # allow keeps the audit event's verdict "allowed" so the
        # Requests page shows the traffic exactly like a call no
        # policy matched — full visibility, zero enforcement.
        return PolicyDecision.allow()
    rules = get_rules()
    if not rules:
        # No rules cached: either a healthy policy-free org (allow) or
        # a control-plane we never reached (honour ``on_outage``).
        return _no_rules_decision()
    rules = _scope_filter(rules, agent_id)
    if not rules:
        # Org HAS policies, just none scoped to this agent — a real,
        # synced state. Always allow; never the outage path.
        return PolicyDecision.allow()
    # Remote governance (0.94.0): ship the call to the control plane and
    # enforce its verdict. On an outage, fall through to the local-cache
    # engine below — loudly — with ``pii_scan`` failing CLOSED when the
    # local NER model is absent.
    if _remote_active():
        from egisai._remote_governance import RemoteOutage

        try:
            return _evaluate_remote_input(call, rules, agent_id)
        except RemoteOutage as exc:
            _note_decision_fallback(
                getattr(exc, "detail", exc.__class__.__name__)
            )
            if _fallback_pii_fail_closed(rules):
                return _pii_engine_unavailable_decision()
            # else: fall through to the in-process cache engine.
    # First-call gate: if the analyzer is still warming and a
    # ``pii_scan`` rule is scoped to this call, briefly wait. After
    # this returns the analyzer is either warm OR we've decided to
    # proceed with the regex fallback. Idempotent across phases.
    _maybe_wait_for_pii_analyzer(rules)
    if _onprem_pii_fail_closed(rules):
        return _pii_engine_unavailable_decision()
    ctx = PolicyContext(
        tenant=call.tenant or "",
        model=call.model,
        prompt_text=call.prompt_text,
        prompt_chars=len(call.prompt_text),
        stream=call.stream,
        agent_id=agent_id,
        hook=call.hook,
        attachments=tuple(call.attachments),
    )
    blocker = _get_semantic_blocker() if _has_semantic_rule(rules) else None
    inj_blocker = (
        _get_injection_blocker() if _has_injection_rule(rules) else None
    )
    # Reset the per-request remote-PII-failure flag so a prior call's
    # failure never bleeds forward; the post-eval gate below reads it.
    from egisai.policy import pii as _pii

    _pii.reset_remote_failure()
    try:
        decision = evaluate_policies(
            rules,
            ctx,
            semantic_blocker=blocker,
            surfaces=call.surfaces,
            injection_blocker=inj_blocker,
        )
    except Exception:  # noqa: BLE001
        LOGGER.warning("policy evaluator errored, allowing by default", exc_info=True)
        decision = PolicyDecision.allow()
    # On-prem: if the remote NER engine failed during this evaluation the
    # masking above silently fell back to regex-only — refuse rather than
    # run with a known coverage gap.
    if _onprem_pii_remote_degraded(rules):
        return _pii_engine_unavailable_decision()
    _record_limits_usage(call.surfaces, agent_id, decision.verdict)
    return decision


def evaluate_output(call: OutputCall) -> PolicyDecision:
    """Run the cached output rules against a model response.

    Phase 0 mirrors ``evaluate``: a paused agent's response is
    refused before any post-model policy fires. This also covers
    framework patches whose first wrapped entry point is the
    output / tool-result hook (``claude_agent_sdk``).
    """
    agent_id = _active_agent_id()
    if _is_agent_paused(agent_id):
        return _agent_paused_decision()
    if _is_agent_ungoverned(agent_id):
        # Mirror of the input side: the operator opted this agent
        # out of enforcement, so its responses pass untouched too.
        return PolicyDecision.allow()
    rules = get_rules()
    if not rules:
        # Mirror ``evaluate``: honour the fail-closed posture on the
        # response side too, for frameworks whose first governed entry
        # point is the output / tool-result hook.
        return _no_rules_decision()
    rules = _scope_filter(rules, agent_id)
    if not rules:
        return PolicyDecision.allow()
    # Remote governance (0.94.0): mirror the input side.
    if _remote_active():
        from egisai._remote_governance import RemoteOutage

        try:
            return _evaluate_remote_output(call, rules, agent_id)
        except RemoteOutage as exc:
            _note_decision_fallback(
                getattr(exc, "detail", exc.__class__.__name__)
            )
            if _fallback_pii_fail_closed(rules):
                return _pii_engine_unavailable_decision()
            # else: fall through to the in-process cache engine.
    # Same first-call gate as ``evaluate`` — covers frameworks (e.g.
    # ``claude_agent_sdk``) where the first patched entry point is the
    # output / tool-result hook rather than the model-call entrypoint.
    _maybe_wait_for_pii_analyzer(rules)
    if _onprem_pii_fail_closed(rules):
        return _pii_engine_unavailable_decision()
    # Snapshot the end-user identity so identity-aware access rules
    # (``deny_resource_access``) can decide per user. Read once, here,
    # so the policy engine stays a pure function of its inputs.
    identity = get_context()
    ctx = OutputPolicyContext(
        tenant=call.tenant or "",
        model=call.model,
        text=call.text,
        tool_names=list(call.tool_names),
        tool_calls=list(call.tool_calls),
        mcp_targets=list(call.mcp_targets),
        stream=call.stream,
        allow_sanitize=call.allow_sanitize,
        user_role=identity.user_role or "",
        end_user_id=identity.end_user_id or "",
        user_id=identity.user_id or "",
        hook=call.hook,
        attachments=tuple(call.attachments),
    )
    blocker = _get_semantic_blocker() if _has_semantic_rule(rules) else None
    inj_blocker = (
        _get_injection_blocker() if _has_injection_rule(rules) else None
    )
    from egisai.policy import pii as _pii

    _pii.reset_remote_failure()
    try:
        decision = evaluate_output_policies(
            rules,
            ctx,
            semantic_blocker=blocker,
            surfaces=call.surfaces,
            injection_blocker=inj_blocker,
        )
    except Exception:  # noqa: BLE001
        LOGGER.warning("output evaluator errored, allowing by default", exc_info=True)
        return PolicyDecision.allow()
    # Mirror the input side: on-prem a remote NER failure during this
    # evaluation means the response was masked regex-only — fail closed.
    if _onprem_pii_remote_degraded(rules):
        return _pii_engine_unavailable_decision()
    return decision


def extract_prompt_text(messages: Any) -> str:
    """Flatten OpenAI-style messages into a single searchable string.

    System messages are excluded — policies evaluate user input, not
    the developer's instructions to the model.
    """
    if messages is None:
        return ""
    if isinstance(messages, str):
        return messages
    if isinstance(messages, list):
        chunks: list[str] = []
        for m in messages:
            if isinstance(m, str):
                chunks.append(m)
                continue
            if isinstance(m, dict):
                if m.get("role") == "system":
                    continue
                content = m.get("content")
                if isinstance(content, str):
                    chunks.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            t = part.get("text") or part.get("content")
                            if isinstance(t, str):
                                chunks.append(t)
                        elif isinstance(part, str):
                            chunks.append(part)
        return "\n".join(c for c in chunks if c)
    return str(messages)


def extract_anthropic_prompt(messages: Any, system: Any = None) -> str:
    """Flatten Anthropic-shaped messages.

    The ``system`` kwarg is intentionally ignored (same reason as
    ``extract_prompt_text``) and kept on the signature for API
    stability.
    """
    _ = system
    return extract_prompt_text(messages)


def extract_payload_text(payload: Any) -> str:
    """Concatenate every user-visible text field from a captured payload.

    Read-side counterpart of ``mutate_prompt_text``. Handles
    OpenAI / Anthropic / OpenAI Responses / Gemini shapes. Returns
    ``""`` for unrecognised payloads.
    """
    if not isinstance(payload, dict):
        return ""

    chunks: list[str] = []

    def _walk_messages(messages: Any) -> None:
        if not isinstance(messages, list):
            return
        for m in messages:
            if not isinstance(m, dict) or m.get("role") == "system":
                continue
            content = m.get("content")
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    t = part.get("text") or part.get("content")
                    if isinstance(t, str):
                        chunks.append(t)

    _walk_messages(payload.get("messages"))

    inp = payload.get("input")
    if isinstance(inp, str):
        chunks.append(inp)
    elif isinstance(inp, list):
        _walk_messages(inp)

    contents = payload.get("contents")
    if isinstance(contents, str):
        # Google Gemini's ergonomic shape — ``client.models.
        # generate_content(model=..., contents="hi gemini")`` —
        # passes the whole prompt as a top-level string. Without
        # this branch the prompt is invisible to PII scanners and
        # to label_redact, which means a raw SSN in that string
        # would never trip pii_scan and never get masked. The
        # smoke-battery test ``test_genai_async_path_sanitize``
        # pinned this regression.
        chunks.append(contents)
    elif isinstance(contents, list):
        for item in contents:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                parts = item.get("parts")
                if isinstance(parts, list):
                    for part in parts:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            chunks.append(part["text"])
                elif isinstance(parts, str):
                    chunks.append(parts)

    return "\n".join(c for c in chunks if c)


def extract_payload_attachments(payload: Any) -> list[Any]:
    """Collect every file/image/document attachment from a captured payload.

    Companion to :func:`extract_payload_text`, but for the non-text parts
    it deliberately drops. Walks OpenAI chat / OpenAI Responses /
    Anthropic / Gemini multimodal shapes and returns a list of
    :class:`egisai.policy.files.Attachment` (metadata + decoded bytes when
    the part carried base64/data-URL content). Returns ``[]`` for payloads
    with no attachments. Never raises — a malformed part is skipped.
    """
    from egisai.policy.files import Attachment, normalize_format

    if not isinstance(payload, dict):
        return []

    out: list[Any] = []

    def _decode_data_url(url: str) -> tuple[str, bytes | None]:
        """``data:<mime>;base64,<data>`` → (mime, bytes). ("", None) else."""
        if not isinstance(url, str) or not url.startswith("data:"):
            return "", None
        try:
            header, _, b64 = url.partition(",")
            mime = header[5:].split(";")[0].strip()
            import base64

            return mime, base64.b64decode(b64)
        except Exception:  # noqa: BLE001 — best effort; skip undecodable
            return "", None

    def _add(name: str, mime: str, content: bytes | None) -> None:
        fmt = normalize_format(name, mime)
        if not fmt and content is None:
            return
        out.append(
            Attachment(
                name=name or "",
                mime=mime or "",
                fmt=fmt,
                size_bytes=len(content) if content is not None else 0,
                content=content,
            )
        )

    def _part(part: Any) -> None:
        if not isinstance(part, dict):
            return
        ptype = part.get("type")
        # OpenAI chat: {"type":"image_url","image_url":{"url":"data:..."|"http..."}}
        if ptype == "image_url":
            iu = part.get("image_url")
            url = iu.get("url") if isinstance(iu, dict) else iu
            mime, content = _decode_data_url(url if isinstance(url, str) else "")
            _add("", mime or "image/*", content)
        # OpenAI Responses: {"type":"input_image","image_url":"data:..."}
        elif ptype == "input_image":
            url = part.get("image_url")
            mime, content = _decode_data_url(url if isinstance(url, str) else "")
            _add("", mime or "image/*", content)
        # OpenAI Responses: {"type":"input_file","filename":...,"file_data":"data:..."}
        elif ptype == "input_file":
            name = part.get("filename") or ""
            mime, content = _decode_data_url(part.get("file_data") or "")
            _add(str(name), mime, content)
        # Anthropic: {"type":"image"|"document","source":{...}}
        elif ptype in ("image", "document"):
            src = part.get("source")
            if isinstance(src, dict):
                mime = str(src.get("media_type") or "")
                content = None
                if src.get("type") == "base64" and isinstance(src.get("data"), str):
                    try:
                        import base64

                        content = base64.b64decode(src["data"])
                    except Exception:  # noqa: BLE001
                        content = None
                name = str(part.get("title") or "")
                _add(name, mime, content)
        # Gemini: {"inline_data":{"mime_type":...,"data":base64}} / {"file_data":...}
        elif isinstance(part.get("inline_data"), dict):
            idata = part["inline_data"]
            mime = str(idata.get("mime_type") or "")
            content = None
            if isinstance(idata.get("data"), str):
                try:
                    import base64

                    content = base64.b64decode(idata["data"])
                except Exception:  # noqa: BLE001
                    content = None
            _add("", mime, content)
        elif isinstance(part.get("file_data"), dict):
            fdata = part["file_data"]
            _add("", str(fdata.get("mime_type") or ""), None)

    def _walk_messages(messages: Any) -> None:
        if not isinstance(messages, list):
            return
        for m in messages:
            if not isinstance(m, dict):
                continue
            content = m.get("content")
            if isinstance(content, list):
                for part in content:
                    _part(part)

    _walk_messages(payload.get("messages"))

    inp = payload.get("input")
    if isinstance(inp, list):
        _walk_messages(inp)

    contents = payload.get("contents")
    if isinstance(contents, list):
        for item in contents:
            if isinstance(item, dict):
                parts = item.get("parts")
                if isinstance(parts, list):
                    for part in parts:
                        _part(part)

    return out


def mutate_prompt_text(payload: Any, transform: Callable[[str], str]) -> bool:
    """Apply ``transform`` to every user-visible text field in ``payload``.

    Mutates the same dict / list objects the framework SDK holds, so
    the upstream HTTP body picks up the change. System messages are
    skipped. Returns ``True`` if anything changed.
    """
    if not isinstance(payload, dict):
        return False
    mutated = False

    def _apply_to_text(value: Any) -> Any:
        nonlocal mutated
        if isinstance(value, str):
            new = transform(value)
            if new != value:
                mutated = True
            return new
        return value

    def _walk_messages(messages: Any) -> None:
        if not isinstance(messages, list):
            return
        for m in messages:
            if not isinstance(m, dict) or m.get("role") == "system":
                continue
            content = m.get("content")
            if isinstance(content, str):
                m["content"] = _apply_to_text(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if isinstance(part.get("text"), str):
                        part["text"] = _apply_to_text(part["text"])
                    elif isinstance(part.get("content"), str):
                        part["content"] = _apply_to_text(part["content"])

    _walk_messages(payload.get("messages"))

    inp = payload.get("input")
    if isinstance(inp, str):
        payload["input"] = _apply_to_text(inp)
    elif isinstance(inp, list):
        _walk_messages(inp)

    contents = payload.get("contents")
    if isinstance(contents, str):
        # Mirror of ``extract_payload_text``: Gemini's
        # ``contents="..."`` ergonomic shape passes the whole
        # prompt as a top-level string. Mutating that key in
        # place ensures the SDK's outbound kwargs carry the
        # sanitized text rather than the original.
        payload["contents"] = _apply_to_text(contents)
    elif isinstance(contents, list):
        for i, item in enumerate(contents):
            if isinstance(item, str):
                contents[i] = _apply_to_text(item)
            elif isinstance(item, dict):
                parts = item.get("parts")
                if isinstance(parts, list):
                    for part in parts:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            part["text"] = _apply_to_text(part["text"])
                elif isinstance(parts, str):
                    item["parts"] = _apply_to_text(parts)

    return mutated


def extract_gemini_prompt(contents: Any) -> str:
    """Gemini accepts a string, a list of parts, or a list of {role, parts}."""
    if isinstance(contents, str):
        return contents
    if isinstance(contents, list):
        chunks: list[str] = []
        for item in contents:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                parts = item.get("parts", item.get("content"))
                if isinstance(parts, list):
                    for p in parts:
                        if isinstance(p, str):
                            chunks.append(p)
                        elif isinstance(p, dict):
                            t = p.get("text")
                            if isinstance(t, str):
                                chunks.append(t)
                elif isinstance(parts, str):
                    chunks.append(parts)
        return "\n".join(chunks)
    return str(contents)
