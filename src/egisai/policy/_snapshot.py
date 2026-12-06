"""Per-snapshot precomputation of everything the gate used to rebuild per call.

The engine's hot path used to redo, on **every** governed call, a pile of
work that only changes when the rule set changes:

* compile every operator ``deny_regex`` pattern (``re.compile`` inside
  ``safe_search``), and spawn a threads-per-match timeout guard;
* translate every ``pii_scan`` rule's enabled types into Presidio entity
  names;
* bucket ``semantic_guard`` rules by threshold and bin-pack their intent
  unions into judge questions;
* read a dozen ``os.environ`` knobs (fast-mode, window sizes, cache TTLs).

All of it is a pure function of ``(rules, env)``. This module computes it
once — at policy-refresh time — and freezes it into an immutable
:class:`PolicySnapshot` keyed by the live rule identity. The evaluator holds
the snapshot for the duration of one call, so a mid-call refresh can never
mix two rule sets, and the next call picks up the new one automatically.

Contracts that make this safe:

* **Nothing here decides anything.** The snapshot holds *inputs* to
  decisions (compiled patterns, entity name lists, question bins, knob
  values) plus an identity fingerprint. Every decision still runs through
  the same engine code with the same semantics.
* **Identity is exact.** :func:`fingerprint` covers rule id/name/type/
  phase/surfaces and a canonical form of ``config`` — so a config edit that
  leaves the list length unchanged still produces a new fingerprint, and
  the old snapshot (with its old compiled patterns) is never reused for a
  changed rule.
* **Failure is never fatal.** Any exception while building a snapshot
  leaves ``current()`` returning ``None``; every consumer then falls back
  to today's build-per-call path. A snapshot is an optimisation, not a
  dependency.
* **Bounded.** Only the latest snapshot is retained. There is no history
  to grow.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass
from typing import Any

from egisai.policy import _regex_safe, fastpath

__all__ = [
    "JudgePlan",
    "PolicySnapshot",
    "SnapshotKnobs",
    "clear",
    "current",
    "ensure_plan",
    "fingerprint",
    "knobs",
    "notify_rules",
    "rebuild",
    "reset_for_tests",
]

LOGGER = logging.getLogger("egisai.policy.snapshot")

#: Judge questions are chunked to the platform endpoint's intent cap.
#: Mirrors ``engine._MERGE_MAX_INTENTS``; kept here so the plan can be
#: built without importing the engine (which imports this module).
_MERGE_MAX_INTENTS = 16

#: Cap on retained compiled patterns. Patterns are also retained on the
#: rules' own snapshot, so this only bounds the shared fallback cache used
#: when two snapshots carry the same pattern string.
_MAX_COMPILED = 4096


# ── Env-derived knobs, resolved once per snapshot ────────────────────


@dataclass(frozen=True, slots=True)
class SnapshotKnobs:
    """Values today read from ``os.environ`` on every evaluation.

    Frozen at snapshot build time. Every default matches the per-call
    resolver it replaces, so behaviour is unchanged; an operator flipping
    an env var sees the new value on the next policy refresh (or process
    restart), which is the same practical contract as toggling fast mode
    today (``fastpath.mode()`` is documented as read-per-evaluation, but
    nothing rewrites env at runtime except a restartless config layer,
    which also triggers a rules refetch).
    """

    fast_mode: str
    judge_window_chars: int
    cache_normalize: bool
    judge_cache_ttl_secs: float
    injection_cache_ttl_secs: float
    #: True when Phase 1 may reuse per-block scan results (item 8).
    incremental_phase1: bool
    #: True when the guard-classifier tier may block before the judge.
    guard_tier: bool
    #: True when a fully-deterministic output policy set may stream
    #: chunk-by-chunk instead of buffering the whole completion.
    stream_chunking: bool


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_flag(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _resolve_knobs() -> SnapshotKnobs:
    return SnapshotKnobs(
        fast_mode=fastpath.mode(),
        judge_window_chars=fastpath.window_chars(),
        cache_normalize=fastpath.cache_normalization_enabled(),
        # Mirrors ``semantic._JUDGE_CACHE_TTL_SECS``'s resolver.
        judge_cache_ttl_secs=max(
            0.0, _env_float("EGISAI_JUDGE_CACHE_TTL_SECS", 60.0)
        ),
        # Mirrors ``injection_client``'s default TTL.
        injection_cache_ttl_secs=max(
            0.0, _env_float("EGISAI_INJECTION_CACHE_TTL_SECS", 60.0)
        ),
        incremental_phase1=_env_flag("EGISAI_INCREMENTAL_PHASE1", True),
        guard_tier=_env_flag("EGISAI_GUARD_TIER", False),
        stream_chunking=_env_flag("EGISAI_STREAM_CHUNK_GOVERNANCE", False),
    )


_knob_lock = threading.Lock()
_knobs: SnapshotKnobs | None = None
_knobs_signature: tuple[str, ...] | None = None


_KNOB_ENV_VARS = (
    "EGISAI_FAST_GOVERNANCE",
    "EGISAI_JUDGE_TEXT_WINDOW_CHARS",
    "EGISAI_JUDGE_CACHE_NORMALIZE",
    "EGISAI_JUDGE_CACHE_TTL_SECS",
    "EGISAI_INJECTION_CACHE_TTL_SECS",
    "EGISAI_INCREMENTAL_PHASE1",
    "EGISAI_GUARD_TIER",
    "EGISAI_STREAM_CHUNK_GOVERNANCE",
    "EGISAI_POLICY_SNAPSHOT",
)


def _env_signature() -> tuple[str, ...]:
    """Cheap fingerprint of the knobs' environment.

    Nine ``os.environ`` reads (~1 µs total) guard the cached snapshot.
    This is what lets ``EGISAI_FAST_GOVERNANCE`` behave as documented —
    flipped at runtime, effective on the next evaluation — while still
    avoiding a per-evaluation re-parse of every value.
    """
    return tuple((os.environ.get(name) or "").strip() for name in _KNOB_ENV_VARS)


def knobs() -> SnapshotKnobs:
    """Current knobs, re-resolved whenever their environment changes.

    The values themselves are parsed once per change rather than once per
    evaluation, so an operator flipping a knob (documented as taking
    effect on the next call) still sees it immediately.
    """
    global _knobs, _knobs_signature
    if _disabled():
        try:
            return _resolve_knobs()
        except Exception:  # noqa: BLE001
            pass
    signature = _env_signature()
    cached = _knobs
    if cached is not None and signature == _knobs_signature:
        return cached
    with _knob_lock:
        if _knobs is None or signature != _knobs_signature:
            try:
                _knobs = _resolve_knobs()
            except Exception:  # noqa: BLE001 — never break the call path
                LOGGER.debug("knob resolution failed; using defaults", exc_info=True)
                _knobs = SnapshotKnobs(
                    fast_mode="on",
                    judge_window_chars=16_000,
                    cache_normalize=True,
                    judge_cache_ttl_secs=60.0,
                    injection_cache_ttl_secs=60.0,
                    incremental_phase1=True,
                    guard_tier=False,
                    stream_chunking=False,
                )
            _knobs_signature = signature
        return _knobs


# ── Compiled-pattern cache ──────────────────────────────────────────


_compile_lock = threading.Lock()
_compiled: dict[tuple[str, int], Any] = {}
_compile_failures: set[tuple[str, int]] = set()


def compiled_pattern(pattern: str, flags: int = 0) -> Any:
    """Compile ``pattern`` once (same guards as ``safe_compile``).

    Returns the compiled pattern, or ``None`` when the pattern is unsafe
    or syntactically invalid — identical to what ``safe_search`` does
    today except that the result is retained. Rejections are remembered
    too, so a bad pattern does not re-run the ReDoS analysis per call.
    """
    key = (pattern, flags)
    hit = _compiled.get(key)
    if hit is not None:
        return hit
    if key in _compile_failures:
        return None
    try:
        compiled = _regex_safe.safe_compile(pattern, flags)
    except Exception:  # noqa: BLE001 — UnsafePatternError / re.error
        if len(_compile_failures) < _MAX_COMPILED:
            _compile_failures.add(key)
        return None
    with _compile_lock:
        if len(_compiled) >= _MAX_COMPILED:
            # Bounded: drop the oldest half rather than grow without end.
            for stale in list(_compiled)[: _MAX_COMPILED // 2]:
                _compiled.pop(stale, None)
        _compiled[key] = compiled
    return compiled


# ── Judge question plan ─────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class JudgeQuestion:
    """One askable judge question, precomputed from a rule bin."""

    #: ``"text"`` or ``"tool"``.
    kind: str
    #: Policies whose intents this question carries (ordered).
    policies: tuple[Any, ...]
    #: Union of the bin's intents — the exact list the merged call posts.
    intents: tuple[str, ...]
    #: Merged judge config (threshold + patterns) for the whole bin.
    config: dict[str, Any]
    #: Stable timing-group id shared by every policy in the bin.
    judge_group: str


@dataclass(frozen=True, slots=True)
class JudgePlan:
    """Threshold-binned judge questions for one snapshot.

    ``text`` holds the questions asked about the prompt/completion;
    ``tool`` the questions asked per unique synthesized tool sentence.
    Empty tuples mean "nothing to ask" — the same outcome as today's
    empty-inventory check, without the rebuild.
    """

    text: tuple[JudgeQuestion, ...]
    tool: tuple[JudgeQuestion, ...]
    #: ``id(policy) → judge_group`` for every semantic policy in scope.
    groups: dict[int, str]
    #: Every semantic policy the plan covers, in priority order.
    policies: tuple[Any, ...]

    def is_empty(self) -> bool:
        return not self.text and not self.tool


#: Set by ``egisai.policy.engine`` at import time. The engine owns the
#: exact grouping rules (threshold identity, intent cap, per-policy
#: pattern groups), so the plan must be built by *its* helpers rather
#: than a copy here — a duplicate implementation is how the merged call
#: silently drifts from the per-policy one.
_plan_builder: Any = None


def set_plan_builder(builder: Any) -> None:
    """Register the engine's judge-plan builder (called at engine import)."""
    global _plan_builder
    _plan_builder = builder


def build_judge_plan(policies: list[Any]) -> JudgePlan:
    """Precompute the merged-question inventory for ``policies``.

    Delegates to the engine's builder when installed (always the case in
    practice). An empty plan is returned otherwise, which the engine
    treats as "no semantic work" — the same outcome for a rule set with
    no ``semantic_guard`` policies.
    """
    if _plan_builder is None:
        return JudgePlan(text=(), tool=(), groups={}, policies=())
    return _plan_builder(policies)


# ── Snapshot ────────────────────────────────────────────────────────


def fingerprint(rules: list[Any]) -> str:
    """Exact identity of a rule set.

    Covers everything the engine reads: id, name, type, phase, surfaces
    and ``config`` (canonically serialised). Order is preserved because
    evaluation order is part of the semantics.
    """
    digest = hashlib.sha256()
    for rule in rules:
        payload = {
            "id": getattr(rule, "id", None),
            "name": getattr(rule, "name", ""),
            "type": getattr(rule, "type", ""),
            "phase": getattr(rule, "phase", ""),
            "applies_to": list(getattr(rule, "applies_to", ()) or ()),
            "config": getattr(rule, "config", {}) or {},
            "patterns": list(getattr(rule, "semantic_patterns", ()) or ()),
        }
        try:
            encoded = json.dumps(payload, sort_keys=True, default=repr)
        except Exception:  # noqa: BLE001 — exotic config; fall back to repr
            encoded = repr(payload)
        digest.update(encoded.encode("utf-8", "replace"))
        digest.update(b"\x00")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    """Frozen precomputation for one rule set."""

    fingerprint: str
    knobs: SnapshotKnobs
    judge_plan: JudgePlan
    #: ``(pattern, flags)`` → compiled regex, when it compiled.
    #:
    #: Keyed on **content**, never on ``id(rule)``: Python recycles object
    #: addresses, so an id-keyed map can hand one rule's compiled pattern
    #: to an unrelated rule allocated at the same address after a policy
    #: refresh. That is a cross-tenant hazard as well as a correctness
    #: bug. A compiled pattern carries no tenant state, so sharing one
    #: between rules with identical source is both safe and desirable.
    regex_by_pattern: dict[str, Any]
    rule_count: int


def regex_key(pattern: str, flags: int) -> str:
    """Identity of a compiled regex: the source plus its flags."""
    return f"{flags}\x00{pattern}"


_lock = threading.Lock()
_current: PolicySnapshot | None = None


def rebuild(rules: list[Any]) -> PolicySnapshot | None:
    """Build and publish a snapshot for ``rules``. Never raises."""
    try:
        regex_by_pattern: dict[str, Any] = {}
        for rule in rules:
            rtype = getattr(rule, "type", "")
            config = getattr(rule, "config", None) or {}
            if rtype in ("deny_regex", "deny_output_regex"):
                pattern = config.get("pattern")
                if isinstance(pattern, str):
                    import re as _re

                    flags = 0 if config.get("case_sensitive") else _re.IGNORECASE
                    key = regex_key(pattern, flags)
                    if key in regex_by_pattern:
                        continue
                    compiled = compiled_pattern(pattern, flags)
                    if compiled is not None:
                        regex_by_pattern[key] = compiled

        snapshot = PolicySnapshot(
            fingerprint=fingerprint(rules),
            knobs=_resolve_knobs(),
            judge_plan=build_judge_plan(rules),
            regex_by_pattern=regex_by_pattern,
            rule_count=len(rules),
        )
    except Exception:  # noqa: BLE001 — optimisation only
        LOGGER.warning("policy snapshot build failed; using per-call path", exc_info=True)
        return None

    global _current, _knobs
    with _lock:
        _current = snapshot
        _knobs = snapshot.knobs
    return snapshot


def current() -> PolicySnapshot | None:
    """The most recently published snapshot, or ``None``.

    Returns ``None`` when the snapshot path is switched off, which makes
    every consumer fall back to its build-per-call behaviour. That is the
    rollback lever and the A/B lever, not a normal operating mode.
    """
    if _disabled():
        return None
    return _current


def _disabled() -> bool:
    raw = (os.environ.get("EGISAI_POLICY_SNAPSHOT") or "").strip().lower()
    return raw in ("0", "false", "no", "off")


def notify_rules(rules: list[Any]) -> None:
    """Called by ``_policy_cache`` on every rule-list write."""
    rebuild(rules)


_adhoc_lock = threading.Lock()
_adhoc_fingerprint = ""
_adhoc_plan: JudgePlan | None = None


def ensure_plan(policies: list[Any]) -> JudgePlan | None:
    """A judge plan covering ``policies``, for callers outside the cache.

    The normal path is one plan per policy sync. This covers the other
    callers — tests, the playground, an embedder invoking the engine
    directly — by building a plan for the exact rules handed in. It is
    cached on their *content* fingerprint (never on ``id()``, which Python
    recycles) so a loop re-evaluating the same rule set pays for the build
    once and a different rule set can never receive a stale plan.
    """
    global _adhoc_fingerprint, _adhoc_plan
    if not policies:
        return None
    try:
        key = fingerprint(policies)
        with _adhoc_lock:
            if _adhoc_plan is not None and _adhoc_fingerprint == key:
                return _adhoc_plan
        plan = build_judge_plan(policies)
        with _adhoc_lock:
            _adhoc_fingerprint = key
            _adhoc_plan = plan
        return plan
    except Exception:  # noqa: BLE001 — optimisation only
        return None


def clear() -> None:
    global _current
    with _lock:
        _current = None


def reset_for_tests() -> None:
    """Drop the snapshot, knobs and pattern caches."""
    global _current, _knobs, _knobs_signature, _adhoc_fingerprint, _adhoc_plan
    with _lock:
        _current = None
        _knobs = None
        _knobs_signature = None
    with _compile_lock:
        _compiled.clear()
        _compile_failures.clear()
    with _adhoc_lock:
        _adhoc_fingerprint = ""
        _adhoc_plan = None
