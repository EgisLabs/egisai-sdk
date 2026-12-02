"""Access-inventory report resilience: backoff, prune, bounded memory.

The Access tab is populated by a fire-and-forget POST the SDK makes
the first time it sees an agent's declared tool bundle. That report is
deliberately fail-open — it must never break the customer's call — but
"fail open" was implemented as "fail silently and retry forever", which
produced three production-visible defects this file pins shut:

* **Unbounded retry.** ``_reported`` only ever held successes, so a
  bundle the backend kept rejecting (older backend 404s the route, a
  4xx from a schema mismatch, an API key that lost the scope) retried
  on EVERY governed call — one daemon thread + one HTTP round-trip per
  call, forever. The identity resolver already had a negative cache
  for exactly this shape (``_ensure_backoff``); the access path had
  none.
* **Merge unions never shrink.** ``_merged_items`` is a monotonic
  union by design so multi-source declarations converge instead of
  flip-flopping. The side effect was that a deleted tool stayed
  advertised forever: the union still held it, every later report
  re-shipped it, and the backend honours full-bundle semantics — so it
  genuinely appeared as a live capability on the Access tab.
* **Unbounded growth.** ``_reported`` / ``_merged_items`` are keyed by
  agent and lived for the process lifetime. A long-lived worker
  serving many agents grew them without limit.

The tests drive the real module state (not mocks of it) so a future
refactor that renames a cache still has to keep the behaviour.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

import egisai._access as access
from egisai._access import (
    compute_bundle_hash,
    maybe_report_access_items,
    prune_merged_items,
    reset_access_cache,
)

_BUNDLE_A = [
    {"kind": "tool", "name": "read_help", "description": "", "schema_hash": None, "param_names": []},
    {"kind": "tool", "name": "list_clients", "description": "", "schema_hash": None, "param_names": []},
]
_BUNDLE_B = [
    {"kind": "tool", "name": "get_performance", "description": "", "schema_hash": None, "param_names": []},
]


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    reset_access_cache()
    monkeypatch.delenv(access._ACCESS_BACKOFF_ENV, raising=False)
    yield
    reset_access_cache()


def _drain_report_threads() -> None:
    for t in threading.enumerate():
        if t.name == "egisai-access-report":
            t.join(timeout=5.0)


# ── Negative cache (backoff) ────────────────────────────────────────


def test_failed_report_arms_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """One failure must suppress the next attempt inside the window.

    Without this the SDK spawns a thread and an HTTP round-trip on
    every single governed call for as long as the backend rejects the
    bundle.
    """
    calls: list[int] = []

    def _boom(**kwargs: Any) -> None:
        calls.append(1)
        raise RuntimeError("backend rejects inventory")

    import egisai._backend as backend

    monkeypatch.setattr(backend, "report_agent_access", _boom)

    maybe_report_access_items("agent-backoff", _BUNDLE_A)
    _drain_report_threads()
    assert len(calls) == 1
    assert access._in_access_backoff("agent-backoff") is True

    # Same bundle, still inside the window → no second attempt.
    maybe_report_access_items("agent-backoff", _BUNDLE_A)
    _drain_report_threads()
    assert len(calls) == 1, "backoff failed: the SDK retried immediately"


def test_backoff_does_not_suppress_a_different_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One agent's rejection must not silence every other agent."""
    calls: list[str] = []

    def _record(**kwargs: Any) -> None:
        calls.append(kwargs["agent_id"])
        if kwargs["agent_id"] == "bad-agent":
            raise RuntimeError("nope")

    import egisai._backend as backend

    monkeypatch.setattr(backend, "report_agent_access", _record)

    maybe_report_access_items("bad-agent", _BUNDLE_A)
    _drain_report_threads()
    maybe_report_access_items("good-agent", _BUNDLE_A)
    _drain_report_threads()

    assert "bad-agent" in calls
    assert "good-agent" in calls, (
        "a per-agent negative cache must never be global"
    )


def test_backoff_expires_so_a_fix_is_picked_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After the window the SDK must retry without a restart.

    An operator who deploys the backend fix (or fixes the API key)
    expects the next call to heal the Access tab — not to wait for a
    process restart.
    """
    monkeypatch.setenv(access._ACCESS_BACKOFF_ENV, "0.01")
    attempts: list[int] = []

    def _once(**kwargs: Any) -> None:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("first fails")

    import egisai._backend as backend

    monkeypatch.setattr(backend, "report_agent_access", _once)

    maybe_report_access_items("agent-heal", _BUNDLE_A)
    _drain_report_threads()
    assert len(attempts) == 1

    time.sleep(0.05)  # past the 10 ms window
    maybe_report_access_items("agent-heal", _BUNDLE_A)
    _drain_report_threads()
    assert len(attempts) == 2, "backoff never expired — SDK would never heal"


def test_backoff_zero_disables_the_negative_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``=0`` restores the old retry-every-call behaviour for tests."""
    monkeypatch.setenv(access._ACCESS_BACKOFF_ENV, "0")
    attempts: list[int] = []

    def _fail(**kwargs: Any) -> None:
        attempts.append(1)
        raise RuntimeError("down")

    import egisai._backend as backend

    monkeypatch.setattr(backend, "report_agent_access", _fail)

    maybe_report_access_items("agent-nb", _BUNDLE_A)
    _drain_report_threads()
    maybe_report_access_items("agent-nb", _BUNDLE_A)
    _drain_report_threads()
    assert len(attempts) == 2


def test_success_clears_a_prior_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """A later success must not stay suppressed by an old failure."""
    import egisai._backend as backend

    states = {"fail": True}

    def _toggle(**kwargs: Any) -> None:
        if states["fail"]:
            raise RuntimeError("down")

    monkeypatch.setattr(backend, "report_agent_access", _toggle)

    maybe_report_access_items("agent-recover", _BUNDLE_A)
    _drain_report_threads()
    assert access._in_access_backoff("agent-recover") is True

    # Operator fixes the backend; clear the window as expiry would.
    access._access_backoff.pop("agent-recover", None)
    states["fail"] = False
    maybe_report_access_items("agent-recover", _BUNDLE_A)
    _drain_report_threads()
    assert access._reported.get("agent-recover") == compute_bundle_hash(_BUNDLE_A)


# ── Merge-union pruning (a removed tool must actually disappear) ─────


def test_prune_drops_capabilities_the_agent_no_longer_declares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression — a dropped tool stayed on the Access tab forever.

    Merge mode is a monotonic union, so ``read_help`` survived every
    later report even after the framework stopped declaring it. The
    backend treats the shipped list as the complete bundle and
    tombstones what's absent, so the stale entry genuinely appeared as
    a live capability.
    """
    sent: list[list[dict[str, Any]]] = []

    def _capture(**kwargs: Any) -> None:
        sent.append(kwargs["items"])

    import egisai._backend as backend

    monkeypatch.setattr(backend, "report_agent_access", _capture)

    maybe_report_access_items("agent-prune", _BUNDLE_A, merge=True)
    _drain_report_threads()
    assert {i["name"] for i in sent[-1]} == {"read_help", "list_clients"}

    # The agent now declares only get_performance.
    prune_merged_items("agent-prune", _BUNDLE_B)
    maybe_report_access_items("agent-prune", _BUNDLE_B, merge=True)
    _drain_report_threads()

    assert {i["name"] for i in sent[-1]} == {"get_performance"}, (
        "prune failed — a removed capability was re-shipped as live"
    )


def test_prune_keeps_capabilities_still_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pruning is a filter, not a reset."""
    import egisai._backend as backend

    monkeypatch.setattr(backend, "report_agent_access", lambda **kw: None)

    maybe_report_access_items("agent-keep", _BUNDLE_A, merge=True)
    _drain_report_threads()

    prune_merged_items("agent-keep", _BUNDLE_A)
    with access._lock:
        names = set(access._merged_items["agent-keep"])
    assert names == {("tool", "read_help"), ("tool", "list_clients")}


def test_prune_is_safe_for_unknown_agents_and_empty_input() -> None:
    """Never raises on an agent the SDK has never reported."""
    prune_merged_items("never-seen", _BUNDLE_A)
    prune_merged_items("", _BUNDLE_A)
    reset_access_cache()
    maybe_report_access_items("x", _BUNDLE_A, merge=True)
    prune_merged_items("x", [])
    with access._lock:
        assert access._merged_items.get("x") == {}


# ── Bounded memory ─────────────────────────────────────────────────


def test_agent_caches_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A long-lived worker must not grow the caches without limit.

    Simulates far more distinct agents than any real process sees and
    asserts the module resets rather than growing forever — the
    documented lossy-on-overflow trade-off.
    """
    import egisai._backend as backend

    monkeypatch.setattr(backend, "report_agent_access", lambda **kw: None)
    monkeypatch.setattr(access, "_ACCESS_CACHE_MAX_AGENTS", 8)

    for i in range(50):
        with access._lock:
            access._reported[f"agent-{i}"] = "hash"
            access._merged_items[f"agent-{i}"] = {}
        with access._lock:
            access._evict_if_oversized()

    assert len(access._reported) <= 8
    assert len(access._merged_items) <= 8, (
        "merge unions must be evicted in lockstep with _reported — a "
        "dangling union restores a stale capability set on the next report"
    )


def test_evict_leaves_a_normal_sized_cache_untouched() -> None:
    """The cap must not fire in normal operation."""
    with access._lock:
        access._reported["solo"] = "hash"
    with access._lock:
        access._evict_if_oversized()
    assert access._reported == {"solo": "hash"}


def test_backoff_map_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pathological caller minting many identities can't leak here."""
    monkeypatch.setattr(access, "_ACCESS_BACKOFF_MAX_ENTRIES", 8)
    for i in range(50):
        access._note_access_failure(f"agent-{i}")
    assert len(access._access_backoff) <= 8


# ── Dedup still works (no behavioural regression) ───────────────────


def test_unchanged_bundle_does_not_report_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hot-path contract: one POST per distinct bundle, no more."""
    calls: list[int] = []

    import egisai._backend as backend

    monkeypatch.setattr(
        backend, "report_agent_access", lambda **kw: calls.append(1)
    )

    for _ in range(5):
        maybe_report_access_items("agent-dedup", _BUNDLE_A)
    _drain_report_threads()
    assert len(calls) == 1

    maybe_report_access_items("agent-dedup", _BUNDLE_B)
    _drain_report_threads()
    assert len(calls) == 2


def test_empty_or_missing_agent_is_a_no_op() -> None:
    """Both guards must short-circuit before any work."""
    maybe_report_access_items(None, _BUNDLE_A)
    maybe_report_access_items("agent", [])
    assert access._reported == {}
    assert access._access_backoff == {}
