"""Single-flight for identical in-flight judge questions.

Agentic turns repeat: the same transcript with the same intent list is
judged by several policies, by a retried tool call, and by the parallel
fan-out inside one evaluation. Today every one of those is an independent
HTTP round-trip that receives the same answer.

The verdict cache in ``semantic.SemanticBlocker`` already collapses
*sequential* repeats. This collapses *concurrent* ones: the first caller
for a given key performs the call, everyone else waits on its result and
reuses it. Nothing is stored after the call completes — this is
deduplication of in-flight work, not a cache, so a later call re-asks
exactly as it does today.

Exactness
---------
The key is the caller's own verdict-cache key (prompt text + intents +
threshold + normalisation), so only questions that would produce the same
cached answer are shared. A judge outage is *not* swallowed: each waiter
receives the primary's error and applies its own fail-open handling, which
is what would have happened had it called independently.

Bounded and thread-safe
-----------------------
One entry per in-flight key, removed in a ``finally``. The map can
therefore never exceed the number of concurrent evaluations, and a crashed
leader always releases its waiters.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

__all__ = [
    "run",
    "arun",
    "in_flight",
    "stats",
    "async_stats",
    "reset_for_tests",
]

T = TypeVar("T")


class _Flight:
    """One in-flight sync call and the waiters attached to it."""

    __slots__ = ("event", "error", "value")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None


class _AsyncFlight:
    """One in-flight async call; the ``Future`` distributes the result."""

    __slots__ = ("future",)

    def __init__(self, future: Any) -> None:
        self.future = future


_lock = threading.Lock()
_flights: dict[str, _Flight] = {}
_joined = 0
_led = 0

#: Async flights are scoped per running event loop: a ``Future`` is bound
#: to the loop that created it, and the sync/async paths keep separate HTTP
#: clients, so they must never join each other's flights.
_aloop_lock = threading.Lock()
_aflights: dict[int, dict[str, _AsyncFlight]] = {}
_a_joined = 0
_a_led = 0


# ── Sync ────────────────────────────────────────────────────────────


def run(key: str, fn: Callable[[], T]) -> T:
    """Run ``fn`` once per concurrent ``key``; joiners reuse the result."""
    global _joined, _led
    leader = False
    with _lock:
        existing = _flights.get(key)
        if existing is None:
            flight = _Flight()
            _flights[key] = flight
            _led += 1
            leader = True
        else:
            flight = existing
            _joined += 1

    if not leader:
        flight.event.wait()
        if flight.error is not None:
            raise flight.error
        return flight.value  # type: ignore[no-any-return]

    try:
        value = fn()
    except BaseException as exc:  # noqa: BLE001 — shared with every waiter
        flight.error = exc
        raise
    else:
        flight.value = value
        return value
    finally:
        flight.event.set()
        with _lock:
            if _flights.get(key) is flight:
                _flights.pop(key, None)


# ── Async ───────────────────────────────────────────────────────────


async def arun(key: str, fn: Callable[[], Awaitable[Any]]) -> Any:
    """Async single-flight; ``fn`` is a zero-arg coroutine function."""
    import asyncio

    global _a_joined, _a_led
    loop = asyncio.get_running_loop()
    loop_key = id(loop)
    leader = False
    with _aloop_lock:
        registry = _aflights.setdefault(loop_key, {})
        existing = registry.get(key)
        if existing is None:
            flight = _AsyncFlight(loop.create_future())
            registry[key] = flight
            _a_led += 1
            leader = True
        else:
            flight = existing
            _a_joined += 1

    if not leader:
        return await flight.future  # type: ignore[union-attr]

    try:
        value = await fn()
    except BaseException as exc:  # noqa: BLE001 — shared with every waiter
        if not flight.future.done():
            flight.future.set_exception(exc)
        # Retrieving the exception marks the future observed for waiters
        # that never attached (a dropped request), which avoids a
        # "never retrieved" warning without swallowing it for real waiters.
        flight.future.exception()
        raise
    else:
        if not flight.future.done():
            flight.future.set_result(value)
        return value
    finally:
        with _aloop_lock:
            current = _aflights.get(loop_key)
            if current is not None:
                if current.get(key) is flight:
                    current.pop(key, None)
                if not current:
                    _aflights.pop(loop_key, None)


# ── Observability ───────────────────────────────────────────────────


def enabled() -> bool:
    """Whether in-flight dedup is on (default on).

    Two kill switches: ``EGISAI_SINGLEFLIGHT=0`` disables this alone, and
    ``EGISAI_POLICY_SNAPSHOT=0`` reverts the whole optimisation set.
    """
    raw = (os.environ.get("EGISAI_SINGLEFLIGHT") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    raw = (os.environ.get("EGISAI_POLICY_SNAPSHOT") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def in_flight() -> int:
    with _lock:
        return len(_flights)

def stats() -> dict[str, int]:
    with _lock:
        return {"in_flight": len(_flights), "led": _led, "joined": _joined}


def async_stats() -> dict[str, int]:
    with _aloop_lock:
        return {
            "loops": len(_aflights),
            "in_flight": sum(len(r) for r in _aflights.values()),
            "led": _a_led,
            "joined": _a_joined,
        }


def reset_for_tests() -> None:
    global _joined, _led, _a_joined, _a_led
    with _lock:
        _flights.clear()
        _joined = 0
        _led = 0
    with _aloop_lock:
        _aflights.clear()
        _a_joined = 0
        _a_led = 0
