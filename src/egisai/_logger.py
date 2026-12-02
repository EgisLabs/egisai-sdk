"""Async, batched, fire-and-forget event logger.

Events are queued in memory and drained by a daemon thread on a
periodic + batch-size-driven schedule. Flushing never blocks the
request path; the queue is bounded so a platform outage can't grow
memory unboundedly.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from egisai._backend import post_events
from egisai._config import get_config

LOGGER = logging.getLogger("egisai.logger")

_QUEUE_MAX = 5000

_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=_QUEUE_MAX)
_thread: threading.Thread | None = None
_stop_event = threading.Event()

# Counters for ``egisai.diagnostics()``. Lossy-on-overflow is part of
# the contract — bounded memory matters more than perfect audit
# completeness during a multi-hour platform outage — but the customer
# needs a way to *see* that drops happened so they can scale up the
# queue or investigate the outage.
_dropped_total: int = 0
_dropped_lock = threading.Lock()


def enqueue(event: dict[str, Any]) -> None:
    """Drop an event onto the flush queue. Never blocks the caller.

    Strips ``payload`` and any underscore-prefixed keys before
    queueing — only previewable, audit-safe fields ship. When the
    queue is full, the oldest pending event is discarded so the
    most recent decision is always preserved (and the global drop
    counter exposed via :func:`egisai.diagnostics` is incremented).
    """
    global _dropped_total
    safe = {
        k: v for k, v in event.items()
        if k != "payload" and not (isinstance(k, str) and k.startswith("_"))
    }
    try:
        _q.put_nowait(safe)
        return
    except queue.Full:
        pass

    dropped = False
    try:
        _q.get_nowait()
        dropped = True
    except queue.Empty:
        pass
    try:
        _q.put_nowait(safe)
    except queue.Full:
        dropped = True

    if dropped:
        with _dropped_lock:
            _dropped_total += 1
        # Single-line warn so a long outage doesn't flood the log.
        if _dropped_total in (1, 10, 100, 1000) or _dropped_total % 1000 == 0:
            LOGGER.warning(
                "[egisai] audit queue full — %d event(s) dropped so far. "
                "platform_unreachable=%s",
                _dropped_total,
                _q.qsize() == _QUEUE_MAX,
            )


def get_dropped_total() -> int:
    """Total number of audit events dropped since process start."""
    with _dropped_lock:
        return _dropped_total


def reset_dropped_total() -> None:
    """Reset the drop counter (used in tests)."""
    global _dropped_total
    with _dropped_lock:
        _dropped_total = 0


def _drain(max_items: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    while len(out) < max_items:
        try:
            out.append(_q.get_nowait())
        except queue.Empty:
            break
    return out


def _requeue(batch: list[dict[str, Any]]) -> None:
    """Put a failed batch back so a later cycle can retry it.

    Without this, ``_drain`` removes events from the queue and
    ``post_events`` reports the failure — but nobody puts the events
    back, so one 500 or timeout silently deletes up to
    ``flush_batch_size`` audit rows. That is the worst data loss for a
    compliance product: the customer believes the call was governed
    and recorded, and nothing on the dashboard says otherwise.

    Order is preserved: the failed batch is the oldest data we hold,
    so it must be retried before anything queued after it. We drain the
    queue and rebuild it as ``batch + remainder``. This runs only on
    the flush worker thread — the sole consumer — so the drain cannot
    race with another reader. Producers may enqueue concurrently; that
    only appends to the tail and is preserved by the rebuild.

    Bounded: if the rebuilt queue would exceed ``_QUEUE_MAX`` the
    OLDEST events are dropped and counted, so a long outage can never
    grow memory without limit (the documented lossy-on-overflow
    contract).
    """
    global _dropped_total
    rest: list[dict[str, Any]] = []
    while True:
        try:
            rest.append(_q.get_nowait())
        except queue.Empty:
            break
    combined = batch + rest
    overflow = max(0, len(combined) - _QUEUE_MAX)
    kept = combined[overflow:]
    for ev in kept:
        try:
            _q.put_nowait(ev)
        except queue.Full:
            overflow += 1
    if overflow:
        with _dropped_lock:
            _dropped_total += overflow


def _flush_loop() -> None:
    cfg = get_config()
    interval = cfg.flush_interval_seconds
    batch_size = cfg.flush_batch_size
    while not _stop_event.is_set():
        try:
            first = _q.get(timeout=interval)
        except queue.Empty:
            continue
        batch = [first] + _drain(max_items=batch_size - 1)
        try:
            ok = post_events(batch)
        except Exception:  # noqa: BLE001 — belt and braces; never lose a batch
            LOGGER.warning("egisai flush worker error", exc_info=True)
            ok = False
        if not ok:
            _requeue(batch)
            # Back off so an outage doesn't spin the worker (and the
            # customer's CPU) at full speed retrying a dead endpoint.
            _stop_event.wait(interval)


def start_worker() -> None:
    global _thread
    if _thread is not None and _thread.is_alive():
        return
    _stop_event.clear()
    _thread = threading.Thread(
        target=_flush_loop,
        name="egisai-flush",
        daemon=True,
    )
    _thread.start()


def stop_worker(timeout: float = 2.0) -> None:
    """Drain remaining events and stop. Safe to call multiple times."""
    if _thread is None:
        return
    try:
        remaining = _drain(max_items=_QUEUE_MAX)
        if remaining:
            post_events(remaining)
    except Exception:  # noqa: BLE001
        pass
    _stop_event.set()
    if _thread.is_alive():
        _thread.join(timeout=timeout)


def queue_size() -> int:
    return _q.qsize()


def now_monotonic() -> float:
    return time.monotonic()
