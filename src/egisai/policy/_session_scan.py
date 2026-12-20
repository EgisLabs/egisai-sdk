"""Incremental transcript scanning: each turn scans only what is new.

Why this exists
---------------
An agent resends its whole transcript on every turn. A coding agent's
session grows to hundreds of thousands of tokens, so a detector whose cost
is linear in the text re-reads turns 1..N-1 on turn N and the session's
total cost is quadratic. Measured on a 20-turn, ~300k-token session
(``bench/egis_bench/longsession.py``): the prompt-injection scan alone
took 8 s on the last turn, almost all of it re-reading turns that had
already been scanned clean.

The idea
--------
When a turn's text was scanned **in full** and found clean, remember a
fingerprint of it: its length and a SHA-256 of its bytes. On the next
turn, if the new text starts with exactly those bytes, only the part
after them is new. Scan:

    the new content + the whole previous turn + ``overlap`` chars before it

so a pattern split across the boundary between two messages is still
whole inside the window.

Exactness rules (each one fails toward a full scan)
---------------------------------------------------
* **Only clean prefixes are remembered.** A prefix with any finding at
  all, even one below the operator's threshold, is never recorded, so a
  prefix that could combine with new text is always rescanned in full.
* **A hit in the window is confirmed by a full scan.** The window can
  only ever produce a *clean* answer on its own; anything it finds sends
  the whole text through the detector exactly as today, and that answer
  is returned. Window effects can therefore never block a call a full
  scan would allow (detectors with whole-text suppressions, such as the
  injection scanner's "how do I…" exemption, stay exact).
* **Whole-text counts** (the injection scanner's invisible-character
  total) are carried: a prefix is recorded only when its count is zero,
  so the window's count is the text's count.
* **The key covers everything the answer depends on**: workspace, the
  rule's id, version, type and config, the fingerprint of the whole
  in-scope policy set (any policy change in the workspace → full
  rescan), the SDK version and the detector's own build. A miss is a
  full scan.
* **Process-local, bounded, expiring.** Entries hold lengths and
  digests only — never text, never a matched value. A restart, another
  Cloud Run instance, an expired or evicted entry, an edited or
  truncated history: all are misses, and a miss is a full scan, never a
  skip.
* **Any error is a full scan.**

Off switch: ``EGISAI_INCREMENTAL_SCAN=0`` (also off when the global
optimisation kill switch ``EGISAI_POLICY_SNAPSHOT=0`` is set). Off means
today's code path exactly: the full text is scanned every time and this
module is never consulted.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

LOGGER = logging.getLogger("egisai.policy.session_scan")

__all__ = [
    "ENV",
    "enabled",
    "policy_set_fingerprint",
    "reset_for_tests",
    "scan_incremental",
    "stats",
]

ENV = "EGISAI_INCREMENTAL_SCAN"

#: Below this the whole text is scanned: a full scan of ~20 KB costs a
#: few milliseconds, less than it is worth to reason about.
_MIN_CHARS = 20_000
#: Texts shorter than this are not remembered either (nothing to save).
_RECORD_MIN_CHARS = 2_000
#: Characters scanned before the previous turn, on top of the whole
#: previous turn. Larger than any single bounded pattern the detectors
#: ship (the longest bounded injection pattern is 120 chars, a quoted
#: example 162) by a wide margin.
_DEFAULT_OVERLAP = 4_096
#: Tail characters fingerprinted separately so a candidate prefix can be
#: rejected without hashing the whole prefix.
_TAIL = 64
#: Bounds. Entries per (workspace, rule) scope, scopes per process.
_MAX_ENTRIES_PER_SCOPE = 256
_MAX_SCOPES = 1_024
_DEFAULT_TTL_SECS = 1_800.0


def enabled() -> bool:
    """True unless ``EGISAI_INCREMENTAL_SCAN`` or the global kill switch
    turns it off. Read per call so a flip takes effect immediately."""
    global_off = (os.environ.get("EGISAI_POLICY_SNAPSHOT") or "").strip().lower()
    if global_off in ("0", "false", "no", "off"):
        return False
    raw = (os.environ.get(ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(float(raw)))
    except ValueError:
        return default


def _overlap() -> int:
    return _env_int("EGISAI_INCREMENTAL_SCAN_OVERLAP", _DEFAULT_OVERLAP, 1_024)


def _ttl() -> float:
    return float(_env_int("EGISAI_INCREMENTAL_SCAN_TTL_SECS", int(_DEFAULT_TTL_SECS), 1))


def _sdk_version() -> str:
    try:
        from egisai import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def policy_set_fingerprint(rules: Any) -> str:
    """Identity of a workspace's whole in-scope policy set.

    Part of every key, so adding, removing, editing or re-versioning any
    rule in scope makes every remembered prefix a miss (full rescan).
    """
    h = hashlib.sha256()
    try:
        for rule in rules:
            h.update(
                repr(
                    (
                        getattr(rule, "id", None),
                        getattr(rule, "version", None),
                        getattr(rule, "type", None),
                        getattr(rule, "name", None),
                        sorted((getattr(rule, "config", None) or {}).items(), key=str),
                        getattr(rule, "phase", None),
                    )
                ).encode("utf-8", "replace")
            )
    except Exception:  # noqa: BLE001 — an unhashable rule: never match
        return "unhashable:" + os.urandom(8).hex()
    return h.hexdigest()


# ── The cache ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Entry:
    #: Byte length of the remembered text and SHA-256 of all of it.
    length: int
    digest: bytes
    #: SHA-256 of its last ``_TAIL`` bytes: a cheap first check.
    tail: bytes
    #: Byte length of the turn before it, i.e. where "the previous turn"
    #: starts for the next call. 0 when unknown, which makes the next
    #: window start at 0: a full scan.
    prev_length: int
    stored_at: float
    #: False for a text whose full scan found something. Such an entry is
    #: never used to skip anything: it only tells the next turn that the
    #: window would find the same thing again and a full scan is due
    #: anyway, so the window pass is not paid for twice.
    clean: bool = True


_lock = threading.Lock()
#: scope key -> (tail digest, byte length) -> entry
_scopes: OrderedDict[str, OrderedDict[tuple[bytes, int], _Entry]] = OrderedDict()
_counters = {
    "full": 0,
    "window": 0,
    "confirm": 0,
    "miss": 0,
    "dirty": 0,
    "error": 0,
}


def _encode(text: str) -> bytes:
    return text.encode("utf-8", "surrogatepass")


def _tail_digest(data: bytes, length: int) -> bytes:
    return hashlib.sha256(data[max(0, length - _TAIL) : length]).digest()


def reset_for_tests() -> None:
    with _lock:
        _scopes.clear()
        for k in _counters:
            _counters[k] = 0


def stats() -> dict[str, int]:
    with _lock:
        return dict(_counters, scopes=len(_scopes))


def _bump(name: str) -> None:
    with _lock:
        _counters[name] += 1


@dataclass(frozen=True)
class _Plan:
    #: Character offset the window starts at.
    start: int
    #: Character length of the verified prefix.
    prefix_chars: int
    #: Whether that prefix scanned clean (see ``_Entry.clean``).
    clean: bool = True


def _lookup(scope: str, data: bytes) -> _Plan | None:
    """Longest remembered, unexpired prefix of ``data`` in ``scope``."""
    now = time.monotonic()
    ttl = _ttl()
    with _lock:
        entries = _scopes.get(scope)
        if not entries:
            return None
        _scopes.move_to_end(scope)
        for key in [k for k, e in entries.items() if now - e.stored_at > ttl]:
            del entries[key]
        candidates = sorted(
            (e for e in entries.values() if e.length <= len(data)),
            key=lambda e: e.length,
            reverse=True,
        )
    for e in candidates:
        if _tail_digest(data, e.length) != e.tail:
            continue
        if hashlib.sha256(data[: e.length]).digest() != e.digest:
            continue
        # Lengths are stored in bytes; the window is cut in characters.
        # A prefix ending mid-character cannot be a real earlier turn.
        try:
            prefix_chars = len(data[: e.length].decode("utf-8", "surrogatepass"))
            prev_chars = (
                len(data[: e.prev_length].decode("utf-8", "surrogatepass"))
                if 0 < e.prev_length <= e.length
                else 0
            )
        except UnicodeDecodeError:
            continue
        start = max(0, prev_chars - _overlap()) if prev_chars and e.clean else 0
        return _Plan(start=start, prefix_chars=prefix_chars, clean=e.clean)
    return None


def _record(scope: str, data: bytes, prev_length: int, *, clean: bool = True) -> None:
    length = len(data)
    tail = _tail_digest(data, length)
    entry = _Entry(
        length=length,
        digest=hashlib.sha256(data).digest(),
        tail=tail,
        prev_length=prev_length if clean else 0,
        stored_at=time.monotonic(),
        clean=clean,
    )
    with _lock:
        entries = _scopes.get(scope)
        if entries is None:
            entries = OrderedDict()
            _scopes[scope] = entries
        _scopes.move_to_end(scope)
        entries.pop((tail, length), None)
        entries[(tail, length)] = entry
        while len(entries) > _MAX_ENTRIES_PER_SCOPE:
            entries.popitem(last=False)
        while len(_scopes) > _MAX_SCOPES:
            _scopes.popitem(last=False)


# ── The one entry point ──────────────────────────────────────────────


def scan_incremental(
    text: str,
    *,
    scope: str,
    full_scan: Callable[[str], Any],
    is_clean: Callable[[Any], bool],
    carried_count: Callable[[str], int] | None = None,
    widen: Callable[[str, int], int] | None = None,
) -> Any:
    """Run ``full_scan`` over only the new part of ``text`` when safe.

    ``full_scan(text)`` is the detector, unchanged. ``is_clean(result)``
    says whether a result has no finding at all (not merely below a
    threshold). ``carried_count(text)`` is a whole-text count the
    detector thresholds on (invisible characters); a prefix is only
    remembered when it is zero. ``widen(text, start)`` moves the window
    start further back so that no match the detector could find spans
    it (0 means scan everything); the default keeps the overlap only.

    Returns the detector's result: either the full scan's, or the
    window's when the window is clean and the prefix was proven clean.
    """
    if not enabled():
        return full_scan(text)
    try:
        return _scan(text, scope, full_scan, is_clean, carried_count, widen)
    except Exception:  # noqa: BLE001 — never trade a verdict for a cache bug
        _bump("error")
        LOGGER.debug("incremental scan failed; scanning in full", exc_info=True)
        return full_scan(text)


def _scan(
    text: str,
    scope: str,
    full_scan: Callable[[str], Any],
    is_clean: Callable[[Any], bool],
    carried_count: Callable[[str], int] | None,
    widen: Callable[[str, int], int] | None,
) -> Any:
    data = _encode(text)
    plan = _lookup(scope, data) if len(text) >= _MIN_CHARS else None
    start = plan.start if plan is not None else 0
    if start > 0 and widen is not None:
        start = min(start, max(0, widen(text, start)))

    if plan is not None and start > 0:
        window = text[start:]
        result = full_scan(window)
        if is_clean(result) and (carried_count is None or carried_count(window) == 0):
            _bump("window")
            # This text is now proven clean too; the previous turn for
            # the next call is the one that just ended.
            _record(scope, data, len(_encode(text[: plan.prefix_chars])))
            return result
        # Anything at all in the window: the full text decides, exactly
        # as it would have without this module.
        _bump("confirm")
    elif plan is None:
        _bump("miss")
    elif not plan.clean:
        _bump("dirty")

    result = full_scan(text)
    _bump("full")
    if len(text) >= _RECORD_MIN_CHARS:
        if is_clean(result) and (carried_count is None or carried_count(text) == 0):
            prev = len(_encode(text[: plan.prefix_chars])) if plan is not None else 0
            _record(scope, data, prev)
        elif not is_clean(result):
            _record(scope, data, 0, clean=False)
    return result
