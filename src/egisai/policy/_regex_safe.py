"""Defensive regex compilation + matching for operator-supplied patterns.

Two-layer protection against catastrophic backtracking (ReDoS):

1. ``safe_compile`` — rejects patterns that are too long, contain
   nested-quantifier shapes, or contain long runs of optional /
   star quantifiers responsible for most real-world ReDoS reports.
2. ``safe_search`` — runs the match on a background daemon thread
   with a wall-clock timeout (default 50 ms). On timeout the
   function returns ``None`` ("no match") so the customer's call is
   unblocked, and a warning is logged. This layer protects against
   any blocking call that *releases the GIL* — sleeps, network
   reads, etc. Python's built-in ``re`` engine does **not** release
   the GIL during matching, so Layer 2 cannot interrupt a runaway
   ``re`` evaluation; that's why Layer 1 is intentionally strict.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
from typing import Any

LOGGER = logging.getLogger("egisai.policy.regex_safe")


_MAX_PATTERN_LEN = 1024
_MAX_INPUT_LEN = 64 * 1024

# Quantified group followed by another quantifier — the canonical
# nested-quantifier shape behind most catastrophic-backtracking reports.
_NESTED_QUANT_RE = re.compile(
    r"\)[\*\+\?]?\s*[\*\+\{]"
    r"|"
    r"[\)\]]\?\?\s*[\*\+]"
    r"|"
    r"\([^)]*?[\*\+\{]\)\s*[\*\+\{]"
)

_RUNAWAY_QUANT_MIN = 5
_RUNAWAY_QUANT_WINDOW = 25


def _has_runaway_optional_chain(pattern: str) -> bool:
    """Detect a chain of 5+ ``?`` / ``*`` quantifiers in a short window.

    Catches the runaway shape ``a?a?a?a?a?aaaaa`` which has no group
    at the top level but still triggers exponential backtracking when
    each optional and the trailing mandatory atom can match the same
    character. We deliberately ignore ``?`` that follows an opening
    paren (``(?:``, ``(?P<name>``, ``(?=``, …) — those are group
    syntax, not quantifiers — and we skip escaped characters so a
    pattern containing ``\\?`` literal question marks isn't penalised.
    """
    positions: list[int] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == "(" and i + 1 < n and pattern[i + 1] == "?":
            i += 2
            continue
        if c in "?*":
            positions.append(i)
        i += 1

    if len(positions) < _RUNAWAY_QUANT_MIN:
        return False
    for j in range(len(positions) - (_RUNAWAY_QUANT_MIN - 1)):
        window = positions[j + _RUNAWAY_QUANT_MIN - 1] - positions[j]
        if window <= _RUNAWAY_QUANT_WINDOW:
            return True
    return False


DEFAULT_REGEX_TIMEOUT_S = 0.05


# ── Shared timeout guard ────────────────────────────────────────────
#
# Layer 2 used to be one fresh ``threading.Thread`` per match: ~38 µs of
# spawn/join overhead on every operator pattern on every governed call.
# A small reusable worker set keeps the *contract* (a match that overruns
# the wall-clock budget returns ``None``) while costing ~4 µs instead.
#
# Design notes that matter for correctness:
#
# * **Daemon workers, hand-rolled.** A ``ThreadPoolExecutor`` uses
#   non-daemon threads and joins them at interpreter exit. A runaway
#   ``re`` never releases the GIL, so a stuck match would block process
#   shutdown forever — a real incident. These workers are daemon
#   threads, so a wedged pattern can never prevent exit.
# * **A wedged worker is retired, not reused.** If a match exceeds the
#   budget the worker is still spinning; it is abandoned (it dies with
#   the process) and the pool may grow a replacement, so one bad pattern
#   cannot permanently consume a slot.
# * **Bounded.** At most ``_POOL_WORKERS`` live workers. When they are
#   all busy the match runs inline, which is the pre-existing behaviour
#   for a fast pattern and no worse for a slow one (a runaway ``re``
#   cannot be interrupted either way).
# * **No polling.** Jobs are handed off through a ``queue.Queue``, so an
#   idle worker parks on a blocking get and wakes immediately.
_POOL_WORKERS = 4
_pool_lock = threading.Lock()
_idle: list[_GuardWorker] = []
_total = 0


class _Job:
    __slots__ = ("args", "done", "fn", "result")

    def __init__(self, fn: Any, args: tuple) -> None:
        self.fn = fn
        self.args = args
        self.done = threading.Event()
        self.result: Any = None


class _GuardWorker:
    """One daemon thread that runs matches handed to it."""

    __slots__ = ("_jobs", "thread", "wedged")

    def __init__(self) -> None:
        self._jobs: queue.Queue[_Job] = queue.Queue(maxsize=1)
        self.wedged = False
        self.thread = threading.Thread(
            target=self._loop, name="egisai-regex-guard", daemon=True
        )
        self.thread.start()

    def _loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:  # shutdown sentinel
                return
            try:
                job.result = job.fn(*job.args)
            except BaseException as exc:  # noqa: BLE001 — handed to caller
                job.result = exc
            job.done.set()

    def submit(self, fn: Any, args: tuple) -> _Job:
        job = _Job(fn, args)
        self._jobs.put(job)
        return job


def _acquire_worker() -> _GuardWorker | None:
    """A live worker from the idle set, or a new one under the cap."""
    global _total
    with _pool_lock:
        if _idle:
            return _idle.pop()
        if _total < _POOL_WORKERS:
            _total += 1
            return _GuardWorker()
        return None


def _release_worker(worker: _GuardWorker) -> None:
    with _pool_lock:
        if len(_idle) < _POOL_WORKERS:
            _idle.append(worker)
            return
        global _total
        _total = max(0, _total - 1)


def _retire_worker() -> None:
    """Drop a worker that is still spinning on a timed-out match."""
    global _total
    with _pool_lock:
        _total = max(0, _total - 1)


class UnsafePatternError(ValueError):
    """``safe_compile`` rejected the pattern."""


def safe_compile(pattern: str, flags: int = 0) -> re.Pattern[str]:
    """Compile ``pattern`` with safety guards.

    Raises ``UnsafePatternError`` if the pattern fails validation,
    or ``re.error`` for syntax errors.
    """
    if not isinstance(pattern, str):
        raise UnsafePatternError(
            f"regex pattern must be a string, got {type(pattern).__name__}"
        )
    if len(pattern) > _MAX_PATTERN_LEN:
        raise UnsafePatternError(
            f"regex pattern exceeds {_MAX_PATTERN_LEN} chars; refusing to compile"
        )
    if _NESTED_QUANT_RE.search(pattern):
        raise UnsafePatternError(
            "regex pattern contains a nested quantifier shape "
            "(``(...)+`` followed by another quantifier) that is a "
            "common cause of catastrophic backtracking; refusing to "
            "compile. Rewrite the pattern to use possessive quantifiers "
            "or atomic groups, or split it into multiple patterns."
        )
    if _has_runaway_optional_chain(pattern):
        raise UnsafePatternError(
            "regex pattern contains 5+ optional / star quantifiers in "
            "close succession (e.g. ``a?a?a?a?a?aaaaa``) — that shape "
            "causes exponential backtracking when the optional atoms "
            "and the mandatory tail can match the same character. "
            "Rewrite the pattern to use atomic groups, anchored "
            "alternation, or possessive quantifiers."
        )
    return re.compile(pattern, flags)


class RegexGuardTimeout(RuntimeError):
    """``safe_search_or_raise`` gave up on a pattern that would not terminate.

    Raised (rather than swallowed into "no match") so a caller that
    *must* not silently under-enforce can turn it into a visible
    failure. See :func:`safe_search_or_raise`.
    """


def _compile_or_none(
    pattern: str | re.Pattern[str], flags: int
) -> tuple[re.Pattern[str] | None, str | None]:
    """Compile, returning ``(compiled, rejection_reason)``.

    The rejection reason is a short operator-facing string, or ``None``
    on success. Shared by the swallow-and-warn and raise-on-failure
    entry points so the two can never disagree about what is unsafe.
    """
    try:
        return (
            pattern if isinstance(pattern, re.Pattern) else safe_compile(pattern, flags)
        ), None
    except UnsafePatternError as exc:
        return None, str(exc)
    except re.error as exc:
        return None, f"invalid regular expression: {exc}"


def safe_search_or_raise(
    pattern: str | re.Pattern[str],
    text: str,
    flags: int = 0,
    *,
    timeout_s: float = DEFAULT_REGEX_TIMEOUT_S,
) -> re.Match[str] | None:
    """``safe_search`` that raises instead of silently returning no-match.

    The difference matters for a *security* control. ``safe_search``
    treats a rejected or timed-out pattern as "no match", which is the
    right call for a hint-level detector (a broken rule must never
    break the customer's call path) and exactly the wrong call for a
    rule whose whole job is to refuse traffic: a rule that silently
    stops matching is a rule that silently stops enforcing, and the
    operator sees a green dashboard.

    Two failure classes are surfaced:

    ``UnsafePatternError`` / ``re.error``
        The pattern cannot be compiled at all. Raised before any text
        is examined, so the caller learns on the first governed call.
    ``RegexGuardTimeout``
        The pattern compiled but did not finish inside ``timeout_s``
        for this input. Raised so the caller can fail closed rather
        than let the payload through.

    Input longer than ``_MAX_INPUT_LEN`` is truncated exactly as
    ``safe_search`` truncates it — that is a deliberate, documented
    scope limit rather than a failure.
    """
    if not isinstance(text, str):
        return None
    if len(text) > _MAX_INPUT_LEN:
        text = text[:_MAX_INPUT_LEN]

    compiled, reason = _compile_or_none(pattern, flags)
    if compiled is None:
        raise UnsafePatternError(reason or "pattern rejected by the regex guard")

    result_box: list[re.Match[str] | None] = [None]
    exc_box: list[BaseException | None] = [None]

    def _runner() -> None:
        try:
            result_box[0] = compiled.search(text)
        except BaseException as e:  # noqa: BLE001 — propagate via box
            exc_box[0] = e

    worker = threading.Thread(target=_runner, name="egisai-regex-safe", daemon=True)
    worker.start()
    worker.join(timeout=timeout_s)
    if worker.is_alive():
        raise RegexGuardTimeout(
            f"regex exceeded the {timeout_s * 1000:.0f} ms safety budget; "
            "the pattern is treated as unsafe for this input"
        )
    if exc_box[0] is not None:
        raise RegexGuardTimeout(
            f"regex match raised {exc_box[0].__class__.__name__}; the pattern "
            "could not be evaluated for this input"
        )
    return result_box[0]


def safe_search(
    pattern: str | re.Pattern[str],
    text: str,
    flags: int = 0,
    *,
    timeout_s: float = DEFAULT_REGEX_TIMEOUT_S,
) -> re.Match[str] | None:
    """Drop-in for ``re.search`` with input-length and wall-clock guards.

    Returns ``None`` on timeout, compile failure, or any worker-thread
    exception. ``pattern`` may be a pre-compiled pattern (the snapshot
    path passes one so compilation happens once per rule sync); a string
    is compiled on demand and memoized by
    :func:`egisai.policy._snapshot.compiled_pattern`.
    """
    if not isinstance(text, str):
        return None
    if len(text) > _MAX_INPUT_LEN:
        text = text[:_MAX_INPUT_LEN]

    compiled: re.Pattern[str] | None
    if isinstance(pattern, re.Pattern):
        compiled = pattern
    else:
        from egisai.policy._snapshot import compiled_pattern

        compiled = compiled_pattern(pattern, flags)
        if compiled is None:
            # Distinguish "unsafe/invalid" (already logged by the guard
            # path) from "compiled fine" — both are a no-match here.
            try:
                safe_compile(pattern, flags)
            except UnsafePatternError as exc:
                LOGGER.warning("safe_search: rejected unsafe pattern (%s)", exc)
            except re.error as exc:
                LOGGER.warning("safe_search: invalid regex syntax (%s)", exc)
            return None

    # A match that finishes instantly is the overwhelmingly common case.
    # Running it inline keeps the hot path free of any hand-off; the
    # guarded path below is only reached when a pattern is slow enough
    # that a timeout could actually matter.
    try:
        return _search_with_timeout(compiled, text, timeout_s)
    except Exception:  # noqa: BLE001 — never break the call path
        LOGGER.warning(
            "safe_search: regex match raised; treating as no match",
            exc_info=True,
        )
        return None


def _search_with_timeout(
    compiled: re.Pattern[str], text: str, timeout_s: float
) -> re.Match[str] | None:
    """Match ``compiled`` against ``text`` under the wall-clock budget.

    Uses a reusable daemon worker so the timeout contract survives a
    runaway pattern without paying thread-spawn cost per match. If every
    worker is busy the match runs inline — the pre-existing behaviour for
    the fast case, and no worse for a slow one (a runaway ``re`` cannot be
    interrupted either way).
    """
    worker = _acquire_worker()
    if worker is None:
        return compiled.search(text)

    job = worker.submit(compiled.search, (text,))
    if job.done.wait(timeout_s):
        _release_worker(worker)
        value = job.result
        if isinstance(value, BaseException):
            raise value
        return value  # type: ignore[no-any-return]

    # Still spinning. Abandon the worker (it is a daemon, so it cannot
    # block interpreter exit) and let the pool grow a replacement.
    worker.wedged = True
    _retire_worker()
    LOGGER.warning(
        "safe_search: regex exceeded %.0f ms timeout; treating as no "
        "match. Rewrite the pattern to eliminate catastrophic "
        "backtracking.",
        timeout_s * 1000,
    )
    return None
