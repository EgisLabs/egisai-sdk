"""Phase-1 scan reuse: whole-text memos, plus exact block reuse for PII.

Agentic loops resend the whole transcript every turn, so turn 5 re-scans
turns 1–4 verbatim. The NER tier already sidesteps this with stable chunk
caching (``_pii_chunker`` + ``_pii_analysis_cache``). This module gives the
rest of Phase 1 the same property, in two shapes — picked per detector by
what can be *proven* exact, never by what looks fast.

1. Whole-text memo (regex, injection).
   A SHA-256 of the text plus a scope identity maps to the detector's
   yes/no answer. Identical text ⇒ identical answer, so this is exact by
   construction with no reasoning about the pattern at all. It is what
   makes a retried call, a duplicated evaluation inside one patch, and an
   unchanged resent turn free.

2. Block decomposition (PII, regex-fallback engine only).
   PII detectors are *ours* and have a bounded maximum match length, so
   splitting at newlines and unioning per-block findings is exact when the
   boundary regions are also scanned with a window wider than any single
   value (the same argument ``_pii_chunker`` already ships). Decomposition
   is deliberately NOT applied to operator regexes: an operator pattern can
   contain ``.*`` or ``^``, whose match length is unbounded and whose
   anchoring changes when the text is cut — so for those, only the
   whole-text memo is used. Guessing there would trade a real verdict for a
   microsecond.

Exactness guards (both shapes)
------------------------------
* Custom operator PII patterns can contain newline-matching classes and are
  unbounded, so their presence disables block decomposition for the whole
  call. They still get the whole-text memo.
* The warm Presidio/NER path keeps using ``_pii_analysis_cache``'s own
  chunk cache; this module does not add a second decomposition layer on top
  of NER (two overlap schemes composing is how margin bugs happen).
* Every value stored is a bool, a small frozenset of type ids, or a
  ``PIIFinding`` list — never the text and never a matched value, so a
  cache entry cannot leak PII (``security-and-compliance.mdc`` rule 1).

Bounded and thread-safe
-----------------------
``OrderedDict`` under a lock with a hard entry cap, oldest-first eviction.

Off switch: ``EGISAI_INCREMENTAL_PHASE1=0``.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from typing import Any

__all__ = [
    "blocks",
    "bool_result",
    "enabled",
    "findings",
    "put_bool_result",
    "put_findings",
    "put_types",
    "reset_for_tests",
    "stats",
    "types_present",
]

#: Minimum text length before decomposition is worth attempting. Below
#: this, splitting plus hashing costs more than one inline scan.
_MIN_CHARS = 2_000

#: Target block size for PII decomposition.
_TARGET_CHARS = 4_000

#: Boundary window. MUST exceed the longest single value any PII detector
#: can produce. Today's longest is a 128-char entropy blob plus a short
#: prefix, so 512 has >3x headroom — the same margin ``_pii_chunker`` uses
#: for its hard cuts. If a future detector can match longer than this, raise
#: it in the same change.
_BOUNDARY_WINDOW = 512

#: Hard cap on entries per map.
_MAX_ENTRIES = 4096

_lock = threading.Lock()
_bools: OrderedDict[tuple[str, bytes], bool] = OrderedDict()
_types: OrderedDict[tuple[str, bytes], frozenset[str]] = OrderedDict()
_findings: OrderedDict[tuple[str, bytes], tuple[Any, ...]] = OrderedDict()
_hits = 0
_misses = 0


def enabled() -> bool:
    """Whether Phase-1 reuse is on for this process (default on)."""
    if _policy_snapshot_disabled():
        return False
    raw = (os.environ.get("EGISAI_INCREMENTAL_PHASE1") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _policy_snapshot_disabled() -> bool:
    """Global kill switch shared by every optimisation in this change.

    ``EGISAI_POLICY_SNAPSHOT=0`` restores the pre-optimisation code path
    end to end: no precomputed plan, no compiled-pattern reuse, no
    whole-text memos, no block decomposition. It exists for A/B
    benchmarking and as the rollback lever; leave it unset in production.
    """
    raw = (os.environ.get("EGISAI_POLICY_SNAPSHOT") or "").strip().lower()
    return raw in ("0", "false", "no", "off")


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", "replace")).digest()


def _trim(mapping: OrderedDict[Any, Any]) -> None:
    while len(mapping) > _MAX_ENTRIES:
        mapping.popitem(last=False)


# ── 1. Whole-text boolean memo (operator regex, injection) ──────────


def bool_result(scope: str, text: str) -> bool | None:
    """Memoized yes/no for ``(scope, text)``, or ``None`` on a miss.

    ``scope`` must identify everything besides the text that the answer
    depends on — the rule id plus its pattern for a ``deny_regex``, the
    class set plus threshold for injection. Callers build it; this module
    only hashes it.
    """
    if not text or not enabled():
        return None
    key = (scope, _digest(text))
    global _hits, _misses
    with _lock:
        hit = _bools.get(key)
        if hit is None:
            _misses += 1
            return None
        _bools.move_to_end(key)
        _hits += 1
        return hit


def put_bool_result(scope: str, text: str, value: bool) -> None:
    if not text or not enabled():
        return
    key = (scope, _digest(text))
    with _lock:
        _bools[key] = value
        _bools.move_to_end(key)
        _trim(_bools)


# ── 2. Block decomposition (PII, regex-fallback engine) ─────────────


def blocks(text: str) -> list[tuple[int, int]] | None:
    """Block ranges for PII decomposition, or ``None`` to use whole text.

    Ranges are the block bodies only (separator excluded) plus one window
    straddling each cut, so a value sitting on a boundary is fully inside
    the window even when it was split across the two bodies. Duplicates
    between a body and its window are deduped by the caller's finding
    filter, which only asks "does any finding of type T exist".
    """
    if not enabled() or not text or len(text) < _MIN_CHARS:
        return None
    length = len(text)
    cuts: list[int] = []
    start = 0
    while start < length:
        if length - start <= _TARGET_CHARS + _TARGET_CHARS // 2:
            break
        lo = start + _TARGET_CHARS // 2
        hi = start + _TARGET_CHARS
        cut = text.rfind("\n\n", lo, hi)
        if cut != -1:
            cuts.append(cut)
            start = cut
            continue
        cut = text.rfind("\n", lo, hi)
        if cut != -1:
            cuts.append(cut)
            start = cut
            continue
        # No newline in the window (minified / binary-ish): a hard cut has
        # no safe boundary, so decomposition gives up for this text.
        return None
    if not cuts:
        return None

    ranges: list[tuple[int, int]] = []
    prev = 0
    for cut in cuts:
        if cut > prev:
            ranges.append((prev, cut))
        # Boundary window centred on the cut.
        win_lo = max(0, cut - _BOUNDARY_WINDOW)
        win_hi = min(length, cut + _BOUNDARY_WINDOW)
        ranges.append((win_lo, win_hi))
        prev = cut
    if prev < length:
        ranges.append((prev, length))
    return ranges


def findings(scope: str, block: str) -> tuple[Any, ...] | None:
    """Cached ``PIIFinding`` tuple for ``block``, or ``None`` on a miss.

    Findings hold only a type id, a shape-preserving mask (``4111-****-
    4111``), a confidence and a method — the same four fields that already
    travel to the audit row — never the raw value and never the block text
    (``security-and-compliance.mdc`` rule 1). ``PIIFinding`` is frozen, so
    a cached tuple can be shared across callers without copying.
    """
    if not enabled():
        return None
    key = (scope, _digest(block))
    global _hits, _misses
    with _lock:
        hit = _findings.get(key)
        if hit is None:
            _misses += 1
            return None
        _findings.move_to_end(key)
        _hits += 1
        return hit


def put_findings(scope: str, block: str, items: tuple[Any, ...]) -> None:
    if not enabled():
        return
    key = (scope, _digest(block))
    with _lock:
        _findings[key] = items
        _findings.move_to_end(key)
        _trim(_findings)


def types_present(scope: str, block: str) -> frozenset[str] | None:
    """Cached set of PII type ids detected in ``block``, or ``None``."""
    if not enabled():
        return None
    key = (scope, _digest(block))
    global _hits, _misses
    with _lock:
        hit = _types.get(key)
        if hit is None:
            _misses += 1
            return None
        _types.move_to_end(key)
        _hits += 1
        return hit


def put_types(scope: str, block: str, found: frozenset[str]) -> None:
    if not enabled():
        return
    key = (scope, _digest(block))
    with _lock:
        _types[key] = found
        _types.move_to_end(key)
        _trim(_types)


def stats() -> dict[str, int]:
    with _lock:
        return {
            "hits": _hits,
            "misses": _misses,
            "bools": len(_bools),
            "types": len(_types),
            "findings": len(_findings),
        }


def reset_for_tests() -> None:
    global _hits, _misses
    with _lock:
        _bools.clear()
        _types.clear()
        _findings.clear()
        _hits = 0
        _misses = 0
