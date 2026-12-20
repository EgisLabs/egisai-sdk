"""Memoize Presidio analysis so identical text is never NER'd twice.

The analyzer is by far the most expensive thing on the governance
path — a spaCy NER forward pass costs roughly 45 ms per 1,000
characters — and the call path asks it the *same question* many
times per request:

* every active ``pii_scan`` policy calls :func:`egisai.policy.pii.scan`
  on the same flattened prompt, so N policies meant N passes;
* a ``sanitize`` verdict then re-analyzes to apply masks, and the
  audit preview re-analyzes again via ``label_redact``;
* in an agentic loop the transcript is append-only, so every turn
  re-analyzes all the messages that earlier turns already analyzed.

``analyzer.analyze()`` is a pure function of ``(text, entities)`` for
a fixed model, so all of that is recomputation of a known answer.
Caching it collapses each group into a single pass and leaves the
returned spans byte-identical — this is de-duplication, not
approximation, so no verdict changes.

**What is stored.** Only :class:`Span` records: an entity label plus
offsets and a confidence score. The key is a SHA-256 of the text.
Neither the text nor any detected value is retained, so the cache
holds nothing sensitive even though it is keyed by PII-bearing input
(security-and-compliance.mdc rule 1). Offsets are meaningless without
the text, which only the caller that supplied it ever has.

**Chunked reuse for long documents.** Whole-text keys can't help
when a caller re-sends an *almost* identical document (an agentic
transcript that grew by one turn, a Cursor payload whose system
prompt never changes). Long texts are therefore split at stable
newline boundaries by :mod:`egisai.policy._pii_chunker` and each
chunk is cached independently — the unchanged prefix of an
append-only document is served entirely from cache and only the new
tail is analyzed. ``EGISAI_PII_CHUNKING=off`` restores single-pass
analysis.

**Parallel chunks.** The chunks of one document are independent
analyses of disjoint strings, and Presidio spends most of its time in
spaCy's matrix ops, which release the GIL. Analyzing them on a small
thread pool therefore gives real wall-clock speedup — measured ~2.4x
at four threads, with returns going negative beyond that — which is
what makes the *first* sight of a large payload affordable. Results
are collected in chunk order, so output is identical to the
sequential path either way. Worker count is derived from the
container's true CPU allowance, so a single-vCPU deployment runs the
sequential path unchanged.

**A ceiling on concurrent analysis.** Parallelism *within* one
document is bounded, but nothing bounded parallelism *across*
documents, and on a server that is the number that matters. The
gateway runs governance on a pool of worker threads, each of which
can start its own chunked analysis, so N concurrent governed requests
put up to ``N x parallel_workers`` NER passes on the box at once. On a
2-vCPU container that was ~16 CPU-saturating threads fighting over two
cores, and the loser is everything else in the process: the asyncio
event loop stops getting scheduled, so dashboard requests, SSE
keepalives, and health probes all stall while a large scan runs. The
work was never *blocking* the loop — it was starving it.

:func:`_analyze` is the one place Presidio actually runs, on every
path (direct, chunked, and each chunk's recursion), so a semaphore
there caps concurrent passes process-wide no matter how many callers
or pools exist above it. It is held only around the analyzer call, and
``_analyze_chunked`` does not hold it while waiting on its chunk
threads, so the pool cannot deadlock against itself. Sized to the
container's CPU allowance: more threads than cores buys nothing on
CPU-bound work and costs everyone else their timeslice.

**An optional shared second level.** Everything above is
process-local, which is exactly as far as it goes: the cache dies
with the process and is not visible to the instance next door. On
the gateway that is the difference between a returning Cursor
session costing ~400 ms and costing ~9 s, because a long context
that was analyzed yesterday — or five minutes ago on another
autoscaled instance — is a total miss today.

:func:`set_span_store` lets an embedder plug in a shared store
(the gateway backs it with Redis) that survives restarts and is
seen by every instance. The SDK deliberately knows nothing about
the transport: it hands over a key and frozen spans, and every
call is wrapped so a slow or broken store degrades to L1-only
rather than failing a scan. L2 is consulted only where a real
analyzer pass would otherwise happen, so for a long document that
is once per *chunk* — which is what makes an append-only
transcript reuse yesterday's work for everything but its new tail.

The store is keyed by :func:`set_engine_fingerprint`, an identity
for the model that produced the spans. In-process this is handled
by :func:`clear` on analyzer rebuild, but a shared store outlives
deploys: without the fingerprint in the key, upgrading the NER
model would serve spans from the retired one indefinitely. Entries
under a superseded fingerprint are simply never read again and age
out on the store's own TTL.

**Tuning.** ``EGISAI_PII_CACHE_TTL_SECS`` (default 300, ``0``
disables the cache entirely — including L2),
``EGISAI_PII_CACHE_MAX`` (default 2048 entries — sized so a
200k-character document's ~50 chunks plus several whole-text
entries never thrash), ``EGISAI_PII_PARALLEL_WORKERS`` (default
``min(4, cpus)``; ``1`` forces sequential chunk analysis), and
``EGISAI_PII_MAX_CONCURRENCY`` (default ``cpus``; the process-wide
ceiling described above).

**Per-entity reuse** (``EGISAI_INCREMENTAL_SCAN``, default on). A pass
scoped to an explicit entity list is keyed by that list, so when a long
session's sanitize step meets a new PII type, the key changes and the
whole transcript is analyzed again for every type, old ones included.
With the switch on, each chunk also remembers its spans per entity type
(and per tier, ``ner``/``regex``, and truecase/key-shape mode), so a
request serves the types already analyzed and runs one pass for the
missing ones only.

This is exact. Presidio handles each entity type on its own: recognizers
filter to the requested entities, context enhancement scores one result
at a time, and duplicate removal compares only results of the same type.
So the spans of type ``e`` from a pass over any entity set that contains
``e`` are the spans of a pass over ``e`` alone. The one thing a combined
pass decides across types is the order of results tied on score, start
and length, and Presidio leaves that to ``set()`` iteration (a seeded
string hash, so it varies by process). Results on this path use
Presidio's own sort key with the entity type as the last tie-break, so
fresh and assembled results are identical, and both equal today's
wherever today's order is determined.

Fail closed: a pass that returns a type it was not asked for, an empty
entity list (Presidio reads it as "everything"), active custom operator
patterns, or the switch being off all take the original single pass.
Entries hold digests and spans only, share the TTL and size bound of the
main cache, and are cleared with it when the analyzer is rebuilt.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from egisai.policy import _cpu, _pii_chunker, _pii_truecase

__all__ = [
    "Span",
    "SpanStore",
    "analyze_cached",
    "clear",
    "max_concurrency",
    "parallel_workers",
    "set_engine_fingerprint",
    "set_span_store",
    "start_detector_capture",
    "stats",
    "stop_detector_capture",
]

LOGGER = logging.getLogger("egisai.policy.pii_cache")

#: Beyond this, GIL contention outweighs the added parallelism —
#: measured on the spaCy ``en_core_web_lg`` path, where 8 threads is
#: slower than 4. Also bounds thread creation inside SDK host
#: processes, which did not ask us for a large pool.
_MAX_PARALLEL_WORKERS = 4


# ── Per-evaluation detector timing (opt-in, no PII) ────────────────────
#
# :func:`_analyze` is the single place the spaCy/Presidio pass actually
# runs, so it is also the single place that can attribute wall-clock time
# to the "NER" detector vs the cheap "regex-only" (blank-pipeline) pass.
# A caller that wants the breakdown (today: the ``/v1/sdk/decision``
# Server-Timing header) sets a fresh mutable accumulator on this
# ContextVar before evaluation and reads it after. The accumulator holds
# only cumulative milliseconds + call counts — never text, never a span.
#
# Cross-thread: the backend runs the engine via ``governance_offload``,
# which hands the worker a ``copy_context()`` that SHARES this dict by
# reference (same mechanism the judge-budget / token accumulators use),
# so a pass that runs on the governance worker thread still lands in the
# caller's dict. Passes that run on the chunk pool's own child threads
# (only long, chunked documents) start from an empty context and are not
# attributed — the hot, non-chunked decision path is fully covered.
_detector_sink: contextvars.ContextVar[dict[str, float] | None] = (
    contextvars.ContextVar("egisai_pii_detector_sink", default=None)
)


def start_detector_capture() -> dict[str, float]:
    """Begin accumulating per-detector timings on the current context.

    Returns the mutable accumulator; the caller reads it after the
    evaluation completes. Keys: ``pii_ner_ms`` / ``pii_ner_calls``
    (full spaCy pass) and ``pii_regex_ms`` / ``pii_regex_calls``
    (blank-pipeline, regex-only pass). Numbers only — no PII.
    """
    sink: dict[str, float] = {
        "pii_ner_ms": 0.0,
        "pii_ner_calls": 0.0,
        "pii_regex_ms": 0.0,
        "pii_regex_calls": 0.0,
    }
    _detector_sink.set(sink)
    return sink


def stop_detector_capture() -> None:
    """Clear the detector accumulator for the current context."""
    _detector_sink.set(None)


def _record_pass_timing(need_ner: bool, elapsed_ms: float) -> None:
    """Attribute one analyzer pass to the ner / regex detector bucket."""
    sink = _detector_sink.get()
    if sink is None:
        return
    if need_ner:
        sink["pii_ner_ms"] += elapsed_ms
        sink["pii_ner_calls"] += 1.0
    else:
        sink["pii_regex_ms"] += elapsed_ms
        sink["pii_regex_calls"] += 1.0


@dataclass(frozen=True, slots=True)
class Span:
    """One analyzer hit, reduced to the fields the callers read.

    Presidio's own ``RecognizerResult`` is mutable and carries
    explanation objects we never touch. Storing this frozen shape
    instead keeps cached entries small and makes it impossible for
    one caller to corrupt another caller's copy.
    """

    entity_type: str
    start: int
    end: int
    score: float
    # True when nearby words agreed with this detector. A bool, never
    # the word itself — the cache must not retain prompt text.
    context: bool = False


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return default


def _ttl_secs() -> float:
    return max(0.0, _env_float("EGISAI_PII_CACHE_TTL_SECS", 300.0))


def _max_entries() -> int:
    return max(1, _env_int("EGISAI_PII_CACHE_MAX", 2048))


_lock = threading.Lock()
_cache: OrderedDict[str, tuple[float, tuple[Span, ...]]] = OrderedDict()
_hits = 0
_misses = 0
#: Per-entity spans: "digest|mode|tier" -> entity -> (stored_at, spans).
#: Bounded like ``_cache`` (one slot per text), cleared with it.
_typed: OrderedDict[str, dict[str, tuple[float, tuple[Span, ...]]]] = OrderedDict()
_typed_counts = {"typed_served": 0, "typed_analyzed": 0, "typed_fallback": 0}

_pool_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_pool_size = 0

_gate_lock = threading.Lock()
_gate: threading.BoundedSemaphore | None = None
_gate_size = 0


# ── L2: an optional shared, cross-process span store ─────────────────


class SpanStore(Protocol):
    """A shared cache of analyzer spans, plugged in by the embedder.

    Implementations are expected to be cheap relative to the NER pass
    they replace (single-digit milliseconds) and to bound themselves —
    the SDK calls these on the governance hot path and treats a slow
    store as a broken one only insofar as the store lets it.

    Both methods may raise; the caller swallows everything and
    continues as if the store were absent. Implementations therefore
    do **not** need internal error handling to be safe here.
    """

    def get(self, key: str) -> tuple[Span, ...] | None:
        """Return spans stored under ``key``, or ``None`` if unknown."""
        ...

    def put(self, key: str, spans: tuple[Span, ...]) -> None:
        """Store ``spans`` under ``key``. Best-effort; may be dropped."""
        ...


_l2_lock = threading.Lock()
_l2_store: SpanStore | None = None
_l2_fingerprint = ""
_l2_hits = 0


def set_span_store(store: SpanStore | None) -> None:
    """Install (or remove, with ``None``) the shared L2 span store.

    Called once by the embedder at boot — the gateway does this in
    its lifespan with a Redis-backed store. The SDK running inside a
    customer's process never calls it, so the default is unchanged
    single-process caching.
    """
    global _l2_store
    with _l2_lock:
        _l2_store = store


def set_engine_fingerprint(fingerprint: str) -> None:
    """Declare which model's spans are being cached.

    Part of every L2 key, so spans produced by a retired model can
    never be served after an upgrade. An empty fingerprint disables
    L2 entirely: we would rather pay for a re-analysis than key a
    shared store under an engine we cannot name.
    """
    global _l2_fingerprint
    with _l2_lock:
        _l2_fingerprint = fingerprint or ""


def _l2_snapshot() -> tuple[SpanStore | None, str]:
    with _l2_lock:
        return _l2_store, _l2_fingerprint


def _l2_key(key: str) -> str:
    return f"{_l2_fingerprint}|{key}"


def _l2_get(key: str) -> tuple[Span, ...] | None:
    """Ask the shared store, or ``None`` if it is absent or unhappy.

    Every failure mode — no store, no fingerprint, timeout, decode
    error, a store that returns nonsense — lands on ``None``, which
    the caller handles by analyzing the text itself. L2 can therefore
    only ever make things faster, never wrong and never broken.
    """
    global _l2_hits
    store, fingerprint = _l2_snapshot()
    if store is None or not fingerprint:
        return None
    try:
        spans = store.get(_l2_key(key))
    except Exception:  # noqa: BLE001 — fail-open by design
        LOGGER.debug("PII span store get failed; using local analysis", exc_info=True)
        return None
    if spans is None:
        return None
    if not isinstance(spans, tuple) or not all(isinstance(s, Span) for s in spans):
        # A corrupted or version-skewed entry must not become a
        # verdict. Treat it exactly like a miss.
        LOGGER.debug("PII span store returned an unusable entry; ignoring it")
        return None
    with _l2_lock:
        _l2_hits += 1
    return spans


def _l2_put(key: str, spans: tuple[Span, ...]) -> None:
    """Publish freshly computed spans, best-effort."""
    store, fingerprint = _l2_snapshot()
    if store is None or not fingerprint:
        return
    try:
        store.put(_l2_key(key), spans)
    except Exception:  # noqa: BLE001 — fail-open by design
        LOGGER.debug("PII span store put failed; entry stays local", exc_info=True)


def max_concurrency() -> int:
    """Process-wide ceiling on simultaneous analyzer passes.

    Defaults to the container's CPU allowance. Presidio/spaCy is
    CPU-bound and releases the GIL, so up to one pass per core is
    genuinely parallel and anything beyond that only takes timeslices
    away from the rest of the process — including, on the gateway, the
    asyncio event loop that serves every other request.
    """
    raw = os.environ.get("EGISAI_PII_MAX_CONCURRENCY")
    if raw:
        try:
            explicit = int(raw)
        except ValueError:
            explicit = 0
        if explicit > 0:
            return explicit
    return max(1, _cpu.available_cpus())


def _get_gate() -> threading.BoundedSemaphore:
    """The shared analyzer gate, rebuilt if the configured width moves.

    Lazy for the same reason the chunk pool is: an SDK host process
    that never scans anything should not pay for our synchronisation
    primitives at import.
    """
    global _gate, _gate_size
    width = max_concurrency()
    with _gate_lock:
        if _gate is None or _gate_size != width:
            _gate = threading.BoundedSemaphore(width)
            _gate_size = width
        return _gate


def reset_gate_for_test() -> None:
    """Drop the gate so a test can change ``EGISAI_PII_MAX_CONCURRENCY``."""
    global _gate, _gate_size
    with _gate_lock:
        _gate, _gate_size = None, 0


def parallel_workers() -> int:
    """Threads to spread one document's chunks over. ``1`` = sequential."""
    raw = os.environ.get("EGISAI_PII_PARALLEL_WORKERS")
    if raw:
        try:
            explicit = int(raw)
        except ValueError:
            explicit = 0
        if explicit > 0:
            return min(explicit, _MAX_PARALLEL_WORKERS)
    return max(1, min(_MAX_PARALLEL_WORKERS, _cpu.available_cpus()))


def _get_pool(workers: int) -> ThreadPoolExecutor | None:
    """Lazily build the shared chunk pool, or ``None`` to stay inline.

    Built on first use rather than at import so a process that never
    scans a long document never pays for the threads — the SDK runs
    inside customer applications and must stay cheap when idle. The
    pool is rebuilt if the requested width changes, which in practice
    only happens when a test overrides the env var.
    """
    global _pool, _pool_size
    if workers < 2:
        return None
    with _pool_lock:
        if _pool is None or _pool_size != workers:
            stale = _pool
            _pool = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="egis-pii-chunk"
            )
            _pool_size = workers
            if stale is not None:
                # Don't wait: in-flight chunk work belongs to another
                # caller and will finish on its own threads.
                stale.shutdown(wait=False)
        return _pool


def shutdown_pool_for_test() -> None:
    """Drop the chunk pool so a test can start from a clean state."""
    global _pool, _pool_size
    with _pool_lock:
        stale, _pool, _pool_size = _pool, None, 0
    if stale is not None:
        stale.shutdown(wait=True)


def _key(text: str, entities: list[str] | None) -> str:
    """Content hash of the exact question asked of the analyzer.

    ``entities`` selects which recognizers run, so it changes the
    answer and has to be part of the key. ``None`` ("every
    recognizer") is distinct from any explicit list, hence the
    sentinel rather than an empty join.
    """
    digest, mode = _digest_and_mode(text)
    scope = "*" if entities is None else ",".join(sorted(entities))
    return f"{digest}|{scope}|{mode}"


def _digest_and_mode(text: str) -> tuple[str, str]:
    digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    # Truecasing changes what the model sees, so a span list computed
    # with it on must never answer a lookup with it off (and vice versa).
    mode = "tc" if _truecase_enabled() else "raw"
    # The API-key recognizer drops placeholders and identifiers only
    # while ``EGISAI_INCREMENTAL_SCAN`` is on (``_key_shapes``), so spans
    # from one setting must never answer the other. Off, the key is the
    # previous one exactly.
    from egisai.policy import _key_shapes

    if _key_shapes.enabled():
        mode += "|ks1"
    return digest, mode


def _typed_scope(entities: list[str] | None) -> tuple[str, ...] | None:
    """Entities to serve per type, or ``None`` for the original single pass."""
    if not entities:
        # ``None`` and ``[]`` both mean "every recognizer" to Presidio:
        # there is no list to split.
        return None
    from egisai.policy import _pii_custom, _session_scan

    if not _session_scan.enabled():
        return None
    try:
        if _pii_custom.active():
            return None
    except Exception:  # noqa: BLE001 — unsure: original path
        return None
    return tuple(sorted(set(entities)))


def _canonical(spans: Iterable[Span]) -> tuple[Span, ...]:
    """Presidio's result order, with the entity type breaking its ties.

    Presidio sorts by ``(-score, start, -length)`` and leaves exact ties
    in ``set()`` order; see the module docstring.
    """
    return tuple(
        sorted(
            spans,
            key=lambda s: (
                -s.score,
                s.start,
                -(s.end - s.start),
                s.entity_type,
                s.end,
                s.context,
            ),
        )
    )


def _types_within(spans: Iterable[Span], entities: Iterable[str]) -> bool:
    wanted = set(entities)
    return all(span.entity_type in wanted for span in spans)


def _supported_entities(analyzer: Any) -> frozenset[str] | None:
    """Entities some loaded recognizer serves, or ``None`` if unknown."""
    try:
        return frozenset(analyzer.get_supported_entities(language="en"))
    except Exception:  # noqa: BLE001 — unknown shape: original path
        return None


def _typed_store(base: str, entities: Iterable[str], spans: tuple[Span, ...]) -> None:
    now = time.monotonic()
    by_type: dict[str, list[Span]] = {}
    for span in spans:
        by_type.setdefault(span.entity_type, []).append(span)
    with _lock:
        slot = _typed.get(base)
        if slot is None:
            slot = {}
            _typed[base] = slot
        _typed.move_to_end(base)
        for entity in entities:
            slot[entity] = (now, tuple(by_type.get(entity, ())))
        limit = _max_entries()
        while len(_typed) > limit:
            _typed.popitem(last=False)


def _analyze_typed(
    analyzer: Any,
    *,
    text: str,
    entities: tuple[str, ...],
    need_ner: bool,
    key: str,
) -> tuple[Span, ...]:
    """One text's spans for ``entities``, analyzing only uncached types."""
    digest, mode = _digest_and_mode(text)
    base = f"{digest}|{mode}|{'ner' if need_ner else 'regex'}"
    ttl = _ttl_secs()
    now = time.monotonic()
    have: dict[str, tuple[Span, ...]] = {}
    with _lock:
        slot = _typed.get(base)
        if slot is not None:
            _typed.move_to_end(base)
            for entity in entities:
                entry = slot.get(entity)
                if entry is not None and now - entry[0] <= ttl:
                    have[entity] = entry[1]
    missing = [entity for entity in entities if entity not in have]

    if missing:
        shared = _l2_get(key)
        if shared is not None:
            spans = _canonical(shared)
            if _types_within(spans, entities):
                _typed_store(base, entities, spans)
            return spans
        supported = _supported_entities(analyzer)
        if supported is None or not supported.intersection(entities):
            # Unknown registry, or nothing here has a recognizer (Presidio
            # raises for that): ask the original question, as before.
            spans = _canonical(
                _analyze(
                    analyzer, text=text, entities=list(entities), need_ner=need_ner
                )
            )
            _l2_put(key, spans)
            return spans
        # An entity no recognizer serves never yields a span, and a pass
        # over only such entities would raise where the combined pass
        # does not: record those as empty without asking.
        to_run = [entity for entity in missing if entity in supported]
        fresh = (
            _analyze(analyzer, text=text, entities=to_run, need_ner=need_ner)
            if to_run
            else ()
        )
        if not _types_within(fresh, to_run):
            # A recognizer answered for a type it was not asked about:
            # the split is not provably exact here, so ask the original
            # question instead and remember nothing per type.
            with _lock:
                _typed_counts["typed_fallback"] += 1
            spans = _canonical(
                _analyze(
                    analyzer, text=text, entities=list(entities), need_ner=need_ner
                )
            )
            _l2_put(key, spans)
            return spans
        _typed_store(base, missing, fresh)
        for entity in missing:
            have[entity] = tuple(s for s in fresh if s.entity_type == entity)

    with _lock:
        _typed_counts["typed_served"] += len(entities) - len(missing)
        _typed_counts["typed_analyzed"] += len(missing)
    spans = _canonical(span for entity in entities for span in have[entity])
    if missing:
        _l2_put(key, spans)
    return spans


def analyze_cached(
    analyzer: Any,
    *,
    text: str,
    entities: list[str] | None,
    need_ner: bool = True,
) -> tuple[Span, ...]:
    """Return analyzer spans for ``text``, reusing a recent identical run.

    On a miss the analyzer runs **outside** the cache lock. Two
    threads asking the same question concurrently may therefore both
    compute it — a small, bounded duplication that is much cheaper
    than serialising every governed request behind one mutex.
    """
    if not text:
        # No entity can occur in an empty string, so skip both the
        # analyzer and a cache entry that could never be reused.
        return ()

    ttl = _ttl_secs()
    if ttl <= 0.0:
        return _analyze(
            analyzer, text=text, entities=entities, need_ner=need_ner
        )

    global _hits, _misses
    # ``need_ner`` is part of the key: spans from a blank-NLP pass are
    # equivalent for the recognizers that ran, but a caller that *does*
    # need NER must never be served a NER-less entry.
    key = _key(text, entities) + ("|ner" if need_ner else "|regex")
    typed = _typed_scope(entities)
    if typed is not None:
        # Results on this path are in canonical order (``_canonical``),
        # so they never share entries with the original path's.
        key += "|pt1"
    now = time.monotonic()

    with _lock:
        entry = _cache.get(key)
        if entry is not None:
            stored_at, spans = entry
            if now - stored_at <= ttl:
                _cache.move_to_end(key)
                _hits += 1
                return spans
            del _cache[key]
        _misses += 1

    if (
        _pii_chunker.chunking_enabled()
        and len(text) > _pii_chunker.min_chunkable_chars()
    ):
        # Each chunk recurses back into this function below
        # ``min_chunkable_chars``, so L2 is consulted per chunk rather
        # than for the whole document. That is the granularity that
        # actually reuses anything: the full text of an append-only
        # transcript is novel on every turn, its leading chunks never
        # are.
        spans = _analyze_chunked(
            analyzer, text=text, entities=entities, need_ner=need_ner
        )
    elif typed is not None:
        spans = _analyze_typed(
            analyzer, text=text, entities=typed, need_ner=need_ner, key=key
        )
    else:
        shared = _l2_get(key)
        if shared is not None:
            spans = shared
        else:
            spans = _analyze(
                analyzer, text=text, entities=entities, need_ner=need_ner
            )
            _l2_put(key, spans)

    with _lock:
        _cache[key] = (time.monotonic(), spans)
        _cache.move_to_end(key)
        limit = _max_entries()
        while len(_cache) > limit:
            _cache.popitem(last=False)

    return spans


def _analyze_chunked(
    analyzer: Any,
    *,
    text: str,
    entities: list[str] | None,
    need_ner: bool = True,
) -> tuple[Span, ...]:
    """Analyze a long document as independently cached chunks.

    Each chunk recurses through :func:`analyze_cached`, so a chunk
    that appeared in an earlier (shorter or edited) version of the
    document is a cache hit — this is what turns an append-only
    transcript from O(total length) per call into O(new content).

    Chunk-local offsets are shifted back to document coordinates.
    Where chunks overlap (only after a forced mid-line cut, see
    ``_pii_chunker``), the same value may be detected twice; exact
    duplicates and same-entity overlapping spans are unioned, which
    can only widen coverage — the fail-closed direction.

    Chunks are analyzed on a small thread pool when the container has
    the cores to use one. That is safe on three counts: the chunks are
    disjoint strings, Presidio's analyzer holds no per-call state (a
    shared analyzer returns identical spans under concurrency — see
    ``tests/test_pii_parallel_chunks.py``), and results are gathered in
    chunk order so the merge below sees exactly the sequence it would
    have seen inline. Nesting is bounded: chunks are always smaller
    than ``min_chunkable_chars``, so a chunk never re-enters this
    function and the pool cannot deadlock waiting on itself.
    """
    ranges = _pii_chunker.chunk_ranges(text)

    def analyze_range(bounds: tuple[int, int]) -> list[Span]:
        start, end = bounds
        return [
            Span(
                entity_type=span.entity_type,
                start=span.start + start,
                end=span.end + start,
                score=span.score,
                context=span.context,
            )
            for span in analyze_cached(
                analyzer, text=text[start:end], entities=entities,
                need_ner=need_ner,
            )
        ]

    pool = _get_pool(parallel_workers()) if len(ranges) > 1 else None
    if pool is None:
        per_chunk = [analyze_range(bounds) for bounds in ranges]
    else:
        # ``map`` yields in submission order and re-raises worker
        # exceptions on iteration, so a Presidio failure surfaces to
        # ``pii.scan``'s fail-closed handler exactly as it does inline.
        per_chunk = list(pool.map(analyze_range, ranges))

    return merge_spans(span for chunk in per_chunk for span in chunk)


def merge_spans(spans: Iterable[Span]) -> tuple[Span, ...]:
    """Merge per-chunk spans (already in document offsets) into one list.

    Sorted by position; where the same entity is seen by both sides of a
    chunk overlap, the ranges are unioned and the stronger score kept —
    which can only widen coverage (the fail-closed direction). Shared by
    the in-process chunked pass above and the control plane's split
    remote pass, so both merge identically.
    """
    collected: list[Span] = list(spans)
    collected.sort(key=lambda s: (s.start, s.end))
    merged: list[Span] = []
    for span in collected:
        if merged:
            last = merged[-1]
            if (
                span.entity_type == last.entity_type
                and span.start < last.end
            ):
                # Same entity seen by both sides of an overlap:
                # union the ranges, keep the stronger score.
                merged[-1] = Span(
                    entity_type=last.entity_type,
                    start=last.start,
                    end=max(last.end, span.end),
                    score=max(last.score, span.score),
                    context=last.context or span.context,
                )
                continue
        merged.append(span)
    return tuple(merged)


def _analyze(
    analyzer: Any,
    *,
    text: str,
    entities: list[str] | None,
    need_ner: bool = True,
) -> tuple[Span, ...]:
    """Call Presidio and reduce the result to frozen spans.

    The single chokepoint for analyzer work, and therefore where the
    process-wide concurrency ceiling is enforced — see
    :func:`max_concurrency`. Callers **queue** here rather than being
    turned away: skipping detection to relieve CPU pressure would put
    unscanned text through a ``pii_scan`` policy, which is the one
    thing this engine must never do (security-and-compliance rule 4).
    """
    _started = time.perf_counter()
    # The model reads a truecased copy (known lowercase names / places
    # capitalised; same length, so offsets are unchanged) — see
    # ``_pii_truecase``. Only when the model actually runs: the
    # regex-only pass is case-insensitive where it needs to be already.
    if need_ner and _truecase_enabled():
        text = _pii_truecase.truecase_for_ner(text)
    with _get_gate():
        # Keep the decision trace long enough to see whether nearby
        # words supported the hit. The trace is reduced to a bool below
        # and is not cached as text. Fakes used in tests don't accept
        # the flag; a real Presidio engine does.
        results = analyzer.analyze(
            **_analyze_kwargs(
                analyzer, text=text, entities=entities, need_ner=need_ner
            )
        )
    _record_pass_timing(need_ner, (time.perf_counter() - _started) * 1000.0)
    return tuple(
        Span(
            entity_type=r.entity_type,
            start=int(r.start),
            end=int(r.end),
            score=float(r.score),
            context=_context_supported(r),
        )
        for r in results
    )


def _truecase_enabled() -> bool:
    """Kill switch: ``EGISAI_PII_TRUECASE=0`` restores case-sensitive NER."""
    return os.environ.get("EGISAI_PII_TRUECASE", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _analyze_kwargs(
    analyzer: Any,
    *,
    text: str,
    entities: list[str] | None,
    need_ner: bool = True,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "text": text,
        "entities": entities,
        "language": "en",
    }
    try:
        params = inspect.signature(analyzer.analyze).parameters
    except (TypeError, ValueError):
        return kwargs
    if "return_decision_process" in params:
        kwargs["return_decision_process"] = True
    if not need_ner and "nlp_artifacts" in params:
        artifacts = _blank_artifacts(analyzer, text)
        if artifacts is not None:
            kwargs["nlp_artifacts"] = artifacts
    return kwargs


def _blank_artifacts(analyzer: Any, text: str) -> Any:
    """Tokenizer-only NLP artifacts, or ``None`` to let Presidio run NER.

    Presidio's ``analyze()`` runs its NLP engine over the whole text
    *before* any recognizer executes, and that pass (tok2vec, tagger,
    lemmatizer, NER) is the single most expensive step on the governance
    path. When the enabled entity set contains no model-backed type, the
    NER half of that pass feeds only recognizers that are not running, so
    supplying blank-pipeline artifacts — tokens plus character offsets,
    which the regex recognizers *do* read through the context enhancer —
    removes it.

    Measured on a PII-dense 500-char prompt with the spaCy ``lg`` pipeline:
    36.5 ms → 8.4 ms (−77 %), with an identical span list (same entity
    types, offsets and scores, verified per text).

    Guarded, because this must never change what is detected: the caller
    only sets ``need_ner=False`` when every enabled type is in
    ``pii._REGEX_ONLY_TYPES``, and any failure here returns ``None`` so the
    full pipeline runs instead.
    """
    try:
        if _ettin_active(analyzer):
            return None
        nlp = _blank_nlp()
        if nlp is None:
            return None
        doc = nlp(text)
        from presidio_analyzer.nlp_engine import NlpArtifacts

        return NlpArtifacts(
            entities=[],
            tokens=doc,
            tokens_indices=[token.idx for token in doc],
            lemmas=[token.text.lower() for token in doc],
            nlp_engine=getattr(analyzer, "nlp_engine", None),
            language="en",
        )
    except Exception:  # noqa: BLE001 — fall back to the full pipeline
        return None


_ner_lock = threading.Lock()
_ner_blank: Any = None


def _blank_nlp() -> Any:
    """Process-wide ``spacy.blank("en")`` pipeline, or ``None``."""
    global _ner_blank
    if _ner_blank is not None:
        return _ner_blank
    with _ner_lock:
        if _ner_blank is None:
            try:
                import spacy

                _ner_blank = spacy.blank("en")
            except Exception:  # noqa: BLE001
                return None
        return _ner_blank


def _ettin_active(analyzer: Any) -> bool:
    """True when the Ettin ONNX recognizer is in this analyzer's registry."""
    try:
        for recognizer in analyzer.registry.recognizers:
            name = getattr(recognizer, "name", "") or ""
            if "ettin" in str(name).lower():
                return True
        return False
    except Exception:  # noqa: BLE001 — unknown shape: assume model-backed
        return True


def _context_supported(result: Any) -> bool:
    """Whether Presidio's context enhancer agreed with this hit."""
    explanation = getattr(result, "analysis_explanation", None)
    if explanation is None:
        return False
    word = getattr(explanation, "supportive_context_word", "") or ""
    return bool(str(word).strip())


def clear() -> None:
    """Drop every locally cached entry.

    Called whenever the analyzer itself is rebuilt — spans from a
    previous model must never be served for a new one.

    The shared L2 store is deliberately left alone: it belongs to
    every instance, not this one, so wiping it here would throw away
    other processes' valid work to solve a local problem. Correctness
    across a model change is handled by the fingerprint in the L2 key
    instead — superseded entries become unreachable and age out on
    the store's own TTL.
    """
    global _hits, _misses, _l2_hits
    with _lock:
        _cache.clear()
        _typed.clear()
        for name in _typed_counts:
            _typed_counts[name] = 0
        _hits = 0
        _misses = 0
    with _l2_lock:
        _l2_hits = 0


def stats() -> dict[str, int]:
    """Hit/miss counters, for tests and latency diagnostics."""
    with _l2_lock:
        l2_hits = _l2_hits
    with _lock:
        return {
            "hits": _hits,
            "misses": _misses,
            "entries": len(_cache),
            "l2_hits": l2_hits,
            "typed_entries": len(_typed),
            **_typed_counts,
        }
