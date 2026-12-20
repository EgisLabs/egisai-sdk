"""Per-entity reuse in the PII analysis cache (``EGISAI_INCREMENTAL_SCAN``).

The claim under test: when a request adds an entity type, only that type
is analyzed, and the spans returned are exactly the spans a fresh pass
returns: same spans, scores, order, overlap handling and chunk merge.

The stub analyzer behaves like Presidio where it matters here: it filters
to the requested entities, and it returns results in a shuffled order
(Presidio's ``set()`` order) with ties on score, start and length across
types, overlapping same-type spans and spans across chunk boundaries.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass

import pytest

from egisai.policy import _pii_analysis_cache as cache
from egisai.policy import _pii_custom, _pii_loader, pii


@dataclass
class _Result:
    entity_type: str
    start: int
    end: int
    score: float


#: entity -> (pattern, score). EMAIL and URL tie on the same span and
#: score; PHONE and BANK tie too; DIGITS overlaps itself.
_PATTERNS = {
    "EMAIL_ADDRESS": (re.compile(r"\b\w+@\w+\.com\b"), 0.9),
    "URL": (re.compile(r"\b\w+@\w+\.com\b|\bhttps?://\S+"), 0.9),
    "PHONE_NUMBER": (re.compile(r"\b\d{3}-\d{4}\b"), 0.4),
    "US_BANK_NUMBER": (re.compile(r"\b\d{3}-\d{4}\b"), 0.4),
    "CREDIT_CARD": (re.compile(r"\b4\d{15}\b"), 1.0),
    "DIGITS": (re.compile(r"(?=(\d{6}))"), 0.3),
}
_UNSERVED = "IT_PASSPORT"


class _Analyzer:
    def __init__(self, extra: str | None = None) -> None:
        self.calls: list[tuple[str, ...]] = []
        self._rng = random.Random(5)
        self._extra = extra

    def get_supported_entities(self, language: str = "en") -> list[str]:
        return list(_PATTERNS)

    def analyze(self, *, text: str, entities: list[str] | None, language: str):
        wanted = list(_PATTERNS) if not entities else list(entities)
        if not set(wanted) & set(_PATTERNS):
            raise ValueError("No matching recognizers were found to serve the request.")
        self.calls.append(tuple(wanted))
        out = []
        for entity in wanted:
            if entity not in _PATTERNS:
                continue
            rx, score = _PATTERNS[entity]
            for m in rx.finditer(text):
                if m.groups():
                    out.append(_Result(entity, m.start(1), m.end(1), score))
                else:
                    out.append(_Result(entity, m.start(), m.end(), score))
        if self._extra:
            out.append(_Result(self._extra, 0, 1, 0.5))
        self._rng.shuffle(out)
        return out


_TEXT = (
    "mail bob@acme.com or call 555-1234; card 4111111111111111; "
    "ref 12345678 at https://x.example/p ana@corp.com 555-9876 "
)
_ALL = sorted(_PATTERNS) + [_UNSERVED]


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "EGISAI_PII_CACHE_TTL_SECS",
        "EGISAI_PII_CACHE_MAX",
        "EGISAI_INCREMENTAL_SCAN",
        "EGISAI_POLICY_SNAPSHOT",
        "EGISAI_PII_CHUNKING",
        "EGISAI_PII_CHUNK_CHARS",
    ):
        monkeypatch.delenv(name, raising=False)
    cache.clear()
    cache.set_span_store(None)
    yield
    cache.clear()
    cache.set_span_store(None)


def _fresh(text: str, entities: list[str]) -> tuple[cache.Span, ...]:
    cache.clear()
    return cache.analyze_cached(_Analyzer(), text=text, entities=entities, need_ner=False)


def _today(monkeypatch: pytest.MonkeyPatch, text: str, entities: list[str]):
    monkeypatch.setenv("EGISAI_INCREMENTAL_SCAN", "0")
    cache.clear()
    out = cache.analyze_cached(_Analyzer(), text=text, entities=entities, need_ner=False)
    monkeypatch.delenv("EGISAI_INCREMENTAL_SCAN")
    cache.clear()
    return out


# ── Only new types are analyzed ─────────────────────────────────────


def test_a_new_type_analyzes_only_that_type() -> None:
    analyzer = _Analyzer()
    cache.analyze_cached(analyzer, text=_TEXT, entities=["EMAIL_ADDRESS"], need_ner=False)
    cache.analyze_cached(
        analyzer, text=_TEXT, entities=["EMAIL_ADDRESS", "PHONE_NUMBER"], need_ner=False
    )
    cache.analyze_cached(
        analyzer, text=_TEXT, entities=["PHONE_NUMBER", "EMAIL_ADDRESS"], need_ner=False
    )
    cache.analyze_cached(analyzer, text=_TEXT, entities=["PHONE_NUMBER"], need_ner=False)
    assert analyzer.calls == [("EMAIL_ADDRESS",), ("PHONE_NUMBER",)]
    assert cache.stats()["typed_analyzed"] == 2


def test_unserved_entities_are_never_asked_for() -> None:
    analyzer = _Analyzer()
    out = cache.analyze_cached(analyzer, text=_TEXT, entities=["URL", _UNSERVED], need_ner=False)
    assert analyzer.calls == [("URL",)]
    assert out == _fresh(_TEXT, ["URL"])
    # Nothing here has a recognizer: the original question, which fails
    # exactly as it did before.
    with pytest.raises(ValueError):
        cache.analyze_cached(_Analyzer(), text=_TEXT, entities=[_UNSERVED], need_ner=False)


# ── Byte-identical to a fresh pass ──────────────────────────────────


def test_cached_equals_fresh_for_every_mixed_sequence(monkeypatch) -> None:
    rng = random.Random(3)
    subsets = [
        list(c)
        for r in range(1, len(_ALL) + 1)
        for c in itertools.combinations(_ALL, r)
        if c != (_UNSERVED,)  # raises, as before: see the test above
    ]
    analyzer = _Analyzer()
    for _ in range(200):
        entities = rng.choice(subsets)
        rng.shuffle(entities)
        got = cache.analyze_cached(analyzer, text=_TEXT, entities=entities, need_ner=False)
        saved = dict(cache._typed), dict(cache._cache)
        assert got == _fresh(_TEXT, entities), entities
        # Today's pass: same spans; its order is Presidio's set() order.
        assert got == cache._canonical(_today(monkeypatch, _TEXT, entities))
        cache._typed.update(saved[0])
        cache._cache.update(saved[1])


def test_ties_overlaps_and_order_are_canonical() -> None:
    out = _fresh(_TEXT, ["EMAIL_ADDRESS", "URL", "PHONE_NUMBER", "US_BANK_NUMBER", "DIGITS"])
    keys = [(-s.score, s.start, -(s.end - s.start)) for s in out]
    assert keys == sorted(keys)
    ties = [
        (a, b)
        for a, b in itertools.pairwise(out)
        if (a.score, a.start, a.end) == (b.score, b.start, b.end)
    ]
    assert ties, "the stub must produce cross-type ties"
    assert all(a.entity_type < b.entity_type for a, b in ties)
    # Overlapping same-type spans survive untouched in a single text.
    digits = [s for s in out if s.entity_type == "DIGITS"]
    assert any(a.end > b.start for a, b in itertools.pairwise(digits))


def test_chunk_boundaries_merge_identically(monkeypatch) -> None:
    monkeypatch.setenv("EGISAI_PII_CHUNK_CHARS", "200")
    from egisai.policy import _pii_chunker

    text = "".join(f"line {i} {_TEXT}\n" for i in range(60))
    text += "x" * 450 + " 123456789012 bob@acme.com\n"  # forced mid-line cut
    assert len(text) > _pii_chunker.min_chunkable_chars()
    assert len(_pii_chunker.chunk_ranges(text)) > 5
    analyzer = _Analyzer()
    sequence = [
        ["EMAIL_ADDRESS"],
        ["EMAIL_ADDRESS", "DIGITS"],
        ["URL", "EMAIL_ADDRESS", "DIGITS", "PHONE_NUMBER"],
        ["US_BANK_NUMBER", "PHONE_NUMBER", "DIGITS"],
    ]
    for entities in sequence:
        before = len(analyzer.calls)
        got = cache.analyze_cached(analyzer, text=text, entities=entities, need_ner=False)
        new_calls = analyzer.calls[before:]
        saved = dict(cache._typed), dict(cache._cache)
        assert got == _fresh(text, entities), entities
        cache._typed.update(saved[0])
        cache._cache.update(saved[1])
        # Each chunk is asked only about types it has not seen.
        assert all(set(call) <= set(entities) for call in new_calls)
    assert analyzer.calls[-1] == ("US_BANK_NUMBER",)


# ── Fail closed ─────────────────────────────────────────────────────


def test_an_unrequested_type_takes_the_original_pass() -> None:
    analyzer = _Analyzer(extra="SURPRISE")
    entities = ["EMAIL_ADDRESS", "URL"]
    out = cache.analyze_cached(analyzer, text=_TEXT, entities=entities, need_ner=False)
    assert analyzer.calls == [("EMAIL_ADDRESS", "URL"), ("EMAIL_ADDRESS", "URL")]
    assert any(s.entity_type == "SURPRISE" for s in out)
    assert cache.stats()["typed_fallback"] == 1
    assert not any(cache._typed.values())


@pytest.mark.parametrize("reason", ["switch_off", "snapshot_off", "custom", "empty"])
def test_original_path_when_not_provably_exact(monkeypatch, reason) -> None:
    entities: list[str] = ["EMAIL_ADDRESS", "URL"]
    if reason == "switch_off":
        monkeypatch.setenv("EGISAI_INCREMENTAL_SCAN", "0")
    elif reason == "snapshot_off":
        monkeypatch.setenv("EGISAI_POLICY_SNAPSHOT", "0")
    elif reason == "custom":
        monkeypatch.setattr(_pii_custom, "active", lambda: ("x",))
    else:
        # ``[]`` means "every recognizer" to Presidio: no list to split.
        analyzer = _Analyzer()
        cache.analyze_cached(analyzer, text=_TEXT, entities=[], need_ner=False)
        assert analyzer.calls == [tuple(_PATTERNS)]
        assert not cache._typed
        return
    analyzer = _Analyzer()
    cache.analyze_cached(analyzer, text=_TEXT, entities=entities, need_ner=False)
    cache.analyze_cached(analyzer, text=_TEXT, entities=entities + ["PHONE_NUMBER"], need_ner=False)
    assert analyzer.calls[-1] == tuple(entities + ["PHONE_NUMBER"])
    assert not cache._typed


def test_tiers_never_answer_each_other() -> None:
    analyzer = _Analyzer()
    cache.analyze_cached(analyzer, text=_TEXT, entities=["URL"], need_ner=False)
    cache.analyze_cached(analyzer, text=_TEXT, entities=["URL"], need_ner=True)
    assert analyzer.calls == [("URL",), ("URL",)]


def test_ttl_and_clear_drop_per_type_entries(monkeypatch) -> None:
    analyzer = _Analyzer()
    cache.analyze_cached(analyzer, text=_TEXT, entities=["URL"], need_ner=False)
    cache.clear()
    cache.analyze_cached(analyzer, text=_TEXT, entities=["URL", "DIGITS"], need_ner=False)
    assert analyzer.calls[-1] == ("DIGITS", "URL")
    monkeypatch.setenv("EGISAI_PII_CACHE_TTL_SECS", "0.000001")
    cache.analyze_cached(
        analyzer, text=_TEXT, entities=["URL", "DIGITS", "CREDIT_CARD"], need_ner=False
    )
    assert analyzer.calls[-1] == ("CREDIT_CARD", "DIGITS", "URL")


def test_only_digests_and_spans_are_stored() -> None:
    cache.analyze_cached(_Analyzer(), text=_TEXT, entities=["EMAIL_ADDRESS"], need_ner=False)
    for base, slot in cache._typed.items():
        assert "bob" not in base and "acme" not in base
        for stored_at, spans in slot.values():
            assert isinstance(stored_at, float)
            assert all(isinstance(s, cache.Span) for s in spans)


class _Store:
    def __init__(self) -> None:
        self.data: dict[str, tuple[cache.Span, ...]] = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, spans):
        self.data[key] = spans


def test_shared_store_answers_a_new_instance() -> None:
    store = _Store()
    cache.set_span_store(store)
    cache.set_engine_fingerprint("fp")
    try:
        entities = ["EMAIL_ADDRESS", "URL"]
        first = cache.analyze_cached(_Analyzer(), text=_TEXT, entities=entities, need_ner=False)
        assert all(k.endswith("|regex|pt1") for k in store.data)
        cache.clear()  # another instance, or a restart
        analyzer = _Analyzer()
        again = cache.analyze_cached(analyzer, text=_TEXT, entities=entities, need_ner=False)
        assert again == first and analyzer.calls == []
        # The shared entry also seeded the per-type cache.
        cache.analyze_cached(analyzer, text=_TEXT, entities=entities + ["DIGITS"], need_ner=False)
        assert analyzer.calls == [("DIGITS",)]
    finally:
        cache.set_engine_fingerprint("")


# ── Through pii.py: tiers chosen as before ──────────────────────────


def test_a_new_regex_type_never_runs_ner_and_ner_is_shared(monkeypatch) -> None:
    analyzer = _Analyzer()
    monkeypatch.setattr(_pii_loader, "try_get_analyzer", lambda: analyzer)
    passes: list[tuple[bool, tuple[str, ...] | None]] = []
    real = cache._analyze

    def spy(analyzer, *, text, entities, need_ner=True):
        passes.append((need_ner, tuple(entities) if entities else None))
        return real(analyzer, text=text, entities=entities, need_ner=need_ner)

    monkeypatch.setattr(cache, "_analyze", spy)
    pii.sanitize(_TEXT, types=["email"])
    pii.sanitize(_TEXT, types=["email", "phone"])
    assert [ner for ner, _ in passes] == [False, False]
    assert not set(passes[1][1] or ()) & set(passes[0][1] or ())

    passes.clear()
    pii.scan(_TEXT, types=["person_name"])
    pii.scan(_TEXT, types=["person_name", "email", "phone"])
    pii.sanitize(_TEXT, types=["person_name", "credit_card"])
    assert passes == [(True, None)], "one shared NER pass, reused"


def test_real_analyzer_output_is_identical(monkeypatch) -> None:
    _pii_loader.prime_analyzer_async(quiet=True)
    _pii_loader.wait_for_warm(180.0)
    if _pii_loader.try_get_analyzer() is None:
        pytest.skip("spaCy analyzer not available")
    text = (
        "Reach ana@corp.com or +1 415-555-0134, card 4111 1111 1111 1111, "
        "IBAN DE89370400440532013000 from 10.0.0.7 (aa:bb:cc:dd:ee:ff), "
        "SSN 123-45-6789, https://corp.example/a?b=c, routing 021000021.\n"
    ) * 3
    growth = [
        ["email"],
        ["email", "phone"],
        ["phone", "credit_card", "iban"],
        sorted(pii._REGEX_ONLY_TYPES),
    ]

    def run():
        cache.clear()
        out = []
        for types in growth:
            findings = [
                (f.type, f.value_redacted, f.confidence) for f in pii.scan(text, types=types)
            ]
            out.append(
                (findings, pii.sanitize(text, types=types), pii.label_redact(text, types=types))
            )
        return out

    reused = run()
    assert cache.stats()["typed_served"] > 0
    monkeypatch.setattr(cache, "_typed_scope", lambda entities: None)
    assert run() == reused
