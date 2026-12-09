"""Shared-NER-analysis optimisation + per-detector timing capture.

Two claims, both about keeping the hot path honest:

1. When the spaCy NER pass runs anyway, the analyzer is asked for the
   FULL recognizer set (``entities=None``) so detection, the sanitize
   mask pass, the audit label pass, and every ``pii_scan`` rule on one
   text share a single cache entry instead of re-running the identical,
   expensive pass per entity subset. This must be a pure speed-up — the
   findings and masks a narrow-subset request produces are byte-identical
   either way (egisai filters downstream), which the real-analyzer parity
   test below proves.

2. ``start_detector_capture`` / ``stop_detector_capture`` attribute
   analyzer wall-time to the NER vs regex-only bucket, as numbers only —
   never text, never a span value.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from egisai.policy import _pii_analysis_cache as cache
from egisai.policy import pii


@dataclass
class _Result:
    entity_type: str
    start: int
    end: int
    score: float


class _CountingAnalyzer:
    def __init__(self, results: list[_Result] | None = None) -> None:
        self.calls: list[tuple[str, tuple[str, ...] | None]] = []
        self._results = results if results is not None else []

    def analyze(self, *, text: str, entities: list[str] | None, language: str):
        self.calls.append((text, tuple(entities) if entities else None))
        return list(self._results)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EGISAI_PII_CACHE_TTL_SECS", raising=False)
    monkeypatch.delenv("EGISAI_POLICY_SNAPSHOT", raising=False)
    cache.clear()
    cache.stop_detector_capture()
    yield
    cache.clear()
    cache.stop_detector_capture()


# ── 1. Entity-scope sharing ────────────────────────────────────────────


def test_analysis_entities_shares_full_set_when_ner() -> None:
    """A model-backed subset collapses to ``entities=None`` so passes share."""
    assert pii._analysis_entities(["person_name", "email"], need_ner=True) is None
    # Unfiltered is already None.
    assert pii._analysis_entities(None, need_ner=True) is None


def test_analysis_entities_keeps_subset_for_regex_only() -> None:
    """A regex-only pass keeps its narrow scope → blank fast path intact."""
    out = pii._analysis_entities(["email"], need_ner=False)
    assert out == pii._entities_for_filter(["email"])


def test_snapshot_rollback_restores_per_subset_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``EGISAI_POLICY_SNAPSHOT=0`` restores the pre-optimisation scope."""
    monkeypatch.setenv("EGISAI_POLICY_SNAPSHOT", "0")
    out = pii._analysis_entities(["person_name", "email"], need_ner=True)
    assert out == pii._entities_for_filter(["person_name", "email"])


# ── 2. Detector timing capture ─────────────────────────────────────────


def test_detector_capture_counts_ner_pass() -> None:
    analyzer = _CountingAnalyzer([])
    sink = cache.start_detector_capture()
    try:
        cache.analyze_cached(analyzer, text="novel ner text", entities=None,
                             need_ner=True)
    finally:
        cache.stop_detector_capture()
    assert sink["pii_ner_calls"] == 1.0
    assert sink["pii_ner_ms"] >= 0.0
    assert sink["pii_regex_calls"] == 0.0


def test_detector_capture_counts_regex_pass() -> None:
    analyzer = _CountingAnalyzer([])
    sink = cache.start_detector_capture()
    try:
        cache.analyze_cached(analyzer, text="novel regex text", entities=["EMAIL"],
                             need_ner=False)
    finally:
        cache.stop_detector_capture()
    assert sink["pii_regex_calls"] == 1.0
    assert sink["pii_ner_calls"] == 0.0


def test_detector_capture_holds_no_text() -> None:
    """The accumulator is numbers only — never the analyzed text."""
    analyzer = _CountingAnalyzer([])
    sink = cache.start_detector_capture()
    try:
        cache.analyze_cached(analyzer, text="secret ssn 123-45-6789",
                             entities=None, need_ner=True)
    finally:
        cache.stop_detector_capture()
    blob = repr(sink)
    assert "secret" not in blob and "123-45-6789" not in blob
    assert set(sink) == {
        "pii_ner_ms", "pii_ner_calls", "pii_regex_ms", "pii_regex_calls",
    }


def test_no_capture_is_a_noop() -> None:
    """Without an active capture, ``_analyze`` must not raise or allocate."""
    analyzer = _CountingAnalyzer([])
    # No start_detector_capture() → sink is None.
    cache.analyze_cached(analyzer, text="x", entities=None, need_ner=True)


# ── 3. Real-analyzer verdict parity (skipped if spaCy absent) ───────────


def _warm_analyzer():
    from egisai.policy import _pii_loader

    _pii_loader.prime_analyzer_async(quiet=True)
    _pii_loader.wait_for_warm(180.0)
    return _pii_loader.try_get_analyzer()


def test_sanitize_byte_identical_shared_vs_narrow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared full-set analysis masks exactly like the narrow per-subset one."""
    analyzer = _warm_analyzer()
    if analyzer is None:
        pytest.skip("spaCy analyzer not available")

    text = (
        "The customer, Ana Garcia, wrote about invoice 4471 and her email "
        "ana.garcia@acmecorp.co; her colleague Bob Lee is cc'd."
    )
    # Shared (default): entities=None analysis, filtered to the subset.
    shared, _ = pii.sanitize(text, types=["person_name", "email"])
    # Rollback: narrow per-subset analysis.
    monkeypatch.setenv("EGISAI_POLICY_SNAPSHOT", "0")
    cache.clear()
    narrow, _ = pii.sanitize(text, types=["person_name", "email"])
    assert shared == narrow
    # And something was actually masked (guards against a trivial pass).
    assert shared != text
