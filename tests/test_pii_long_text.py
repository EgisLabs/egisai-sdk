"""Long-text rules shared by the control plane and the SDK clients.

A very long prompt used to time out the remote PII pass after a fixed
10 s, and on a ``pii_scan``-governed call that timeout is a fail-closed
block ("PII check unavailable"). These pin the shared rules that fix it:
how a long text is batched, how long a pass may take, and that the SDK's
clients wait at least that long — while ordinary texts are untouched.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from egisai.policy import _pii_chunker, _pii_long_text
from egisai.policy._pii_analysis_cache import Span, merge_spans


@pytest.fixture(autouse=True)
def _defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "EGISAI_PII_SPLIT_MIN_CHARS",
        "EGISAI_PII_SPLIT_BATCH_CHARS",
        "EGISAI_PII_REMOTE_MAX_SECS",
        "EGISAI_PII_CHUNK_CHARS",
        "EGISAI_PII_CHUNKING",
    ):
        monkeypatch.delenv(name, raising=False)


def _doc(n_chars: int, line: str = "The customer asked about invoice 42 today.\n") -> str:
    return (line * (n_chars // len(line) + 1))[:n_chars]


# ── batch_ranges ─────────────────────────────────────────────────────


def test_batches_cover_the_text_as_runs_of_whole_chunks() -> None:
    text = _doc(200_000)
    batches = _pii_long_text.batch_ranges(text)
    chunks = _pii_chunker.chunk_ranges(text)

    assert batches[0][0] == 0 and batches[-1][1] == len(text)
    starts = {s for s, _ in chunks}
    ends = {e for _, e in chunks}
    for start, end in batches:
        assert start in starts and end in ends  # never cuts inside a chunk
    # Contiguous (newline cuts) — no gap, no overlap.
    for (_, prev_end), (next_start, _) in zip(batches, batches[1:], strict=False):
        assert next_start == prev_end
    target = _pii_long_text.batch_target_chars()
    assert all(end - start < target + 2 * _pii_chunker.chunk_target_chars()
               for start, end in batches)
    assert len(batches) >= 200_000 // (target + 8_000)


def test_hard_cut_overlap_is_kept_across_batches() -> None:
    """No newline at all (minified content): chunks overlap after a forced
    cut, so a value crossing it is whole in one batch."""
    text = "x" * 120_000
    batches = _pii_long_text.batch_ranges(text)
    assert batches[0][0] == 0 and batches[-1][1] == len(text)
    for (_, prev_end), (next_start, _) in zip(batches, batches[1:], strict=False):
        assert next_start < prev_end  # overlap, never a gap


def test_append_only_text_keeps_identical_leading_batches() -> None:
    base = _doc(150_000)
    grown = base + _doc(20_000, "A new tool result arrived with more data.\n")
    first = _pii_long_text.batch_ranges(base)
    second = _pii_long_text.batch_ranges(grown)
    assert first[:-1] == second[: len(first) - 1]


def test_small_configured_chunks_never_produce_a_shrinking_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EGISAI_PII_CHUNK_CHARS", "1000")
    monkeypatch.setenv("EGISAI_PII_SPLIT_BATCH_CHARS", "2000")
    # Long newline-free runs force hard cuts; short lines between them
    # make the next chunk end before the overlap does.
    text = ("y" * 3000 + "\n" + "z" * 400 + "\n") * 40
    batches = _pii_long_text.batch_ranges(text)
    assert batches[0][0] == 0 and batches[-1][1] == len(text)
    covered = 0
    for start, end in batches:
        assert start <= covered < end  # no gap anywhere
        covered = end


def test_empty_and_short_texts() -> None:
    assert _pii_long_text.batch_ranges("") == []
    assert _pii_long_text.batch_ranges("short") == [(0, 5)]


# ── thresholds and budgets ───────────────────────────────────────────


def test_ordinary_texts_keep_the_historical_ten_seconds() -> None:
    assert not _pii_long_text.is_long(32_000)
    assert _pii_long_text.remote_budget_secs(0) == 10.0
    assert _pii_long_text.remote_budget_secs(32_000) == 10.0


def test_long_texts_get_a_scaled_capped_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _pii_long_text.is_long(32_001)
    assert _pii_long_text.remote_budget_secs(1_000_000) == pytest.approx(55.0)
    assert _pii_long_text.remote_budget_secs(10_000_000) == 90.0
    monkeypatch.setenv("EGISAI_PII_REMOTE_MAX_SECS", "30")
    assert _pii_long_text.remote_budget_secs(10_000_000) == 30.0
    monkeypatch.setenv("EGISAI_PII_REMOTE_MAX_SECS", "1")  # never below base
    assert _pii_long_text.remote_budget_secs(10_000_000) == 10.0


def test_client_always_outwaits_the_server() -> None:
    for n in (40_000, 500_000, 5_000_000):
        assert _pii_long_text.client_wait_secs(n) > _pii_long_text.remote_budget_secs(n)


def test_thresholds_never_drop_below_the_analyzer_chunking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EGISAI_PII_SPLIT_MIN_CHARS", "10")
    monkeypatch.setenv("EGISAI_PII_SPLIT_BATCH_CHARS", "-5")
    floor = _pii_chunker.min_chunkable_chars()
    assert _pii_long_text.split_min_chars() == floor
    assert _pii_long_text.batch_target_chars() == floor
    monkeypatch.setenv("EGISAI_PII_SPLIT_MIN_CHARS", "junk")
    assert _pii_long_text.split_min_chars() == 32_000


# ── merge_spans (shared with the control plane) ──────────────────────


def test_merge_unions_same_entity_overlaps_only() -> None:
    spans = [
        Span("US_SSN", 100, 111, 0.6),
        Span("US_SSN", 105, 115, 0.9, True),
        Span("PERSON", 0, 10, 0.8),
        Span("PERSON", 20, 30, 0.8),
    ]
    assert merge_spans(spans) == (
        Span("PERSON", 0, 10, 0.8),
        Span("PERSON", 20, 30, 0.8),
        Span("US_SSN", 100, 115, 0.9, True),
    )
    assert merge_spans([]) == ()


# ── SDK clients wait long enough ─────────────────────────────────────


def test_onprem_pii_client_timeout_scales_only_for_long_texts() -> None:
    from egisai.policy import _remote_pii_http as http

    assert http._timeout_for("short") is http._PII_TIMEOUT
    assert http._timeout_for(None) is http._PII_TIMEOUT
    long_timeout = http._timeout_for("x" * 1_000_000)
    assert long_timeout.read == _pii_long_text.client_wait_secs(1_000_000)
    assert long_timeout.connect == http._PII_TIMEOUT.connect


def test_onprem_pii_client_sends_the_scaled_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from egisai import _backend
    from egisai.policy import _remote_pii_http as http

    seen: list[Any] = []

    class _Client:
        def post(self, url: str, json: dict, timeout: Any) -> httpx.Response:
            seen.append(timeout)
            return httpx.Response(200, json={"redacted": "ok"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(_backend, "get_client", lambda: _Client())
    engine = http.HttpRemotePIIEngine()
    engine.label_redact("short")
    engine.label_redact("x" * 100_000)
    assert seen[0] is http._PII_TIMEOUT
    assert seen[1].read == _pii_long_text.client_wait_secs(100_000)


def _governance_client(timeout_secs: float = 5.0) -> Any:
    from egisai._remote_governance import RemoteGovernor

    return RemoteGovernor(
        platform_api_key="egis_test_key",
        platform_base_url="https://platform.test",
        org_id="org",
        timeout_secs=timeout_secs,
    )


def _request(text: str) -> Any:
    from egisai._remote_governance import DecisionRequest

    return DecisionRequest(phase="input", model="m", text=text, surfaces=("model",), hook="test")


def test_decision_call_is_unchanged_for_ordinary_prompts() -> None:
    client = _governance_client()
    calls: list[dict] = []

    def poster(url: str, **kwargs: Any) -> httpx.Response:
        calls.append(kwargs)
        return httpx.Response(200, json={"verdict": "allow"})

    client._post_with_retry(poster, _request("hello"))
    assert "timeout" not in calls[0]


def test_decision_call_waits_longer_for_a_long_prompt() -> None:
    client = _governance_client(timeout_secs=5.0)
    calls: list[dict] = []

    def poster(url: str, **kwargs: Any) -> httpx.Response:
        calls.append(kwargs)
        return httpx.Response(200, json={"verdict": "allow"})

    client._post_with_retry(poster, _request("x" * 600_000))
    assert calls[0]["timeout"] == _pii_long_text.client_wait_secs(600_000)


def test_decision_call_never_waits_less_than_configured() -> None:
    client = _governance_client(timeout_secs=500.0)
    assert client._long_text_timeout(_request("x" * 600_000)) == 500.0
    assert client._long_text_timeout(_request("short")) is None


@pytest.mark.asyncio
async def test_async_decision_call_waits_longer_for_a_long_prompt() -> None:
    client = _governance_client()
    calls: list[dict] = []

    class _Async:
        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            calls.append(kwargs)
            return httpx.Response(200, json={"verdict": "allow"})

    await client._apost_with_retry(_Async(), _request("x" * 600_000))
    await client._apost_with_retry(_Async(), _request("short"))
    assert calls[0]["timeout"] == _pii_long_text.client_wait_secs(600_000)
    assert "timeout" not in calls[1]
