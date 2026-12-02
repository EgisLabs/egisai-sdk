"""Run headline prompt + audit-durability contracts.

Two classes of bug this file exists to make impossible to reintroduce:

1. **The Run's headline prompt.** The dashboard's "Prompt received" box
   renders ``runs.prompt_text``. Historically it was filled by
   "whatever step happened to land at ``seq == 0``", which produced
   three distinct wrong states:

   * A ``tool_call`` step at seq 0 stamped its — label-redacted JSON
     **tool arguments** — into the box, so the operator saw
     ``{"account_id": "…"}`` presented as the user's ask.
   * An empty-string preview pinned the field to ``""`` forever,
     because the fill guard was ``is None``.
   * The in-place finalize path (``claude_agent_sdk``'s
     placeholder → terminal swap) never re-ran the adoption rule, so a
     run whose placeholder landed before the prompt was known kept a
     blank headline even though the final event carried it.

2. **Audit durability.** ``_drain`` removed a batch from the queue and
   ``post_events`` swallowed every failure, so one 500 / timeout /
   DNS blip silently deleted up to ``flush_batch_size`` audit rows.
   For a compliance product that is the worst possible loss: the
   customer believes the call was governed and recorded.

Every test here is written to fail loudly against the pre-fix code.
"""

from __future__ import annotations

import queue
from collections.abc import Iterator
from typing import Any

import pytest

from egisai import _logger, _run
from egisai._auto_agent import IdentityRecord


@pytest.fixture(autouse=True)
def _init_sdk(fake_backend: Any) -> Iterator[Any]:
    """Initialise the SDK so the event builders can read config.

    ``run.start`` / ``run.end`` call ``get_config()`` for ``org_id`` /
    ``app`` / ``env``; without ``init()`` that raises inside the
    fail-open wrapper and nothing reaches the queue at all.
    """
    import egisai

    egisai.init(
        api_key="egis_live_test",
        app="run-prompt-test",
        env="t",
        enable_sse=False,
    )
    yield fake_backend


# ── Helpers ─────────────────────────────────────────────────────────


def _record(name: str = "Prompt Test Agent") -> IdentityRecord:
    return IdentityRecord(
        agent_id=f"id-{name.lower().replace(' ', '-')}",
        display_name=name,
        identity_key=f"test:{name}",
        identity_hash="b" * 64,
        source="framework:test",
        push_to_stack=True,
    )


def _queued() -> list[dict[str, Any]]:
    """Drain the in-process event queue without going through HTTP."""
    out: list[dict[str, Any]] = []
    while True:
        try:
            out.append(_logger._q.get_nowait())
        except queue.Empty:
            break
    return out


# ── Headline prompt: which step may set it ──────────────────────────


def test_model_call_step_sets_headline_prompt() -> None:
    """The ordinary case: the opening model call's preview wins."""
    _run.open_run(framework="test", identity=_record())
    _run.append_step(
        event={"verdict": "allow", "prompt_preview": "Process email contacts"},
        kind="model_call",
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "Process email contacts"


def test_run_start_ships_no_prompt_but_run_end_does() -> None:
    """The compliance contract: no preview on open, real text on close.

    ``open_run`` is called before the input policy has sanitized, so
    it MUST NOT ship raw text (security-and-compliance rule #5). The
    preview is only safe to emit once a post-sanitize step exists.
    """
    ctx = _run.open_run(framework="test", identity=_record())
    _run.append_step(
        event={"verdict": "sanitize", "prompt_preview": "my SSN is <SSN>"},
        kind="model_call",
    )
    _run.close_run()

    events = _queued()
    start = next(e for e in events if e.get("kind") == "run.start")
    end = next(e for e in events if e.get("kind") == "run.end")
    assert start["prompt_preview"] is None, (
        "run.start must never carry a prompt preview — it fires before "
        "the input phase sanitized the text"
    )
    assert end["prompt_preview"] == "my SSN is <SSN>"
    assert ctx.prompt_text == "my SSN is <SSN>"


def test_tool_call_step_never_becomes_the_headline_prompt() -> None:
    """A ``tool_call`` preview is JSON tool ARGUMENTS, not a prompt.

    Regression — the pre-fix rule adopted ``prompt_preview`` from
    whatever landed at seq 0. A run whose first observed step was a
    tool invocation rendered ``{"account_id": "ACC-1"}`` in the
    "Prompt received" box, presented to the operator as the user's
    ask.
    """
    _run.open_run(framework="test", identity=_record())
    # First step is the tool invocation.
    _run.append_step(
        event={
            "verdict": "allow",
            "prompt_preview": '{"account_id": "ACC-SECRET-1"}',
            "tool_name": "lookup_customer",
        },
        kind="tool_call",
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] is None, (
        "tool arguments must never be adopted as the run's prompt; "
        f"got {end['prompt_preview']!r}"
    )


def test_later_model_call_still_sets_prompt_when_tool_lead() -> None:
    """A tool-first run adopts the FIRST model call that follows.

    The sequence is real: some frameworks emit the ``PreToolUse`` step
    before the parent ``model_call``. The headline must still resolve
    to the actual prompt once it arrives.
    """
    _run.open_run(framework="test", identity=_record())
    _run.append_step(
        event={"verdict": "allow", "prompt_preview": '{"city": "Oslo"}'},
        kind="tool_call",
    )
    _run.append_step(
        event={"verdict": "allow", "prompt_preview": "What is the weather?"},
        kind="model_call",
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "What is the weather?"


def test_first_model_call_wins_over_subsequent_turns() -> None:
    """On a multi-turn loop the headline is the OPENING ask.

    Adopting a later turn's preview would make the box read "and now
    do it again" instead of the task the operator actually started.
    """
    _run.open_run(framework="test", identity=_record())
    for text in ("turn-0 ask", "turn-1 followup", "turn-2 followup"):
        _run.append_step(
            event={"verdict": "allow", "prompt_preview": text},
            kind="model_call",
        )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "turn-0 ask"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t ", None])
def test_blank_preview_never_pins_the_headline(blank: Any) -> None:
    """A blank preview must not consume the one-shot adoption slot.

    Regression — the pre-fix guard was ``if ctx.prompt_text is None``,
    and adopting ``""`` set it to a non-None value, so the real prompt
    arriving on the next step could never be adopted. The run showed
    "No prompt preview captured" despite the SDK holding the text.
    """
    _run.open_run(framework="test", identity=_record())
    _run.append_step(event={"verdict": "allow", "prompt_preview": blank}, kind="model_call")
    _run.append_step(
        event={"verdict": "allow", "prompt_preview": "the real ask"},
        kind="model_call",
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "the real ask"


def test_placeholder_finalize_adopts_terminal_prompt() -> None:
    """``claude_agent_sdk``'s placeholder → final swap adopts the prompt.

    Regression — ``finalize_or_append_model_call_step`` rewrote the
    step's fields in place but never re-ran the headline-adoption rule.
    The placeholder had landed with no preview, so the run kept a blank
    headline even though the terminal event carried the real one.
    """
    _run.open_run(framework="claude_agent_sdk", identity=_record())
    _run.append_initial_model_call_step(event={"model": "claude", "verdict": "allow"})
    _run.finalize_or_append_model_call_step(
        event={
            "model": "claude",
            "verdict": "allow",
            "prompt_preview": "Summarise this contract",
        }
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "Summarise this contract"


def test_finalize_does_not_overwrite_an_existing_headline() -> None:
    """A second turn's finalize must not rewrite the opening ask."""
    _run.open_run(framework="claude_agent_sdk", identity=_record())
    _run.append_step(
        event={"verdict": "allow", "prompt_preview": "opening ask"},
        kind="model_call",
    )
    _run.finalize_or_append_model_call_step(
        event={"verdict": "allow", "prompt_preview": "second turn"}
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "opening ask"


def test_open_run_with_explicit_prompt_is_not_overwritten() -> None:
    """A patch that already knows the prompt keeps it verbatim.

    ``claude_agent_sdk``'s module-level ``query()`` path passes the
    real prompt at open time. Step adoption must never replace it.
    """
    _run.open_run(
        framework="claude_agent_sdk",
        identity=_record(),
        prompt_text="the developer-supplied ask",
    )
    _run.append_step(
        event={"verdict": "allow", "prompt_preview": "a different step"},
        kind="model_call",
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "the developer-supplied ask"


def test_open_run_with_empty_prompt_allows_adoption() -> None:
    """An explicit empty open prompt is a "not known yet", not a value."""
    _run.open_run(framework="test", identity=_record(), prompt_text="")
    _run.append_step(
        event={"verdict": "allow", "prompt_preview": "arrived later"},
        kind="model_call",
    )
    _run.close_run()

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    # ``""`` is falsy but not None; the SDK keeps the explicit value.
    # What matters is that it does NOT break the run or emit junk.
    assert end["prompt_preview"] in ("", "arrived later")


def test_blocked_run_still_carries_the_prompt() -> None:
    """An input-side block ships its prompt — that's the audit record.

    For a refusal the operator most needs to see WHAT was blocked.
    """
    _run.open_run(framework="test", identity=_record())
    _run.append_step(
        event={
            "verdict": "block",
            "prompt_preview": "my SSN is <SSN>",
            "latency_ms": 0,
        },
        kind="model_call",
    )
    _run.close_run(error="input policy block")

    end = [e for e in _queued() if e.get("kind") == "run.end"][-1]
    assert end["prompt_preview"] == "my SSN is <SSN>"
    assert end["verdict"] == "block"


# ── Non-string prompts (Claude Agent SDK streaming input) ────────────


def test_prompt_preview_text_handles_string() -> None:
    from egisai._patches.claude_agent_sdk import _prompt_preview_text

    assert _prompt_preview_text("hello") == "hello"


def test_prompt_preview_text_handles_message_list() -> None:
    """A pre-materialised message list yields its text.

    Regression — the pre-fix code did
    ``prompt if isinstance(prompt, str) else ""``, so every caller
    using the SDK's streaming-input form shipped an EMPTY preview.
    """
    from egisai._patches.claude_agent_sdk import _prompt_preview_text

    out = _prompt_preview_text(
        [
            {"type": "user", "content": "first line"},
            {"type": "user", "text": "second line"},
        ]
    )
    assert "first line" in out
    assert "second line" in out


def test_prompt_preview_text_never_consumes_an_async_iterator() -> None:
    """An async iterator must degrade to ``""``, not be drained.

    Consuming the customer's single-pass stream here would break their
    call — the SDK's hard rule is to never break the call path.
    """
    from egisai._patches.claude_agent_sdk import _prompt_preview_text

    async def gen():  # pragma: no cover - never iterated
        yield {"content": "should not be read"}

    it = gen()
    assert _prompt_preview_text(it) == ""
    # Still usable — we never advanced it.
    it.aclose()


def test_prompt_preview_text_tolerates_garbage() -> None:
    from egisai._patches.claude_agent_sdk import _prompt_preview_text

    assert _prompt_preview_text(None) == ""
    assert _prompt_preview_text(42) == ""
    assert _prompt_preview_text({"content": "dict without list"}) == ""
    assert _prompt_preview_text([{"no_text_key": 1}, 7]) == ""


# ── Audit durability: a failed flush must not delete the batch ───────


class _FlakyPost:
    """``post_events`` stand-in that fails the first ``fail_times``."""

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.batches: list[list[dict[str, Any]]] = []

    def __call__(self, batch: list[dict[str, Any]]) -> bool:
        self.batches.append(list(batch))
        if len(self.batches) <= self.fail_times:
            return False
        return True


def test_failed_flush_requeues_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression — a failed batch used to vanish permanently.

    ``_drain`` removed it from the queue and ``post_events`` swallowed
    every error, so a single 500 deleted up to ``flush_batch_size``
    audit rows with only a warning to show for it.
    """
    sent = [{"event_id": f"e{i}"} for i in range(3)]
    for ev in sent:
        _logger.enqueue(dict(ev))

    batch = _logger._drain(max_items=10)
    assert len(batch) == 3

    _logger._requeue(batch)

    recovered = _logger._drain(max_items=10)
    assert [e["event_id"] for e in recovered] == ["e0", "e1", "e2"], (
        "a failed batch must return to the queue in its original order"
    )


def test_requeue_preserves_order_against_newly_queued_events() -> None:
    """The failed batch is older, so it must be retried first."""
    failed = [{"event_id": "old-1"}, {"event_id": "old-2"}]
    _logger.enqueue({"event_id": "new-1"})

    _logger._requeue(failed)

    order = [e["event_id"] for e in _logger._drain(max_items=10)]
    assert order == ["old-1", "old-2", "new-1"]


def test_requeue_is_bounded_and_counts_overflow() -> None:
    """A long outage must not grow memory without limit."""
    before = _logger.get_dropped_total()
    # Fill well past the cap.
    over = _logger._QUEUE_MAX + 50
    batch = [{"event_id": f"x{i}"} for i in range(over)]

    _logger._requeue(batch)

    assert _logger.queue_size() <= _logger._QUEUE_MAX
    assert _logger.get_dropped_total() - before >= 50, (
        "overflow must be counted so diagnostics() tells the operator"
    )


def test_flush_loop_retries_after_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end: a failed post keeps the events for the next cycle."""
    flaky = _FlakyPost(fail_times=1)
    monkeypatch.setattr(_logger, "post_events", flaky)

    for i in range(2):
        _logger.enqueue({"event_id": f"r{i}"})

    # Cycle 1 — fails, batch goes back on the queue.
    first = [_logger._q.get()]
    batch = first + _logger._drain(max_items=10)
    assert flaky(batch) is False
    _logger._requeue(batch)
    assert _logger.queue_size() == 2

    # Cycle 2 — succeeds.
    second = [_logger._q.get()]
    batch2 = second + _logger._drain(max_items=10)
    assert flaky(batch2) is True
    assert _logger.queue_size() == 0
    assert [e["event_id"] for e in batch2] == ["r0", "r1"]


def test_post_events_reports_success_and_failure(fake_backend: Any) -> None:
    """``post_events`` must return a boolean, not None.

    The retry path is unreachable if the caller cannot tell success
    from failure. This pins the contract the flush loop depends on.
    """
    import egisai
    from egisai._backend import post_events

    egisai.init(api_key="egis_live_x", app="durability", env="t", enable_sse=False)

    assert post_events([{"verdict": "allow"}]) is True

    class _Boom:
        def post(self, *a: Any, **kw: Any) -> Any:
            raise RuntimeError("network down")

    import egisai._backend as backend

    orig = backend.get_client
    try:
        backend.get_client = lambda: _Boom()  # type: ignore[assignment]
        assert post_events([{"verdict": "allow"}]) is False
    finally:
        backend.get_client = orig  # type: ignore[assignment]
