"""New-turn previews: each step of an agent loop shows what it ADDED.

An agent loop re-sends the whole conversation on every model call, so the
full-conversation preview (``prompt_preview``) always starts with the
original prompt. ``turn_preview`` records only what arrived after the
model's previous message; ``redaction_scope`` says whether a sanitize
masked new data or data re-sent from earlier calls.
"""

from __future__ import annotations

from typing import Any

import pytest

from egisai._turns import bounded_window, redaction_scope, split_turn

# ── split_turn: payload shapes ───────────────────────────────────────


def test_first_call_has_no_earlier_turn() -> None:
    assert split_turn({"messages": [{"role": "user", "content": "hi"}]}) is None
    assert (
        split_turn(
            {
                "messages": [
                    {"role": "system", "content": "be nice"},
                    {"role": "user", "content": "hi"},
                ]
            }
        )
        is None
    )


def test_plain_chat_new_turn_is_the_latest_user_message() -> None:
    split = split_turn(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "follow-up"},
            ]
        }
    )
    assert split is not None
    assert split.new == "follow-up"
    assert split.has_tool_results is False
    assert split.earlier == "first question\nfirst answer"


def test_openai_tool_loop_labels_tool_results_by_name() -> None:
    split = split_turn(
        {
            "messages": [
                {"role": "user", "content": "weather in Paris and Rome?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "get_weather"}},
                        {"id": "c2", "type": "function", "function": {"name": "get_weather"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "Paris: 18C"},
                {"role": "tool", "tool_call_id": "c2", "content": "Rome: 24C"},
            ]
        }
    )
    assert split is not None
    assert split.has_tool_results is True
    assert split.new == (
        "[Tool result · get_weather]\nParis: 18C\n\n[Tool result · get_weather]\nRome: 24C"
    )
    assert "weather in Paris" in split.earlier
    assert "Paris: 18C" not in split.earlier


def test_second_iteration_only_shows_the_latest_tool_result() -> None:
    split = split_turn(
        {
            "messages": [
                {"role": "user", "content": "do the thing"},
                {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "step1"}}]},
                {"role": "tool", "tool_call_id": "a", "content": "result one"},
                {"role": "assistant", "tool_calls": [{"id": "b", "function": {"name": "step2"}}]},
                {"role": "tool", "tool_call_id": "b", "content": "result two"},
            ]
        }
    )
    assert split is not None
    assert split.new == "[Tool result · step2]\nresult two"
    assert "result one" in split.earlier


def test_tool_name_falls_back_to_message_name_then_generic() -> None:
    split = split_turn(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "calling"},
                {"role": "tool", "name": "lookup", "content": "a"},
                {"role": "tool", "tool_call_id": "unknown", "content": "b"},
            ]
        }
    )
    assert split is not None
    assert split.new == "[Tool result · lookup]\na\n\n[Tool result]\nb"


def test_anthropic_tool_result_string_content() -> None:
    split = split_turn(
        {
            "messages": [
                {"role": "user", "content": "find the customer"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Looking it up."},
                        {"type": "tool_use", "id": "tu1", "name": "crm_lookup", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu1", "content": "Jane, SSN 123-45-6789"}
                    ],
                },
            ]
        }
    )
    assert split is not None
    assert split.has_tool_results is True
    assert split.new == "[Tool result · crm_lookup]\nJane, SSN 123-45-6789"


def test_anthropic_block_list_tool_result_is_not_shown() -> None:
    """Block-list tool results are not inspected by the policy engine, so
    they must not appear in a preview (it would misstate enforcement)."""
    split = split_turn(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t",
                            "content": [{"type": "text", "text": "hidden"}],
                        }
                    ],
                },
            ]
        }
    )
    assert split is None


def test_anthropic_mixed_tool_result_and_user_text() -> None:
    split = split_turn(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x"}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t", "content": "data"},
                        {"type": "text", "text": "now summarise"},
                    ],
                },
            ]
        }
    )
    assert split is not None
    assert split.new == "[Tool result · x]\ndata\n\n[User]\nnow summarise"


def test_openai_responses_input_items() -> None:
    split = split_turn(
        {
            "input": [
                {"role": "user", "content": "plan a trip"},
                {"type": "reasoning", "summary": []},
                {"type": "function_call", "call_id": "fc1", "name": "search", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "fc1", "output": "not inspected"},
                {"role": "user", "content": [{"type": "input_text", "text": "cheaper please"}]},
            ]
        }
    )
    assert split is not None
    assert split.new == "cheaper please"


def test_gemini_contents() -> None:
    split = split_turn(
        {
            "contents": [
                {"role": "user", "parts": [{"text": "hello"}]},
                {"role": "model", "parts": [{"text": "hi"}]},
                {"role": "user", "parts": [{"text": "tell me more"}]},
            ]
        }
    )
    assert split is not None
    assert split.new == "tell me more"
    assert split.earlier == "hello\nhi"


def test_bare_message_list_is_accepted() -> None:
    split = split_turn(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
    )
    assert split is not None and split.new == "c"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "just a string",
        {},
        {"messages": "nope"},
        {"messages": []},
        {"messages": [1, 2, None]},
        {"messages": [{"role": "assistant", "content": "only the model spoke"}]},
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
        {"messages": [{"role": "user"}, {"role": "assistant"}, {"role": "user", "content": ""}]},
        {"messages": [{"role": "assistant"}, {"role": "system", "content": "x"}]},
    ],
)
def test_unrecognised_or_empty_shapes_return_none(payload: Any) -> None:
    assert split_turn(payload) is None


def test_pathologically_long_lists_are_skipped() -> None:
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}] * 6000
    msgs.append({"role": "user", "content": "z"})
    assert split_turn({"messages": msgs}) is None


def test_long_tool_names_are_capped_and_flattened() -> None:
    split = split_turn(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "c"},
                {"role": "tool", "name": "n\n" + "a" * 200, "content": "r"},
            ]
        }
    )
    assert split is not None
    label = split.new.split("\n", 1)[0]
    assert "\n" not in label and len(label) < 100


# ── redaction_scope / bounded_window ─────────────────────────────────


def _split(earlier: str, new: str):
    from egisai._turns import TurnSplit

    return TurnSplit(earlier=earlier, new=new, has_tool_results=True)


def test_redaction_scope() -> None:
    assert redaction_scope(_split("a", "b"), _split("a", "B")) == "new"
    assert redaction_scope(_split("a", "b"), _split("A", "b")) == "earlier"
    assert redaction_scope(_split("a", "b"), _split("A", "B")) == "both"
    assert redaction_scope(_split("a", "b"), _split("a", "b")) is None
    assert redaction_scope(None, _split("a", "b")) is None
    assert redaction_scope(_split("a", "b"), None) is None


def test_bounded_window_backs_off_to_whitespace() -> None:
    assert bounded_window("short", 10) == "short"
    text = "word " * 100
    out = bounded_window(text, 52)
    assert len(out) <= 52 and not out.endswith("wor")
    assert bounded_window("x" * 100, 10) == "x" * 10


# ── end to end through the SDK gate ──────────────────────────────────


def _drain_events() -> list[dict]:
    from egisai import _logger

    out: list[dict] = []
    while not _logger._q.empty():
        out.append(_logger._q.get_nowait())
    return out


def _rule(action: str) -> dict:
    return {
        "id": 1,
        "name": f"{action}-ssn",
        "type": "pii_scan",
        "tenant": None,
        "config": {"action": action, "kinds": ["ssn"], "threshold": 0.5},
    }


def _init(fake_backend, rule: dict, **kw: Any) -> None:
    import egisai

    fake_backend.set_rules([rule], etag=f'"{rule["name"]}"')
    egisai.init(
        api_key="egis_live_x",
        app="a",
        env="t",
        base_url="http://fake",
        enable_sse=False,
        **kw,
    )


def _forward():
    class _R:
        usage = type("U", (), {"prompt_tokens": 5, "completion_tokens": 2})()

    return _R()


def _run_gate(payload: dict) -> dict:
    from egisai._evaluator import extract_prompt_text
    from egisai._patches._common import gate_call

    gate_call(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4",
        prompt_text=extract_prompt_text(payload["messages"]),
        stream=False,
        payload=payload,
        forward=_forward,
    )
    events = [e for e in _drain_events() if e.get("prompt_preview") is not None]
    assert events, "the gate recorded no model_call event"
    return events[-1]


def _tool_loop(first_prompt: str, tool_result: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": first_prompt},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "function": {"name": "crm_lookup"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": tool_result},
        ],
        "tools": None,
    }


def test_first_call_has_no_turn_preview(fake_backend) -> None:
    _init(fake_backend, _rule("sanitize"))
    ev = _run_gate({"messages": [{"role": "user", "content": "hello"}], "tools": None})
    assert "turn_preview" not in ev
    assert "turn_preview_before" not in ev
    assert "redaction_scope" not in ev


def test_middle_step_records_what_is_new_and_keeps_full_preview(fake_backend) -> None:
    _init(fake_backend, _rule("sanitize"))
    ev = _run_gate(_tool_loop("Look up customer 42.", "Customer 42 is Acme Corp."))
    assert ev["verdict"] == "allow"
    # The full conversation preview is unchanged (routing etc. read it).
    assert ev["prompt_preview"].startswith("Look up customer 42.")
    assert ev["turn_preview"] == "[Tool result · crm_lookup]\nCustomer 42 is Acme Corp."


def test_pii_in_a_tool_result_is_masked_and_scoped_new(fake_backend) -> None:
    _init(fake_backend, _rule("sanitize"))
    ev = _run_gate(_tool_loop("Look up customer 42.", "SSN on file: 123-45-6789"))
    assert ev["verdict"] == "sanitize"
    assert ev["redaction_scope"] == "new"
    # After: masked; before: typed label. Never the raw value.
    assert "123-45-6789" not in ev["turn_preview"]
    assert "###-##-####" in ev["turn_preview"]
    assert "<SSN>" in ev["turn_preview_before"]
    assert "123-45-6789" not in ev["turn_preview_before"]
    assert "crm_lookup" in ev["turn_preview"]


def test_pii_only_in_resent_history_is_scoped_earlier(fake_backend) -> None:
    """The original prompt's SSN is re-sent on every call; masking it again
    is not new data in this step."""
    _init(fake_backend, _rule("sanitize"))
    ev = _run_gate(_tool_loop("My SSN is 123-45-6789, open a ticket.", "Ticket #5512 opened."))
    assert ev["verdict"] == "sanitize"
    assert ev["redaction_scope"] == "earlier"
    assert ev["turn_preview"] == "[Tool result · crm_lookup]\nTicket #5512 opened."
    assert "turn_preview_before" not in ev


def test_block_never_leaks_raw_text_in_turn_preview(fake_backend) -> None:
    from egisai._patches._common import gate_call

    _init(fake_backend, _rule("block"), on_block="stub")
    payload = _tool_loop("Look up customer 42.", "SSN 123-45-6789")

    def _stub(decision, trace_id, model):
        return {"blocked": True}

    def _never():
        raise AssertionError("forward must not run on a block")

    from egisai._evaluator import extract_prompt_text

    gate_call(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4",
        prompt_text=extract_prompt_text(payload["messages"]),
        stream=False,
        payload=payload,
        stub_factory=_stub,
        forward=_never,
    )
    ev = [e for e in _drain_events() if e.get("prompt_preview") is not None][-1]
    assert ev["verdict"] == "block"
    assert "123-45-6789" not in ev["turn_preview"]
    assert "<SSN>" in ev["turn_preview"]


def test_turn_preview_is_dropped_when_the_pii_engine_fails(monkeypatch) -> None:
    """A degraded PII engine must drop the preview, never ship raw text."""
    from egisai._patches import _common
    from egisai.policy import pii

    def _failing(text: str) -> str:
        pii.note_remote_failure()
        return text  # what a fail-closed engine hands back: the raw text

    monkeypatch.setattr(_common, "label_redact", _failing)
    assert _common._safe_turn_preview("SSN 123-45-6789") is None
    # The caller's own failure flag is untouched.
    pii.reset_remote_failure()
    _common._safe_turn_preview("anything")
    assert pii.remote_failed() is False


def test_turn_preview_redaction_errors_are_swallowed(monkeypatch) -> None:
    from egisai._patches import _common

    def _boom(text: str) -> str:
        raise RuntimeError("engine down")

    monkeypatch.setattr(_common, "label_redact", _boom)
    assert _common._safe_turn_preview("text") is None


def test_turn_preview_input_is_bounded(monkeypatch) -> None:
    from egisai._patches import _common

    seen: list[int] = []

    def _record(text: str) -> str:
        seen.append(len(text))
        return text

    monkeypatch.setattr(_common, "label_redact", _record)
    out = _common._safe_turn_preview("word " * 10_000)
    assert seen and seen[0] <= _common._TURN_REDACT_WINDOW
    assert out is not None and len(out) <= _common._MAX_PREVIEW_LEN
