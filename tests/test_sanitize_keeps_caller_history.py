"""A sanitize masks what is SENT, never the caller's own message objects.

The gate used to mask PII by rewriting the caller's message dicts in place.
In an agent loop those dicts are the agent's conversation history, so after
one sanitized call the history held ``[name-redacted]``-style placeholders
for good: every later call re-sent already-masked text, the policy found
nothing to mask and the run showed all green, while the agent and its tools
worked on placeholders. These tests pin the fix for every provider patch:
the provider receives the masked copy and the caller's objects are intact.
"""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest

from egisai._patches._common import (
    _COPY_MAX_DEPTH,
    _apply_sanitization,
    _copy_containers,
    _detach_maskable,
)
from egisai.policy import PolicyDecision

SSN = "123-45-6789"
MASKED_SSN = "###-##-####"


# ── helpers ──────────────────────────────────────────────────────────


def _drain_events() -> list[dict]:
    from egisai import _logger

    out: list[dict] = []
    while not _logger._q.empty():
        out.append(_logger._q.get_nowait())
    return out


def _model_events() -> list[dict]:
    return [e for e in _drain_events() if e.get("prompt_preview") is not None]


def _init_sanitize(fake_backend) -> None:
    import egisai

    fake_backend.set_rules(
        [
            {
                "id": 1,
                "name": "sanitize-ssn",
                "type": "pii_scan",
                "tenant": None,
                "config": {"action": "sanitize", "kinds": ["ssn"], "threshold": 0.5},
            }
        ],
        etag='"sanitize-ssn"',
    )
    egisai.init(
        api_key="egis_live_x",
        app="a",
        env="t",
        base_url="http://fake",
        enable_sse=False,
    )


class _Recorder:
    """Stands in for the provider SDK method; records what it was sent."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _record(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        # Snapshot NOW: a later in-place write must not rewrite history.
        self.calls.append((copy.deepcopy(args), copy.deepcopy(kwargs)))
        return {"ok": True}

    def sync(self, *args: Any, **kwargs: Any) -> Any:
        return self._record(args, kwargs)

    async def async_(self, *args: Any, **kwargs: Any) -> Any:
        return self._record(args, kwargs)


def _chat_history() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a KYC assistant."},
        {"role": "user", "content": f"Screen the customer, SSN {SSN}."},
    ]


# ── _copy_containers ─────────────────────────────────────────────────


def test_copy_containers_copies_dicts_and_lists_and_shares_leaves() -> None:
    text = "x" * 1000
    obj = object()
    src = [{"content": text, "parts": [{"text": text}], "obj": obj}]
    out = _copy_containers(src)
    assert out == src
    assert out is not src
    assert out[0] is not src[0]
    assert out[0]["parts"] is not src[0]["parts"]
    assert out[0]["parts"][0] is not src[0]["parts"][0]
    # Leaves are shared, not duplicated.
    assert out[0]["content"] is text
    assert out[0]["obj"] is obj


def test_copy_containers_stops_at_the_depth_cap() -> None:
    deep: Any = "leaf"
    for _ in range(_COPY_MAX_DEPTH + 5):
        deep = [deep]
    out = _copy_containers(deep)
    node_in, node_out = deep, out
    for _ in range(_COPY_MAX_DEPTH):
        assert node_out is not node_in
        node_in, node_out = node_in[0], node_out[0]
    # Past the cap the rest of the structure is shared (never recursed).
    assert node_out is node_in


# ── _detach_maskable rules ───────────────────────────────────────────


def test_detach_rebinds_call_kwargs_to_the_copy() -> None:
    messages = _chat_history()
    kwargs = {"messages": messages, "model": "m"}
    payload = {"messages": messages, "tools": None}
    _detach_maskable(payload, kwargs, forward_reads_payload=False)
    assert payload["messages"] is not messages
    assert kwargs["messages"] is payload["messages"]
    assert payload["messages"] == messages


def test_detach_with_forward_reading_payload_needs_no_kwargs() -> None:
    contents = [{"role": "user", "parts": [{"text": "hi"}]}]
    payload = {"contents": contents}
    _detach_maskable(payload, None, forward_reads_payload=True)
    assert payload["contents"] is not contents
    assert payload["contents"] == contents


def test_detach_is_skipped_when_the_copy_would_not_be_sent() -> None:
    """No kwargs link and a forward that ignores ``payload``: masking must
    stay in place (the legacy path) or the provider would get raw PII."""
    messages = _chat_history()
    payload = {"messages": messages}
    _detach_maskable(payload, None, forward_reads_payload=False)
    assert payload["messages"] is messages
    # A kwargs dict holding a DIFFERENT object is not a link either.
    _detach_maskable(payload, {"messages": list(messages)}, forward_reads_payload=False)
    assert payload["messages"] is messages


@pytest.mark.parametrize("payload", [None, "text", ["a"], {"input": "plain string"}])
def test_detach_ignores_strings_and_unknown_shapes(payload: Any) -> None:
    before = copy.deepcopy(payload)
    _detach_maskable(payload, {}, forward_reads_payload=True)
    assert payload == before


# ── _apply_sanitization: the caller's objects stay intact ────────────


def _sanitize_decision(**kw: Any) -> PolicyDecision:
    d = PolicyDecision.sanitize(
        types=["ssn"],
        reason_code="pii",
        message="masked",
        matched_policy="sanitize-ssn",
    )
    for k, v in kw.items():
        object.__setattr__(d, k, v)
    return d


def test_sanitization_masks_the_copy_and_leaves_the_caller_alone() -> None:
    messages = _chat_history()
    snapshot = copy.deepcopy(messages)
    kwargs = {"messages": messages}
    payload = {"messages": messages, "tools": None}
    ev: dict[str, Any] = {}
    assert _apply_sanitization(
        decision=_sanitize_decision(), payload=payload, ev=ev, call_kwargs=kwargs
    )
    assert messages == snapshot
    assert MASKED_SSN in kwargs["messages"][1]["content"]
    assert SSN not in kwargs["messages"][1]["content"]
    # The system message is never touched.
    assert kwargs["messages"][0] == snapshot[0]
    assert ev["sanitizations"][0]["type"] == "ssn"
    assert SSN not in ev["prompt_preview"]


def test_server_mask_replay_also_runs_on_the_copy() -> None:
    """Model-backed types (names, passports) are masked by replaying the
    control plane's text. That replay must not reach the caller either."""
    raw = "Screen John Smith, passport X1234567."
    masked = "Screen [name-redacted], passport [passport-redacted]."
    messages = [{"role": "user", "content": raw}]
    kwargs = {"messages": messages}
    payload = {"messages": messages}
    decision = _sanitize_decision(
        sanitize_types=["person_name", "passport"], sanitized_text=masked
    )
    assert _apply_sanitization(
        decision=decision, payload=payload, ev={}, call_kwargs=kwargs
    )
    assert messages[0]["content"] == raw
    sent = kwargs["messages"][0]["content"]
    assert "John" not in sent and "X1234567" not in sent
    assert "[name-redacted]" in sent


def test_legacy_callers_without_a_link_still_mask_in_place() -> None:
    """Direct ``gate_call`` users that don't opt in keep today's behaviour:
    the payload is masked in place, so nothing is ever sent unmasked."""
    messages = _chat_history()
    payload = {"messages": messages}
    assert _apply_sanitization(decision=_sanitize_decision(), payload=payload, ev={})
    assert MASKED_SSN in messages[1]["content"]


# ── every provider patch: provider gets masked, caller keeps raw ─────


def _assert_masked(text: str) -> None:
    assert SSN not in text
    assert MASKED_SSN in text


def test_openai_chat_sync(fake_backend) -> None:
    from egisai._patches.openai import _wrap_create_chat

    _init_sanitize(fake_backend)
    rec = _Recorder()
    messages = _chat_history()
    snapshot = copy.deepcopy(messages)
    _wrap_create_chat(rec.sync, is_async=False)(object(), model="gpt-4o", messages=messages)
    assert messages == snapshot
    _assert_masked(rec.calls[0][1]["messages"][1]["content"])


def test_openai_chat_async(fake_backend) -> None:
    from egisai._patches.openai import _wrap_create_chat

    _init_sanitize(fake_backend)
    rec = _Recorder()
    messages = _chat_history()
    snapshot = copy.deepcopy(messages)
    asyncio.run(
        _wrap_create_chat(rec.async_, is_async=True)(
            object(), model="gpt-4o", messages=messages
        )
    )
    assert messages == snapshot
    _assert_masked(rec.calls[0][1]["messages"][1]["content"])


@pytest.mark.parametrize("is_async", [False, True])
def test_openai_responses_list_input(fake_backend, is_async: bool) -> None:
    from egisai._patches.openai import _wrap_create_responses

    _init_sanitize(fake_backend)
    rec = _Recorder()
    items = [{"role": "user", "content": [{"type": "input_text", "text": f"SSN {SSN}"}]}]
    snapshot = copy.deepcopy(items)
    wrapped = _wrap_create_responses(rec.async_ if is_async else rec.sync, is_async)
    call = wrapped(object(), model="gpt-4o", input=items)
    if is_async:
        asyncio.run(call)
    assert items == snapshot
    _assert_masked(rec.calls[0][1]["input"][0]["content"][0]["text"])


def test_openai_responses_string_input_is_still_masked(fake_backend) -> None:
    from egisai._patches.openai import _wrap_create_responses

    _init_sanitize(fake_backend)
    rec = _Recorder()
    _wrap_create_responses(rec.sync, is_async=False)(
        object(), model="gpt-4o", input=f"SSN {SSN}"
    )
    _assert_masked(rec.calls[0][1]["input"])


@pytest.mark.parametrize("is_async", [False, True])
def test_anthropic_messages(fake_backend, is_async: bool) -> None:
    from egisai._patches.anthropic import _wrap_messages_create

    _init_sanitize(fake_backend)
    rec = _Recorder()
    messages = [
        {"role": "user", "content": [{"type": "text", "text": f"SSN {SSN}"}]},
    ]
    snapshot = copy.deepcopy(messages)
    wrapped = _wrap_messages_create(rec.async_ if is_async else rec.sync, is_async)
    call = wrapped(
        object(), model="claude-x", system="be careful", messages=messages, max_tokens=10
    )
    if is_async:
        asyncio.run(call)
    assert messages == snapshot
    sent = rec.calls[0][1]
    _assert_masked(sent["messages"][0]["content"][0]["text"])
    assert sent["system"] == "be careful"


@pytest.mark.parametrize("is_async", [False, True])
def test_google_genai_list_contents(fake_backend, is_async: bool) -> None:
    from egisai._patches.genai import _wrap_async, _wrap_sync

    _init_sanitize(fake_backend)
    rec = _Recorder()
    contents = [{"role": "user", "parts": [{"text": f"SSN {SSN}"}]}]
    snapshot = copy.deepcopy(contents)
    wrapped = (
        _wrap_async(rec.async_, stream=False)
        if is_async
        else _wrap_sync(rec.sync, stream=False)
    )
    call = wrapped(object(), model="gemini-x", contents=contents)
    if is_async:
        asyncio.run(call)
    assert contents == snapshot
    _assert_masked(rec.calls[0][1]["contents"][0]["parts"][0]["text"])


def test_google_genai_string_contents_is_still_masked(fake_backend) -> None:
    from egisai._patches.genai import _wrap_sync

    _init_sanitize(fake_backend)
    rec = _Recorder()
    _wrap_sync(rec.sync, stream=False)(object(), model="gemini-x", contents=f"SSN {SSN}")
    _assert_masked(rec.calls[0][1]["contents"])


@pytest.mark.parametrize("is_async", [False, True])
def test_google_generativeai_positional_contents(fake_backend, is_async: bool) -> None:
    from egisai._patches.google import _wrap_generate

    _init_sanitize(fake_backend)
    rec = _Recorder()
    contents = [{"role": "user", "parts": [{"text": f"SSN {SSN}"}]}]
    snapshot = copy.deepcopy(contents)
    wrapped = _wrap_generate(rec.async_ if is_async else rec.sync, is_async)
    call = wrapped(object(), contents)
    if is_async:
        asyncio.run(call)
    assert contents == snapshot
    # positional: (self, contents)
    _assert_masked(rec.calls[0][0][1][0]["parts"][0]["text"])


def test_bedrock_converse(fake_backend) -> None:
    from egisai._patches.bedrock_runtime import _wrap_converse

    _init_sanitize(fake_backend)
    rec = _Recorder()
    messages = [{"role": "user", "content": [{"text": f"SSN {SSN}"}]}]
    snapshot = copy.deepcopy(messages)
    _wrap_converse(rec.sync)(modelId="anthropic.claude-x", messages=messages)
    assert messages == snapshot
    _assert_masked(rec.calls[0][1]["messages"][0]["content"][0]["text"])


# ── the reported bug: a multi-step loop stays governed ───────────────


def test_agent_loop_history_keeps_raw_text_and_every_step_is_sanitized(
    fake_backend,
) -> None:
    """Step 1 masks the SSN. Step 2 re-sends the same (raw) history plus a
    tool result: it must be sanitized again — not pass as clean because the
    history was already masked — and scoped ``earlier`` (repeat data)."""
    from egisai._patches.openai import _wrap_create_chat

    _init_sanitize(fake_backend)
    rec = _Recorder()
    create = _wrap_create_chat(rec.sync, is_async=False)
    history = _chat_history()

    create(object(), model="gpt-4o", messages=history)
    events = _model_events()
    history.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "screen"}}],
        }
    )
    history.append({"role": "tool", "tool_call_id": "c1", "content": "no match"})
    create(object(), model="gpt-4o", messages=history)
    events += _model_events()

    assert SSN in history[1]["content"]  # the agent's own history is intact
    for _args, sent in rec.calls:
        _assert_masked(sent["messages"][1]["content"])

    assert [e["verdict"] for e in events] == ["sanitize", "sanitize"]
    assert events[1]["redaction_scope"] == "earlier"
    for e in events:
        assert SSN not in str(e.get("prompt_preview"))
        assert SSN not in str(e.get("payload_preview"))
