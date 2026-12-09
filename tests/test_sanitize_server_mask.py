"""Remote sanitize masks + forwards for every framework adapter.

Regression for the bug where a ``sanitize`` verdict that needed
model-backed (NER) masking was turned into a BLOCK in the default
remote posture — the call never reached the model even though the
control plane had already returned the masked prompt.

The fix: the patch layer replays the control plane's masking
(``decision.sanitized_text``) onto the outbound payload, so a sanitize
policy always masks and forwards when masking is possible — for every
supported payload shape — and only blocks when a masked span genuinely
cannot be removed from the payload.

The default remote posture ships **without a local NER model**, so the
server-replay path is the only thing that can mask a name there. These
tests pin that path by stubbing the SDK's local sanitizer to a no-op,
which also makes them deterministic regardless of whether Presidio
happens to be installed in the test environment.
"""

from __future__ import annotations

import pytest

import egisai._patches._common as _common
from egisai._evaluator import extract_payload_text
from egisai._patches._common import (
    _apply_sanitization,
    _sanitize_unenforceable_block,
)
from egisai.policy.engine import PolicyDecision

_NAME = "Alice Johnson"
_SSN = "123-45-6789"


@pytest.fixture(autouse=True)
def _no_local_ner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the default remote posture: no local sanitizer at all.

    Forces every masking to come from the control plane's ``sanitized_text``
    replay, exactly as it does in a process that never downloaded the NER
    model.
    """
    monkeypatch.setattr(_common, "pii_sanitize", lambda text, **_kw: (text, []))


def _server_decision(before: str) -> PolicyDecision:
    """A control-plane sanitize decision that masked both spans."""
    masked = before.replace(_NAME, "[PERSON]").replace(_SSN, "[SSN]")
    return PolicyDecision(
        verdict="sanitize",
        reason_code="pii_sanitized",
        message="masked",
        matched_policy="Sanitize PII in prompts",
        sanitize_types=["person_name", "ssn"],
        sanitized_text=masked,
    )


def _assert_masked_and_forwarded(payload: dict) -> None:
    before = extract_payload_text(payload)
    assert _NAME in before and _SSN in before
    ev: dict = {"_prompt_text_original": before}

    ok = _apply_sanitization(
        decision=_server_decision(before), payload=payload, ev=ev
    )

    assert ok is True  # masking applied → forward, never block
    after = extract_payload_text(payload)
    assert _NAME not in after  # model-backed span masked via server text
    assert _SSN not in after
    assert "[PERSON]" in after
    # Audit records the model-backed type even without a local model.
    types = {s["type"] for s in ev["sanitizations"]}
    assert "person_name" in types


def test_openai_chat_messages_shape() -> None:
    # Also the "legacy" framework: a raw single OpenAI call uses this
    # exact payload shape.
    payload = {
        "messages": [
            {"role": "system", "content": "You are a helpdesk bot."},
            {"role": "user", "content": f"Contact {_NAME} about SSN {_SSN}."},
        ]
    }
    _assert_masked_and_forwarded(payload)


def test_openai_responses_input_list_shape() -> None:
    payload = {
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Contact {_NAME} about SSN {_SSN}.",
                    }
                ],
            }
        ]
    }
    _assert_masked_and_forwarded(payload)


def test_anthropic_content_block_shape() -> None:
    payload = {
        "system": "You are a helpdesk bot.",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Contact {_NAME} about SSN {_SSN}.",
                    }
                ],
            }
        ],
    }
    _assert_masked_and_forwarded(payload)


def test_gemini_contents_string_shape() -> None:
    payload = {"contents": f"Contact {_NAME} about SSN {_SSN}."}
    _assert_masked_and_forwarded(payload)


def test_gemini_contents_parts_shape() -> None:
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"Contact {_NAME} about SSN {_SSN}."}],
            }
        ]
    }
    _assert_masked_and_forwarded(payload)


def test_claude_agent_sdk_input_string_shape() -> None:
    # claude_agent_sdk forwards ``payload["input"]`` (a string) to the
    # subprocess over stdio.
    payload = {"input": f"Contact {_NAME} about SSN {_SSN}."}
    _assert_masked_and_forwarded(payload)
    assert _NAME not in payload["input"]


@pytest.mark.parametrize(
    "before, masked",
    [
        # The reported shape — "am" must survive the replay.
        (
            "Hi, I am John Smith, my SSN is 123-45-6789",
            "Hi, I am [name-redacted], my SSN is ###-##-####",
        ),
        # Two names, each a standalone short word.
        (
            "Call Sam and Pam about the plan",
            "Call [name-redacted] and [name-redacted] about the plan",
        ),
        # The raw name is a substring of other words (banana) — a word
        # boundary replay must NOT touch them.
        ("ann anna banana", "[name-redacted] anna banana"),
        # Name at the very start and end.
        ("John Smith emailed Jane Doe", "[name-redacted] emailed [name-redacted]"),
        # Deterministic + model-backed in one sentence.
        (
            "Contact Maria Lopez at maria@acme.co now",
            "Contact [name-redacted] at [email-redacted] now",
        ),
    ],
)
def test_replay_masks_only_the_entities_never_a_neighbour(
    before: str, masked: str
) -> None:
    """The SDK-side replay reproduces the server's masking exactly,
    without dropping or shifting any neighbouring word."""
    payload = {"messages": [{"role": "user", "content": before}]}
    ev: dict = {"_prompt_text_original": before}
    decision = PolicyDecision(
        verdict="sanitize",
        reason_code="pii_sanitized",
        message="masked",
        matched_policy="Sanitize PII in prompts",
        sanitize_types=["person_name", "ssn", "email"],
        sanitized_text=masked,
    )

    ok = _apply_sanitization(decision=decision, payload=payload, ev=ev)

    assert ok is True
    assert payload["messages"][0]["content"] == masked


def test_unenforceable_span_fails_closed() -> None:
    # A model-backed span that straddles two text nodes cannot be removed
    # by substring replacement — the outbound payload would still leak it,
    # so _apply_sanitization returns False and the caller blocks.
    payload = {
        "messages": [
            {"role": "user", "content": "Contact Alice"},
            {"role": "user", "content": "Johnson now"},
        ]
    }
    before = extract_payload_text(payload)
    masked = before.replace("Alice\nJohnson", "[PERSON]")
    decision = PolicyDecision(
        verdict="sanitize",
        reason_code="pii_sanitized",
        message="masked",
        matched_policy="Sanitize PII in prompts",
        sanitize_types=["person_name"],
        sanitized_text=masked,
    )
    ev: dict = {"_prompt_text_original": before}

    ok = _apply_sanitization(decision=decision, payload=payload, ev=ev)

    assert ok is False
    block = _sanitize_unenforceable_block(decision)
    assert block.verdict == "block"
    assert block.reason_code == "pii_sanitize_unenforceable"
    assert "could not be applied" in (block.message or "")
