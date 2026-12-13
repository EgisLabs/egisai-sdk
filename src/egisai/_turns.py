"""Find the part of a model request that is new on this call.

An agent loop re-sends the whole conversation on every model call::

    call 1: [user]
    call 2: [user, assistant(tool call), tool result]
    call 3: [user, assistant(tool call), tool result, assistant(tool call), tool result]

Policies must keep evaluating the whole conversation, but an audit
preview of the whole conversation always *starts* with the original
prompt, so every step of a run looked like the first one. This module
splits a request into the **earlier** conversation and the **new turn**
— everything after the model's most recent message — so the audit trail
can show what actually arrived on each call.

Coverage contract: only text the policy engine itself reads is ever
returned (the same fields as :func:`egisai._evaluator.extract_payload_text`
and :func:`egisai._evaluator.mutate_prompt_text`). A preview must never
show text the policies did not inspect, or it would misstate what was
enforced. Payload shapes we don't recognise return ``None`` and callers
keep their previous behaviour.

Pure, allocation-light, and never raises on malformed input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Roles whose messages are instructions, not conversation. Skipped
#: entirely, like the policy engine skips them.
_SYSTEM_ROLES = frozenset({"system", "developer"})
#: Roles the *model* speaks with. The new turn starts after the last one.
_MODEL_ROLES = frozenset({"assistant", "model"})
#: Longest tool name rendered in a label.
_MAX_TOOL_NAME = 64
#: Longest message list we walk. Real conversations are far below this;
#: the cap only bounds work on a pathological payload.
_MAX_ITEMS = 10_000


@dataclass(frozen=True)
class TurnSplit:
    """A request split at the model's most recent message."""

    #: Inspected text of every non-system message before the new turn
    #: (flattened the way the policy engine flattens it). Only used to
    #: tell whether a sanitize pass changed the earlier conversation.
    earlier: str
    #: Inspected text of the new turn, labelled when it carries tool
    #: results (``[Tool result · lookup_customer]``).
    new: str
    #: ``True`` when the new turn carries at least one tool result.
    has_tool_results: bool


def _items(payload: Any) -> list[Any] | None:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return None
    for key in ("messages", "input", "contents"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return None


def _is_system(item: Any) -> bool:
    return isinstance(item, dict) and item.get("role") in _SYSTEM_ROLES


def _is_model_side(item: Any) -> bool:
    """A message the model produced (text, tool call, or reasoning)."""
    if not isinstance(item, dict):
        return False
    if item.get("role") in _MODEL_ROLES:
        return True
    # OpenAI Responses API: model output items have no role, only a
    # type — ``function_call``, ``reasoning``, ``web_search_call``, …
    kind = item.get("type")
    return isinstance(kind, str) and (kind == "reasoning" or kind.endswith("_call"))


def _part_text(part: Any) -> str | None:
    """Text of one content part, read exactly like the policy engine."""
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        text = part.get("text") or part.get("content")
        if isinstance(text, str):
            return text
    return None


def _tool_names(items: list[Any]) -> dict[str, str]:
    """Tool-call id → tool name, from the model's earlier messages."""
    names: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict) or not _is_model_side(item):
            continue
        # OpenAI chat: assistant.tool_calls[].{id, function.name}
        calls = item.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function")
                name = fn.get("name") if isinstance(fn, dict) else None
                if isinstance(call.get("id"), str) and isinstance(name, str):
                    names[call["id"]] = name
        # Anthropic: assistant.content[].{type: tool_use, id, name}
        content = item.get("content")
        if isinstance(content, list):
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "tool_use"
                    and isinstance(part.get("id"), str)
                    and isinstance(part.get("name"), str)
                ):
                    names[part["id"]] = part["name"]
        # OpenAI Responses: {type: function_call, call_id, name}
        if isinstance(item.get("call_id"), str) and isinstance(item.get("name"), str):
            names[item["call_id"]] = item["name"]
    return names


def _flatten(item: Any) -> list[str]:
    """Inspected text chunks of one item (no labels)."""
    if isinstance(item, str):
        return [item]
    if not isinstance(item, dict):
        return []
    chunks: list[str] = []
    content = item.get("content")
    if isinstance(content, str):
        chunks.append(content)
    elif isinstance(content, list):
        chunks.extend(t for t in (_part_text(p) for p in content) if t)
    parts = item.get("parts")
    if isinstance(parts, str):
        chunks.append(parts)
    elif isinstance(parts, list):
        # Gemini: only ``parts[].text`` is inspected.
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
    return [c for c in chunks if c]


def _label(name: str | None) -> str:
    clean = " ".join((name or "").split())[:_MAX_TOOL_NAME]
    return f"[Tool result · {clean}]" if clean else "[Tool result]"


def _segments(item: Any, names: dict[str, str]) -> list[tuple[bool, str, str]]:
    """``(is_tool_result, label, text)`` for one new-turn item."""
    if isinstance(item, str):
        return [(False, "[User]", item)] if item else []
    if not isinstance(item, dict):
        return []
    role = item.get("role")
    if role in ("tool", "function"):
        ref = item.get("tool_call_id")
        name = item.get("name") or (names.get(ref) if isinstance(ref, str) else None)
        text = "\n".join(_flatten(item))
        return [(True, _label(name if isinstance(name, str) else None), text)] if text else []
    out: list[tuple[bool, str, str]] = []
    content = item.get("content")
    if isinstance(content, list):
        for part in content:
            part_text = _part_text(part)
            if not part_text:
                continue
            if isinstance(part, dict) and part.get("type") == "tool_result":
                ref = part.get("tool_use_id")
                name = names.get(ref) if isinstance(ref, str) else None
                out.append((True, _label(name), part_text))
            else:
                out.append((False, "[User]", part_text))
        return out
    return [(False, "[User]", t) for t in _flatten(item)]


def split_turn(payload: Any) -> TurnSplit | None:
    """Split ``payload`` (request body or message list) at the model's
    most recent message.

    ``None`` when the shape is unrecognised, when the model hasn't
    spoken yet (the first call — the whole request *is* the new turn),
    or when nothing inspectable follows the model's last message.
    """
    try:
        items = _items(payload)
        if not items or len(items) > _MAX_ITEMS:
            return None
        last_model = -1
        for idx in range(len(items) - 1, -1, -1):
            if _is_model_side(items[idx]):
                last_model = idx
                break
        if last_model < 0:
            return None
        names = _tool_names(items[:last_model + 1])
        segments: list[tuple[bool, str, str]] = []
        for item in items[last_model + 1:]:
            if _is_system(item):
                continue
            segments.extend(_segments(item, names))
        if not segments:
            return None
        has_tools = any(is_tool for is_tool, _, _ in segments)
        if has_tools:
            new = "\n\n".join(f"{label}\n{text}" for _, label, text in segments)
        else:
            new = "\n".join(text for _, _, text in segments)
        earlier_chunks: list[str] = []
        for item in items[:last_model + 1]:
            if not _is_system(item):
                earlier_chunks.extend(_flatten(item))
        return TurnSplit(
            earlier="\n".join(earlier_chunks),
            new=new,
            has_tool_results=has_tools,
        )
    except Exception:  # noqa: BLE001 — a preview helper must never break a call
        return None


def redaction_scope(before: TurnSplit | None, after: TurnSplit | None) -> str | None:
    """Where a sanitize pass masked text: ``new`` / ``earlier`` / ``both``.

    Compares the split taken before masking with the one taken after.
    ``earlier`` means everything masked was already in the conversation
    before this call — the same data being masked again, not new data.
    ``None`` when it can't be told (no split, or nothing changed in the
    inspected text).
    """
    if before is None or after is None:
        return None
    new_changed = before.new != after.new
    earlier_changed = before.earlier != after.earlier
    if new_changed and earlier_changed:
        return "both"
    if new_changed:
        return "new"
    if earlier_changed:
        return "earlier"
    return None


def bounded_window(text: str, limit: int) -> str:
    """First ``limit`` chars, backed off to a whitespace boundary.

    Backing off avoids handing a PII detector half of a value (an SSN
    cut mid-way neither matches a recognizer nor reads as the original).
    """
    if len(text) <= limit:
        return text
    cut = text[:limit]
    idx = max(cut.rfind(" "), cut.rfind("\n"), cut.rfind("\t"))
    if idx >= limit // 2:
        return cut[:idx]
    return cut


__all__ = ["TurnSplit", "bounded_window", "redaction_scope", "split_turn"]
