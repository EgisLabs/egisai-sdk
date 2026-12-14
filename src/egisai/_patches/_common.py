"""Shared gate logic used by every framework patch.

For each governed call:

1. Build an audit event from the captured kwargs.
2. Auto-detect the agent identity from the system prompt
   (``set_context(agent=…)`` wins).
3. Evaluate the cached policies.
4. Allow → forward to the original function, time it, capture token
   usage. Sanitize → mask in place, then forward. Block → raise
   ``PermissionError`` or return the framework-specific stub.
5. Enqueue the event for async flushing.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any

from egisai._auto_agent import (
    current_identity,
    resolve_identity,
)
from egisai._config import get_config
from egisai._context import (
    ensure_trace_id,
    get_context,
    get_init_latency,
    get_policy_checked,
    get_policy_usage,
    get_source,
    reset_init_latency,
    reset_policy_usage,
    reset_trace,
    set_policy_checked,
    set_source,
)
from egisai._evaluator import (
    InputCall,
    OutputCall,
    evaluate,
    evaluate_output,
    extract_payload_attachments,
    extract_payload_text,
    mutate_prompt_text,
)
from egisai._events import build_event, safe_preview
from egisai._logger import enqueue
from egisai._run import StepKind, append_step, current_run
from egisai._turns import TurnSplit, bounded_window, redaction_scope, split_turn
from egisai.policy import PolicyDecision, _processing, label_redact
from egisai.policy.pii import Sanitization
from egisai.policy.pii import sanitize as pii_sanitize


def _serialize_matched_policies(
    decision: PolicyDecision,
) -> list[dict[str, Any]]:
    """Convert ``decision.matched_policies`` to JSON-friendly dicts."""
    out: list[dict[str, Any]] = []
    for r in decision.matched_policies:
        out.append(
            {
                "name": r.name,
                "type": r.type,
                "verdict": r.verdict,
                "reason_code": r.reason_code,
                "message": r.message,
                # Wire field is now ``sanitize_types`` (matches the
                # operator-facing terminology). The backend accepts
                # both ``sanitize_types`` and the legacy
                # ``sanitize_kinds`` for one release while older SDKs
                # are still in the field.
                "sanitize_types": list(r.sanitize_types),
                "sanitize_mask_char": r.sanitize_mask_char,
            }
        )
    if not out and decision.matched_policy and decision.verdict in (
        "block",
        "sanitize",
    ):
        out.append(
            {
                "name": decision.matched_policy,
                "type": "",
                "verdict": decision.verdict,
                "reason_code": decision.reason_code or "",
                "message": decision.message or "",
                "sanitize_types": list(decision.sanitize_types),
                "sanitize_mask_char": decision.sanitize_mask_char,
            }
        )
    return out


def _stamp_policy_timings(
    ev: dict[str, Any],
    decision: PolicyDecision,
    *,
    concatenate: bool = False,
) -> None:
    """Copy per-rule timings onto the audit event next to ``policy_latency_ms``.

    Additive instrumentation: never changes the verdict. Output-side
    callers pass ``concatenate=True`` so response-phase rows append
    onto whatever the input phase already booked, and
    ``semantic_in_scope`` sums across both phases.
    """
    rows = [t.as_dict() for t in decision.policy_timings]
    scope = int(decision.semantic_in_scope or 0)
    if concatenate:
        existing = ev.get("policy_timings")
        prior = existing if isinstance(existing, list) else []
        ev["policy_timings"] = prior + rows
        ev["semantic_in_scope"] = int(ev.get("semantic_in_scope") or 0) + scope
        return
    ev["policy_timings"] = rows
    ev["semantic_in_scope"] = scope


def _decision_block(decision: PolicyDecision) -> dict[str, Any]:
    """Per-phase decision summary persisted alongside the audit row.

    Two of these are produced per call (``prompt_decision`` and
    ``response_decision``) so the dashboard can render the pre-model
    and post-model verdicts independently. The shape mirrors the
    top-level audit fields one-for-one, plus ``matched_policies``
    for the per-phase rule list.
    """
    return {
        "verdict": decision.verdict,
        "reason_code": decision.reason_code,
        "reason": decision.message,
        "matched_policy": decision.matched_policy,
        "matched_policies": _serialize_matched_policies(decision),
    }


_MAX_PREVIEW_LEN = 2048


def _safe_text_preview(text: str | None) -> str | None:
    """Label-redact + truncate.

    Any string returned by this function is safe to persist in the
    audit log even if it originally contained raw PII.
    """
    if not text:
        return text
    redacted = label_redact(text)
    if len(redacted) <= _MAX_PREVIEW_LEN:
        return redacted
    return redacted[: _MAX_PREVIEW_LEN - 3] + "..."


#: Raw characters of a new-turn text handed to ``label_redact``. The
#: stored preview is capped at ``_MAX_PREVIEW_LEN`` anyway; bounding the
#: input keeps the extra PII pass small however large a tool result is.
_TURN_REDACT_WINDOW = 4096


def _redact_turn_isolated(text: str) -> str | None:
    from egisai.policy import pii as _pii

    # Fresh failure flag: a degraded PII engine must make us DROP this
    # preview, never fall back to returning the text unredacted.
    _pii.reset_remote_failure()
    try:
        redacted = label_redact(bounded_window(text, _TURN_REDACT_WINDOW))
    except Exception:  # noqa: BLE001
        return None
    if _pii.remote_failed():
        return None
    if len(redacted) <= _MAX_PREVIEW_LEN:
        return redacted
    return redacted[: _MAX_PREVIEW_LEN - 3] + "..."


def _safe_turn_preview(text: str | None) -> str | None:
    """Label-redacted, truncated preview of a new-turn text, or ``None``.

    Runs in a copy of the current context so the redaction's PII-engine
    failure flag can never leak into (or be read from) the governed
    call's own evaluation state. Any failure drops the preview: it is a
    display aid, and the full-conversation preview is still recorded.
    """
    if not text or not text.strip():
        return None
    try:
        return contextvars.copy_context().run(_redact_turn_isolated, text)
    except Exception:  # noqa: BLE001
        return None


def _stamp_turn_preview(ev: dict, payload: Any, prompt_text: str | None) -> None:
    """Record the part of this request that is new on this call.

    ``prompt_preview`` keeps the whole conversation (routing, approvals
    and the run headline read it). ``turn_preview`` adds just what came
    in after the model's last message — the tool result or the user's
    new message — so a multi-step run doesn't show the first prompt on
    every step. Only sent when it differs from the full prompt.
    """
    split = split_turn(payload)
    if split is None or split.new.strip() == (prompt_text or "").strip():
        return
    preview = _safe_turn_preview(split.new)
    if preview:
        ev["turn_preview"] = preview


def _stamp_turn_sanitization(
    ev: dict, before: TurnSplit | None, after: TurnSplit | None
) -> None:
    """After a sanitize pass: the masked new turn, its pre-mask view, and
    whether the masked data was new on this call or already earlier."""
    scope = redaction_scope(before, after)
    if scope is not None:
        ev["redaction_scope"] = scope
    if after is None:
        return
    after_preview = _safe_turn_preview(after.new)
    if after_preview:
        ev["turn_preview"] = after_preview
    else:
        ev.pop("turn_preview", None)
    if before is not None and before.new != after.new:
        before_preview = _safe_turn_preview(before.new)
        if before_preview:
            ev["turn_preview_before"] = before_preview

LOGGER = logging.getLogger("egisai.patches")

# A function that, given the framework-specific response object, returns
# a small dict with ``tokens_in``, ``tokens_out``, and (optionally)
# ``cost_usd``. Returning an empty dict is fine — the audit row just
# stays with zeros for that call.
ExtractUsage = Callable[[Any], dict[str, Any]]


def _stamp_usage(ev: dict, response: Any, extract_usage: ExtractUsage | None) -> None:
    """Copy ``tokens_in`` / ``tokens_out`` / ``cost_usd`` onto the event."""
    if extract_usage is None or response is None:
        return
    try:
        usage = extract_usage(response) or {}
    except Exception:  # noqa: BLE001
        LOGGER.debug("usage extractor failed for %s", ev.get("source"), exc_info=True)
        return
    if "tokens_in" in usage and usage["tokens_in"] is not None:
        ev["tokens_in"] = int(usage["tokens_in"])
    if "tokens_out" in usage and usage["tokens_out"] is not None:
        ev["tokens_out"] = int(usage["tokens_out"])
    if usage.get("cost_usd") is not None:
        ev["cost_usd"] = float(usage["cost_usd"])


#: Split text into whitespace-delimited tokens (a run of whitespace, or a
#: run of non-whitespace). Diffing on these tokens — rather than on
#: individual characters — keeps every replacement aligned to whole-word
#: boundaries, so replaying the control plane's masking can never drop,
#: split, or shift a neighbouring word.
_WORD_TOKEN_RE = re.compile(r"\s+|\S+")


def _server_mask_pairs(before: str, masked: str) -> list[tuple[str, str]]:
    """Raw→masked word-run pairs the control plane applied.

    Derived by a **word-level** diff of the exact prompt we sent the
    decision service against the masked prompt it returned. This lets the
    patch layer replay model-backed masking (``person_name`` / ``address``
    / semantic types) on the outbound payload **without a local NER
    model** — the control plane already ran the model, we only replace the
    whitespace-delimited runs it changed.

    A word-level (not character-level) diff is essential: a character diff
    matches incidental shared letters between the raw value and the mask
    token (``[name-redacted]`` shares ``a``/``m``/``e`` with ordinary
    words) and produces garbage pairs that corrupt the sentence. Tokenising
    on whitespace first means a pair is always one or more whole words, so
    the sentence around the value is never touched.

    Longest raw run first so a longer PII span is replaced before any
    shorter run nested inside it.
    """
    import difflib

    a = _WORD_TOKEN_RE.findall(before)
    b = _WORD_TOKEN_RE.findall(masked)
    pairs: list[tuple[str, str]] = []
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        raw = "".join(a[i1:i2]).strip()
        rep = "".join(b[j1:j2]).strip()
        # Only true replacements (a word-run became a masked word-run) are
        # safe to replay. A pure insert/delete carries no raw PII to mask,
        # so skipping it can't leak.
        if raw and rep:
            pairs.append((raw, rep))
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    return pairs


def _bounded_contains(text: str, word_run: str) -> bool:
    """True if ``word_run`` appears in ``text`` on whitespace boundaries."""
    if not word_run:
        return False
    pattern = r"(?<!\S)" + re.escape(word_run) + r"(?!\S)"
    return re.search(pattern, text) is not None


def _apply_server_mask(payload: Any, before: str, masked: str) -> list[str]:
    """Replay the control plane's masking on ``payload`` in place.

    Replaces each masked word-run only where it appears on whitespace
    boundaries, so a run like ``ann`` masks the standalone name ``ann`` but
    never the ``ann`` inside ``banana``. Returns the raw word-runs it
    replaced so the caller can verify none survive in the outbound payload.
    """
    pairs = _server_mask_pairs(before, masked)
    if not pairs:
        return []

    def _repl(text: str) -> str:
        for raw, rep in pairs:
            pattern = r"(?<!\S)" + re.escape(raw) + r"(?!\S)"
            # Replace via a callable (not a string) so any backslash in the
            # masked replacement isn't interpreted as a regex group ref.
            def _sub(_m: re.Match[str], _rep: str = rep) -> str:
                return _rep

            text = re.sub(pattern, _sub, text)
        return text

    mutate_prompt_text(payload, _repl)
    return [raw for raw, _ in pairs]


#: Payload keys whose message containers ``mutate_prompt_text`` rewrites.
_MASKABLE_KEYS = ("messages", "input", "contents")
#: Deeper than any message shape the masker walks (≤ 4 levels); past it a
#: value is shared by reference, which is safe because nothing writes there.
_COPY_MAX_DEPTH = 32


def _copy_containers(value: Any, depth: int = 0) -> Any:
    """Copy the dict / list skeleton of ``value``; share everything else.

    The masker only ever writes into dicts and lists (``m["content"] =``,
    ``part["text"] =``, ``contents[i] =``), so copying exactly those makes
    every write land on the copy. Strings, bytes and framework objects
    are shared, so the copy is cheap (no text is duplicated) and can't
    fail on an object that refuses ``deepcopy``.
    """
    if depth >= _COPY_MAX_DEPTH:
        return value
    if isinstance(value, dict):
        return {k: _copy_containers(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_containers(v, depth + 1) for v in value]
    return value


def _detach_maskable(
    payload: Any,
    call_kwargs: dict[str, Any] | None,
    forward_reads_payload: bool,
) -> None:
    """Point the outbound request at a private copy before masking it.

    Masking used to rewrite the caller's own message objects in place. In
    an agent loop those objects ARE the agent's history, so after one
    sanitized call the history held ``[name-redacted]``-style placeholders
    for good: every later call re-sent pre-masked text, the policy found
    nothing to mask, and the run looked clean (all green) while the agent
    and its tools worked on placeholders.

    A key is detached only when the outbound request is guaranteed to
    carry the copy, so masking can never miss what is actually sent:

    * ``call_kwargs`` (the patch's own per-call ``**kwargs`` dict — never
      the caller's) holds the very same object → rebind it to the copy;
      the forward and any routing adapter read ``kwargs`` at call time;
    * or the patch's forward reads the value back out of ``payload``
      (``forward_reads_payload``).

    Otherwise the key is left alone and is masked in place, exactly as
    before — never forwarded unmasked.
    """
    if not isinstance(payload, dict):
        return
    for key in _MASKABLE_KEYS:
        original = payload.get(key)
        if not isinstance(original, (dict, list)):
            continue  # strings are immutable: already written to ``payload``
        rebind = call_kwargs is not None and call_kwargs.get(key) is original
        if not (rebind or forward_reads_payload):
            continue
        copied = _copy_containers(original)
        payload[key] = copied
        if rebind:
            call_kwargs[key] = copied  # type: ignore[index]


def _apply_sanitization(
    *,
    decision: PolicyDecision,
    payload: Any,
    ev: dict,
    call_kwargs: dict[str, Any] | None = None,
    forward_reads_payload: bool = False,
) -> bool:
    """Mask PII in ``payload`` and stamp the audit event with what we did.

    Masks a private copy of the outbound messages where the patch allows
    it (``call_kwargs`` / ``forward_reads_payload``, see
    :func:`_detach_maskable`), so the caller's own objects — the agent's
    history — keep their original text; otherwise masks the payload in
    place as before. Either way the upstream framework serializes the
    masked text. The audit event records the count and mask shape per
    kind, never the original value.

    Masking has two sources that compose:

    * **Deterministic** (SSN / card / IBAN / email / phone / api_key) —
      masked locally with regex, always available.
    * **Model-backed** (``person_name`` / ``address`` / semantic types) —
      the SDK has no local NER model in the default remote posture, so we
      replay the control plane's masking from ``decision.sanitized_text``
      (the prompt it already masked) onto the payload.

    Returns ``True`` when the outbound payload is leak-free. Returns
    ``False`` only when a span the control plane masked could not be
    removed from the payload (an unsupported payload shape) — the caller
    then fails CLOSED and blocks rather than forward unmasked PII.
    """
    aggregated: dict[str, Sanitization] = {}

    def _transform(text: str) -> str:
        new_text, records = pii_sanitize(
            text,
            types=decision.sanitize_types or None,
            mask_char=decision.sanitize_mask_char,
        )
        for rec in records:
            existing = aggregated.get(rec.type)
            if existing is None:
                aggregated[rec.type] = rec
            else:
                aggregated[rec.type] = Sanitization(
                    type=rec.type,
                    count=existing.count + rec.count,
                    pattern=existing.pattern,
                )
        return new_text

    before_text = ev.get("_prompt_text_original") or extract_payload_text(payload)
    ev["prompt_preview_before"] = _safe_text_preview(before_text)
    turn_before = split_turn(payload)
    _detach_maskable(payload, call_kwargs, forward_reads_payload)

    # 1) Deterministic pass — masks regex PII locally and fills the audit
    #    counts. Idempotent, so it's safe to also run when the control
    #    plane already masked those spans.
    mutate_prompt_text(payload, _transform)

    # 2) Model-backed pass — replay the control plane's masking for the
    #    NER / semantic spans the local deterministic pass cannot detect.
    server_masked = getattr(decision, "sanitized_text", None)
    applied_raw_spans: list[str] = []
    if (
        isinstance(server_masked, str)
        and server_masked
        and server_masked != before_text
    ):
        applied_raw_spans = _apply_server_mask(payload, before_text, server_masked)
        # Record the model-backed types in the audit even though the
        # deterministic pass could not re-detect them locally.
        for t in decision.sanitize_types or ():
            if t not in aggregated:
                aggregated[t] = Sanitization(
                    type=t, count=1, pattern="[redacted]"
                )

    ev["payload_preview"] = safe_preview(payload)

    after_text = extract_payload_text(payload)
    ev["prompt_preview"] = _safe_text_preview(after_text)
    _stamp_turn_sanitization(ev, turn_before, split_turn(payload))

    # Wire field is now ``type`` (matches the operator-facing
    # terminology used everywhere else). Backend accepts both
    # ``type`` and the legacy ``kind`` on inbound audit events for
    # one release.
    ev["sanitizations"] = [
        {"type": s.type, "count": s.count, "pattern": s.pattern}
        for s in aggregated.values()
    ]

    # Leak-free verification: no raw word-run the control plane masked may
    # survive in the outbound payload on a word boundary. If one does, the
    # payload shape was beyond our reach — signal failure so the caller
    # blocks. The boundary check mirrors ``_apply_server_mask`` so a run
    # like ``ann`` is not falsely flagged by the ``ann`` inside ``banana``.
    for raw in applied_raw_spans:
        if _bounded_contains(after_text, raw):
            return False
    return True


def _sanitize_unenforceable_block(decision: PolicyDecision) -> PolicyDecision:
    """Turn an un-maskable sanitize into a block with a specific reason.

    Only reached when :func:`_apply_sanitization` could not remove a
    masked span from the outbound payload (an unsupported payload shape),
    so forwarding would leak PII. Block with a clear, actionable reason
    instead of silently passing the raw value to the provider.
    """
    from egisai.policy.engine import MatchedPolicyRecord

    message = (
        "PII sanitize could not be applied to this request's payload "
        "shape, so the call was blocked rather than forwarded with "
        "unmasked PII. File an issue with the framework and payload type."
    )
    rec = MatchedPolicyRecord(
        name=decision.matched_policy or "PII sanitize",
        type="pii_scan",
        verdict="block",
        reason_code="pii_sanitize_unenforceable",
        message=message,
    )
    return PolicyDecision.deny(
        reason_code="pii_sanitize_unenforceable",
        message=message,
        matched_policy=rec.name,
        matched_policies=(rec,),
    )


def _restamp_input_decision(ev: dict, decision: PolicyDecision) -> None:
    """Re-stamp the input audit fields after a late verdict change.

    Used when a ``sanitize`` falls back to a block because masking could
    not be applied — the event must reflect the block that actually
    shipped, not the sanitize we attempted.
    """
    ev["verdict"] = decision.verdict
    ev["reason_code"] = decision.reason_code
    ev["reason"] = decision.message
    ev["matched_policy"] = decision.matched_policy
    ev["matched_policies"] = _serialize_matched_policies(decision)
    ev["prompt_decision"] = _decision_block(decision)


def _label_redact_tool_input(tool_input: Any) -> str | None:
    """Render a tool's input as a compliance-safe preview.

    Same shape as ``claude_agent_sdk._safe_preview_tool_input``:
    JSON-serialize the input (or ``repr`` it if that fails), then
    push through ``label_redact`` + the 2 KB truncation cap so a
    free-text argument the model wrote (an end-user email, a
    free-form reason string) never lands raw on the audit row.
    """
    if tool_input is None or tool_input == "":
        return None
    if isinstance(tool_input, str):
        rendered = tool_input
    else:
        try:
            import json

            rendered = json.dumps(tool_input, default=str, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            rendered = repr(tool_input)
    return _safe_text_preview(rendered)


def _dispatch_per_tool_steps(
    *,
    response: Any,
    payload: Any,
    source: str,
    target: str,
    model: str,
    stream: bool,
    extract_output_signals: ExtractOutputSignals,
    ev_template: dict[str, Any],
    enforcement_status: str,
) -> None:
    """Emit one ``tool_call`` step per tool the model asked to invoke.

    Mirrors the multi-step waterfall that ``claude_agent_sdk``
    already paints: when a model_call returns tool calls, the
    timeline should show each tool as its own dot on the rail so
    the operator reads the agentic loop top-to-bottom as
    ``model -> tool -> model -> tool -> ...`` instead of collapsing
    every turn's tools into a single, opaque ``model_call`` row.

    For synchronous patches (OpenAI Chat / Responses) the tool
    hasn't *executed* yet by the time we see this; the next
    framework iteration is what runs it. The step is therefore
    a faithful record of what the model invoked plus the
    label-redacted argument shape. ``enforcement_status`` is
    passed in by the caller so each framework can describe its
    own actual enforcement guarantee — ``"enforced"`` for
    synchronous patches (the model_call's output policy already
    had a chance to block the tool request), ``"advisory"`` for
    streaming agentic frameworks that execute tools in a
    subprocess we can't stop.

    No per-tool output-policy re-evaluation here: the parent
    model_call step's ``response_decision`` already evaluated all
    tool calls together. We deliberately keep the per-tool step
    informational so the timeline reads ``model -> tool`` rather
    than ``model -> [redundant policy] -> tool``.
    """
    try:
        _text, _tool_names, tool_calls, _mcp_targets = extract_output_signals(
            response, payload
        )
    except Exception:  # noqa: BLE001
        LOGGER.debug(
            "per-tool extractor failed for %s", source, exc_info=True
        )
        return
    if not tool_calls:
        return

    import uuid as _uuid

    now = time.monotonic()
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        name = call.get("name")
        if not isinstance(name, str) or not name:
            continue
        # Tools may carry their args under either ``arguments``
        # (Chat Completions) or ``input`` (Responses API / Claude
        # tool_use) depending on the extractor's normalisation.
        tool_input = call.get("arguments")
        if tool_input is None:
            tool_input = call.get("input")

        ev: dict[str, Any] = {
            "event_id": _uuid.uuid4().hex,
            "trace_id": ev_template.get("trace_id"),
            "timestamp": ev_template.get("timestamp"),
            "app": ev_template.get("app"),
            "env": ev_template.get("env"),
            "org_id": ev_template.get("org_id"),
            "agent_id": ev_template.get("agent_id"),
            "user_id": ev_template.get("user_id"),
            "user_role": ev_template.get("user_role"),
            "session_id": ev_template.get("session_id"),
            "workflow_id": ev_template.get("workflow_id"),
            "end_user_id": ev_template.get("end_user_id"),
            "source": source,
            "target": f"{target}.tool_call",
            "model": model,
            "stream": stream,
            "tool_name": name,
            # Wire key MUST be ``prompt_preview`` — the backend reads
            # the audit row's preview text from this field
            # (``app.routers.sdk._build_request_log_row`` → ``ev.get(
            # "prompt_preview")``). Shipping under ``request_text``
            # (the column name on the DB side) is silently dropped
            # because the ingest reader doesn't look at that key.
            # Bug fix in 0.27.1 — see CHANGELOG.
            "prompt_preview": _label_redact_tool_input(tool_input),
            # The parent model_call's output policy already gated
            # this tool request. Each per-tool step records the
            # invocation as ``allow`` so the timeline reads green
            # for the tool box; the operator can drill into the
            # parent model_call step to see the aggregate
            # response_decision for the turn.
            "verdict": "allow",
            "enforcement_status": enforcement_status,
            "latency_ms": 0,
            "policy_latency_ms": 0,
            "policy_tokens_in": 0,
            "policy_tokens_out": 0,
        }

        try:
            append_step(event=ev, kind="tool_call", started_at=now)
        except Exception:  # noqa: BLE001
            LOGGER.debug("tool_call step emit failed", exc_info=True)


def _stamp_identity_provenance(ev: dict, record: Any) -> None:
    """Copy ``identity_source`` + ``identity_hash`` from an IdentityRecord.

    The two fields are read by ingest in two places:

    * ``run.start`` events emitted by framework patches that open a
      Run carry them through :func:`egisai._run._build_run_start_event`
      so the backend's ``_upsert_run_from_start`` writes them onto the
      ``runs`` row.
    * Legacy single-row audit events (raw LLM calls — no framework
      wrap above the gate) need them stamped here so the backend's
      synth-Run path (``ingest_events`` ``else:`` branch when
      ``ev.get("run_id") is None``) can copy them onto the Run row it
      synthesises from this event.

    Without this helper the synth Run lands with NULL
    ``identity_source`` / ``identity_hash`` and the Agent Identity
    card on the dashboard renders blank for every Bedrock Converse /
    raw OpenAI Chat / raw Anthropic call. The fields themselves are
    derived from controlled-vocabulary tokens (``identity_source``)
    plus a SHA-256 digest (``identity_hash``); neither carries raw
    prompt content, so this stamp is compliance-safe.
    """
    if record is None:
        return
    source = getattr(record, "source", None)
    digest = getattr(record, "identity_hash", None)
    if source:
        ev.setdefault("identity_source", source)
    if digest:
        ev.setdefault("identity_hash", digest)


def _attribute_event(ev: dict, payload: Any) -> None:
    """Attribute the event to the right agent identity.

    Reads from the LOCKED Run identity first (a framework wrap above
    us already opened a Run with a resolved identity — we must not
    re-derive mid-run, otherwise Tier 5 prompt-hashing drift across
    turns would register 4 agents for what is logically 1). If no Run
    is open we fall through to the per-call stack identity, and then
    to the full 7-tier resolver as a last resort.

    See ``egisai._auto_agent.resolve_identity`` for the full tier
    table.

    Identity provenance (``identity_source`` + ``identity_hash``) is
    stamped onto ``ev`` alongside ``agent_id`` whenever the resolver
    surfaces an :class:`IdentityRecord`. The backend's legacy
    synth-Run path reads these off the event when no ``run.start``
    envelope preceded the event (raw LLM calls — patches that don't
    open their own Run), so the synth ``runs`` row carries the same
    Agent Identity provenance a framework-wrapped Run would.
    """
    # Run-scoped lock — the framework patch resolved identity ONCE at
    # entry; every inner LLM call shares that identity even if their
    # per-call payload would have otherwise resolved differently.
    run = current_run()
    if run is not None and run.agent_id:
        ev["agent_id"] = run.agent_id
        ev["app"] = run.agent_name or ev.get("app")
        _stamp_identity_provenance(ev, run.identity)
        return

    ctx = get_context()
    record = current_identity()
    if record is not None and record.agent_id:
        ev["agent_id"] = record.agent_id
        ev["app"] = record.display_name
        _stamp_identity_provenance(ev, record)
        return

    # No pre-pushed identity — fall through to the resolver. This
    # path is hit by direct callers (legacy tests) and any patch
    # that doesn't wrap its forward via ``gate_call``.
    from egisai._config import get_config_optional

    cfg_opt = get_config_optional()
    hints = (
        getattr(cfg_opt, "auto_stack_hints", "loose")
        if cfg_opt is not None
        else "loose"
    )
    resolved = resolve_identity(payload, auto_stack_hints=hints)
    if resolved is not None and resolved.agent_id:
        ev["agent_id"] = resolved.agent_id
        ev["app"] = resolved.display_name
        _stamp_identity_provenance(ev, resolved)
        return

    if ctx.agent_id:
        # set_context(agent_id=…) escape hatch — explicit UUID on the
        # context with no display name. Keep the legacy Behavior.
        return

    cfg = get_config()
    if cfg.agent_id:
        return


# ── Run / step dispatch ─────────────────────────────────────────────


def _dispatch_step(
    ev: dict[str, Any],
    *,
    started_at: float,
    ended_at: float | None = None,
    kind: StepKind = "model_call",
) -> None:
    """Send a finished audit event to the right destination.

    When a Run is open (framework wrap above us, or auto-opened by
    the gate for raw LLM use), the event is recorded as a step under
    that Run and the streaming ``run.step`` envelope is enqueued.
    When no Run is open, the legacy single-row event is enqueued —
    this preserves the older wire format for tests / callers that
    intentionally bypass the run framework.
    """
    if append_step(  # type: ignore[func-returns-value]
        event=ev, kind=kind, started_at=started_at, ended_at=ended_at,
    ) is not None:
        return
    enqueue(ev)


# Output-side signal extractor: ``(response, request_payload) → (text,
# tool_names, tool_calls, mcp_targets)``. Patchers that don't care about
# output-side policies pass ``None``; the gate then skips Phase 3.
ExtractOutputSignals = Callable[
    [Any, Any],
    tuple[str, list[str], list[dict[str, Any]], list[str]],
]


def _build_input_event(
    *,
    source: str,
    target: str,
    model: str,
    prompt_text: str,
    stream: bool,
    payload: Any,
) -> dict[str, Any]:
    """Construct the audit event and attribute it to an agent identity."""
    ev = build_event(
        source=source, target=target, payload=payload, model=model, stream=stream
    )
    _attribute_event(ev, payload)
    # Access-inventory reporting for the dashboard's "Access" tab AND
    # the per-call ``tools`` inventory shown on the request-detail /
    # run-timeline modals ("Tools & MCP available to this call").
    #
    # Both are derived from the SAME metadata-only extraction
    # (``extract_access_items`` — name + PII-sanitized description +
    # schema hash + parameter names + MCP server association, NEVER the
    # schema JSON, call arguments, or argument values; see the privacy
    # contract in ``egisai._access``). We extract once and feed both
    # sinks:
    #   * ``maybe_report_access_items`` ships the full bundle to the
    #     per-agent Access tab (only when the bundle hash changes).
    #   * ``ev["tools"]`` is a compact, capped copy stamped on THIS
    #     call's audit event so the dashboard can show exactly which
    #     tools / MCP servers the call had available. It rides every
    #     ``model_call`` step (``tool_call`` steps record the invoked
    #     tool via ``tool_name`` instead) and survives the logger's
    #     ``payload``-stripping because it is a top-level, non-
    #     underscore key. Steady state stays cheap — the extraction
    #     only does real work when the payload actually declares tools.
    try:
        from egisai._access import (
            compact_tool_inventory,
            extract_access_items,
            maybe_report_access_items,
        )

        if isinstance(payload, dict) and (
            payload.get("tools") or payload.get("toolConfig")
        ):
            items = extract_access_items(payload)
            if items:
                maybe_report_access_items(ev.get("agent_id"), items)
                compact = compact_tool_inventory(items)
                if compact:
                    ev["tools"] = compact
    except Exception:  # noqa: BLE001
        LOGGER.debug("access report hook failed", exc_info=True)
    ev["prompt_chars"] = len(prompt_text or "")
    ev["prompt_preview"] = _safe_text_preview(prompt_text)
    ev["_prompt_text_original"] = prompt_text
    _stamp_turn_preview(ev, payload, prompt_text)
    return ev


def _run_input_phase(
    *,
    source: str,
    target: str,
    model: str,
    prompt_text: str,
    stream: bool,
    ev: dict[str, Any],
    attachments: tuple[Any, ...] = (),
) -> PolicyDecision:
    """Evaluate input-side policies and stamp the verdict onto ``ev``.

    Stamps both the legacy top-level fields (``verdict``,
    ``matched_policies``, …) for older backends and the new
    structured ``prompt_decision`` block consumed by 0.12.4+.
    """
    # Reset the init-latency contextvar BEFORE we start the policy
    # timer so the next call's measurement is independent of any
    # prior state. The contextvar is per-call (asyncio task / thread)
    # so concurrent calls don't poison each other.
    reset_init_latency()
    policy_started = time.monotonic()
    decision = evaluate(
        InputCall(
            source=source,
            target=target,
            model=model,
            prompt_text=prompt_text,
            stream=stream,
            hook="model",
            attachments=attachments,
        )
    )
    elapsed_ms = int((time.monotonic() - policy_started) * 1000)
    # Subtract one-shot warm-up wall-clock (PII NER loader on call
    # #1) from the policy column. The wait is library init, not
    # per-call governance work — the dashboard's
    # ``policy_latency_ms`` should reflect the cost the operator's
    # rules actually paid, not "how long the SDK took to start up
    # the very first time". The cold-start cost is still surfaced
    # on ``init_latency_ms`` so SOC 2 / capacity-planning use cases
    # don't lose the signal.
    # The engine already composed processing (no hops, no warmup)
    # and we use that instead of wall − init.
    init_ms = get_init_latency()
    ev["policy_latency_ms"] = _processing.latency_ms(
        decision, max(0, elapsed_ms - init_ms)
    )
    if init_ms > 0:
        ev["init_latency_ms"] = init_ms
    policy_in, policy_out = get_policy_usage()
    ev["policy_tokens_in"] = policy_in
    ev["policy_tokens_out"] = policy_out
    ev["verdict"] = decision.verdict
    ev["reason_code"] = decision.reason_code
    ev["reason"] = decision.message
    ev["matched_policy"] = decision.matched_policy
    ev["matched_policies"] = _serialize_matched_policies(decision)
    ev["prompt_decision"] = _decision_block(decision)
    _stamp_policy_timings(ev, decision)
    return decision


def _block_response(
    *,
    decision: PolicyDecision,
    ev: dict[str, Any],
    model: str,
    stub_factory: Callable[[PolicyDecision, str, str], Any] | None,
    step_started: float | None = None,
) -> Any:
    """Dispatch the block step + return-or-raise the framework-shaped response.

    ``ev`` is dispatched as-is; the caller is responsible for setting
    ``ev["latency_ms"]`` first (zero for input-side blocks, real
    elapsed time for output-side blocks).

    Reaching this function means the SDK is about to actually refuse
    the call (synthetic stub OR raise) — so ``enforcement_status``
    is stamped ``"enforced"`` if the caller hasn't already set it.
    Patches that can't enforce at this point (agentic streaming SDKs)
    set ``enforcement_status="advisory"`` BEFORE calling this and we
    preserve their choice.
    """
    ev.setdefault("enforcement_status", ENFORCEMENT_ENFORCED)
    _dispatch_step(
        ev,
        started_at=step_started if step_started is not None else time.monotonic(),
        kind="model_call",
    )
    cfg = get_config()
    msg = (
        f"[egisai] {decision.message or 'blocked by policy'} "
        f"(matched={decision.matched_policy})"
    )
    if cfg.on_block == "raise" or stub_factory is None:
        raise PermissionError(msg)
    return stub_factory(decision, ensure_trace_id(), model)


# Sentinel meaning "the hold resolved to approved — resume the call".
_APPROVAL_PROCEED = object()


def _handle_pending(
    *,
    decision: PolicyDecision,
    ev: dict[str, Any],
    model: str,
    surface: str,
    stub_factory: Callable[[PolicyDecision, str, str], Any] | None,
    step_started: float | None,
) -> Any:
    """Hold the call for human approval, then resume, block, or park it.

    Returns :data:`_APPROVAL_PROCEED` when the human approved and the
    gate should continue to the real forward. Otherwise returns (or
    raises) a terminal response: a block on reject / expire, or the
    ``on_pending`` outcome (raise ``ApprovalPendingError`` / stub) when
    the wait budget elapsed without a decision.

    The approval wait is booked ONLY on ``ev["approval_wait_ms"]`` — it
    never touches ``latency_ms`` / ``policy_latency_ms``.
    """
    from egisai._approvals import ApprovalPendingError, request_approval

    outcome = request_approval(
        decision=decision, ev=ev, surface=surface, model=model
    )
    ev["approval_wait_ms"] = outcome.wait_ms
    if outcome.approval_id:
        ev["approval_id"] = outcome.approval_id
    ev["approval_state"] = outcome.state

    if outcome.decided and outcome.approved:
        # Approved — resume. Timers restart in the caller (a fresh
        # ``model_started`` is stamped right before the forward), so
        # the wait never inflates model latency.
        return _APPROVAL_PROCEED

    if outcome.decided and not outcome.approved:
        # Rejected or expired-with-block: refuse the call. Record the
        # hold's outcome on the audit event before the block dispatch.
        ev["latency_ms"] = 0
        ev.setdefault("enforcement_status", ENFORCEMENT_ENFORCED)
        return _block_response(
            decision=decision,
            ev=ev,
            model=model,
            stub_factory=stub_factory,
            step_started=step_started,
        )

    # Budget elapsed with no decision — apply ``on_pending``. We do NOT
    # emit an audit row here: the call was neither allowed nor blocked,
    # it's parked. The hold itself is the record (tracked server-side in
    # ``approval_requests``); ``request_logs`` stays terminal-only, so a
    # parked call never pollutes verdict counters, trust, or behavior.
    cfg = get_config()
    msg = (
        f"[egisai] {decision.message or 'awaiting human approval'} "
        f"(matched={decision.matched_policy})"
    )
    if cfg.on_pending == "raise" or stub_factory is None:
        raise ApprovalPendingError(msg, approval_id=outcome.approval_id)
    return stub_factory(decision, ensure_trace_id(), model)


def _redact_response_in_place(
    response: Any, source: str, decision: PolicyDecision
) -> bool:
    """Mask PII in a non-streaming provider response, in place.

    The opt-in ``pii_scan`` ``response_redact`` path lands here. Only the
    well-known, structurally safe response shapes are rewritten —
    OpenAI chat completions (``choices[*].message.content``) and
    Anthropic messages (``content[*].text`` text blocks). Any other
    shape (the Responses API's richer output items, an unknown provider,
    a streamed response) returns ``False`` so the caller falls back to a
    hard block: a detected leak is never forwarded unredacted.
    """
    types = tuple(decision.sanitize_types)
    mask_char = decision.sanitize_mask_char or "#"

    def _mask(text: str) -> str:
        if not text:
            return text
        try:
            masked, _ = pii_sanitize(
                text, types=list(types) or None, mask_char=mask_char
            )
            return masked
        except Exception:  # noqa: BLE001
            try:
                return label_redact(text, list(types) or None)
            except Exception:  # noqa: BLE001
                return text

    try:
        # OpenAI chat completions
        choices = getattr(response, "choices", None)
        if isinstance(choices, list) and choices:
            touched = False
            for ch in choices:
                msg = getattr(ch, "message", None)
                if msg is None:
                    continue
                content = getattr(msg, "content", None)
                if isinstance(content, str) and content:
                    msg.content = _mask(content)
                    touched = True
            if touched:
                return True
        # Anthropic messages
        blocks = getattr(response, "content", None)
        if isinstance(blocks, list) and blocks:
            touched = False
            for blk in blocks:
                btext = getattr(blk, "text", None)
                if isinstance(btext, str) and btext:
                    blk.text = _mask(btext)
                    touched = True
            if touched:
                return True
    except Exception:  # noqa: BLE001
        LOGGER.debug("response redaction failed for %s", source, exc_info=True)
        return False
    return False


def _coerce_sanitize_to_block(decision: PolicyDecision) -> PolicyDecision:
    """Fall back to a hard block when an output sanitize can't be applied.

    Used when a ``response_redact`` sanitize verdict reaches a surface
    with no safe mutation point (streamed or unknown response shape).
    Blocking keeps the leak from being forwarded.
    """
    import dataclasses

    return dataclasses.replace(
        decision,
        verdict="block",
        reason_code="pii_detected_in_output",
        message=(
            decision.message
            or "PII detected in the response and it could not be redacted "
            "safely; the response was blocked."
        ),
    )


def _run_output_phase(
    *,
    response: Any,
    payload: Any,
    source: str,
    target: str,
    model: str,
    stream: bool,
    extract_output_signals: ExtractOutputSignals | None,
    ev: dict[str, Any] | None = None,
) -> PolicyDecision | None:
    """Run output-side policies; return the full decision or ``None``.

    Returns the ``PolicyDecision`` whenever the post-model phase
    actually executed (allow OR block). Returns ``None`` when the
    phase was skipped — extractor missing, response empty, or
    nothing was extractable to evaluate. The caller uses this to
    decide whether to stamp ``response_decision`` on the audit
    event.

    Privacy contract: the model's response text is **evaluated but
    never persisted**. We extract it here only long enough to feed
    output-side policies (``deny_output_regex``, ``deny_tool_call``,
    ``semantic_guard``, etc.) and to expose match decisions on the
    audit row; the text itself is then discarded. The audit event
    never carries ``response_preview``. The dashboard surfaces what
    the model *did* (verdict, matched policy, tool names) — not what
    it *said*. This is the deliberate compliance posture: storing
    model outputs creates a perpetual leak surface (model output is
    less constrained than its input), and SOC 2 / GDPR auditors
    consistently prefer "we never had it" over "we redacted it
    well".

    When ``ev`` is provided, this function also stamps:

    * ``policy_latency_ms`` and ``policy_tokens_in`` /
      ``policy_tokens_out`` — **additive** to whatever the input
      phase already booked. The output-side ``semantic_guard``
      judge is a real LLM round-trip; its wall-clock time and
      token spend must be reflected on the row alongside the
      input-side judge's spend, not overwritten and not silently
      dropped.
    """
    if extract_output_signals is None or response is None:
        return None
    try:
        text, tool_names, tool_calls, mcp_targets = extract_output_signals(
            response, payload
        )
    except Exception:  # noqa: BLE001
        LOGGER.debug(
            "output signal extractor failed for %s", source, exc_info=True
        )
        return None

    if not (text or tool_names or tool_calls or mcp_targets):
        return None

    # NOTE: ``text`` is intentionally NOT stamped onto ``ev``. See
    # the docstring's privacy contract; the text only fuels policy
    # evaluation below and then goes out of scope with this function.

    prev_pol_in, prev_pol_out = get_policy_usage()
    # Reset the init-latency contextvar so any cold-start wait paid
    # inside this phase (extremely rare — Phase 1's deterministic
    # checks are already loaded by call-#1's input phase, but
    # framework patches that route the OUTPUT side first like
    # ``claude_agent_sdk`` may pay it here) is booked separately.
    reset_init_latency()
    policy_started = time.monotonic()

    decision = evaluate_output(
        OutputCall(
            source=source,
            target=target,
            model=model,
            text=text or "",
            tool_names=list(tool_names or []),
            tool_calls=list(tool_calls or []),
            mcp_targets=list(mcp_targets or []),
            stream=stream,
            hook="response",
        )
    )

    if ev is not None:
        elapsed_ms = int((time.monotonic() - policy_started) * 1000)
        init_ms = get_init_latency()
        cur_pol_in, cur_pol_out = get_policy_usage()
        ev["policy_latency_ms"] = int(ev.get("policy_latency_ms") or 0) + (
            _processing.latency_ms(decision, max(0, elapsed_ms - init_ms))
        )
        if init_ms > 0:
            ev["init_latency_ms"] = int(ev.get("init_latency_ms") or 0) + init_ms
        ev["policy_tokens_in"] = int(ev.get("policy_tokens_in") or 0) + max(
            0, cur_pol_in - prev_pol_in
        )
        ev["policy_tokens_out"] = int(ev.get("policy_tokens_out") or 0) + max(
            0, cur_pol_out - prev_pol_out
        )
        _stamp_policy_timings(ev, decision, concatenate=True)

    return decision


# ── enforcement_status ─────────────────────────────────────────────
#
# Values:
#
# * ``"enforced"`` (default) — the SDK actually prevented the call
#   from reaching its full destination. This is the case for every
#   input-side block (we never forwarded the prompt), and for every
#   output-side block on patches that synthesize a stub response or
#   raise (the user's code never sees the model's real output).
#
# * ``"advisory"`` — the policy decided block, BUT by the time the
#   SDK could act the call had already completed and (in agentic
#   frameworks) tools had already executed inside a subprocess we
#   don't own. ``claude_agent_sdk`` with ``on_block="stub"`` is the
#   canonical case: the Node.js CLI ran the entire agent loop end
#   to end before Python ever saw ``ResultMessage``, so an output
#   policy firing here is a post-hoc finding, not an enforcement.
#
# The two are intentionally separate from ``verdict`` so the audit
# row honestly reflects BOTH "what the policy decided" and "what
# actually happened to the user's call". SOC 2 / GDPR / HIPAA all
# expect this distinction: hiding it inside the verdict (e.g. by
# downgrading block -> "advisory verdict") would obscure the count
# of policies that fired, which auditors need to be able to query.

ENFORCEMENT_ENFORCED = "enforced"
ENFORCEMENT_ADVISORY = "advisory"


def _stamp_output_block(
    ev: dict[str, Any],
    decision: PolicyDecision,
    *,
    enforcement_status: str = ENFORCEMENT_ENFORCED,
) -> None:
    """Re-stamp the audit event so it reflects the output-side block.

    Input-side matches that fired (allow / sanitize) are preserved
    on ``ev["matched_policies"]``; the output match is appended so
    the audit row carries the full chain. The structured
    ``response_decision`` block carries the post-model verdict alone
    so the dashboard can render the two phases side-by-side.

    ``enforcement_status`` defaults to ``"enforced"`` because every
    caller in this module (``_gate_call_inner`` / ``_async_gate_call_inner``)
    follows the stamp with ``_block_response``, which DOES actually
    refuse the call (stub or raise). Patches whose framework doesn't
    permit enforcement at output time (notably ``claude_agent_sdk``)
    must pass ``enforcement_status=ENFORCEMENT_ADVISORY`` explicitly.
    """
    ev["verdict"] = "block"
    ev["reason_code"] = decision.reason_code
    ev["reason"] = decision.message
    ev["matched_policy"] = decision.matched_policy
    existing = ev.get("matched_policies") or []
    ev["matched_policies"] = list(existing) + _serialize_matched_policies(decision)
    ev["response_decision"] = _decision_block(decision)
    ev["enforcement_status"] = enforcement_status


# ── Smart Model Routing (gate integration) ──────────────────────────


def _prepare_route(
    *,
    ev: dict[str, Any],
    model: str,
    stream: bool,
    payload: Any,
    routing_adapter: Any,
) -> dict[str, Any] | None:
    """Decide + apply a routing swap for this call. Never raises.

    Runs AFTER the input phase (so the preview shipped to the decision
    service is the post-sanitization, label-redacted audit preview)
    and BEFORE the forward. Returns a small state dict when a swap was
    actually applied, else ``None``:

    * ``decision`` — the platform's routing decision.
    * ``cross_forward`` — non-None when the swap crosses providers;
      the gate runs it instead of ``forward()``.
    * ``revert`` — undoes a same-provider ``kwargs`` rewrite so the
      fail-open retry can re-run on the requested model.

    Wall-clock spent deciding is deliberately NOT booked on
    ``ev["policy_latency_ms"]``. Choosing a model and evaluating a rule
    are both governance, but an operator reading the dashboard's
    "Policy" number is asking what their *policies* cost — folding the
    routing decision in there produced the exact confusion this split
    exists to end: every policy disabled, and the column still reporting
    tens of milliseconds with nothing to point at. The inline Gateway
    keeps its routing window out of the same column and reports it on
    the ``X-Egis-Timing`` response header instead, so the two ingest
    paths still agree on what "Policy" means.
    """
    if routing_adapter is None:
        return None
    try:
        from egisai import _routing

        shape = _routing.inspect_payload(payload)
        # Cross-provider swaps require a faithful payload translation;
        # streams, tool-carrying calls, and image-carrying calls stay
        # same-provider.
        allow_cross = (
            routing_adapter.supports_cross
            and not stream
            and not shape.has_tools
            and not shape.has_images
        )
        decision = _routing.maybe_route(
            model=model,
            prompt_preview=ev.get("prompt_preview") or "",
            prompt_chars=int(ev.get("prompt_chars") or 0),
            has_tools=shape.has_tools,
            agent_id=ev.get("agent_id"),
            allow_cross=allow_cross,
            shape=shape,
        )
        if not decision:
            return None

        state: dict[str, Any] = {
            "decision": decision,
            "requested_model": model,
            "requested_provider": _routing.provider_for_model(model),
            "cross_forward": None,
            "revert": None,
            "applied": False,
        }
        if decision.get("provider") == state["requested_provider"]:
            if routing_adapter.apply_same_provider(str(decision["model"])):
                state["applied"] = True
                state["revert"] = (
                    lambda: routing_adapter.apply_same_provider(model)
                )
        elif allow_cross and routing_adapter.build_cross_forward is not None:
            cross = routing_adapter.build_cross_forward(decision)
            if cross is not None:
                state["applied"] = True
                state["cross_forward"] = cross
        return state if state["applied"] else None
    except Exception:  # noqa: BLE001
        LOGGER.debug("routing prepare failed — keeping requested model", exc_info=True)
        return None


def _routed_forward_sync(
    state: dict[str, Any], forward: Callable[[], Any]
) -> Any:
    """Run the routed call; fall back to the requested model on failure.

    Fail-open contract: a routing swap must never make a call fail
    that would otherwise have succeeded. Any ``Exception`` from the
    routed attempt reverts the swap and re-runs the original forward —
    exactly what would have happened with routing off. Non-Exception
    ``BaseException``s (KeyboardInterrupt, …) propagate untouched.
    """
    cross = state["cross_forward"]
    try:
        if cross is not None:
            return cross()
        return forward()
    except Exception:  # noqa: BLE001
        LOGGER.warning(
            "routed call on %s failed — retrying on the requested model %s",
            state["decision"].get("model"),
            state["requested_model"],
        )
        _unroute(state)
        return forward()


async def _routed_forward_async(
    state: dict[str, Any], forward: Callable[[], Any]
) -> Any:
    """Async sibling of :func:`_routed_forward_sync`.

    The cross-provider executor is synchronous httpx; parking it on a
    worker thread keeps the caller's event loop free (same rationale
    as the judge round-trips above).
    """
    cross = state["cross_forward"]
    try:
        if cross is not None:
            return await asyncio.to_thread(cross)
        return await forward()
    except Exception:  # noqa: BLE001
        LOGGER.warning(
            "routed call on %s failed — retrying on the requested model %s",
            state["decision"].get("model"),
            state["requested_model"],
        )
        _unroute(state)
        return await forward()


def _unroute(state: dict[str, Any]) -> None:
    """Revert an applied swap so the retry runs on the requested model."""
    state["applied"] = False
    revert = state.get("revert")
    if revert is not None:
        try:
            revert()
        except Exception:  # noqa: BLE001
            LOGGER.debug("routing revert failed", exc_info=True)


def _stamp_route(ev: dict[str, Any], state: dict[str, Any]) -> None:
    """Record the applied swap on the audit event.

    ``ev["model"]`` flips to the SERVED model (cost math, per-model
    rollups, and provider attribution all read it); the requested side
    lands on the additive routing fields. The signed cost delta is
    computed at ingest from real token usage — the SDK never claims a
    savings figure the backend can't verify.
    """
    decision = state["decision"]
    ev["model"] = decision.get("model")
    ev["requested_model"] = state["requested_model"]
    ev["requested_provider"] = state["requested_provider"]
    ev["routing_applied"] = True
    ev["routing_direction"] = decision.get("direction")
    ev["routing_reason"] = decision.get("reason")
    # Structured decision factors from /v1/sdk/route — echoed
    # verbatim; the backend whitelist-validates at ingest. Powers
    # the dashboard's "Why this model?" transparency panel.
    ev["routing_factors"] = decision.get("factors")


def _run_route_quality_probe(
    *,
    trace_id: str,
    requested_model: str,
    served_model: str,
    requested_tier: int | None,
    served_tier: int | None,
    prompt_preview: str,
    answer_text: str,
) -> None:
    """Score a routed downgrade's answer and land the verdict. Never raises.

    Runs on a daemon thread — the customer's call has already returned,
    so nothing here touches their latency. The raw answer is
    label-redacted HERE (off the hot path) before it leaves the
    process; the platform's judge only ever sees the redacted preview
    (compliance rule 1). The verdict is enqueued as a ``routing.quality``
    event that the backend stamps onto the matching row by ``trace_id``.
    """
    try:
        from egisai import _backend

        answer_preview = _safe_text_preview(answer_text) or ""
        if not answer_preview.strip():
            return
        resp = _backend.route_quality(
            requested_model=requested_model,
            served_model=served_model,
            prompt_preview=prompt_preview,
            answer_preview=answer_preview,
            requested_tier=requested_tier,
            served_tier=served_tier,
        )
        if not resp:
            return
        quality = resp.get("quality")
        if not quality:
            return
        enqueue(
            {
                "kind": "routing.quality",
                "trace_id": trace_id,
                "routing_quality": quality,
                "routing_quality_score": resp.get("score"),
            }
        )
    except Exception:  # noqa: BLE001 — measuring quality never breaks
        LOGGER.debug("route quality probe failed", exc_info=True)


def _maybe_probe_route_quality(
    *,
    ev: dict[str, Any],
    route_state: dict[str, Any],
    response: Any,
    payload: Any,
    extract_output_signals: ExtractOutputSignals | None,
) -> None:
    """Spawn an off-hot-path quality probe for a routed downgrade.

    Sampled per the handshake rate (``_routing.should_sample_quality``)
    so the feature is free until an operator opts in. Only downgrades
    are probed — an upgrade already spent more for quality, so there's
    nothing to second-guess. Best-effort and fully fail-open: any
    problem here leaves the row's quality columns NULL.
    """
    try:
        if extract_output_signals is None:
            return
        decision = route_state.get("decision") or {}
        if decision.get("direction") != "downgrade":
            return
        trace_id = ev.get("trace_id")
        if not trace_id:
            return
        from egisai import _routing

        if not _routing.should_sample_quality():
            return
        try:
            signals = extract_output_signals(response, payload)
            answer_text = signals[0] if signals else ""
        except Exception:  # noqa: BLE001
            answer_text = ""
        if not answer_text or not answer_text.strip():
            return
        factors = decision.get("factors") or {}
        threading.Thread(
            target=_run_route_quality_probe,
            kwargs={
                "trace_id": str(trace_id),
                "requested_model": route_state["requested_model"],
                "served_model": str(decision.get("model") or ""),
                "requested_tier": factors.get("requested_tier"),
                "served_tier": factors.get("served_tier"),
                "prompt_preview": ev.get("prompt_preview") or "",
                "answer_text": answer_text,
            },
            daemon=True,
            name="egisai-route-quality",
        ).start()
    except Exception:  # noqa: BLE001
        LOGGER.debug("route quality scheduling failed", exc_info=True)


def _resolve_and_scope_identity(payload: Any) -> Any:
    """Resolve the agent identity and (if non-stack) push it.

    Returns a context manager that pops the identity on exit. When
    the resolver already found a pre-pushed identity (parent framework
    patch is in scope), or the resolved tier doesn't push (stack /
    class / hash / app — those are per-call only), we return a
    no-op context.

    Called BEFORE the policy phase so:
      * ``_active_agent_id`` reads the right identity inside scoped
        rules (closes the policy-attribution gap that existed pre-0.17).
      * Inner nested ``gate_call``s in the same task see the same
        identity instead of re-deriving from their own (often empty)
        payload.
    """
    from contextlib import nullcontext

    from egisai._auto_agent import identity_scope as _scope
    from egisai._config import get_config_optional

    cfg = get_config_optional()
    hints = getattr(cfg, "auto_stack_hints", "loose") if cfg else "loose"
    record = resolve_identity(payload, auto_stack_hints=hints)
    if record is None or not record.push_to_stack:
        return nullcontext(record)
    return _scope(record)


def gate_call(
    *,
    source: str,
    target: str,
    model: str,
    prompt_text: str,
    stream: bool,
    payload: Any,
    stub_factory: Callable[[PolicyDecision, str, str], Any] | None = None,
    extract_usage: ExtractUsage | None = None,
    extract_output_signals: ExtractOutputSignals | None = None,
    emit_tool_call_steps: bool = False,
    routing_adapter: Any = None,
    call_kwargs: dict[str, Any] | None = None,
    forward_reads_payload: bool = False,
    forward: Callable[[], Any],
) -> Any:
    """Run the gate around a single synchronous model call.

    ``forward`` is a zero-arg callable invoking the original
    function; it runs only on allow / sanitize verdicts. Events are
    recorded as a step under the current Run (auto-opened when no
    framework wrap above us is hosting one).

    Output-side policies (``deny_tool_call``, ``deny_mcp_call``,
    ``deny_output_regex``, output-side ``semantic_guard``) run
    against the response when ``extract_output_signals`` is
    provided.

    ``emit_tool_call_steps`` (default ``False``) opts a framework
    into the multi-step waterfall: when the model's response carries
    tool calls and the call wasn't refused, one extra ``tool_call``
    step is appended per tool the model invoked. This is the visual
    that turns the dashboard timeline into a clear
    ``request -> [policy] -> model -> [policy] -> tool -> [policy]
    -> model -> ...`` sequence instead of a single opaque model
    row. Synchronous patches (OpenAI Chat / Responses) pass
    ``True`` here. Agentic-subprocess patches (claude_agent_sdk)
    already emit their own per-tool steps inline as ToolUseBlocks
    stream in.

    Identity resolution runs FIRST (before policy) so scoped policy
    rules can match on the auto-detected agent — pre-0.17 only
    ``set_context(agent=…)`` callers benefited from scoped rules.
    """
    # Fail open when the SDK isn't initialized. A framework patch can
    # outlive its ``init()`` (e.g. ``shutdown()`` was called, or in a
    # test the config was reset while the monkeypatch stayed live). In
    # that state the gate has no policies, no logger, and no config to
    # build an event from — governing is impossible, so we MUST let the
    # user's call through untouched rather than crash it. This upholds
    # the SDK's hard rule: "fail open, never break the user's call
    # path" (see sdk-design-philosophy). In normal use ``init()`` sets
    # the config before installing any patch, so this never trips.
    from egisai._config import get_config_optional

    if get_config_optional() is None:
        return forward()

    prev_source = get_source()
    prev_checked = get_policy_checked()

    if not prev_source:
        reset_trace()
    set_source(source)

    try:
        if prev_checked:
            return forward()

        with _resolve_and_scope_identity(payload):
            return _gate_call_inner(
                source=source,
                target=target,
                model=model,
                prompt_text=prompt_text,
                stream=stream,
                payload=payload,
                stub_factory=stub_factory,
                extract_usage=extract_usage,
                extract_output_signals=extract_output_signals,
                emit_tool_call_steps=emit_tool_call_steps,
                routing_adapter=routing_adapter,
                call_kwargs=call_kwargs,
                forward_reads_payload=forward_reads_payload,
                forward=forward,
            )
    finally:
        set_source(prev_source)


def _gate_call_inner(
    *,
    source: str,
    target: str,
    model: str,
    prompt_text: str,
    stream: bool,
    payload: Any,
    stub_factory: Callable[[PolicyDecision, str, str], Any] | None,
    extract_usage: ExtractUsage | None,
    extract_output_signals: ExtractOutputSignals | None,
    emit_tool_call_steps: bool,
    forward: Callable[[], Any],
    routing_adapter: Any = None,
    call_kwargs: dict[str, Any] | None = None,
    forward_reads_payload: bool = False,
) -> Any:
    """Body of ``gate_call`` after identity has been resolved + pushed.

    We only reach this helper when ``prev_checked`` was False on the
    outer ``gate_call``; the outer's `prev_source` is reset by *its*
    try/finally so we don't manage it here.
    """
    ev = _build_input_event(
        source=source,
        target=target,
        model=model,
        prompt_text=prompt_text,
        stream=stream,
        payload=payload,
    )

    set_policy_checked(True)
    reset_policy_usage()
    step_started = time.monotonic()
    try:
        decision = _run_input_phase(
            source=source,
            target=target,
            model=model,
            prompt_text=prompt_text,
            stream=stream,
            ev=ev,
            attachments=tuple(extract_payload_attachments(payload)),
        )

        if decision.verdict == "block":
            ev["latency_ms"] = 0
            return _block_response(
                decision=decision,
                ev=ev,
                model=model,
                stub_factory=stub_factory,
                step_started=step_started,
            )

        if decision.verdict == "pending_approval":
            resumed = _handle_pending(
                decision=decision,
                ev=ev,
                model=model,
                surface="model",
                stub_factory=stub_factory,
                step_started=step_started,
            )
            if resumed is not _APPROVAL_PROCEED:
                return resumed

        if decision.verdict == "sanitize":
            if not _apply_sanitization(
                decision=decision,
                payload=payload,
                ev=ev,
                call_kwargs=call_kwargs,
                forward_reads_payload=forward_reads_payload,
            ):
                block = _sanitize_unenforceable_block(decision)
                _restamp_input_decision(ev, block)
                ev["latency_ms"] = 0
                return _block_response(
                    decision=block,
                    ev=ev,
                    model=model,
                    stub_factory=stub_factory,
                    step_started=step_started,
                )

        # Smart Model Routing — after sanitization (the decision
        # service only ever sees the redacted preview), before the
        # forward. Fully fail-open; see ``_prepare_route``.
        route_state = _prepare_route(
            ev=ev,
            model=model,
            stream=stream,
            payload=payload,
            routing_adapter=routing_adapter,
        )

        model_started = time.monotonic()
        try:
            if route_state is not None:
                response = _routed_forward_sync(route_state, forward)
            else:
                response = forward()
        except BaseException:
            ev["latency_ms"] = int((time.monotonic() - model_started) * 1000)
            ev["error"] = "call failed"
            _dispatch_step(ev, started_at=step_started, kind="model_call")
            raise
        ev["latency_ms"] = int((time.monotonic() - model_started) * 1000)
        served_model = model
        if route_state is not None and route_state["applied"]:
            _stamp_route(ev, route_state)
            served_model = str(route_state["decision"].get("model") or model)
        _stamp_usage(ev, response, extract_usage)

        output_decision = _run_output_phase(
            response=response,
            payload=payload,
            source=source,
            target=target,
            model=served_model,
            stream=stream,
            extract_output_signals=extract_output_signals,
            ev=ev,
        )
        if (
            output_decision is not None
            and output_decision.verdict == "pending_approval"
        ):
            resumed = _handle_pending(
                decision=output_decision,
                ev=ev,
                model=served_model,
                surface="model",
                stub_factory=stub_factory,
                step_started=step_started,
            )
            if resumed is not _APPROVAL_PROCEED:
                return resumed
            # Approved — let the response through as a normal allow.
            output_decision = None
        if output_decision is not None and output_decision.verdict == "sanitize":
            # Opt-in response redaction: mask the leak in place where we
            # have a safe mutation point, otherwise fall back to a block.
            if not stream and _redact_response_in_place(
                response, source, output_decision
            ):
                ev["response_decision"] = _decision_block(output_decision)
            else:
                output_decision = _coerce_sanitize_to_block(output_decision)
        if output_decision is not None and output_decision.verdict == "block":
            _stamp_output_block(ev, output_decision)
            return _block_response(
                decision=output_decision,
                ev=ev,
                model=served_model,
                stub_factory=stub_factory,
                step_started=step_started,
            )
        if output_decision is not None:
            ev["response_decision"] = _decision_block(output_decision)

        ev.setdefault("enforcement_status", ENFORCEMENT_ENFORCED)
        _dispatch_step(ev, started_at=step_started, kind="model_call")

        # Post-hoc routing quality — off-hot-path score of a routed
        # downgrade's answer. Sampled + best-effort; lands on the row
        # just dispatched, matched by trace_id.
        if route_state is not None and route_state.get("applied"):
            _maybe_probe_route_quality(
                ev=ev,
                route_state=route_state,
                response=response,
                payload=payload,
                extract_output_signals=extract_output_signals,
            )

        # Multi-step waterfall: if the framework opted in and the
        # model returned tool calls, append one ``tool_call`` step
        # per tool so the timeline reads ``model -> tool -> ...``
        # instead of collapsing the whole turn into a single box.
        # Synchronous patches (OpenAI) describe these as
        # ``enforced`` — the parent model_call's output policy
        # already had a chance to refuse the request before this
        # response left the gate. The per-tool emission only fires
        # when a Run is open above us (framework wrap like
        # ``Runner.run``); raw ``client.chat.completions.create()``
        # without an agent wrap falls through to the legacy
        # one-event path which the backend synthesises into a
        # one-step Run on ingest.
        if emit_tool_call_steps and extract_output_signals is not None:
            _dispatch_per_tool_steps(
                response=response,
                payload=payload,
                source=source,
                target=target,
                model=served_model,
                stream=stream,
                extract_output_signals=extract_output_signals,
                ev_template=ev,
                enforcement_status=ENFORCEMENT_ENFORCED,
            )
        return response
    finally:
        # Outer `gate_call` guaranteed prev_checked was False
        # (we returned early otherwise), so reset to False here.
        set_policy_checked(False)


async def async_gate_call(
    *,
    source: str,
    target: str,
    model: str,
    prompt_text: str,
    stream: bool,
    payload: Any,
    stub_factory: Callable[[PolicyDecision, str, str], Any] | None = None,
    extract_usage: ExtractUsage | None = None,
    extract_output_signals: ExtractOutputSignals | None = None,
    emit_tool_call_steps: bool = False,
    routing_adapter: Any = None,
    call_kwargs: dict[str, Any] | None = None,
    forward_reads_payload: bool = False,
    forward: Callable[[], Any],
) -> Any:
    """Async sibling of ``gate_call`` — same semantics, awaits ``forward()``."""
    # Fail open when the SDK isn't initialized — see the sync
    # ``gate_call`` for the full rationale.
    from egisai._config import get_config_optional

    if get_config_optional() is None:
        return await forward()

    prev_source = get_source()
    prev_checked = get_policy_checked()

    if not prev_source:
        reset_trace()
    set_source(source)

    try:
        if prev_checked:
            return await forward()

        with _resolve_and_scope_identity(payload):
            return await _async_gate_call_inner(
                source=source,
                target=target,
                model=model,
                prompt_text=prompt_text,
                stream=stream,
                payload=payload,
                stub_factory=stub_factory,
                extract_usage=extract_usage,
                extract_output_signals=extract_output_signals,
                emit_tool_call_steps=emit_tool_call_steps,
                routing_adapter=routing_adapter,
                call_kwargs=call_kwargs,
                forward_reads_payload=forward_reads_payload,
                forward=forward,
            )
    finally:
        set_source(prev_source)


async def _async_gate_call_inner(
    *,
    source: str,
    target: str,
    model: str,
    prompt_text: str,
    stream: bool,
    payload: Any,
    stub_factory: Callable[[PolicyDecision, str, str], Any] | None,
    extract_usage: ExtractUsage | None,
    extract_output_signals: ExtractOutputSignals | None,
    emit_tool_call_steps: bool,
    forward: Callable[[], Any],
    routing_adapter: Any = None,
    call_kwargs: dict[str, Any] | None = None,
    forward_reads_payload: bool = False,
) -> Any:
    """Body of ``async_gate_call`` after identity has been resolved + pushed."""
    ev = _build_input_event(
        source=source,
        target=target,
        model=model,
        prompt_text=prompt_text,
        stream=stream,
        payload=payload,
    )

    set_policy_checked(True)
    reset_policy_usage()
    step_started = time.monotonic()
    try:
        # Async gate hot-path: ``_run_input_phase`` ultimately calls
        # ``SemanticBlocker.check()`` which is a *blocking* httpx
        # round-trip to ``/v1/sdk/judge``. Calling it directly from
        # an asyncio coroutine pins the entire event loop until the
        # judge responds (median ~500 ms, P99 several seconds), so
        # *every other* concurrent request on the same loop —
        # tools, websockets, queue consumers, framework keep-alives
        # — stalls. ``asyncio.to_thread`` parks the synchronous body
        # on a worker thread; Python 3.9+ propagates the current
        # ContextVar snapshot (identity record, source, policy
        # usage accumulator, init-latency accumulator) into the
        # worker so behavior is byte-identical to a direct call.
        # We don't propagate ContextVar **writes** back to the
        # parent task — that's fine because every accumulator we
        # care about is read inside the same phase that wrote it,
        # and the audit ``ev`` dict is mutated in place (dict
        # references survive thread boundaries).
        decision = await asyncio.to_thread(
            _run_input_phase,
            source=source,
            target=target,
            model=model,
            prompt_text=prompt_text,
            stream=stream,
            ev=ev,
            attachments=tuple(extract_payload_attachments(payload)),
        )

        if decision.verdict == "block":
            ev["latency_ms"] = 0
            return _block_response(
                decision=decision,
                ev=ev,
                model=model,
                stub_factory=stub_factory,
                step_started=step_started,
            )

        if decision.verdict == "pending_approval":
            # The hold poll is a blocking sleep/HTTP loop; park it on a
            # worker thread so the event loop stays free while a human
            # decides (same posture as the judge round-trip above).
            resumed = await asyncio.to_thread(
                _handle_pending,
                decision=decision,
                ev=ev,
                model=model,
                surface="model",
                stub_factory=stub_factory,
                step_started=step_started,
            )
            if resumed is not _APPROVAL_PROCEED:
                return resumed

        if decision.verdict == "sanitize":
            if not _apply_sanitization(
                decision=decision,
                payload=payload,
                ev=ev,
                call_kwargs=call_kwargs,
                forward_reads_payload=forward_reads_payload,
            ):
                block = _sanitize_unenforceable_block(decision)
                _restamp_input_decision(ev, block)
                ev["latency_ms"] = 0
                return _block_response(
                    decision=block,
                    ev=ev,
                    model=model,
                    stub_factory=stub_factory,
                    step_started=step_started,
                )

        # Smart Model Routing — see the sync sibling. The decision
        # round-trip is a blocking httpx call, so it's parked on a
        # worker thread to keep the event loop free (same posture as
        # the judge calls above).
        route_state: dict[str, Any] | None = None
        if routing_adapter is not None:
            route_state = await asyncio.to_thread(
                _prepare_route,
                ev=ev,
                model=model,
                stream=stream,
                payload=payload,
                routing_adapter=routing_adapter,
            )

        model_started = time.monotonic()
        try:
            if route_state is not None:
                response = await _routed_forward_async(route_state, forward)
            else:
                response = await forward()
        except BaseException:
            ev["latency_ms"] = int((time.monotonic() - model_started) * 1000)
            ev["error"] = "call failed"
            _dispatch_step(ev, started_at=step_started, kind="model_call")
            raise
        ev["latency_ms"] = int((time.monotonic() - model_started) * 1000)
        served_model = model
        if route_state is not None and route_state["applied"]:
            _stamp_route(ev, route_state)
            served_model = str(route_state["decision"].get("model") or model)
        _stamp_usage(ev, response, extract_usage)

        # Same to_thread wrap as the input phase — output-side
        # ``semantic_guard`` rules also issue a blocking judge
        # HTTP call, so we keep the event loop free here too.
        output_decision = await asyncio.to_thread(
            _run_output_phase,
            response=response,
            payload=payload,
            source=source,
            target=target,
            model=served_model,
            stream=stream,
            extract_output_signals=extract_output_signals,
            ev=ev,
        )
        if (
            output_decision is not None
            and output_decision.verdict == "pending_approval"
        ):
            resumed = _handle_pending(
                decision=output_decision,
                ev=ev,
                model=served_model,
                surface="model",
                stub_factory=stub_factory,
                step_started=step_started,
            )
            if resumed is not _APPROVAL_PROCEED:
                return resumed
            # Approved — let the response through as a normal allow.
            output_decision = None
        if output_decision is not None and output_decision.verdict == "sanitize":
            # Opt-in response redaction: mask the leak in place where we
            # have a safe mutation point, otherwise fall back to a block.
            if not stream and _redact_response_in_place(
                response, source, output_decision
            ):
                ev["response_decision"] = _decision_block(output_decision)
            else:
                output_decision = _coerce_sanitize_to_block(output_decision)
        if output_decision is not None and output_decision.verdict == "block":
            _stamp_output_block(ev, output_decision)
            return _block_response(
                decision=output_decision,
                ev=ev,
                model=served_model,
                stub_factory=stub_factory,
                step_started=step_started,
            )
        if output_decision is not None:
            ev["response_decision"] = _decision_block(output_decision)

        ev.setdefault("enforcement_status", ENFORCEMENT_ENFORCED)
        _dispatch_step(ev, started_at=step_started, kind="model_call")

        # Post-hoc routing quality — async sibling of the sync path.
        # The probe itself runs on its own daemon thread, so there's
        # no event-loop cost here beyond the sampling check.
        if route_state is not None and route_state.get("applied"):
            _maybe_probe_route_quality(
                ev=ev,
                route_state=route_state,
                response=response,
                payload=payload,
                extract_output_signals=extract_output_signals,
            )

        # Multi-step waterfall — async sibling of the same per-tool
        # emission the sync path runs. See ``_gate_call_inner``.
        if emit_tool_call_steps and extract_output_signals is not None:
            _dispatch_per_tool_steps(
                response=response,
                payload=payload,
                source=source,
                target=target,
                model=served_model,
                stream=stream,
                extract_output_signals=extract_output_signals,
                ev_template=ev,
                enforcement_status=ENFORCEMENT_ENFORCED,
            )
        return response
    finally:
        # Outer `async_gate_call` guaranteed prev_checked was
        # False (it returned early otherwise), so reset to False.
        set_policy_checked(False)
