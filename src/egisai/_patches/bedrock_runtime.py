"""Identity + governance patch for AWS Bedrock's Converse API.

Bedrock is unique among the supported providers because it uses
boto3, not a vendor SDK. The ``bedrock-runtime`` client exposes
``converse`` / ``converse_stream`` — both take a ``system=`` list of
``{"text": "..."}`` blobs plus ``toolConfig`` and ``modelId``.

This patch:
  * Hooks ``boto3.client("bedrock-runtime")``'s ``converse`` and
    ``converse_stream`` methods at instantiation time (boto3 generates
    these methods dynamically from the service model, so we patch the
    client *instance* the first time the user constructs one).
  * Derives an identity hash from
    ``(system_text, sorted_tool_names, modelId)`` — Tier 5 path
    because Converse doesn't carry an agent name.
  * Forwards through ``gate_call`` so policies still fire.

Import-guarded on boto3; fail-open.
"""

from __future__ import annotations

import logging
from typing import Any

from egisai._auto_agent import (
    _derive_identity_from_system,
    _hash_bundle,
    canonicalize_identity_text,
)
from egisai._evaluator import extract_anthropic_prompt
from egisai._output_signals import extract_bedrock_converse
from egisai._patches import has_module
from egisai._patches._common import gate_call

LOGGER = logging.getLogger("egisai.patches.bedrock_runtime")

FRAMEWORK_SOURCE = "framework:bedrock_runtime"


def _system_text(system_arg: Any) -> str:
    if isinstance(system_arg, list):
        chunks = []
        for s in system_arg:
            if isinstance(s, dict):
                t = s.get("text")
                if isinstance(t, str):
                    chunks.append(t)
        return "\n".join(chunks).strip()
    if isinstance(system_arg, str):
        return system_arg.strip()
    return ""


def _tool_names(tool_config: Any) -> list[str]:
    if not isinstance(tool_config, dict):
        return []
    tools = tool_config.get("tools") or []
    names: list[str] = []
    for t in tools:
        if isinstance(t, dict):
            spec = t.get("toolSpec") or {}
            n = spec.get("name")
            if isinstance(n, str):
                names.append(n)
    return sorted(names)


def _extract_usage(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        return {}
    usage = response.get("usage") or {}
    return {
        "tokens_in": usage.get("inputTokens"),
        "tokens_out": usage.get("outputTokens"),
    }


def _make_call(orig: Any, model_id: str, kwargs: dict) -> Any:
    system_text = _system_text(kwargs.get("system"))
    tools = _tool_names(kwargs.get("toolConfig"))
    messages = kwargs.get("messages") or []

    # Pre-resolve a Tier 5-style identity from the composite bundle.
    # We don't directly push it here; the gate's resolver does the
    # push when it walks the tiers. Computing the digest upfront
    # would only help if we wanted to short-circuit Tier 5 — for
    # the Converse API, Tier 5 IS the right path (and since Identity
    # v2 it hashes the model-masked canonical prompt, so switching
    # ``modelId`` never forks the agent). ``model_id`` is therefore
    # deliberately NOT in this bundle any more.
    bundle = (
        "bedrock_runtime",
        canonicalize_identity_text(system_text) if system_text else "",
        tuple(tools),
    )
    digest = _hash_bundle(bundle)

    if system_text:
        _, display_name = _derive_identity_from_system(system_text)
    else:
        display_name = f"bedrock-{model_id[:24]}"

    # Bedrock dictionaries use camelCase. We translate to the
    # gate's expected payload shape so prompt extraction picks up
    # both system + messages.
    prompt_text = extract_anthropic_prompt(messages, system_text)
    payload = {
        "messages": messages,
        "system": system_text,
        "tools": kwargs.get("toolConfig"),
        # Stamp the structural digest on the payload so a future
        # Bedrock-specific resolver tier can short-circuit. Current
        # resolver ignores unknown keys.
        "_bedrock_identity_hash": digest,
        "_bedrock_identity_name": display_name,
    }
    return gate_call(
        source="bedrock_runtime",
        target="bedrock.converse",
        model=model_id,
        prompt_text=prompt_text,
        stream=False,
        payload=payload,
        extract_usage=_extract_usage,
        # Output-side enforcement: deny_tool_call / deny_output_regex /
        # output semantic_guard fire against the assistant turn so a
        # Bedrock-hosted model can't return PII or invoke a denylisted
        # tool without the gate seeing it. Without this, the gate's
        # output phase short-circuits (extractor=None) and policies
        # silently skip post-model.
        extract_output_signals=extract_bedrock_converse,
        # Multi-step waterfall: one ``tool_call`` step per ``toolUse``
        # block in the Bedrock Converse response. Mirrors the OpenAI /
        # Anthropic / Gemini patches so the dashboard timeline reads
        # consistently across all direct LLM providers.
        emit_tool_call_steps=True,
        call_kwargs=kwargs,
        forward=lambda: orig(**kwargs),
    )


def _wrap_converse(orig: Any) -> Any:
    """Wrap ``client.converse`` for one Bedrock client instance."""

    def wrapped(**kwargs: Any) -> Any:
        model_id = str(kwargs.get("modelId") or "unknown")
        return _make_call(orig, model_id, kwargs)

    wrapped.__egisai_wrapped__ = True  # type: ignore[attr-defined]
    return wrapped


def _wrap_converse_stream(orig: Any) -> Any:
    """Wrap ``client.converse_stream`` for one Bedrock client instance."""

    def wrapped(**kwargs: Any) -> Any:
        model_id = str(kwargs.get("modelId") or "unknown")
        return _make_call(orig, model_id, dict(kwargs, _bedrock_stream=True))

    wrapped.__egisai_wrapped__ = True  # type: ignore[attr-defined]
    return wrapped


def patch_client_instance(client: Any) -> None:
    """Patch a single boto3 ``bedrock-runtime`` client in-place.

    Called by the ``boto3.client`` factory wrapper below. Idempotency
    is provided by the ``__egisai_wrapped__`` sentinel set on the
    wrapper function: if a client's ``converse`` already carries that
    attribute we skip re-wrapping it. A previous version of this
    helper also tracked patched objects in a module-level
    ``set[int]`` keyed by ``id(client)``, but CPython recycles
    object ids the moment an instance is GC'd; under pytest, the
    next test's freshly-allocated client could land on a recycled
    id, the set would think it was already patched, and the gate
    would be silently bypassed. The sentinel-attribute path is
    sufficient AND immune to id reuse, so the set is gone.
    """
    if hasattr(client, "converse") and not getattr(
        client.converse, "__egisai_wrapped__", False
    ):
        client.converse = _wrap_converse(client.converse)
    if hasattr(client, "converse_stream") and not getattr(
        client.converse_stream, "__egisai_wrapped__", False
    ):
        client.converse_stream = _wrap_converse_stream(client.converse_stream)


def apply() -> bool:
    if not has_module("boto3"):
        return False
    try:
        import boto3  # type: ignore[import-not-found,import-untyped]
    except Exception:  # noqa: BLE001
        return False
    if getattr(boto3.client, "__egisai_wrapped__", False):
        return True
    _orig_client = boto3.client

    def wrapped_client(*args: Any, **kwargs: Any) -> Any:
        client = _orig_client(*args, **kwargs)
        service_name = args[0] if args else kwargs.get("service_name")
        if service_name in ("bedrock-runtime",):
            patch_client_instance(client)
        return client

    wrapped_client.__egisai_wrapped__ = True  # type: ignore[attr-defined]
    boto3.client = wrapped_client  # type: ignore[assignment]
    return True
