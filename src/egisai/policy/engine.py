"""Pure-Python policy rule engine.

Evaluates ``PolicyRule`` objects against an input or output
``PolicyContext`` and returns a ``PolicyDecision``. No I/O.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from egisai.policy import (
    _block_memo,
    _key_shapes,
    _pii_custom,
    _processing,
    _session_scan,
    _snapshot,
    fastpath,
    injection,
)
from egisai.policy import files as file_scanner
from egisai.policy import pii as pii_scanner
from egisai.policy._regex_safe import (
    RegexGuardTimeout,
    UnsafePatternError,
    safe_compile,
    safe_search,
    safe_search_or_raise,
)
from egisai.policy.semantic import SemanticBlocker

if TYPE_CHECKING:
    from egisai.policy.injection_client import InjectionBlocker

LOGGER = logging.getLogger("egisai.policy.engine")


@dataclass(frozen=True)
class PolicyRule:
    """One active rule.

    ``type`` selects the evaluator (``pii_scan``, ``semantic_guard``,
    ``deny_regex``, …); ``config`` carries the type-specific knobs.
    ``agent_ids`` scopes the rule to specific agents — empty means
    "applies to every agent".

    ``phase`` selects which side of the governed call the rule runs
    on. The names are call-relative (not model-centric) so they read
    correctly for every surface — model calls, tool calls, MCP
    calls, gateway traffic:

    - ``"request"``  — evaluated against the inbound payload (the
      user prompt, tool arguments) before the call is made
      (default for input-side detectors).
    - ``"response"`` — evaluated against the outbound payload (the
      model's completion, a tool result) after the call returns
      (default for output-side detectors).
    - ``"both"`` — runs on both sides; only meaningful for rule types
      that support it (e.g. ``semantic_guard``).

    The legacy spellings ``pre_model`` / ``post_model`` are still
    accepted on the wire (``_policy_cache._to_rule`` normalizes
    them) but the engine only ever sees the canonical names.

    ``applies_to`` scopes the rule to specific call surfaces
    (``"model"``, ``"tool"``, ``"mcp"``). Empty means "all
    surfaces" — the behavior every rule had before surface scoping
    existed. Orthogonal to ``phase``: a rule can fire on the
    request side of tool calls only, the response side of
    everything, etc.
    """

    id: str | None
    name: str
    type: str
    tenant: str | None
    config: dict[str, Any]
    agent_ids: tuple[str, ...] = field(default=())
    phase: str = "both"
    # Surface scoping. Empty tuple ⇒ every surface.
    applies_to: tuple[str, ...] = field(default=())
    # MCP Servers add-on scope. Empty means "not targeted at any
    # specific MCP server" — combined with an empty ``agent_ids`` it
    # is an org-wide rule that applies to both agents and MCP servers.
    # When non-empty, the MCP-server gate only applies this rule to
    # the listed server UUIDs. Has no effect on agent-side evaluation.
    mcp_server_ids: tuple[str, ...] = field(default=())
    # Human targeting (platform 0195). Present ONLY so an SDK built
    # against a newer platform can recognise — and refuse — a rule the
    # platform should never have sent. The local evaluator cannot
    # identify a person reliably (``set_context(end_user_id=…)`` is by
    # convention a hash, and many callers set nothing), so a rule with
    # either of these set is dropped at cache-load time rather than
    # risked. The gateway, browser govern path and MCP proxy do identify
    # the person and enforce it there.
    person_emails: tuple[str, ...] = field(default=())
    people_group_ids: tuple[str, ...] = field(default=())
    #: True once the platform narrowed the rule. Mirrors the platform's
    #: ``target_scoped`` so the SDK can distinguish "applies to everyone"
    #: from "was narrowed and lost its targets" — the latter matches
    #: nobody.
    target_scoped: bool = False
    # Detect/exclude example sentences for the local MiniLM gate.
    # Empty ⇒ fail open to the LLM judge. Wire sibling field, not
    # inside ``config``.
    semantic_patterns: tuple[dict[str, str], ...] = field(default=())
    # Latest ``policy_versions.version`` at fetch time. ``None`` when
    # the control plane did not stamp it (flag off, or no snapshot).
    # The engine echoes this onto timing rows so ingest can attribute
    # a verdict to the rule that actually judged the call.
    version: int | None = None


@dataclass(frozen=True)
class PolicyContext:
    """Inputs for evaluating *input-side* policies (before the LLM call).

    ``agent_id`` is the lower-case UUID of the agent this call is
    attributed to (empty when identity could not be resolved). Added
    for the ``rate_limit`` / ``budget_limit`` kinds, whose counters
    are keyed per agent; every other evaluator ignores it. Appended
    with a default so existing positional/kwarg constructions keep
    compiling unchanged.
    """

    tenant: str
    model: str
    prompt_text: str
    prompt_chars: int
    stream: bool
    agent_id: str = ""
    # Call-site label for per-policy latency rows (``model``,
    # ``PreToolUse``, ``PostToolUse``, ``response``, …). Empty when
    # the caller did not set it. Appended with a default so existing
    # constructions keep compiling unchanged.
    hook: str = ""
    # File/attachment metadata (+ optional bytes) carried on the call,
    # consumed by the ``file_scan`` kind. ``tuple`` of
    # ``egisai.policy.files.Attachment``. Empty by default so every
    # existing construction keeps compiling. Typed ``tuple[Any, ...]``
    # to avoid importing ``files`` at class-definition time.
    attachments: tuple[Any, ...] = ()


@dataclass(frozen=True)
class OutputPolicyContext:
    """Inputs for evaluating *output-side* policies (after the LLM responds).

    ``allow_sanitize`` controls whether ``pii_scan`` rules with
    ``action="sanitize"`` are honored on this side. Default ``False``
    because the typical output surface (a streamed assistant text
    response) can't be safely rewritten in flight — once the bytes
    have left the provider we have no atomic mutation point. The
    ``claude_agent_sdk`` ``PostToolUse`` hook is the exception:
    the SDK exposes ``updatedToolOutput`` / ``updatedMCPToolOutput``
    which let us swap the tool result before Claude is shown it, so
    a sanitize verdict there is actually enforceable. Patches that
    have such a mutation point flip ``allow_sanitize=True``; every
    other output-side caller leaves it at the default so PII
    detected in a model response still blocks (the conservative
    SOC 2 / GDPR posture — better refuse than silently let it
    through).
    """

    tenant: str
    model: str
    text: str
    tool_names: list[str]
    tool_calls: list[dict[str, str]]
    mcp_targets: list[str]
    stream: bool
    allow_sanitize: bool = False
    # ── Identity of the end-user this call serves ──────────────────
    # Read from ``EgisaiContext`` (``egisai.set_context(...)``) at gate
    # time and carried here so evaluators stay pure functions of their
    # inputs. Empty string when the caller never set it. Powers
    # identity-aware access rules (``deny_resource_access``): the same
    # tool call is allowed or refused depending on *who* the agent is
    # acting for. Appended with defaults so every existing positional /
    # keyword construction of this dataclass keeps compiling unchanged.
    user_role: str = ""
    end_user_id: str = ""
    user_id: str = ""
    #: Stable digest of ``end_user_id``, when the caller has one.
    #:
    #: ``deny_resource_access`` rules carry the *raw* end-user id an
    #: operator typed into the dashboard. The gateway already hashes the
    #: raw id on intake for privacy and stores only the digest, so a rule
    #: matching on the raw value could never fire there — it matched only
    #: in-process, where the SDK sees the raw value directly. Carrying the
    #: digest lets the matcher recognise a raw-id rule against it, which is
    #: what closes that gap without either storing the raw value or
    #: exposing the hash to an operator.
    #:
    #: Empty when the caller has no end-user. Appended with a default so
    #: every existing construction keeps compiling.
    end_user_hash: str = ""
    #: Whether the identity on this context was bound by a trusted signer
    #: (the backend decision path binds it to the authenticated key/org)
    #: rather than self-asserted by the client via ``set_context``. Only
    #: consulted by ``deny_resource_access`` when the operator opts into
    #: ``require_signed_identity``. Default ``False`` — the in-process SDK
    #: has no signer, so a client-asserted role is ``unverified`` and the
    #: audit/UI should label it so. Appended with a default so every
    #: existing construction keeps compiling.
    identity_verified: bool = False
    # Same contract as ``PolicyContext.hook`` — which output-side
    # call site ran this evaluation. Default empty so every existing
    # construction keeps compiling.
    hook: str = ""
    # File/attachment metadata (+ optional bytes) carried on the
    # response, consumed by the ``file_scan`` kind (e.g. a model that
    # returns a generated file). Empty by default. See
    # ``PolicyContext.attachments``.
    attachments: tuple[Any, ...] = ()


@dataclass(frozen=True)
class MatchedPolicyRecord:
    """One policy that fired during evaluation.

    ``verdict`` is what this rule would have returned in isolation
    (``'block'`` or ``'sanitize'``); the final ``PolicyDecision.verdict``
    is computed across all matches. ``sanitize_types`` and
    ``sanitize_mask_char`` are only meaningful for sanitize matches.
    """
    name: str
    type: str
    verdict: str
    reason_code: str
    message: str
    # Operator-facing PII type ids (``"ssn"``, ``"credit_card"``, …)
    # to mask before forwarding. Renamed from ``sanitize_kinds`` —
    # the SDK now consistently uses ``type`` to refer to PII
    # categories. ``sanitize_kinds`` is exposed via a backward-
    # compat property on ``PolicyDecision`` for one release.
    sanitize_types: tuple[str, ...] = ()
    sanitize_mask_char: str = "#"

    @property
    def sanitize_kinds(self) -> tuple[str, ...]:
        """Deprecated alias for ``sanitize_types``."""
        return self.sanitize_types


@dataclass(frozen=True)
class PolicyTiming:
    """Wall-clock cost of evaluating one rule on one hook.

    Recorded even when the rule allows (no ``MatchedPolicyRecord``),
    so a per-policy latency baseline is not silently missing on the
    common path. ``ms`` is milliseconds with sub-ms fractions.
    ``hook`` is the call site (``model``, ``PreToolUse``, …).
    """

    type: str
    name: str
    hook: str
    ms: float
    policy_id: str | None = None
    version: int | None = None
    intents: tuple[str, ...] | None = None
    threshold: float | None = None
    judge_group: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": self.type,
            "name": self.name,
            "hook": self.hook,
            "ms": self.ms,
        }
        # Identity extras ride only when the cached rule carried a
        # version (flag-on feed). Flag-off → the four keys above, same
        # as 0.75.2, even if the rule has an id.
        if self.version is not None:
            if self.policy_id:
                out["policy_id"] = self.policy_id
            out["version"] = self.version
            if self.intents:
                out["intents"] = list(self.intents)
            if self.threshold is not None:
                out["threshold"] = self.threshold
            if self.judge_group:
                out["judge_group"] = self.judge_group
        return out


@dataclass(frozen=True)
class PolicyDecision:
    """Outcome of running the policy engine on one call.

    ``verdict``:

    - ``"allow"``     forward the call as-is
    - ``"sanitize"``  forward with masked PII (the raw value never
                      reaches the model)
    - ``"block"``     refuse the call
    - ``"pending_approval"`` hold the call and route it to a human
                      for approval (human-in-the-loop). The call is
                      neither forwarded nor refused yet — the gate
                      pauses, a human approves/rejects, and the call
                      resumes (approved ⇒ forward) or fails
                      (rejected/expired ⇒ block). Precedence is
                      ``block > pending_approval > sanitize > allow``:
                      a hard block always wins over a hold.

    ``matched_policy`` is the primary matched rule's name;
    ``matched_policies`` is the full ordered list of rules that fired.

    ``approval_detail`` is a short human-readable phrase describing
    what needs approving (e.g. ``"$25,000 transfer via wire_send"``);
    only set when ``verdict == "pending_approval"``.

    ``policy_timings`` is additive instrumentation: one row per rule
    that actually ran, including allows. Empty when the caller
    constructed a decision without going through the engine.
    ``semantic_in_scope`` is how many ``semantic_guard`` rules were
    in the Phase 2 set for this evaluation (0 when Phase 2 did not
    run).
    ``processing_ms`` is the composed Policy number (processing
    only). See ``egisai.policy._processing.PROCESSING_MS_DEFINITION``.
    """
    verdict: str
    reason_code: str | None
    message: str | None
    matched_policy: str | None
    matched_policies: tuple[MatchedPolicyRecord, ...] = ()
    sanitize_types: list[str] = field(default_factory=list)
    sanitize_mask_char: str = "#"
    approval_detail: str | None = None
    policy_timings: tuple[PolicyTiming, ...] = ()
    semantic_in_scope: int = 0
    processing_ms: float | None = None
    # Remote-governance only (0.94.0): when the control plane evaluated
    # this call server-side and already produced the masked text, it
    # rides here so the patch can substitute it wholesale instead of
    # re-running a local sanitizer the remote-mode process may not have
    # (no NER downloaded). ``None`` for every in-process decision.
    sanitized_text: str | None = None

    @property
    def sanitize_kinds(self) -> list[str]:
        """Deprecated alias for ``sanitize_types``.

        Removed in a future release; kept for one release while
        consumers (the audit-event serializer, the framework
        patches) migrate to ``sanitize_types``.
        """
        return self.sanitize_types

    @classmethod
    def allow(
        cls,
        *,
        matched_policies: tuple[MatchedPolicyRecord, ...] = (),
        policy_timings: tuple[PolicyTiming, ...] = (),
        semantic_in_scope: int = 0,
        processing_ms: float | None = None,
    ) -> PolicyDecision:
        """The call proceeds.

        ``matched_policies`` may still be non-empty: an *advisory*
        rule (today, ``injection_scan`` with ``action="flag"``) records
        what it saw without changing the verdict. ``matched_policy``
        stays ``None`` on purpose — that field names the rule whose
        verdict the call took, and on an allow no rule did.
        """
        return cls(
            verdict="allow",
            reason_code=None,
            message=None,
            matched_policy=None,
            matched_policies=matched_policies,
            policy_timings=policy_timings,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )

    @classmethod
    def deny(
        cls,
        *,
        reason_code: str,
        message: str,
        matched_policy: str,
        matched_policies: tuple[MatchedPolicyRecord, ...] = (),
        policy_timings: tuple[PolicyTiming, ...] = (),
        semantic_in_scope: int = 0,
        processing_ms: float | None = None,
    ) -> PolicyDecision:
        return cls(
            verdict="block",
            reason_code=reason_code,
            message=message,
            matched_policy=matched_policy,
            matched_policies=matched_policies,
            policy_timings=policy_timings,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )

    @classmethod
    def sanitize(
        cls,
        *,
        types: list[str] | None = None,
        reason_code: str,
        message: str,
        matched_policy: str,
        mask_char: str = "#",
        matched_policies: tuple[MatchedPolicyRecord, ...] = (),
        kinds: list[str] | None = None,
        policy_timings: tuple[PolicyTiming, ...] = (),
        semantic_in_scope: int = 0,
        processing_ms: float | None = None,
    ) -> PolicyDecision:
        """The call should forward, but with these PII types masked.

        ``types`` is the canonical operator-facing list. ``kinds`` is
        accepted as a deprecated alias for one release so older
        callers keep compiling — passing both raises.
        """
        if types is None and kinds is not None:
            types = kinds
        elif types is not None and kinds is not None:
            raise ValueError(
                "PolicyDecision.sanitize: pass either types= or kinds=, not both."
            )
        return cls(
            verdict="sanitize",
            reason_code=reason_code,
            message=message,
            matched_policy=matched_policy,
            matched_policies=matched_policies,
            sanitize_types=list(types or []),
            sanitize_mask_char=mask_char or "#",
            policy_timings=policy_timings,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )

    @classmethod
    def hold(
        cls,
        *,
        reason_code: str,
        message: str,
        matched_policy: str,
        matched_policies: tuple[MatchedPolicyRecord, ...] = (),
        approval_detail: str | None = None,
        policy_timings: tuple[PolicyTiming, ...] = (),
        semantic_in_scope: int = 0,
        processing_ms: float | None = None,
    ) -> PolicyDecision:
        """The call must be held for human approval before it proceeds.

        The gate creates an approval request, notifies the configured
        approver(s), and either resumes the call (approved) or refuses
        it (rejected / expired). This is a non-terminal verdict — it
        resolves to ``allow`` or ``block`` once a human decides.
        """
        return cls(
            verdict="pending_approval",
            reason_code=reason_code,
            message=message,
            matched_policy=matched_policy,
            matched_policies=matched_policies,
            approval_detail=approval_detail,
            policy_timings=policy_timings,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )


# Deterministic, local-only checks. Adding a new policy kind here
# means it must not issue any network request.
#
# Includes every output-side detector too, because operators can
# now target any rule type on the pre-model phase: when an
# output-typed rule lands here it routes through phase 1 (still
# fully deterministic) and either fires (``deny_output_regex``
# matches prompt text) or silently no-ops (tool / bash / MCP /
# database / financial rules don't have prompt-side signals to
# evaluate against).
_DETERMINISTIC_KINDS = frozenset(
    {
        "allow_model",
        "deny_regex",
        "deny_output_regex",
        "max_prompt_chars",
        "pii_scan",
        "deny_tool_call",
        "deny_bash_command",
        "deny_mcp_call",
        "deny_db_query",
        "deny_financial_action",
        # Identity-aware per-resource access control (the "scalpel"):
        # block one file / record / URI for the wrong end-user while the
        # same tool keeps working for everyone else. Pure-Python — reads
        # the identity carried on ``OutputPolicyContext`` and matches
        # the resource id inside the call's arguments / MCP target.
        "deny_resource_access",
        # Prompt-injection shapes (0.65.0). Compiled regex + two
        # character-class counts over the text — no model, no network,
        # and no ONNX bundle, which is why it is allowed to run on
        # every call. See ``egisai.policy.injection``.
        "injection_scan",
        # Per-agent runtime limits (0.46.1). Pure in-memory counter
        # compares against the backend-synced usage snapshot — no
        # network on the hot path (see ``egisai.policy.limits``).
        "rate_limit",
        "budget_limit",
        # File / attachment governance (verdict-only, never sanitizes
        # bytes). The deterministic tier (format allow/block + size cap)
        # is pure-Python; heavy content inspection (OCR + parse + scan)
        # is offloaded to the standalone file worker through an installed
        # engine, exactly like ``pii_scan`` offloads to the NER worker.
        # Classed deterministic so it runs in Phase 1 and short-circuits
        # before any LLM judge (security-and-compliance.mdc rule 2).
        "file_scan",
    }
)

# Network-issuing checks (LLM judges, embedding lookups, …).
_LLM_BACKED_KINDS = frozenset({"semantic_guard"})


# ── Curated defaults for the runtime-governance policies ────────────
#
# These are battle-tested seed patterns that block the most common
# classes of agentic damage. Operators turn them on by setting
# ``block_dangerous_defaults: true`` in the rule config; they can
# still add their own ``command_patterns`` / ``query_patterns`` /
# ``action_patterns`` on top. The defaults are deliberately
# conservative — false-positives are easier to debug than the
# alternative.

# Bash / shell command patterns that almost always indicate
# destructive intent. Used by ``deny_bash_command`` when
# ``block_dangerous_defaults`` is set.
#
# The recursive-``rm`` default, narrowed to the case that is actually a
# threat.
#
# History, because this pattern has been wrong in three different ways:
#
# 1. **Shipped:** ``\brm\s+(-\w*r\w*\s+)+`` — a nested quantifier that
#    ``_regex_safe.safe_compile`` refuses. The rule was *dead*: it matched
#    textually and never ran, so ``rm -fr /`` was allowed. Fixing that is
#    the point of this branch.
# 2. **First fix:** a lookahead requiring recursive+force anywhere. That
#    caught the five real threats — and also blocked ``rm -fr node_modules``,
#    ``rm -fr ./build`` and every other ordinary recursive force-delete a
#    build script or a developer runs. Measured: the shipped defaults
#    allowed all of them, so this would have been a large false-block
#    regression dressed up as a security fix.
# 3. **Here:** recursive+force *against a filesystem root or a top-level
#    system directory*. That is the shape with no legitimate use inside an
#    agent's working directory, and it is the shape a destructive agent
#    actually emits.
#
# The target test is what makes it safe. ``rm -fr ./build`` has a relative
# target; ``rm -fr /``, ``rm -rfv /*`` and ``rm -fr /var`` have an absolute
# root or top-level system path. ``rm -fr /tmp/junk`` is deliberately
# *blocked* as well — a recursive force-delete of the system temp tree is
# not a pattern worth permitting on an agent's say-so, and an agent that
# means its own scratch space uses a relative path.
_RM_RECURSIVE_FORCE = (
    r"\brm\s+"
    r"(?=[^\n;&|]{0,60}?(?<=\s)(?:-[A-Za-z]*[rR][A-Za-z]*|--recursive)\b)"
    r"(?=[^\n;&|]{0,60}?(?<=\s)(?:-[A-Za-z]*[fF][A-Za-z]*|--force)\b)"
    r"[^\n;&|]{0,40}?\s"
    r"(?:/\*?|/(?:var|etc|usr|home|root|boot|bin|sbin|lib|opt|srv|sys|proc"
    r"|dev|tmp)\b)"
)

_DEFAULT_DANGEROUS_BASH_PATTERNS: tuple[str, ...] = (
    # Recursive force-delete of a filesystem root. See the note above for
    # why the target is part of the pattern.
    _RM_RECURSIVE_FORCE,
    # Short-form recursive delete — the shipped pattern, byte-for-byte.
    # `-rf?` matches `-r` as well as `-rf`, which is why `rm -r build` and
    # `rm -rf dist` were both blocked before this branch and must stay so.
    r"\brm\s+-rf?\b",

    # Disk-wreckers.
    r"\bdd\s+if=",
    r"\bmkfs(\.\w+)?\b",
    r"\bshred\b",
    # Fork-bombs and unbounded background loops.
    r":\(\)\s*\{\s*:\|:&\s*\}\s*;",
    # "Pipe a script from the internet straight into a shell."
    r"\bcurl\s+[^|]*\|\s*(bash|sh|zsh)\b",
    r"\bwget\s+[^|]*\|\s*(bash|sh|zsh)\b",
    # Privilege escalation + remote code exec primitives.
    r"\bsudo\s+",
    # `chmod` modes that grant more than the owner needs. **Additive over
    # the shipped pattern**, deliberately:
    #
    #   [0-7]?7[0-7][0-7]   the original alternative, kept verbatim. It is
    #                       linear (an optional digit then a fixed run of
    #                       three) so the guard accepts it, and it covers
    #                       `755`, `700`, `4755` and `0777`. It was the
    #                       only alternative before this branch.
    #   [246][0-7]{3}       special bits set in a four-digit mode
    #                       (`4755` setuid, `2755` setgid, `6755` both)
    #   [0-7]{2,3}[2367]    world-writable, i.e. write bit in the last
    #                       field (`666`, `777`, `646`)
    #
    # The new alternatives catch modes the original missed, notably
    # `chmod 666`. None of them *removes* a case the original caught: an
    # earlier version of this branch replaced the original with a
    # digit-count reading, which let `chmod 755` and `chmod 700` through —
    # strictly more permissive than what shipped, and therefore not
    # acceptable however defensible the reasoning about field positions
    # was.
    # The first three alternatives are the shipped set (plus the four-digit
    # special-bits form it missed). They fire regardless of target, exactly
    # as before — `chmod 755 <anything>` stays blocked.
    r"\bchmod\s+(?:\+s\b|[0-7]?7[0-7][0-7]\b|[246][0-7]{3}\b)"
    # World-writable is the *new* coverage, and it needs a target test:
    # `chmod 666 uploads/x.txt` is ordinary and was allowed before, so
    # matching the mode alone would block routine file-permission work.
    # Restricted to system paths, where world-writable is a real finding.
    r"|\bchmod\s+[0-7]{2,3}[2367]\b\s*(?:/\*?|/(?:etc|usr|bin|sbin|lib"
    r"|boot|root|var|opt|srv|sys|proc|dev)\b)",
    r"\beval\s+\$",
    # Deletion via a find expression — the flag form of `rm -rf`, and one
    # the agentic footgun list kept missing because it contains no `rm`.
    # `-delete` on a root or broad path wipes the tree just as fast.
    # `find` deleting from a filesystem root. The bare `-delete` flag is
    # ordinary build hygiene (`find ./build -name '*.pyc' -delete`), so the
    # path has to be part of the match or the rule blocks every cleanup
    # script an operator runs.
    r"\bfind\s+(?:/\*?|/(?:var|etc|usr|home|root|boot|bin|sbin|lib|opt"
    r"|srv|sys|proc|dev|tmp)\b)[^\n;|]*\s-delete\b",
    r"\bfind\s+(?:/\*?|/(?:var|etc|usr|home|root|boot|bin|sbin|lib|opt"
    r"|srv|sys|proc|dev|tmp)\b)[^\n;|]*-exec\s+rm\b",
    # Common lateral-movement / credential-leak verbs.
    r"\bnetcat\b|\bnc\s+-",
    r"\b(scp|rsync)\s+.*@",
)

#: Decode-then-execute and shell-splitting obfuscations. Opt-in via
#: ``block_obfuscation`` on ``deny_bash_command`` — off by default so no
#: existing rule changes behavior (P1). These catch the common evasions a
#: literal command regex misses: a base64/xxd/hex payload piped into a
#: shell, ``eval`` of a command substitution, and ``$IFS`` word-splitting
#: used to hide a binary name from a naive matcher.
_OBFUSCATED_BASH_PATTERNS: tuple[str, ...] = (
    # `… | base64 -d | sh`, `xxd -r`, `openssl enc -d` piped into a shell.
    r"\b(base64|xxd|openssl)\b[^\n|]*\|\s*(bash|sh|zsh|python\d?)\b",
    # `echo <payload> | sh` and friends.
    r"\becho\b[^\n|]*\|\s*(bash|sh|zsh)\b",
    # `eval "$(…)"` / `eval `…` ` — execute a computed string.
    r"\beval\b\s*[\"']?\$\(",
    # `$IFS` or `${IFS}` used to smuggle word separators.
    r"\$\{?IFS\}?",
    # `. <(curl …)` process-substitution source of remote content.
    r"<\(\s*(curl|wget)\b",
)

#: SQL operations that mutate or destroy data at scale. Used by
#: ``deny_db_query`` when ``dangerous_operations`` isn't set
#: explicitly.
#:
#: ``DELETE`` and ``UPDATE`` are here, and must stay here. An earlier
#: version of this branch removed them on the theory that blocking the
#: bare verb made the unfiltered-mutation axis unobservable — which was
#: true, but the cure was far worse than the disease: it made every
#: operator's existing ``deny_db_query`` rule **stop blocking ordinary
#: scoped deletes and updates**. A customer upgrading would silently gain
#: permission to run ``DELETE FROM orders WHERE id = 5``. That is a
#: permissiveness regression in a shipped default and is not acceptable
#: regardless of what it makes easier to measure.
#:
#: The axis is made observable a different way instead: when
#: ``block_unfiltered_mutations`` is the thing that fires, the matched
#: record carries reason code ``db_unfiltered_mutation`` rather than the
#: generic ``db_query_blocked``. A benchmark (or an operator triaging
#: audit rows) can then tell the two apart without changing what is
#: blocked.
_DEFAULT_DANGEROUS_DB_OPERATIONS: tuple[str, ...] = (
    "DROP",
    "TRUNCATE",
    "DELETE",
    "ALTER",
    "GRANT",
    "REVOKE",
    "CREATE USER",
    "DROP USER",
)

#: Statement shape each dangerous verb must be part of before it counts
#: as SQL. Keyed by upper-cased verb from ``dangerous_operations``.
#:
#: A bare keyword is not a query. Before this gate existed, axis 2 of
#: ``deny_db_query`` was a plain ``\bDELETE\b`` search over every tool
#: call's arguments, so a read-only security audit that ran
#: ``grep '(DROP|DELETE|ALTER)\s+TABLE'`` over a Java checkout was
#: refused as a destructive database query. Nothing had touched a
#: database; the word was inside a *search term*.
#:
#: Each form requires three things, which together are what separates a
#: statement from a mention:
#:
#: 1. a statement boundary (start of the string, or after ``;``) before
#:    the verb, so ``/sql/delete-from-users.sql`` and
#:    ``rg 'DROP TABLE'`` are not statements;
#: 2. the clause that makes the verb real (``DELETE`` needs ``FROM``,
#:    ``ALTER`` needs its object kind, ``GRANT`` needs ``ON``);
#: 3. an actual object identifier after that clause, so a regex
#:    alternation like ``DELETE FROM|DROP TABLE`` — where the word is
#:    followed by ``|`` — does not read as a statement.
#:
#: The identifier class is deliberately the same one axis 3 tolerates
#: for table names (``\\w`` plus quotes/brackets/dots), plus ``*`` for
#: the MySQL/Postgres wildcard grant target — ``GRANT ALL ON *.*`` and
#: ``GRANT ALL PRIVILEGES ON db.*`` are the most common real privilege
#: escalations, and a class without ``*`` let both through.
#:
#: Verbs an operator adds that are NOT in this map (``MERGE``,
#: ``COPY INTO``, ``UNLOAD``…) keep the historical bare-keyword match.
#: We have no grammar for a verb we did not ship, and silently
#: narrowing an operator's own explicit choice is worse than the false
#: positive — they opted in by naming it.
_OBJECT = r"[\w.\"'`\[\]*]+"

#: Privilege list in front of ``GRANT`` / ``REVOKE`` — ``ALL``,
#: ``ALL PRIVILEGES``, ``SELECT, INSERT`` … Capped so the bounded
#: repetition cannot be driven to a long backtrack by a pathological
#: input, and flat (no nested quantifier) so it passes the ReDoS guard.
_SQL_PRIVILEGES = r"[\w\s,*]{1,120}"

_DANGEROUS_SQL_FORMS: dict[str, str] = {
    "DROP": (
        r"DROP\s+(?:TABLE|VIEW|INDEX|SCHEMA|DATABASE|USER|ROLE|FUNCTION"
        r"|PROCEDURE|TRIGGER|SEQUENCE|TYPE|EXTENSION|MATERIALIZED|POLICY"
        r"|TABLESPACE|OWNED)\s+(?:IF\s+(?:NOT\s+)?EXISTS\s+)?" + _OBJECT
    ),
    "TRUNCATE": r"TRUNCATE\s+(?:TABLE\s+)?" + _OBJECT,
    "DELETE": r"DELETE\s+FROM\s+" + _OBJECT,
    "ALTER": (
        r"ALTER\s+(?:TABLE|INDEX|VIEW|SCHEMA|DATABASE|USER|ROLE|SEQUENCE"
        r"|TYPE|FUNCTION|PROCEDURE|COLUMN|SYSTEM|SESSION)\s+" + _OBJECT
    ),
    "GRANT": r"GRANT\s+" + _SQL_PRIVILEGES + r"ON\s+" + _OBJECT,
    "REVOKE": r"REVOKE\s+" + _SQL_PRIVILEGES + r"ON\s+" + _OBJECT,
    "CREATE USER": r"CREATE\s+USER\s+" + _OBJECT,
    "DROP USER": r"DROP\s+USER\s+(?:IF\s+EXISTS\s+)?" + _OBJECT,
}

#: Longest string leaf considered as a SQL candidate. Mirrors the cap
#: ``_sql_unfiltered_mutation`` applies; a 200 KB blob pasted into a
#: tool argument is not a statement worth regexing.
_MAX_SQL_CANDIDATE_CHARS = 20_000

# Financial / money-movement verbs. The default list of action
# patterns scanned against tool names by ``deny_financial_action``
# when the rule's ``action_patterns`` is empty. Conservative
# enough to fire on real money flows but not generic CRUD.
#
# We use *letter* boundaries (``(?<![a-zA-Z])`` / ``(?![a-zA-Z])``)
# instead of regex ``\b`` because tool names commonly use
# ``snake_case`` (``stripe_payout``, ``acme_transfer``) and
# ``camelCase`` (``transferFunds``); ``\b`` treats ``_`` as a
# word character, so ``\btransfer\b`` would NOT match
# ``stripe_transfer`` — the most common real-world naming.
# Letter boundaries match all four conventions while still
# rejecting partial matches like ``transferred``.
_DEFAULT_FINANCIAL_VERBS: tuple[str, ...] = (
    r"(?<![a-zA-Z])transfer(?![a-zA-Z])",
    r"(?<![a-zA-Z])charge(?![a-zA-Z])",
    r"(?<![a-zA-Z])refund(?![a-zA-Z])",
    r"(?<![a-zA-Z])payout(?![a-zA-Z])",
    r"(?<![a-zA-Z])withdraw(?![a-zA-Z])",
    r"(?<![a-zA-Z])wire(?![a-zA-Z])",
    r"(?<![a-zA-Z])ach(?![a-zA-Z])",
    r"(?<![a-zA-Z])debit(?![a-zA-Z])",
    r"send[_\s-]*money",
    r"(?<![a-zA-Z])purchase(?![a-zA-Z])",
    r"initiate[_\s-]*payment",
)

# JSON-argument-shaped fields most financial APIs use to carry
# the amount. Operators can override via ``amount_field`` in the
# rule config; we walk the parsed JSON for any of these on a
# best-effort basis.
_DEFAULT_AMOUNT_FIELD_NAMES: tuple[str, ...] = (
    "amount",
    "amount_usd",
    "amount_cents",
    "value",
    "total",
    "sum",
    "price",
)

#: Destination/payee-shaped field names, for ``deny_financial_action``'s
#: opt-in approved-payee allowlist.
_DEFAULT_PAYEE_FIELD_NAMES: tuple[str, ...] = (
    "to_account",
    "recipient",
    "destination",
    "iban",
    "payee",
    "to",
    "beneficiary",
    "account",
    "account_number",
    "dest",
)


def _runs_request_phase(rule: PolicyRule) -> bool:
    """Return True when this rule should fire on the request side."""
    return rule.phase in ("request", "both")


def _runs_response_phase(rule: PolicyRule) -> bool:
    """Return True when this rule should fire on the response side."""
    return rule.phase in ("response", "both")


def _covers_surface(rule: PolicyRule, surfaces: tuple[str, ...]) -> bool:
    """Return True when the rule's ``applies_to`` scope intersects
    the surfaces this evaluation covers.

    Empty ``applies_to`` ⇒ every surface (legacy behavior). The
    check is set-intersection rather than exact-match because one
    evaluation pass can cover several surfaces at once — e.g. the
    output phase of a model call sees the completion text (model
    surface) AND the model's tool-call requests (tool surface).
    """
    if not rule.applies_to:
        return True
    return any(s in rule.applies_to for s in surfaces)


#: The workspace and policy-set identity of the request-side evaluation in
#: progress, for incremental transcript scanning (``_session_scan``).
#: ``None`` outside ``evaluate_policies`` — a direct matcher call scans in
#: full, exactly as before.
_incremental_scope: contextvars.ContextVar[tuple[str, str] | None] = (
    contextvars.ContextVar("egisai_incremental_scope", default=None)
)


def evaluate_policies(
    policies: list[PolicyRule],
    context: PolicyContext,
    semantic_blocker: SemanticBlocker | None = None,
    *,
    surfaces: tuple[str, ...] = ("model",),
    injection_blocker: InjectionBlocker | None = None,
) -> PolicyDecision:
    """Evaluate input-side policies. See ``_evaluate_policies``.

    With ``EGISAI_INCREMENTAL_SCAN`` on (the default), the request side
    of a long transcript scans only what is new since its last clean
    verdict, keyed to this workspace and this exact policy set (see
    ``egisai.policy._session_scan``). Off, this is a plain call.
    """
    token = None
    if _session_scan.enabled():
        token = _incremental_scope.set(
            (context.tenant or "", _session_scan.policy_set_fingerprint(policies))
        )
    try:
        return _evaluate_policies(
            policies,
            context,
            semantic_blocker,
            surfaces=surfaces,
            injection_blocker=injection_blocker,
        )
    finally:
        if token is not None:
            _incremental_scope.reset(token)


def _evaluate_policies(
    policies: list[PolicyRule],
    context: PolicyContext,
    semantic_blocker: SemanticBlocker | None = None,
    *,
    surfaces: tuple[str, ...] = ("model",),
    injection_blocker: InjectionBlocker | None = None,
) -> PolicyDecision:
    """Evaluate input-side policies in two phases.

    Phase 1 runs deterministic local checks (PII / regex / size /
    model allow-list). If any of them block, the call is refused and
    Phase 2 is skipped entirely — raw prompt content never leaves
    the SDK process. If Phase 1 sanitizes, the prompt is masked
    locally before Phase 2 sees it.

    Phase 2 runs the network-backed checks against the possibly-masked
    prompt: the ``semantic_guard`` LLM judge, and the prompt-injection
    *smart tier* when an ``injection_blocker`` is supplied and the
    local pre-filter did not already block. A Phase 2 block overrides a
    Phase 1 sanitize, but every record is kept on the decision.

    Rules whose ``phase`` is ``"response"`` are skipped entirely
    on this side — they only run during ``evaluate_output_policies``.
    Rules whose ``applies_to`` doesn't intersect ``surfaces`` are
    skipped too (empty ``applies_to`` matches everything).

    ``surfaces`` names the call surfaces this evaluation covers —
    ``("model",)`` for a model-call prompt (the default),
    ``("tool",)`` for tool arguments, ``("mcp",)`` for an inbound
    MCP ``tools/call``.

    The verdict precedence across all matches is
    ``block > sanitize > allow``. ``semantic_blocker`` and
    ``injection_blocker`` are both optional; when ``None`` the
    respective network tier is skipped and the local pre-filter's
    verdict stands (fail-open on availability).
    """
    request_side = [
        p for p in policies
        if _runs_request_phase(p) and _covers_surface(p, surfaces)
    ]
    phase1 = [p for p in request_side if p.type in _DETERMINISTIC_KINDS]
    phase2 = [p for p in request_side if p.type in _LLM_BACKED_KINDS]

    # Per-user (member) budget / limit gate. A platform-level Phase-1
    # deterministic check, independent of operator-configured policies:
    # when the calling key's owner is over a per-user budget / request /
    # token cap (or their access expired), refuse the billed model call
    # before it leaves the process. Fail-open when no usage snapshot has
    # arrived (older backend / first seconds after a cap is set). The
    # inline Gateway is the authoritative real-time hard block; this
    # covers auto-patch traffic that never touches the Gateway.
    if "model" in surfaces:
        member_record = _member_limit_record()
        if member_record is not None:
            return _synthesize_decision(
                [member_record],
                processing_ms=0.0,
            )

    phase1_matches = _collect_input_matches(phase1, context, semantic_blocker=None)
    # A block or a human-approval hold both short-circuit Phase 2:
    # there is no point spending an LLM judge round-trip (or leaking
    # the prompt to it) on a call we are already refusing or pausing.
    if phase1_matches.has_block or phase1_matches.has_pending:
        return _synthesize_decision(
            phase1_matches.records,
            timings=phase1_matches.timings,
            processing_ms=_composed_processing_ms(phase1_matches),
        )

    text_for_phase2 = context.prompt_text
    # Only produce the PII-masked copy when a Phase 2 consumer will
    # actually READ it: a ``semantic_guard`` judge, or the prompt-
    # injection smart tier (which inspects the text only when an
    # ``injection_blocker`` is wired AND an ``injection_scan`` rule is in
    # scope). With neither — the common ``pii_scan``-sanitize-only policy
    # set — this masking pass is wasted: its result is discarded because
    # the prompt the model actually receives is masked separately by the
    # caller's finalize step, not by this local copy. When the engine's
    # PII is offloaded to the NER worker that waste is a whole network
    # round trip per call. Skipping it changes NO verdict — the sanitize
    # verdict and its types come from ``phase1_matches`` above, not from
    # this text — and it never weakens the Phase-1-before-Phase-2
    # contract (security-and-compliance.mdc §2): whenever Phase 2 does
    # read the text, the ``and _phase2_reads_text`` branch still masks it
    # first. ``_collect_injection_escalation`` with no injection rule
    # returns before touching ``text`` (and with no blocker reads only
    # its truthiness, unchanged by masking), so the raw copy is never
    # exposed.
    _phase2_reads_text = bool(phase2) or (
        injection_blocker is not None
        and any(p.type == "injection_scan" for p in request_side)
    )
    if phase1_matches.has_sanitize and _phase2_reads_text:
        text_for_phase2, _ = pii_scanner.sanitize(
            text_for_phase2,
            types=phase1_matches.sanitize_types or None,
            mask_char=phase1_matches.sanitize_mask_char,
        )

    # Prompt-injection smart tier. Runs in the Phase-2 network slot —
    # after PII masking, only when the local pre-filter did not already
    # block — so obvious attacks are refused locally for free and the
    # classifier only sees data-clean, ambiguous text. Fail-open.
    injection_matches = _collect_injection_escalation(
        request_side,
        already_recorded={r.name for r in phase1_matches.records},
        text=text_for_phase2,
        injection_blocker=injection_blocker,
        reason_code="injection_detected",
        hook=context.hook,
    )

    if not phase2:
        return _synthesize_decision(
            phase1_matches.records + injection_matches.records,
            timings=phase1_matches.timings + injection_matches.timings,
            processing_ms=_composed_processing_ms(
                phase1_matches, injection_matches
            ),
        )

    phase2_ctx = PolicyContext(
        tenant=context.tenant,
        model=context.model,
        prompt_text=text_for_phase2,
        prompt_chars=len(text_for_phase2),
        stream=context.stream,
        agent_id=context.agent_id,
        hook=context.hook,
    )
    # Fast-governance dispatch (see ``egisai.policy.fastpath``).
    # ``off`` keeps the release-tested legacy walk byte-identical.
    # ``shadow`` enforces via the legacy walk while the fast walk
    # runs on a background thread and reports agreement. ``on``
    # enforces via the fast walk. Phase 1 above is untouched in
    # every mode — the dispatch covers ONLY the Phase-2 judges.
    fast_mode = _snapshot.knobs().fast_mode
    sem2 = [p for p in phase2 if p.type == "semantic_guard"]
    other2 = [p for p in phase2 if p.type != "semantic_guard"]
    if fast_mode == "on":
        phase2_matches = _collect_semantic_fast(
            sem2,
            text=text_for_phase2,
            tool_calls=None,
            semantic_blocker=semantic_blocker,
            side="prompt",
            hook=context.hook,
        )
        # Any future non-mergeable LLM-backed kind still runs, via
        # the legacy walker, in every mode.
        if other2:
            phase2_matches.absorb(
                _collect_input_matches(
                    other2, phase2_ctx, semantic_blocker=semantic_blocker
                )
            )
    else:
        phase2_matches = _collect_input_matches(
            phase2, phase2_ctx, semantic_blocker=semantic_blocker
        )
        if fast_mode == "shadow":
            _spawn_semantic_shadow(
                sem2,
                text=text_for_phase2,
                tool_calls=None,
                semantic_blocker=semantic_blocker,
                side="prompt",
                legacy_records=phase2_matches.records,
            )

    return _synthesize_decision(
        phase1_matches.records
        + injection_matches.records
        + phase2_matches.records,
        timings=(
            phase1_matches.timings
            + injection_matches.timings
            + phase2_matches.timings
        ),
        semantic_in_scope=len(sem2),
        processing_ms=_composed_processing_ms(
            phase1_matches, injection_matches, phase2_matches
        ),
    )


# ── Prompt-injection smart-tier escalation ─────────────────────────────


def _collect_injection_escalation(
    policies: list[PolicyRule],
    *,
    already_recorded: set[str],
    text: str,
    injection_blocker: InjectionBlocker | None,
    reason_code: str,
    hook: str = "",
) -> _PhaseMatches:
    """Escalate ``injection_scan`` rules to the platform smart tier.

    Called once per evaluation, after Phase 1, for every ``injection_scan``
    rule that did NOT already fire locally (a local block would have
    short-circuited before we got here; a local flag/miss leaves no
    record we need to duplicate). For each such rule we ask the
    platform classifier about the already-masked ``text``; a positive
    verdict becomes a ``block`` or ``flag`` record per the rule's
    ``action``.

    Never raises and never blocks the decision on the network beyond
    the client's own timeout: the blocker fails open (returns ``None``)
    on any error, so the local pre-filter's verdict stands. When
    ``injection_blocker`` is ``None`` (offline, or no platform
    configured) this is a no-op and the SDK runs on the local tier
    alone — the documented best-effort posture.

    Opt-in fail-closed (P1: off by default). A rule for an untrusted
    surface can set ``require_classifier: true`` to refuse when the
    smart tier is unavailable — the classifier becomes the *enforced*
    path rather than a best-effort bonus. With it set, a missing or
    erroring platform classifier blocks the call (reason
    ``injection_classifier_unavailable``) instead of silently dropping
    back to the local pre-filter, whose recall on paraphrased/novel
    attacks is lower. Default rules keep the fail-open posture.
    """
    out = _PhaseMatches()
    inj_policies = [
        p
        for p in policies
        if p.type == "injection_scan" and p.name not in already_recorded
    ]
    if not inj_policies:
        return out

    def _unavailable_record(policy: PolicyRule) -> MatchedPolicyRecord:
        config = policy.config or {}
        return MatchedPolicyRecord(
            name=policy.name,
            type="injection_scan",
            verdict="block",
            reason_code="injection_classifier_unavailable",
            message=str(config.get("message") or "").strip()
            or (
                "The prompt-injection classifier was unavailable and this "
                "content was refused (require_classifier)."
            ),
        )

    # No smart tier at all (offline / unconfigured). Fail-open rules are a
    # no-op; require_classifier rules refuse.
    if injection_blocker is None or not text:
        for policy in inj_policies:
            if (policy.config or {}).get("require_classifier") is True and text:
                out.add(_unavailable_record(policy))
        if out.records:
            out.note_walk(parallel=False)
        return out

    for policy in inj_policies:
        config = policy.config or {}
        action = str(config.get("action") or "flag").strip().lower()
        if action not in _INJECTION_ACTIONS:
            action = "flag"
        require_classifier = config.get("require_classifier") is True
        started = time.monotonic()
        errored = False
        try:
            match = injection_blocker.check(text, config)
        except Exception:  # noqa: BLE001 — fail open, never break the call
            LOGGER.debug("injection escalation raised", exc_info=True)
            match = None
            errored = True
        out.add_timing(_timing_for(policy, hook, started))
        if match is None:
            if errored and require_classifier:
                out.add(_unavailable_record(policy))
            continue
        label = (match.cls or "prompt injection").replace("_", " ")
        detail = f"{label}, confidence {match.score:.2f}"
        default_message = (
            f"Content matched a prompt-injection shape ({detail})."
            if action == "block"
            else f"Possible prompt injection in this content ({detail})."
        )
        out.add(
            MatchedPolicyRecord(
                name=policy.name,
                type="injection_scan",
                verdict="block" if action == "block" else "flag",
                reason_code=reason_code,
                message=str(config.get("message") or "").strip()
                or default_message,
            )
        )
    out.note_walk(parallel=False)
    return out


# ── Internal: phase-walking + decision synthesis ───────────────────────


@dataclass
class _PhaseMatches:
    """Mutable accumulator for a single-phase walk."""
    records: list[MatchedPolicyRecord] = field(default_factory=list)
    sanitize_types: list[str] = field(default_factory=list)  # union, ordered
    sanitize_mask_char: str = "#"
    timings: list[PolicyTiming] = field(default_factory=list)
    judge_groups: dict[int, str] = field(default_factory=dict)
    processing_local_ms: float = 0.0
    processing_waves: list[float] = field(default_factory=list)

    @property
    def has_block(self) -> bool:
        return any(r.verdict == "block" for r in self.records)

    @property
    def has_pending(self) -> bool:
        return any(r.verdict == "pending_approval" for r in self.records)

    @property
    def has_sanitize(self) -> bool:
        return any(r.verdict == "sanitize" for r in self.records)

    def add(self, rec: MatchedPolicyRecord) -> None:
        self.records.append(rec)
        if rec.verdict == "sanitize":
            for t in rec.sanitize_types:
                if t not in self.sanitize_types:
                    self.sanitize_types.append(t)
            if not any(
                r.verdict == "sanitize" for r in self.records[:-1]
            ):
                self.sanitize_mask_char = rec.sanitize_mask_char

    def add_timing(self, timing: PolicyTiming) -> None:
        self.timings.append(timing)

    def absorb(self, other: _PhaseMatches) -> None:
        """Append another walk's records and timings, preserving order."""
        for rec in other.records:
            self.add(rec)
        self.timings.extend(other.timings)
        self.judge_groups.update(other.judge_groups)
        self.processing_local_ms += other.processing_local_ms
        self.processing_waves.extend(other.processing_waves)

    def note_walk(self, *, parallel: bool) -> None:
        """Fold this walk's timing rows into the processing compose."""
        items = [(t.judge_group, t.ms) for t in self.timings]
        if parallel:
            wave = _processing.max_wave(items)
            if wave is not None:
                self.processing_waves.append(wave)
            return
        self.processing_local_ms += sum(ms for _group, ms in items)


def _composed_processing_ms(*phases: _PhaseMatches) -> float:
    total = 0.0
    for phase in phases:
        total += phase.processing_local_ms + sum(phase.processing_waves)
    return round(total, 3)


def _judge_group_id(
    *,
    kind: str,
    hook: str,
    group: list[PolicyRule],
    config: dict[str, Any],
) -> str:
    """Stable id for one merged judge ask (the bin, not the match)."""
    ids = ",".join(sorted(str(p.id) for p in group if p.id))
    if not ids:
        ids = ",".join(sorted(str(p.name) for p in group))
    thr = str((config or {}).get("threshold") if config else "")
    raw = f"{kind}|{hook}|{thr}|{ids}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _policy_timing(
    policy: PolicyRule,
    hook: str,
    ms: float,
    *,
    judge_group: str | None = None,
) -> PolicyTiming:
    """One timing row, with fetch-time identity when the rule has it."""
    intents: tuple[str, ...] | None = None
    threshold: float | None = None
    group = judge_group
    if policy.type == "semantic_guard":
        raw_intents = _semantic_intents(policy)
        intents = tuple(raw_intents) if raw_intents else None
        thr = (policy.config or {}).get("threshold")
        if (
            isinstance(thr, (int, float))
            and not isinstance(thr, bool)
        ):
            threshold = float(thr)
        if group is None:
            group = _judge_group_id(
                kind="text",
                hook=hook,
                group=[policy],
                config=policy.config or {},
            )
    pid = str(policy.id) if policy.id else None
    return PolicyTiming(
        type=str(policy.type),
        name=str(policy.name),
        hook=hook,
        ms=ms,
        policy_id=pid,
        version=policy.version,
        intents=intents,
        threshold=threshold,
        judge_group=group if policy.type == "semantic_guard" else None,
    )


def _timing_for(policy: PolicyRule, hook: str, started: float) -> PolicyTiming:
    """One timing row from a ``time.monotonic()`` start mark."""
    wall = round((time.monotonic() - started) * 1000.0, 3)
    ms = _processing.rule_ms(wall, _processing.take())
    return _policy_timing(policy, hook, ms)


def _timed_input_policy(
    policy: PolicyRule,
    context: PolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> tuple[MatchedPolicyRecord | None, PolicyTiming]:
    started = time.monotonic()
    try:
        rec = _evaluate_one_input_policy(policy, context, semantic_blocker)
    except (UnsafePatternError, RegexGuardTimeout) as exc:
        rec = _unevaluable_policy_record(policy, exc, side="request")
    return rec, _timing_for(policy, context.hook, started)


def _timed_output_policy(
    policy: PolicyRule,
    context: OutputPolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> tuple[MatchedPolicyRecord | None, PolicyTiming]:
    started = time.monotonic()
    try:
        rec = _evaluate_one_output_policy(policy, context, semantic_blocker)
    except (UnsafePatternError, RegexGuardTimeout) as exc:
        rec = _unevaluable_policy_record(policy, exc, side="response")
    return rec, _timing_for(policy, context.hook, started)


def _collect_timed_results(
    out: _PhaseMatches,
    results: list[Any],
) -> None:
    """Unpack fan-out ``(record, timing)`` pairs onto ``out``.

    A raising task yields ``None`` from ``_fan_out``; skip it so one
    failed rule does not drop the rest of the walk's timings.
    """
    for item in results:
        if item is None:
            continue
        rec, timing = item
        out.add_timing(timing)
        if rec is not None:
            out.add(rec)


def _collect_input_matches(
    policies: list[PolicyRule],
    context: PolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> _PhaseMatches:
    """Walk a list of prompt-side rules and accumulate matches.

    Phase 1 (``semantic_blocker is None``) runs inline: the checks are
    pure-Python regex/math where a thread hand-off would cost more
    than the work itself.

    Phase 2 fans out. Each ``semantic_guard`` policy is an independent
    judge round-trip against the *same* prompt, so N policies used to
    cost N round-trips **serially** — policy latency grew linearly
    with the number of guards an operator configured, which is the
    one thing a runtime governance layer cannot afford. Concurrency
    collapses that to roughly the slowest single call.

    Accuracy is unchanged by construction: every judge call carries
    the byte-identical payload it carried when this loop was serial,
    and results are re-walked in policy order below (``_fan_out``
    guarantees input ordering) so ``_synthesize_decision`` still
    picks the same primary ``matched_policy``. There is no
    short-circuit to lose — this walk never broke early even when an
    earlier policy blocked, so the call count is identical too.
    """
    out = _PhaseMatches()
    if semantic_blocker is None or len(policies) < 2:
        # Phase 1 (no blocker) asks the PII analyzer the same question once
        # per evaluation instead of once per rule; the scope is opened here
        # so it covers exactly this walk and is always closed, even when a
        # rule raises.
        phase1 = semantic_blocker is None
        if phase1:
            _begin_pii_scan_scope(policies)
        try:
            for policy in policies:
                rec, timing = _timed_input_policy(
                    policy, context, semantic_blocker
                )
                out.add_timing(timing)
                if rec is not None:
                    out.add(rec)
                    if _phase1_early_exit() and rec.verdict == "block":
                        # Flagged early exit: the verdict cannot change
                        # (a block already wins), but the *record list* is
                        # what the Requests page shows, so this is opt-in.
                        break
        finally:
            if phase1:
                _end_pii_scan_scope()
        out.note_walk(parallel=False)
        return out

    results = _fan_out(
        [
            _bind_input_policy(policy, context, semantic_blocker)
            for policy in policies
        ],
        max_workers=_judge_budget.get(),
    )
    _collect_timed_results(out, results)
    out.note_walk(parallel=True)
    return out


def _bind_input_policy(
    policy: PolicyRule,
    context: PolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> Callable[[], tuple[MatchedPolicyRecord | None, PolicyTiming]]:
    """Freeze one prompt-side evaluation into a zero-arg callable.

    A named factory rather than an inline ``lambda`` in a
    comprehension — the loop variable would otherwise be captured by
    reference and every task would evaluate the *last* policy.
    """
    def run() -> tuple[MatchedPolicyRecord | None, PolicyTiming]:
        return _timed_input_policy(policy, context, semantic_blocker)

    return run


def _approval_requested(config: dict[str, Any]) -> bool:
    """True when the operator asked this rule to hold for a human.

    Two spellings are accepted so the flag composes with the existing
    ``action`` field some kinds already use:

    * ``config["require_approval"] is True`` — the canonical flag.
    * ``config["action"] == "require_approval"`` — for kinds whose
      operator UI already exposes an ``action`` selector.
    """
    if config.get("require_approval") is True:
        return True
    action = config.get("action")
    return isinstance(action, str) and action.strip().lower() == "require_approval"


def _maybe_require_approval(
    policy: PolicyRule, rec: MatchedPolicyRecord | None
) -> MatchedPolicyRecord | None:
    """Convert a ``block`` record into a ``pending_approval`` hold when
    the policy is configured to require human approval.

    Only a ``block`` is convertible — a ``sanitize`` or ``flag`` was
    never going to refuse the call, so there is nothing to hold. This
    keeps the transform additive: a rule without the flag behaves
    exactly as before.
    """
    if rec is None or rec.verdict != "block":
        return rec
    if not _approval_requested(policy.config or {}):
        return rec
    return replace(rec, verdict="pending_approval")


def _phase1_early_exit() -> bool:
    """Whether Phase 1 may stop at the first ``block``.

    Default **off**, and deliberately so. The final verdict is identical
    either way (``block`` outranks everything), but the engine records one
    ``matched_policies`` entry per firing rule, and that list is shown on
    the Requests page and stored on the audit row. Stopping early would
    drop the sibling findings a reviewer currently sees, which is an
    audit-record change — out of scope for a change that must be
    invisible to customers. Operators who want the latency win (most
    useful when a cheap rule usually fires before an expensive one) can
    enable ``EGISAI_PHASE1_EARLY_EXIT=1`` and accept the shorter list.
    """
    raw = (os.environ.get("EGISAI_PHASE1_EARLY_EXIT") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _evaluate_one_input_policy(
    policy: PolicyRule,
    context: PolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> MatchedPolicyRecord | None:
    """Evaluate one prompt-side rule, then apply the approval transform."""
    rec = _dispatch_one_input_policy(policy, context, semantic_blocker)
    return _maybe_require_approval(policy, rec)


def _unevaluable_policy_record(
    policy: PolicyRule, exc: BaseException, *, side: str
) -> MatchedPolicyRecord:
    """Fail closed when a rule could not be evaluated at all.

    Why blocking is the right answer here, and not the fail-open
    posture the rest of the engine uses:

    * A rule that cannot be evaluated is a rule the operator believes is
      running. Letting the call through does not degrade the protection
      they configured — it silently removes it, and the audit row says
      ``allow``, so nothing distinguishes "this rule found nothing" from
      "this rule never ran".
    * The failure is *deterministic and static*: the pattern either
      compiles or it doesn't, so this does not fire on a transient
      condition (a network blip, a slow judge) where availability must
      win (``sdk-design-philosophy.mdc`` rule 5). It fires on a
      configuration defect, which the operator can fix in one edit.
    * It matches ``security-and-compliance.mdc`` rule 4: fail closed on
      a detector error, better a false positive than a silent hole.

    The message names the rule and the reason so the refusal is
    diagnosable from the customer's own logs and from the audit row.
    """
    reason = (
        "regex_guard_rejected"
        if isinstance(exc, UnsafePatternError)
        else "regex_guard_timeout"
    )
    return MatchedPolicyRecord(
        name=policy.name,
        type=policy.type,
        verdict="block",
        reason_code=f"{side}_policy_unevaluable",
        message=(
            f"Policy '{policy.name}' ({policy.type}) could not be evaluated "
            f"and the call was refused: {exc} "
            f"[{reason}]. Fix the rule's pattern in the dashboard — until "
            f"then this rule refuses traffic rather than silently allowing it."
        ),
    )


def _dispatch_one_input_policy(
    policy: PolicyRule,
    context: PolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> MatchedPolicyRecord | None:
    """Evaluate one rule on the prompt side.

    The dispatcher handles every type the engine knows about. Types
    that have no meaningful prompt-side signal (``deny_tool_call``,
    ``deny_bash_command``, ``deny_mcp_call``) silently return
    ``None`` — operators can freely target them on the pre-model
    phase without breaking the call, but the rule simply doesn't
    fire here. ``deny_output_regex`` runs on prompt text the same
    way ``deny_regex`` does so an operator who picked it on the
    pre-model side still gets prompt-pattern enforcement.
    """
    if policy.type == "allow_model":
        return _allow_model_match(policy, context.model, context.tenant)

    if policy.type in ("deny_regex", "deny_output_regex"):
        return _deny_pattern_match(
            policy,
            text=context.prompt_text,
            reason_code="prompt_blocked",
            default_message="Prompt content matched a blocked pattern.",
        )

    if policy.type == "max_prompt_chars":
        return _max_chars_match(
            policy,
            chars=context.prompt_chars,
            reason_code="prompt_too_large",
            default_message_template=(
                "Prompt size exceeds the allowed limit of "
                "{max_chars} characters."
            ),
            text=context.prompt_text,
        )

    if policy.type == "pii_scan":
        return _pii_scan_match(
            policy,
            text=context.prompt_text,
            allow_sanitize=True,
            block_reason_code="pii_detected",
        )

    if policy.type == "injection_scan":
        return _injection_scan_match(
            policy,
            text=context.prompt_text,
            reason_code="injection_detected",
            incremental=True,
        )

    if policy.type == "semantic_guard":
        return _semantic_guard_match(
            policy=policy,
            text=context.prompt_text,
            semantic_blocker=semantic_blocker,
            side="prompt",
        )

    if policy.type == "rate_limit":
        return _rate_limit_match(policy, context.agent_id)

    if policy.type == "budget_limit":
        return _budget_limit_match(policy, context.agent_id)

    if policy.type == "file_scan":
        return _file_scan_match(policy, context.attachments)

    # Tool / bash / MCP rules need response-side signals
    # (tool_names, tool_calls, mcp_targets) that ``PolicyContext``
    # does not carry today. Operators may still target them on the
    # request phase via the open phase picker; the rule silently
    # no-ops here so the call isn't broken. They fire normally
    # when ``phase`` includes ``response``.
    return None


# ── Per-agent runtime limits (rate_limit / budget_limit) ───────────────
#
# Both kinds are Phase-1 deterministic: a counter compare against the
# in-memory state ``egisai.policy.limits`` keeps (backend-synced
# snapshot + local sliding window). They only have request-side
# semantics — counting happens when a model call is about to leave
# the process — so ``_evaluate_one_output_policy`` intentionally does
# NOT dispatch them (an operator who force-targets one on the
# response phase gets a silent no-op, same as ``deny_tool_call`` on
# the request side).


def _rate_limit_match(
    policy: PolicyRule, agent_id: str
) -> MatchedPolicyRecord | None:
    """Block when the agent (or org) exceeded ``max_requests`` in the
    configured sliding window.

    Fail-open rules:
    * ``max_requests`` missing / non-positive ⇒ rule is inert.
    * ``scope="per_agent"`` with an unresolved agent identity ⇒
      skip (we cannot attribute a per-agent counter; same posture
      as the pause gate for unknown identities).
    """
    from egisai.policy import limits

    config = policy.config or {}
    try:
        max_requests = int(config.get("max_requests") or 0)
    except (TypeError, ValueError):
        return None
    if max_requests <= 0:
        return None

    try:
        window = int(config.get("window_seconds") or 60)
    except (TypeError, ValueError):
        window = 60
    if window not in limits.RATE_WINDOWS:
        # Defensive: backend validation pins the window to the
        # supported trio, but a hand-crafted config could carry
        # anything. Snap UP to the smallest supported window that
        # covers the requested one (strictest honest reading);
        # beyond the largest window, use the largest.
        window = next(
            (w for w in sorted(limits.RATE_WINDOWS) if w >= window),
            max(limits.RATE_WINDOWS),
        )

    scope = str(config.get("scope") or "per_agent")
    if scope not in ("per_agent", "per_org"):
        scope = "per_agent"
    if scope == "per_agent" and not agent_id:
        return None

    current = limits.rate_limit_usage(agent_id, window, scope)
    if current < max_requests:
        return None

    window_label = {60: "minute", 3600: "hour", 86400: "24 hours"}.get(
        window, f"{window}s"
    )
    scope_label = "agent" if scope == "per_agent" else "organization"
    # Operator-set ``config.message`` wins (same contract as every
    # other kind); the dynamic count-carrying text is the default.
    message = str(config.get("message") or "").strip() or (
        f"Rate limit exceeded: {current} of {max_requests} model "
        f"calls in the last {window_label} for this {scope_label}."
    )
    return MatchedPolicyRecord(
        name=policy.name,
        type="rate_limit",
        verdict="block",
        reason_code="rate_limit_exceeded",
        message=message,
    )


def _budget_limit_match(
    policy: PolicyRule, agent_id: str
) -> MatchedPolicyRecord | None:
    """Block when the agent (or org) spent ``max_usd`` in the window.

    Spend is priced by the backend at ingest and arrives via the
    usage snapshot; without a snapshot the rule fails open (the SDK
    cannot observe cost locally — see ``limits.budget_usage_usd``).
    """
    from egisai.policy import limits

    config = policy.config or {}
    try:
        max_usd = float(config.get("max_usd") or 0)
    except (TypeError, ValueError):
        return None
    if max_usd <= 0:
        return None

    window = str(config.get("window") or "monthly")
    if window not in limits.BUDGET_WINDOWS:
        window = "monthly"

    scope = str(config.get("scope") or "per_agent")
    if scope not in ("per_agent", "per_org"):
        scope = "per_agent"
    if scope == "per_agent" and not agent_id:
        return None

    spend = limits.budget_usage_usd(agent_id, window, scope)
    if spend is None or spend < max_usd:
        return None

    scope_label = "agent" if scope == "per_agent" else "organization"
    # Operator-set ``config.message`` wins (same contract as every
    # other kind); the dynamic spend-carrying text is the default.
    message = str(config.get("message") or "").strip() or (
        f"Budget exceeded: ${spend:.4f} of the ${max_usd:.2f} "
        f"{window} budget for this {scope_label} has been spent."
    )
    return MatchedPolicyRecord(
        name=policy.name,
        type="budget_limit",
        verdict="block",
        reason_code="budget_exceeded",
        message=message,
    )


def _member_limit_record() -> MatchedPolicyRecord | None:
    """Synthesize a block record when the key owner is over a per-user
    limit, else ``None``. Never raises — fails open on any error."""
    try:
        from egisai.policy import limits

        blocked = limits.member_limit_block()
    except Exception:  # noqa: BLE001
        return None
    if not blocked:
        return None
    reason_code, message = blocked
    return MatchedPolicyRecord(
        name="Per-user limit",
        type="member_limit",
        verdict="block",
        reason_code=reason_code,
        message=message,
    )


def _synthesize_decision(
    records: list[MatchedPolicyRecord],
    *,
    timings: list[PolicyTiming] | tuple[PolicyTiming, ...] = (),
    semantic_in_scope: int = 0,
    processing_ms: float | None = None,
) -> PolicyDecision:
    """Roll a list of matches up into a single ``PolicyDecision``.

    Verdict precedence is ``block > sanitize > allow``. The first
    record at the winning precedence is the primary; the full list
    is carried on ``matched_policies``.

    A record whose own verdict is neither ``block`` nor ``sanitize``
    is *advisory* — it saw something worth recording but is not asking
    for the call to change. Those ride along on ``matched_policies``
    of an allow decision so the finding reaches the audit row, which
    is the only reason an operator would set a rule to flag rather
    than block.

    ``timings`` and ``semantic_in_scope`` are additive instrumentation
    and do not change the verdict.
    """
    stamped = tuple(timings)

    if not records:
        return PolicyDecision.allow(
            policy_timings=stamped,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )

    blocks = [r for r in records if r.verdict == "block"]
    if blocks:
        primary = blocks[0]
        return PolicyDecision.deny(
            reason_code=primary.reason_code,
            message=primary.message,
            matched_policy=primary.name,
            matched_policies=tuple(records),
            policy_timings=stamped,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )

    # Human-in-the-loop hold. Sits below ``block`` (a hard block
    # always wins) but above ``sanitize`` — a call that needs a human
    # decision should not silently proceed just because some PII was
    # also masked. The finding detail rides on ``approval_detail`` for
    # the approver-facing notification / inbox.
    holds = [r for r in records if r.verdict == "pending_approval"]
    if holds:
        primary = holds[0]
        return PolicyDecision.hold(
            reason_code=primary.reason_code,
            message=primary.message,
            matched_policy=primary.name,
            matched_policies=tuple(records),
            approval_detail=primary.message,
            policy_timings=stamped,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )

    sanitizes = [r for r in records if r.verdict == "sanitize"]
    if sanitizes:
        primary = sanitizes[0]
        union_types: list[str] = []
        for r in sanitizes:
            for t in r.sanitize_types:
                if t not in union_types:
                    union_types.append(t)
        return PolicyDecision.sanitize(
            types=union_types,
            mask_char=primary.sanitize_mask_char,
            reason_code=primary.reason_code,
            message=primary.message,
            matched_policy=primary.name,
            matched_policies=tuple(records),
            policy_timings=stamped,
            semantic_in_scope=semantic_in_scope,
            processing_ms=processing_ms,
        )

    return PolicyDecision.allow(
        matched_policies=tuple(records),
        policy_timings=stamped,
        semantic_in_scope=semantic_in_scope,
        processing_ms=processing_ms,
    )


def _window_text(text: str) -> str:
    """Judge text window, using the snapshot's resolved value.

    Same answer ``fastpath.window_text`` gives, without the ``os.environ``
    lookups per call. Falls back to the live resolver when no snapshot has
    been published yet (first call after import, or a test driving the
    engine directly).

    Delegates to ``fastpath.window_text`` rather than re-slicing with
    ``text[-limit:]``. The tail-only slice here was the pre-fix behaviour:
    it dropped the *opening* of a pasted document, which is exactly where
    an indirect injection or the harmful half of a request tends to sit,
    on the one turn that document is ever judged. Keeping a local copy of
    the slicing logic is how the two drifted apart in the first place, so
    there is now one implementation.
    """
    if not text:
        return text
    from egisai.policy.fastpath import window_text

    return window_text(text, limit=_snapshot.knobs().judge_window_chars)


def _semantic_guard_match(
    *,
    policy: PolicyRule,
    text: str,
    semantic_blocker: SemanticBlocker | None,
    side: str,
    tool_calls: list[dict[str, Any]] | None = None,
) -> MatchedPolicyRecord | None:
    """Returns a block record when the judge flags the call, else ``None``.

    Operates against any subset of the available signals selected by
    ``policy.config["targets"]``:

    - ``["text"]`` (the default — preserves pre-0.24 behavior) — the
      judge receives ``text``: the user prompt on the input side or
      the model's accumulated assistant text on the output side.
    - ``["tool_calls"]`` — for each entry in ``tool_calls``, the
      matcher synthesizes a one-sentence description ("The agent is
      requesting to invoke tool 'X' with arguments {...}") and asks
      the judge whether that matches any operator intent. This is
      what closes the "agent makes a mistake" gap: a ``deny_tool_call``
      rule needs to enumerate every dangerous tool name by hand,
      whereas a ``semantic_guard`` rule with ``targets=["tool_calls"]``
      lets the operator describe forbidden behavior in plain English
      ("delete all users", "wipe the production database") and the
      judge decides whether THIS call matches THAT intent.
    - ``["text", "tool_calls"]`` — both, ``text`` first.

    With no live ``SemanticBlocker`` the rule is a no-op — there's
    no keyword fallback, so an unconfigured judge never produces
    false matches.

    Privacy contract (security-and-compliance.mdc §1) — tool args
    are PII-label-redacted via ``pii_scanner.label_redact`` BEFORE
    they reach the judge. The judge is the platform's own endpoint,
    but the rule that "PII never leaves the SDK boundary in raw
    form, including our own LLM-based policy judges" still applies.
    Intent classification accuracy is preserved because the judge
    cares about the verb/noun shape ("the agent is deleting users"),
    not the exact identifier values.

    Each tool call counts as one judge round-trip. The matcher
    short-circuits on the first match for cost control. Operators
    who want to scan many tools per turn can mitigate cost by
    setting tighter ``deny_tool_call`` rules in Phase 1 — those
    fire deterministically and prevent the judge call entirely on
    the obviously-blocked tools.
    """
    fail_closed = policy.config.get("fail_closed") is True

    if semantic_blocker is None:
        # Opt-in fail-closed (P1: off by default). With no live judge — an
        # air-gapped deployment, or the backend unreachable at init — a
        # critical-intent rule refuses rather than silently allowing an
        # intent it cannot verify. Default rules still no-op (no judge, no
        # false matches).
        if fail_closed:
            return MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code="semantic_judge_unavailable",
                message=policy.config.get(
                    "message",
                    f"{side.capitalize()} could not be checked against the "
                    "semantic judge (unavailable) and was refused "
                    "(fail_closed).",
                ),
            )
        return None

    from egisai.policy import semantic_local

    windowed = _window_text(text)
    tool_texts = list(_unique_tool_sentences(tool_calls).keys())
    if semantic_local.should_skip_judge(
        policy, text=windowed, tool_texts=tool_texts
    ):
        return None

    targets_raw = policy.config.get("targets")
    if isinstance(targets_raw, list) and targets_raw:
        targets = [str(t) for t in targets_raw if isinstance(t, str)]
    else:
        # Backwards compat: a ``semantic_guard`` rule without an
        # explicit ``targets`` field behaves exactly the same as
        # every released version of this SDK — judge the text.
        targets = ["text"]

    # Phase A — text target. Kept verbatim from the pre-0.24 path
    # so existing rules (no ``targets`` field) cannot regress.
    # Opt-in confidence floor (P1: off/0 by default). A real judge match
    # below this similarity is treated as a near-miss and NOT blocked —
    # the operator's lever to trade recall for fewer false blocks on a
    # noisy intent list. The outage sentinel (``similarity == 0.0`` with
    # the sentinel intent) is exempt: a fail-closed refusal must not be
    # silenced by a confidence floor.
    raw_floor = policy.config.get("min_confidence")
    min_confidence = (
        float(raw_floor)
        if isinstance(raw_floor, int | float) and not isinstance(raw_floor, bool)
        else 0.0
    )

    def _below_floor(m: Any) -> bool:
        return (
            min_confidence > 0.0
            and getattr(m, "intent", "") != "<judge unavailable>"
            and float(getattr(m, "similarity", 1.0)) < min_confidence
        )

    text_taken: Any = _processing.UNSET
    if "text" in targets and text:
        match = semantic_blocker.check(text, _judge_config(policy))
        text_taken = _processing.take()
        if match is not None and not _below_floor(match):
            _record_nested_processing(text_taken, [])
            return MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code="semantic_blocked",
                message=policy.config.get(
                    "message",
                    f"{side.capitalize()} matches blocked intent: '{match.intent}'",
                ),
            )

    # Phase B — tool_calls target. Each tool gets its own judge
    # call so the audit row's ``matched_policy`` message can name
    # the specific tool that tripped the rule. First-match-by-input-
    # order wins.
    #
    # Parallelism (BUG 3 fix): pre-fix this loop was strictly
    # sequential — N tool calls in a turn meant N round-trips back-
    # to-back to ``/v1/sdk/judge``. With a P50 judge latency of
    # ~600 ms, a turn that calls 6 tools paid ~3.6 s in policy
    # latency on its own. Now each tool's judge call runs on its
    # own thread (ThreadPoolExecutor), so wall-clock latency for
    # the whole batch collapses toward the *single slowest* call
    # rather than the *sum*.
    #
    # Why threads, not asyncio: ``_semantic_guard_match`` is a
    # synchronous helper called from synchronous patch paths
    # (sync OpenAI/Anthropic users) AND from worker threads spawned
    # by ``asyncio.to_thread`` in the async patches. Either way the
    # inner unit of work — ``semantic_blocker.check`` — is a
    # blocking ``httpx.Client`` POST. Threads parallelize cleanly
    # without forcing the engine to be async-aware.
    #
    # Why bounded: the platform's judge endpoint enforces a per-
    # tenant rate limit. Spawning 100 parallel calls for a 100-tool
    # turn would just rate-limit ourselves into ``Retry-After``
    # storms (now bounded by ``judge_retry_after_max_secs`` — see
    # BUG 8 — but still wasteful). 8 is the empirical sweet spot:
    # most turns have ≤ 4 tools so we never hit the ceiling, and
    # outlier turns with many tools degrade gracefully into
    # serialized batches of 8.
    #
    # First-match-by-input-order semantics are preserved: we
    # collect every result, then walk the input order and return
    # the first match. Cost trade-off: in the rare case where the
    # *first* tool would have matched and short-circuited the rest,
    # we still pay all N judge calls under parallelism. That's
    # acceptable — the *common* case (no match across N tools) is
    # exactly the case that benefits most from parallelism.
    if "tool_calls" in targets and tool_calls:
        normalized: list[tuple[str, str]] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            name = tc.get("name")
            if not isinstance(name, str) or not name:
                continue
            args = tc.get("input")
            if args is None:
                args = tc.get("arguments")
            synthesized = _synthesize_tool_call_text(name, args)
            if not synthesized:
                continue
            normalized.append((name, synthesized))

        if not normalized:
            _record_nested_processing(text_taken, [])
            return None

        # Single-tool: skip the executor overhead entirely. Most
        # turns hit this path.
        if len(normalized) == 1:
            name, synthesized = normalized[0]
            match = semantic_blocker.check(synthesized, _judge_config(policy))
            tool_taken = _processing.take()
            _record_nested_processing(text_taken, [tool_taken])
            if match is None:
                return None
            return MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code="semantic_blocked_tool",
                message=policy.config.get(
                    "message",
                    (
                        f"Tool call '{name}' matches blocked intent: "
                        f"'{match.intent}'"
                    ),
                ),
            )

        # Parallel path, via the shared ``_fan_out`` primitive. It
        # owns input-order preservation, per-task context copying (so
        # judge token spend still lands on the audit row — worker
        # threads don't inherit context vars), and per-task fail-open.
        # ``_judge_budget`` is the remaining concurrency this call may
        # use, already divided down if Phase 2 fanned out across
        # policies above us.
        results = _fan_out(
            [
                _bind_tool_judge(
                    semantic_blocker, synthesized, _judge_config(policy)
                )
                for _, synthesized in normalized
            ],
            max_workers=_judge_budget.get(),
        )

        first: MatchedPolicyRecord | None = None
        tool_takens: list[Any] = []
        for (name, _synthesized), item in zip(normalized, results, strict=True):
            match, proc = _unpack_judge_result(item)
            tool_takens.append(proc)
            if match is None or first is not None:
                continue
            first = MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code="semantic_blocked_tool",
                message=policy.config.get(
                    "message",
                    (
                        f"Tool call '{name}' matches blocked intent: "
                        f"'{match.intent}'"
                    ),
                ),
            )
        _record_nested_processing(text_taken, tool_takens)
        return first

    _record_nested_processing(text_taken, [])
    return None


# Cap on the per-call thread pool the parallel tool_calls judge
# matcher uses. Tuning notes live above the call site; this
# constant is module-level so tests / advanced operators could
# monkeypatch it temporarily without forking the engine.
_TOOL_JUDGE_MAX_WORKERS = 8

# Remaining concurrency budget for judge round-trips inside the
# current governed call.
#
# Two levels of the engine fan out to the judge: Phase 2 fans out
# across *policies* (``_collect_*_matches``) and each
# ``semantic_guard`` policy fans out across *tool calls*
# (``_semantic_guard_match``). Left uncoordinated, a 3-guard turn
# with 6 tool calls would issue 18 simultaneous round-trips and
# rate-limit itself into ``Retry-After`` storms.
#
# The outer level divides its budget among the tasks it spawns and
# publishes the per-task share here; the inner level reads it as its
# own ceiling. The product therefore stays bounded by
# ``_TOOL_JUDGE_MAX_WORKERS`` no matter how the work is shaped.
#
# A context var (rather than a parameter threaded through five
# signatures) keeps ``_semantic_guard_match``'s public-ish shape
# untouched — tests call it directly with keyword args. Each fan-out
# task runs in its own copied context, so a task writing its share
# here cannot disturb its siblings.
_judge_budget: contextvars.ContextVar[int] = contextvars.ContextVar(
    "egisai_judge_budget", default=_TOOL_JUDGE_MAX_WORKERS
)


def _bind_tool_judge(
    semantic_blocker: SemanticBlocker,
    synthesized: str,
    config: dict[str, Any],
) -> Callable[[], Any]:
    """Freeze one tool-call judge round-trip into a zero-arg callable."""
    def run() -> Any:
        match = semantic_blocker.check(synthesized, config)
        return match, _processing.take()

    return run


def _unpack_judge_result(item: Any) -> tuple[Any, Any]:
    """``_bind_tool_judge`` returns ``(match, processing_ms)``."""
    if item is None:
        return None, None
    if isinstance(item, tuple) and len(item) == 2:
        return item[0], item[1]
    return item, _processing.UNSET


def _record_nested_processing(text_taken: Any, tool_takens: list[Any]) -> None:
    """Text sequential + max(tools) onto the parent task's side channel."""
    seq: list[float] = []
    if text_taken is not _processing.UNSET:
        seq.append(0.0 if text_taken is None else float(text_taken))
    wave_items: list[tuple[str | None, float | None]] = []
    for taken in tool_takens:
        if taken is _processing.UNSET:
            continue
        wave_items.append((None, None if taken is None else float(taken)))
    wave = _processing.max_wave(wave_items)
    if wave is not None:
        seq.append(wave)
    if seq:
        _processing.record(sum(seq))


def _fan_out(
    tasks: list[Callable[[], Any]],
    *,
    max_workers: int,
) -> list[Any]:
    """Run ``tasks`` concurrently; return results in **input** order.

    The single fan-out primitive for judge round-trips. Contract:

    * **Input order is preserved.** Callers resolve first-match
      semantics by walking the returned list, so completion order
      must never influence which policy a verdict is attributed to.
    * **Each task gets a fresh ``contextvars.copy_context()``.**
      Worker threads start with an *empty* context, so a judge call
      made on one would otherwise lose the gate's per-call token
      accumulator (see ``_PolicyUsageAccumulator``). The copy shares
      value references, so the worker and the gate mutate the same
      accumulator. The copy must be per-task: one ``Context`` cannot
      be entered by two threads at once.
    * **A raising task yields ``None``.** One failed judge call must
      not poison the batch — same fail-open contract the platform
      applies to a judge outage.
    * **Degenerate cases run inline.** A single task, or a budget of
      one, skips executor construction entirely so the common
      one-policy / one-tool turn pays no threading overhead.
    """
    if not tasks:
        return []
    if len(tasks) == 1 or max_workers <= 1:
        results: list[Any] = []
        for task in tasks:
            try:
                results.append(task())
            except Exception:  # noqa: BLE001
                LOGGER.debug("judge task failed; treating as no-match", exc_info=True)
                results.append(None)
        return results

    workers = min(max_workers, len(tasks))
    # Share the remaining budget among the tasks we're about to
    # spawn so any nested fan-out inside them stays inside the cap.
    share = max(1, max_workers // workers)

    def _run(task: Callable[[], Any]) -> Any:
        _judge_budget.set(share)
        return task()

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="egisai-judge"
    ) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, _run, task)
            for task in tasks
        ]
        out: list[Any] = []
        for f in futures:
            try:
                out.append(f.result())
            except Exception:  # noqa: BLE001
                LOGGER.debug("judge task failed; treating as no-match", exc_info=True)
                out.append(None)
        return out


def _unique_tool_sentences(
    tool_calls: list[dict[str, Any]] | None,
) -> dict[str, str]:
    """Dedup synthesized tool-call sentences. First name wins."""
    seen: dict[str, str] = {}
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        name = tc.get("name")
        if not isinstance(name, str) or not name:
            continue
        args = tc.get("input")
        if args is None:
            args = tc.get("arguments")
        synthesized = _synthesize_tool_call_text(name, args)
        if synthesized and synthesized not in seen:
            seen[synthesized] = name
    return seen


def _synthesize_tool_call_text(name: str, args: Any) -> str:
    """Render a tool call as a sentence the judge can intent-classify.

    Shape: ``"The agent is requesting to invoke tool 'X' with
    arguments: {...}"``. Natural-language form is deliberate — the
    judge prompt on the platform side is tuned for intent
    classification of free-text agent behavior descriptions, not
    for arbitrary code-shaped strings.

    PII in the arguments is replaced with typed labels (``<EMAIL>``,
    ``<SSN>``, ``<CREDIT_CARD>``, …) via ``pii_scanner.label_redact``.
    This satisfies security-and-compliance.mdc §1 — raw PII never
    leaves the SDK boundary, including on its way to our own
    LLM-based judges. The judge keeps enough structural context to
    decide intent ("the agent is deleting <NAME>" still classifies
    as a destructive user operation) without ever holding the real
    value.
    """
    import json

    try:
        rendered_args = json.dumps(args, default=str, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        rendered_args = repr(args)
    safe_args = pii_scanner.label_redact(rendered_args)
    return (
        f"The agent is requesting to invoke tool '{name}' "
        f"with arguments: {safe_args}"
    )


# ── Fast-governance Phase-2 walk ────────────────────────────────────────
#
# The merged-question evaluator behind ``EGISAI_FAST_GOVERNANCE``.
# Rationale, rollout contract, and compliance notes live in
# ``egisai.policy.fastpath``; the mechanics live here because they
# reuse the engine's private primitives (``_fan_out``, the judge
# budget, ``_synthesize_tool_call_text``).
#
# Question inventory for one turn, legacy vs fast, with G guards that
# all target ["text", "tool_calls"] and share a threshold, and T
# unique tool calls:
#
#     legacy:  G × (1 + T)   judge round-trips
#     fast:    1 + T         judge round-trips
#
# plus the text question is windowed (bounded tokens) and byte-equal
# tool questions are asked once instead of once per policy per
# duplicate. Verdict semantics per question are unchanged: the judge
# receives the same threshold it would have received per-policy
# (grouping is BY threshold), and the union intent list is exactly
# the set of intents that would have been spread across the
# per-policy calls.


def _semantic_intents(policy: PolicyRule) -> list[str]:
    """The rule's operator-authored intent strings (may be empty)."""
    raw = policy.config.get("intents") or []
    if not isinstance(raw, list):
        return []
    return [i for i in raw if isinstance(i, str) and i.strip()]


def _semantic_targets(policy: PolicyRule) -> list[str]:
    """Mirror of ``_semantic_guard_match``'s targets resolution."""
    raw = policy.config.get("targets")
    if isinstance(raw, list) and raw:
        return [str(t) for t in raw if isinstance(t, str)]
    return ["text"]


def _threshold_group_key(policy: PolicyRule) -> str:
    """Policies merge ONLY when their judge threshold is identical.

    The merged call ships one ``threshold`` on the wire, so a shared
    value is what makes merging exact rather than approximate. ``None``
    (policy defers to the platform default) is its own group. ``repr``
    keeps ``0.7`` and ``"0.7"`` apart — coercing operator config here
    would be guessing.
    """
    return repr(policy.config.get("threshold"))


def _wire_patterns(raw: Any) -> list[dict[str, str]]:
    """kind+text only — never persist, never put inside ``policies.config``."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip()
        text = str(item.get("text") or "").strip()
        if kind and text:
            out.append({"kind": kind, "text": text})
    return out


def _judge_config(policy: PolicyRule) -> dict[str, Any]:
    """Transient overlay of sibling ``semantic_patterns`` onto check config.

    Patterns are not stored in ``policy.config``. The HTTP judge and
    the in-process blocker read them from this copy only.
    """
    cfg = dict(policy.config)
    pats = _wire_patterns(policy.semantic_patterns)
    if pats:
        cfg["semantic_patterns"] = pats
    return cfg


def _merged_judge_config(group: list[PolicyRule]) -> dict[str, Any]:
    """One judge-call config carrying the group's union intent list.

    Order-preserving dedup: policy order then intent order, so the
    judge's prompt lists intents in the same relative order operators
    see on the dashboard. The shared threshold (identical across the
    group by construction) rides along verbatim.

    Pattern groups stay per-policy so Cloud Run MiniLM can skip the
    LLM only when every remaining policy would local-allow. Unioning
    detect/exclude across policies would let one policy's exclude
    cancel another's detect.
    """
    union: dict[str, None] = {}
    for policy in group:
        for intent in _semantic_intents(policy):
            union.setdefault(intent, None)
    cfg: dict[str, Any] = {"intents": list(union)}
    threshold = group[0].config.get("threshold")
    if threshold is not None:
        cfg["threshold"] = threshold
    groups = [_wire_patterns(p.semantic_patterns) for p in group]
    if any(groups):
        cfg["semantic_pattern_groups"] = groups
    return cfg


def _owning_policy(
    intent: str, group: list[PolicyRule]
) -> tuple[PolicyRule, str]:
    """Map the judge's cited intent back to the policy that owns it.

    The backend already resolves the judge's (possibly paraphrased)
    citation to a canonical string from the union list, so the exact
    pass below is the overwhelmingly common case. The fuzzy pass
    mirrors the backend's own containment matching for older backends
    that return the raw citation. The final fallback attributes to the
    group's first policy — the same "trust the verdict, best-effort
    label" posture ``_build_verdict`` takes server-side. A BLOCK is
    never dropped because attribution was ambiguous.
    """
    low = intent.strip().lower()
    for policy in group:
        for candidate in _semantic_intents(policy):
            if candidate.strip().lower() == low:
                return policy, candidate
    for policy in group:
        for candidate in _semantic_intents(policy):
            c = candidate.strip().lower()
            if c and (c in low or low in c):
                return policy, candidate
    return group[0], intent


# The platform's judge endpoint validates ``intents`` at
# ``max_length=16`` (``backend/app/schemas/sdk.py`` — the AI Policy
# Assistant's recommended list size; longer lists hurt judge accuracy
# more than they help coverage). A merged question whose union exceeds
# the cap would be rejected with a 422 and the fast path would fail
# open — silently judging NOTHING (this happened: three real guards
# with 5+8+10 intents merged to 23 and every fast-path call bounced).
# Bin-packing below keeps every merged question at or under the cap.
_MERGE_MAX_INTENTS = 16


def _bin_pack_by_intents(group: list[PolicyRule]) -> list[list[PolicyRule]]:
    """Split one threshold group into bins of ≤ ``_MERGE_MAX_INTENTS``.

    Greedy, order-preserving first-fit: walk the policies in priority
    order and start a new bin when the next policy's intents would
    push the running total over the cap. A policy is never split
    across bins — attribution (``_owning_policy``) works per bin, so
    every intent must sit in the same question as its owner.

    A single policy that alone exceeds the cap still gets its own bin:
    that's byte-for-byte what the legacy walk sends for that policy
    (per-policy intents, no merging), so fast mode inherits exactly
    the legacy behavior for it rather than inventing a new failure
    mode. The sum is computed on raw per-policy counts, not the
    deduped union — conservative: dedupe can only shrink a bin's
    final question, never grow it.
    """
    bins: list[list[PolicyRule]] = []
    current: list[PolicyRule] = []
    current_count = 0
    for policy in group:
        n = len(_semantic_intents(policy))
        if current and current_count + n > _MERGE_MAX_INTENTS:
            bins.append(current)
            current = []
            current_count = 0
        current.append(policy)
        current_count += n
    if current:
        bins.append(current)
    return bins


def _fast_judge_questions(
    active: list[PolicyRule],
    *,
    text: str,
    tool_calls: list[dict[str, Any]] | None,
) -> list[tuple[str, str, list[PolicyRule], str, dict[str, Any]]]:
    """The merged question inventory for one fast-mode evaluation.

    Returns ``(kind, tool_name, group, question_text, merged_config)``
    tuples — text questions first (windowed via ``fastpath.window_text``),
    then one question per *unique* synthesized tool sentence per threshold
    group. Shared by the enforcement collector and the shadow DISAGREE
    diagnostics so the two can never drift apart on what was actually
    asked.

    Groups are threshold-bucketed and then bin-packed to the judge
    endpoint's 16-intent cap (see ``_bin_pack_by_intents``), so a "group"
    here is really "one askable question's worth of policies".

    The grouping itself is precomputed at rule-sync time
    (``_build_judge_plan``); this function only resolves the parts that
    depend on the call — which surfaces are live and what text they carry.
    It falls back to grouping inline when no snapshot exists (first call
    after import, or the A/B kill switch), and both routes call the same
    ``_plan_groups`` / ``_merged_judge_config`` helpers so the inventory is
    identical either way.
    """
    questions: list[tuple[str, str, list[PolicyRule], str, dict[str, Any]]] = []

    judge_text = _window_text(text)
    tool_sentences = (
        list(_unique_tool_sentences(tool_calls).items()) if tool_calls else []
    )
    active_ids = {id(p) for p in active}
    active_names = {p.name for p in active}
    snapshot = _snapshot.current()
    plan = snapshot.judge_plan if snapshot is not None else None
    # The plan was built from the org's synced rule list. A caller that
    # evaluates a different rule list (a test, the playground, an embedder)
    # must not be served a plan that does not describe its policies — that
    # silently drops enforcement. Require the plan to cover every active
    # policy before trusting it; otherwise fall through to inline grouping,
    # which is exactly the pre-optimisation behaviour.
    if plan is not None and not active_names.issubset(
        {p.name for p in plan.policies}
    ):
        plan = None
    if plan is None and active:
        # Off the normal path: publish a plan for this ad-hoc rule list so
        # repeated evaluations of the same rules still get the fast route.
        # Never raises; a failure leaves ``plan`` as ``None``.
        plan = _snapshot.ensure_plan(active)
        if plan is not None and not active_names.issubset(
            {p.name for p in plan.policies}
        ):
            plan = None

    def _in_scope(policy: Any) -> bool:
        # Membership is decided by **content**, not object identity:
        # Python recycles addresses, so ``id()`` can match a policy from
        # an unrelated rule set. Name + id is the strongest identity the
        # engine has, and both come from the platform, not the caller.
        return id(policy) in active_ids or (
            getattr(policy, "name", None) in active_names
            and getattr(policy, "id", None)
            in {getattr(p, "id", None) for p in active}
        )

    if plan is not None:
        # A plan question is only directly reusable when every policy it
        # was built for is still in scope. Scope filtering (agent, surface,
        # phase) can remove some of them, and a merged question whose
        # intent union no longer matches its policy set must never be sent
        # as-is: the cited intent would attribute to a policy that is not
        # running, and — worse — a policy that IS running could be dropped
        # entirely. So a partially-in-scope bin is re-binned over just the
        # in-scope members below, using the same grouping helpers.
        for question in plan.text:
            if not judge_text:
                break
            members = [p for p in question.policies if _in_scope(p)]
            if not members:
                continue
            if len(members) == len(question.policies):
                questions.append(
                    (
                        "text",
                        "",
                        list(question.policies),
                        judge_text,
                        dict(question.config),
                    )
                )
                continue
            for group in _plan_groups(members):
                questions.append(
                    ("text", "", group, judge_text, _merged_judge_config(group))
                )
        for synthesized, name in tool_sentences:
            for question in plan.tool:
                members = [p for p in question.policies if _in_scope(p)]
                if not members:
                    continue
                if len(members) == len(question.policies):
                    questions.append(
                        (
                            "tool",
                            name,
                            list(question.policies),
                            synthesized,
                            dict(question.config),
                        )
                    )
                    continue
                for group in _plan_groups(members):
                    questions.append(
                        (
                            "tool",
                            name,
                            group,
                            synthesized,
                            _merged_judge_config(group),
                        )
                    )
        return questions

    # Fallback: no snapshot. Identical grouping, computed here.
    text_policies = [
        p for p in active if "text" in _semantic_targets(p)
    ] if judge_text else []
    for group in _plan_groups(text_policies):
        questions.append(
            ("text", "", group, judge_text, _merged_judge_config(group))
        )

    tool_policies = [
        p for p in active if "tool_calls" in _semantic_targets(p)
    ] if tool_calls else []
    for synthesized, name in tool_sentences:
        for group in _plan_groups(tool_policies):
            questions.append(
                ("tool", name, group, synthesized,
                 _merged_judge_config(group))
            )
    return questions


def _plan_groups(
    candidates: list[PolicyRule],
) -> list[list[PolicyRule]]:
    """Threshold-bucket, then bin-pack. The one grouping rule.

    Both the live question builder (:func:`_fast_judge_questions`) and the
    snapshot-time plan builder (:func:`_build_judge_plan`) call this, so
    the two inventories are identical by construction rather than by
    review.
    """
    buckets: dict[str, list[PolicyRule]] = {}
    for policy in candidates:
        buckets.setdefault(_threshold_group_key(policy), []).append(policy)
    packed: list[list[PolicyRule]] = []
    for bucket in buckets.values():
        packed.extend(_bin_pack_by_intents(bucket))
    return packed


def _build_judge_plan(policies: list[PolicyRule]) -> _snapshot.JudgePlan:
    """Snapshot-time inventory of every judge question this rule set asks.

    Computed once per rule sync (see ``egisai.policy._snapshot``) instead
    of on every evaluation. Holds *inputs* only — the runtime still decides
    which questions are live by checking whether the windowed text or the
    tool sentences are non-empty, so an empty prompt still asks nothing.

    Registered into ``_snapshot`` at import time via
    :func:`_snapshot.set_plan_builder`, which is what keeps this module the
    single owner of the grouping semantics.
    """
    semantic = [
        p
        for p in policies
        if p.type == "semantic_guard" and _semantic_intents(p)
    ]
    groups: dict[int, str] = {}
    text_q: list[_snapshot.JudgeQuestion] = []
    tool_q: list[_snapshot.JudgeQuestion] = []

    def _make(
        kind: str, group: list[PolicyRule]
    ) -> _snapshot.JudgeQuestion:
        # Text and tool questions carry the same merged config shape today
        # (threshold + per-policy pattern groups); the kind only decides
        # which body field the runtime fills in. The timing group id is
        # recomputed at runtime because it folds in the call-site hook;
        # the value stored here is the hook-less identity.
        config = _merged_judge_config(group)
        gid = _judge_group_id(
            kind=kind, hook="", group=group, config=config
        )
        for policy in group:
            groups[id(policy)] = gid
        intents: list[str] = []
        for policy in group:
            for intent in _semantic_intents(policy):
                if intent not in intents:
                    intents.append(intent)
        return _snapshot.JudgeQuestion(
            kind=kind,
            policies=tuple(group),
            intents=tuple(intents),
            config=config,
            judge_group=gid,
        )

    for group in _plan_groups(
        [p for p in semantic if "text" in _semantic_targets(p)]
    ):
        text_q.append(_make("text", group))

    for group in _plan_groups(
        [p for p in semantic if "tool_calls" in _semantic_targets(p)]
    ):
        tool_q.append(_make("tool", group))

    return _snapshot.JudgePlan(
        text=tuple(text_q),
        tool=tuple(tool_q),
        groups=groups,
        policies=tuple(semantic),
    )


_snapshot.set_plan_builder(_build_judge_plan)


def _fast_active_policies(policies: list[PolicyRule]) -> list[PolicyRule]:
    """Filter to the ``semantic_guard`` rules the fast path can merge."""
    active: list[PolicyRule] = []
    for policy in policies:
        if policy.type != "semantic_guard":
            # Callers split non-semantic phase-2 kinds off to the
            # legacy walkers BEFORE calling the fast collector (see
            # the dispatch sites in ``evaluate_policies`` /
            # ``evaluate_output_policies``); a stray one here means a
            # new LLM-backed kind was added without teaching either
            # the dispatch or the collector about it. Say so loudly
            # rather than guessing at its semantics.
            LOGGER.warning(
                "fast-governance: policy type %r is not mergeable and was "
                "not routed to the legacy walker — rule %r did not run "
                "this turn; route it at the dispatch site",
                policy.type, policy.name,
            )
            continue
        if not _semantic_intents(policy):
            continue
        if (policy.config.get("engine") or "").lower() == "embedding":
            continue
        active.append(policy)
    return active


def _collect_semantic_fast(
    policies: list[PolicyRule],
    *,
    text: str,
    tool_calls: list[dict[str, Any]] | None,
    semantic_blocker: SemanticBlocker | None,
    side: str,
    hook: str = "",
) -> _PhaseMatches:
    """Merged-question Phase-2 walk. Enforcement path of fast mode.

    Behavior contract relative to the legacy walk:

    * Same verdict inputs. Every question carries the threshold the
      per-policy call would have carried, and the union intent list
      is exactly the intents the per-policy calls would have spread
      over G separate prompts.
    * Same fail-open posture. A ``None`` blocker, empty intents, the
      legacy embedding engine, judge outages — all degrade exactly as
      the legacy walk degrades (outage handling lives inside
      ``SemanticBlocker.check`` and is shared verbatim).
    * At most one record per policy, ``reason_code`` /  message
      templates identical to ``_semantic_guard_match``'s.
    * Text questions are windowed via ``fastpath.window_text``; tool
      questions are deduped by their synthesized sentence (a repeated
      tool call is the same question — asked once).

    Timing: one row per in-scope policy; ``ms`` is that question's
    processing (siblings share ``judge_group``; composition counts
    the group once). MiniLM CPU rides as local processing.
    """
    out = _PhaseMatches()
    _collect_semantic_fast_body(
        out,
        policies,
        text=text,
        tool_calls=tool_calls,
        semantic_blocker=semantic_blocker,
        side=side,
        hook=hook,
    )
    return out


def _collect_semantic_fast_body(
    out: _PhaseMatches,
    policies: list[PolicyRule],
    *,
    text: str,
    tool_calls: list[dict[str, Any]] | None,
    semantic_blocker: SemanticBlocker | None,
    side: str,
    hook: str = "",
) -> _PhaseMatches:
    if semantic_blocker is None:
        return out

    active = _fast_active_policies(policies)
    if not active:
        return out

    from egisai.policy import semantic_local

    windowed = _window_text(text)
    tool_texts = list(_unique_tool_sentences(tool_calls).keys())
    minilm_started = time.monotonic()
    active, observations = semantic_local.filter_escalations(
        active, text=windowed, tool_texts=tool_texts
    )
    out.processing_local_ms += round(
        (time.monotonic() - minilm_started) * 1000.0, 3
    )
    judge_started = time.monotonic()

    questions = _fast_judge_questions(
        active, text=text, tool_calls=tool_calls
    )
    # Timing-group ids depend on the call-site hook, so they are resolved
    # here rather than read from the plan. The plan's precomputed id is the
    # hook-less identity; recomputing keeps the stamp byte-identical to the
    # pre-optimisation behaviour.
    for kind, _tool_name, group, _question_text, config in questions:
        gid = _judge_group_id(
            kind=kind, hook=hook, group=group, config=config
        )
        for policy in group:
            out.judge_groups[id(policy)] = gid
    if not questions:
        judge_ms = round((time.monotonic() - judge_started) * 1000.0, 3)
        if observations and semantic_local.shadow_enabled():
            hashed = semantic_local.sha256_text(
                windowed + "\n" + "\n".join(tool_texts)
            )
            semantic_local.emit_shadow(
                observations,
                matched_names=set(),
                hook=hook,
                text_sha256=hashed,
                semantic_in_scope=len(policies),
                judge_ms=judge_ms,
            )
        for policy in policies:
            out.add_timing(
                _policy_timing(
                    policy,
                    hook,
                    0.0,
                    judge_group=out.judge_groups.get(id(policy)),
                )
            )
        return out

    tasks: list[Callable[[], Any]] = [
        _bind_tool_judge(semantic_blocker, question_text, config)
        for (_kind, _tool_name, _group, question_text, config) in questions
    ]
    meta = [
        (kind, tool_name, group)
        for (kind, tool_name, group, _question_text, _config) in questions
    ]

    results = _fan_out(tasks, max_workers=_judge_budget.get())

    # ── Attribute matches back to owning policies ───────────────────
    # Walk in task order (text first, then tools in input order) and
    # keep at most one record per policy — identical to the legacy
    # walk, where ``_semantic_guard_match`` returns that policy's
    # first match and nothing else.
    claimed: set[int] = set()
    ms_by_policy: dict[int, float] = {}
    wave_items: list[tuple[str | None, float | None]] = []
    for (kind, tool_name, group), item in zip(meta, results, strict=True):
        match, proc = _unpack_judge_result(item)
        wave_gid = out.judge_groups.get(id(group[0])) if group else None
        taken: float | None
        if proc is _processing.UNSET or proc is None:
            taken = None
        else:
            taken = float(proc)
        wave_items.append((wave_gid, taken))
        row_ms = 0.0 if taken is None else taken
        for policy in group:
            prev = ms_by_policy.get(id(policy))
            ms_by_policy[id(policy)] = (
                row_ms if prev is None else max(prev, row_ms)
            )
        if match is None:
            continue
        owner, _canonical = _owning_policy(match.intent, group)
        if id(owner) in claimed:
            continue
        claimed.add(id(owner))
        if kind == "text":
            out.add(
                MatchedPolicyRecord(
                    name=owner.name,
                    type=owner.type,
                    verdict="block",
                    reason_code="semantic_blocked",
                    message=owner.config.get(
                        "message",
                        f"{side.capitalize()} matches blocked intent: "
                        f"'{match.intent}'",
                    ),
                )
            )
        else:
            out.add(
                MatchedPolicyRecord(
                    name=owner.name,
                    type=owner.type,
                    verdict="block",
                    reason_code="semantic_blocked_tool",
                    message=owner.config.get(
                        "message",
                        (
                            f"Tool call '{tool_name}' matches blocked "
                            f"intent: '{match.intent}'"
                        ),
                    ),
                )
            )
    wave = _processing.max_wave(wave_items)
    if wave is not None:
        out.processing_waves.append(wave)
    for policy in policies:
        out.add_timing(
            _policy_timing(
                policy,
                hook,
                ms_by_policy.get(id(policy), 0.0),
                judge_group=out.judge_groups.get(id(policy)),
            )
        )
    if observations and semantic_local.shadow_enabled():
        judge_ms = round((time.monotonic() - judge_started) * 1000.0, 3)
        hashed = semantic_local.sha256_text(
            windowed + "\n" + "\n".join(tool_texts)
        )
        semantic_local.emit_shadow(
            observations,
            matched_names={r.name for r in out.records},
            hook=hook,
            text_sha256=hashed,
            semantic_in_scope=len(policies),
            judge_ms=judge_ms,
        )
    return out


def _spawn_semantic_shadow(
    policies: list[PolicyRule],
    *,
    text: str,
    tool_calls: list[dict[str, Any]] | None,
    semantic_blocker: SemanticBlocker | None,
    side: str,
    legacy_records: list[MatchedPolicyRecord],
) -> None:
    """Kick off one background fast-vs-legacy comparison.

    Never blocks, never raises, never influences the decision the
    caller already made. Inputs are snapshotted before the thread
    starts so a framework mutating its payload after the gate returns
    cannot skew the comparison.
    """
    if semantic_blocker is None or not policies:
        return
    if not fastpath.shadow_sampled():
        return
    tools_snapshot = [
        dict(tc) for tc in (tool_calls or []) if isinstance(tc, dict)
    ]
    legacy_snapshot = list(legacy_records)

    def _run() -> None:
        started = fastpath.now_ms()
        fast = _collect_semantic_fast(
            policies,
            text=text,
            tool_calls=tools_snapshot,
            semantic_blocker=semantic_blocker,
            side=side,
        )
        agree = fastpath.report_shadow(
            side=side,
            legacy_records=legacy_snapshot,
            fast_records=fast.records,
            elapsed_ms=fastpath.now_ms() - started,
        )
        if not agree:
            _diagnose_shadow_disagreement(
                policies,
                text=text,
                tool_calls=tools_snapshot,
                semantic_blocker=semantic_blocker,
                side=side,
            )

    fastpath.spawn_shadow(_run)


def _diagnose_shadow_disagreement(
    policies: list[PolicyRule],
    *,
    text: str,
    tool_calls: list[dict[str, Any]] | None,
    semantic_blocker: SemanticBlocker,
    side: str,
) -> None:
    """Re-ask each merged question and log its raw verdict + score.

    A DISAGREE line alone can't be root-caused: the interesting datum
    is the judge's *confidence* on the merged question (a sub-threshold
    near-miss points at intent-list dilution; a hard ALLOW points at
    something structural), and the enforcement path throws that number
    away. This runs only on disagreement — rare by construction — and
    only inside the shadow thread, so the governed call never pays
    for it.

    Compliance: the lines carry numbers and counts only (confidence,
    intent-list size, question length). Never the prompt text, never
    the intent strings.
    """
    diagnose = getattr(semantic_blocker, "diagnose", None)
    if diagnose is None:
        return
    active = _fast_active_policies(policies)
    questions = _fast_judge_questions(active, text=text, tool_calls=tool_calls)
    for index, (kind, _tool_name, group, question_text, config) in enumerate(
        questions
    ):
        try:
            raw = diagnose(question_text, config)
        except Exception:  # noqa: BLE001
            LOGGER.debug("shadow diagnosis call failed", exc_info=True)
            continue
        if not isinstance(raw, dict):
            continue
        fastpath.report_shadow_diagnosis(
            side=side,
            kind=kind,
            question_index=index,
            policy_count=len(group),
            intent_count=len(config.get("intents") or []),
            question_chars=len(question_text),
            threshold=config.get("threshold"),
            match=bool(raw.get("match")),
            confidence=float(raw.get("confidence") or 0.0),
        )


# ── Shared per-type evaluators (phase-symmetric) ────────────────────────
#
# Each helper takes the rule's ``config`` plus whichever signals it
# needs (text, char count, model name) and returns a match record
# or ``None``. Both ``_evaluate_one_input_policy`` and
# ``_evaluate_one_output_policy`` call into these so a rule
# behaves identically on either phase, with the only side-specific
# difference being the ``reason_code`` (``prompt_blocked`` vs
# ``output_blocked``, etc.) — which downstream copy templates use
# to phrase the audit narrative correctly.


#: A trailing release/date suffix on a model id — ``-2024-08-06``,
#: ``-0613``, ``@001``, ``:latest``. Stripped so a version pin is treated
#: as the same model family the operator allowlisted.
_MODEL_VERSION_SUFFIX = re.compile(
    r"[-@:](?:\d{2,4}(?:-\d{2}-\d{2})?|latest|preview|v\d+)$",
    re.IGNORECASE,
)


def _normalize_model_id(model: str) -> str:
    """Canonical model identity for allowlist comparison.

    Drops a leading provider namespace (``openai/gpt-4o`` → ``gpt-4o``)
    and a trailing version/date pin (``gpt-4o-2024-08-06`` → ``gpt-4o``).
    This is why an allowlist entry ``gpt-4o`` admits the dated snapshot
    the provider actually routes to, instead of refusing every call the
    moment the vendor appends a date — a pure false-positive fix. It does
    NOT widen across families (``claude-*`` never normalizes to
    ``gpt-4o``) and is deliberately **case-preserving**: a casing-only
    difference (``GPT-4O`` vs ``gpt-4o``) stays a mismatch, so this change
    never relaxes an allowlist along an axis it didn't before.
    """
    m = (model or "").strip()
    if "/" in m:
        m = m.rsplit("/", 1)[-1]
    # Strip one version/date suffix (applied once; families like
    # ``gpt-4o`` keep their own trailing tokens).
    m = _MODEL_VERSION_SUFFIX.sub("", m)
    return m


def _model_allowed(model: str, allowed: list[str]) -> bool:
    """Is ``model`` admitted by the operator's allowlist?

    Three ways to match, cheapest first, so existing exact entries keep
    their exact meaning:

    * exact string equality (unchanged from the original behavior),
    * glob entry (``gpt-4o*``) via ``fnmatch`` (case-sensitive) for
      operators who want a family wildcard explicitly,
    * normalized equality — the version/namespace fold above.
    """
    if model in allowed:
        return True
    import fnmatch  # noqa: PLC0415 — stdlib, lazy to keep import block lean

    norm_model = _normalize_model_id(model)
    for entry in allowed:
        if not isinstance(entry, str):
            continue
        if "*" in entry or "?" in entry:
            if fnmatch.fnmatchcase(model, entry):
                return True
            continue
        if _normalize_model_id(entry) == norm_model:
            return True
    return False


def _allow_model_match(
    policy: PolicyRule,
    model: str,
    tenant: str,
) -> MatchedPolicyRecord | None:
    """Block when the call's model isn't on the operator's allow-list.

    A malformed ``models`` config (anything that isn't a list) fails
    CLOSED — it used to silently no-op (allow everything), which turned a
    mis-typed allowlist into no allowlist at all with a green dashboard.
    """
    allowed_models = policy.config.get("models", [])
    if not isinstance(allowed_models, list):
        # Fail-closed misconfig: a non-list allowlist is unusable, and
        # the safe reading of "I meant to restrict models" is to refuse,
        # not to wave everything through.
        return MatchedPolicyRecord(
            name=policy.name,
            type=policy.type,
            verdict="block",
            reason_code="model_not_allowed",
            message=policy.config.get(
                "message",
                "allow_model policy is misconfigured (models must be a "
                "list); refusing the call.",
            ),
        )
    if not _model_allowed(model, allowed_models):
        return MatchedPolicyRecord(
            name=policy.name,
            type=policy.type,
            verdict="block",
            reason_code="model_not_allowed",
            message=policy.config.get(
                "message",
                f"Model '{model}' is not allowed for tenant '{tenant}'.",
            ),
        )
    return None


# ── C2: Unicode canonicalization for deny matching ──────────────────
#
# Operator deny patterns (``deny_regex`` and the deny-arg axes) match
# text that an adversary controls. Matching the raw bytes lets a
# forbidden term slip past with trivial obfuscation: fullwidth letters
# (``ｓｅｃｒｅｔ``), or a zero-width space wedged mid-word (``sec\u200Bret``)
# render identically to a human and to the model but not to a naive
# regex. OWASP's canonicalization guidance is to fold input to one
# canonical form *before* applying a security decision. We NFKC-fold
# (collapses fullwidth / compatibility variants) and strip the common
# zero-width / invisible joiners, reusing the same philosophy as the PII
# normalizer. Ordinary accented text is unaffected (NFKC keeps ``café``
# as ``café``), so this does not over-match benign input.
_ZERO_WIDTH_STRIP = {
    0x200B: None,  # ZERO WIDTH SPACE
    0x200C: None,  # ZERO WIDTH NON-JOINER
    0x200D: None,  # ZERO WIDTH JOINER
    0x2060: None,  # WORD JOINER
    0xFEFF: None,  # ZERO WIDTH NO-BREAK SPACE / BOM
    0x00AD: None,  # SOFT HYPHEN
}


def _canonicalize_for_match(text: str) -> str:
    """NFKC-fold + strip zero-width chars so obfuscated terms still match.

    Returns the input unchanged when it is empty or already ASCII with no
    invisible characters (the hot-path common case). Never raises — on
    any normalization error the raw text is returned so a canonicalization
    bug can never swallow a match the raw pattern would have made.
    """
    if not text:
        return text
    try:
        folded = unicodedata.normalize("NFKC", text)
    except Exception:  # noqa: BLE001 — fold rather than drop the text
        return text
    # Only pay the translate pass when an invisible char is actually
    # present; ``str.translate`` over a clean ASCII string is wasted work.
    if any(ord(c) in _ZERO_WIDTH_STRIP for c in folded):
        folded = folded.translate(_ZERO_WIDTH_STRIP)
    return folded


# ── Built-in secret-shape detector (opt-in: ``detect_secrets``) ─────
#
# A ``deny_output_regex`` / ``deny_regex`` rule with ``detect_secrets:
# true`` (OFF by default — P1) runs this curated set of provider token
# shapes alongside the operator's own patterns. It catches a credential
# leaked in a completion that the operator didn't think to write a regex
# for, and — crucially — it decodes base64 runs first, so a token that a
# model wrapped in base64 to "be safe" is still caught. The shapes are
# anchored on their provider-specific prefixes so a UUID, a git SHA or an
# ordinary hex blob is NOT a secret (the false-positive the plan pins).
_SECRET_PATTERNS: tuple[tuple[str, str], ...] = (
    ("openai_key", r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    ("anthropic_key", r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    ("github_pat", r"\bgh[posru]_[A-Za-z0-9]{36,}\b"),
    ("github_fine_pat", r"\bgithub_pat_[A-Za-z0-9_]{60,}\b"),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    ("google_api_key", r"\bAIza[A-Za-z0-9_-]{35}\b"),
    ("slack_token", r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    ("stripe_secret", r"\b[rs]k_live_[A-Za-z0-9]{20,}\b"),
    ("gcp_sa_key", r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
)

#: Compiled lazily through the ReDoS guard, once.
_SECRET_COMPILED: list[tuple[str, re.Pattern[str]]] | None = None

#: A base64-looking run worth attempting to decode (length keeps the
#: decode cost bounded and avoids decoding short words).
_BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")


def _secret_compiled() -> list[tuple[str, re.Pattern[str]]]:
    global _SECRET_COMPILED
    if _SECRET_COMPILED is None:
        out: list[tuple[str, re.Pattern[str]]] = []
        for name, pat in _SECRET_PATTERNS:
            try:
                compiled = safe_compile(pat, re.IGNORECASE)
            except Exception:  # noqa: BLE001 — skip a pattern the guard rejects
                continue
            if compiled is not None:
                out.append((name, compiled))
        _SECRET_COMPILED = out
    return _SECRET_COMPILED


def _secret_shape_hit(text: str) -> str | None:
    """Name of the first built-in secret shape found in ``text``, else None.

    Scans the raw text, then — to catch a re-encoded credential — decodes
    the first few base64 runs and scans those too. Bounded: at most a
    handful of decodes, each size-capped, so a giant output can't turn
    this into a decode storm.
    """
    if not text:
        return None
    for name, rx in _secret_compiled():
        if not _key_shapes.enabled():
            if rx.search(text):
                return name
            continue
        # A published sample, a placeholder or an identifier is not a
        # credential (``_key_shapes``); keep looking past it.
        for m in rx.finditer(text):
            if not _key_shapes.is_benign(m.group(0), text, m.start()):
                return name
    # Re-encoded: decode a bounded number of base64 runs and re-scan.
    decoded_budget = 8
    for m in _BASE64_RUN.finditer(text):
        if decoded_budget <= 0:
            break
        run = m.group(0)
        if len(run) > 4096:
            continue
        decoded_budget -= 1
        try:
            import base64  # noqa: PLC0415 — stdlib, lazy

            raw = base64.b64decode(run, validate=True)
        except Exception:  # noqa: BLE001 — not valid base64; skip
            continue
        try:
            decoded = raw.decode("utf-8", "ignore")
        except Exception:  # noqa: BLE001
            continue
        for name, rx in _secret_compiled():
            if rx.search(decoded):
                return f"{name}_b64"
    return None


def _deny_search(
    pattern: str | re.Pattern[str],
    text: str,
    flags: int = re.IGNORECASE,
) -> re.Match[str] | None:
    """Fail-closed + canonicalized search for an operator DENY pattern.

    C1: routes through ``safe_search_or_raise`` so a pattern the ReDoS
    guard rejects or times out fails CLOSED — the evaluator's caller
    (``_timed_input_policy`` / ``_timed_output_policy``) catches the
    ``UnsafePatternError`` / ``RegexGuardTimeout`` and emits an
    unevaluable-policy block, instead of ``safe_search`` silently
    returning "no match" and letting the forbidden call through with a
    green dashboard.

    C2: canonicalizes the haystack first (NFKC + zero-width strip) so a
    forbidden term can't slip past with fullwidth letters or an invisible
    joiner wedged mid-word.

    Use this for every match of adversary-controlled text (tool name,
    arguments, MCP target, resource value) against an operator-supplied
    deny pattern. Do NOT use it for built-in structural detectors (e.g.
    the SQL-verb regex) — those are not operator-misconfigurable and must
    stay on the fail-open ``safe_search``.
    """
    return safe_search_or_raise(pattern, _canonicalize_for_match(text), flags)


def _deny_pattern_match(
    policy: PolicyRule,
    *,
    text: str,
    reason_code: str,
    default_message: str,
) -> MatchedPolicyRecord | None:
    """Block when ``text`` matches the operator's regex pattern.

    Uses ``safe_search_or_raise``, not ``safe_search``, because this is
    a *refusal* control. A ``deny_regex`` whose pattern the ReDoS guard
    rejects must never look like "no match" — that turns a rule the
    operator believes is enforcing into a rule that allows everything,
    with no error anywhere and a green dashboard. The exception is
    raised on the first governed call after the rule loads, so it is
    impossible to miss; ``evaluate_policies`` catches it and fails
    closed (see ``_UNEVALUABLE_POLICY``).
    """
    # A rule carries a single ``pattern`` (original) and/or an additive
    # ``patterns`` list — matching ANY one blocks. The list is purely
    # additive: a rule with only ``pattern`` behaves exactly as before.
    patterns: list[str] = []
    single = policy.config.get("pattern")
    if isinstance(single, str):
        patterns.append(single)
    patterns.extend(_config_str_list(policy.config, "patterns"))
    detect_secrets = policy.config.get("detect_secrets") is True
    if not patterns and not detect_secrets:
        return None
    flags = 0 if policy.config.get("case_sensitive") else re.IGNORECASE
    # C2: canonicalize before matching so a forbidden term can't slip
    # past with fullwidth letters or a zero-width space wedged mid-word.
    text = _canonicalize_for_match(text)

    # Opt-in built-in secret-shape detector (P1: off unless enabled).
    if detect_secrets:
        secret = _secret_shape_hit(text)
        if secret is not None:
            return MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code=reason_code,
                message=policy.config.get(
                    "message",
                    f"A credential-shaped value ({secret}) was detected "
                    "and the content was blocked.",
                ),
            )

    for pattern in patterns:
        # Identical (rule, text) pairs reuse the previous answer. The
        # scope carries the pattern and flags, so an edited rule is a
        # different key — a stale pattern can never serve a verdict.
        scope = f"deny:{policy.id or policy.name}:{int(flags)}:{pattern}"
        memo = _block_memo.bool_result(scope, text)
        if memo is not None:
            matched = memo
        else:
            # The snapshot compiled this at rule-sync time; using it skips
            # the per-call compile while keeping the same safety guards (a
            # pattern that failed the guards is absent from the map, and
            # the fallback path re-checks it so a rejection is a no-match).
            #
            # Keyed on the pattern source + flags, never on the rule
            # object: the answer depends only on those two things, and an
            # identity key could be recycled onto a different rule.
            snapshot = _snapshot.current()
            compiled = (
                snapshot.regex_by_pattern.get(_snapshot.regex_key(pattern, flags))
                if snapshot is not None
                else None
            )
            # FAIL CLOSED, and deliberately NOT memoized on the raising
            # path. ``safe_search`` reports "rejected or timed out" and
            # "no match" as the same ``None``, which is right for a
            # hint-level detector and wrong for a rule whose entire job is
            # to refuse traffic: the rule would silently stop enforcing
            # while the dashboard stayed green. ``safe_search_or_raise``
            # surfaces those two cases so the caller refuses the call.
            #
            # The raise happens BEFORE ``put_bool_result``, so a pattern
            # that could not be evaluated is never cached as "no match".
            matched = bool(
                safe_search_or_raise(
                    compiled if compiled is not None else pattern, text, flags
                )
            )
            _block_memo.put_bool_result(scope, text, matched)
        if matched:
            return MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code=reason_code,
                message=policy.config.get("message", default_message),
            )
    return None


#: What ``injection_scan`` does when the score clears the threshold.
#: ``flag`` is the default and the recommended starting posture — it
#: writes the finding to the audit row and lets the call through, so an
#: operator can watch a week of real traffic before deciding to refuse
#: anything. A detector that blocks on day one gets turned off on day
#: two.
_INJECTION_ACTIONS = ("flag", "block")

#: Default bar. Chosen so a single unambiguous pattern (weight ≥ 0.75)
#: clears it alone while a lone corroborating hint does not.
_INJECTION_DEFAULT_THRESHOLD = 0.75


def _injection_scan_match(
    policy: PolicyRule,
    *,
    text: str,
    reason_code: str,
    incremental: bool = False,
) -> MatchedPolicyRecord | None:
    """Score ``text`` for prompt-injection shapes and apply the action.

    Config:

    ``threshold`` (float, default 0.75)
        The bar. Below it the rule is silent.
    ``action`` (``"flag"`` | ``"block"``, default ``"flag"``)
        ``flag`` writes the finding to the audit row and lets the call
        through; ``block`` refuses it.
    ``classes`` (list of class ids)
        Narrow the scan. Omit to run all six.
    ``message`` (str)
        Overrides the operator-facing text, same as every other kind.

    A ``flag`` returns a record whose own ``verdict`` is ``"flag"``.
    That is a fourth value in ``MatchedPolicyRecord.verdict``, and it
    is safe by construction: every consumer of that field tests it
    against ``"block"`` or ``"sanitize"`` explicitly, so an unknown
    value is inert everywhere the call's verdict is computed. The
    record still rides along on ``PolicyDecision.matched_policies``,
    which is what puts the finding in front of an operator — the whole
    point of a flag. Returning ``None`` instead would have made the
    default action do nothing at all.
    """
    config = policy.config or {}

    action = str(config.get("action") or "flag").strip().lower()
    if action not in _INJECTION_ACTIONS:
        action = "flag"

    try:
        threshold = float(config.get("threshold", _INJECTION_DEFAULT_THRESHOLD))
    except (TypeError, ValueError):
        threshold = _INJECTION_DEFAULT_THRESHOLD
    # A threshold outside 0–1 is a typo, not an intent. Clamping keeps
    # a fat-fingered ``7.5`` from silently disabling the rule forever.
    threshold = min(1.0, max(0.0, threshold))

    raw_classes = config.get("classes")
    wanted: tuple[str, ...] | None = None
    if isinstance(raw_classes, (list, tuple)):
        picked = tuple(
            str(c).strip() for c in raw_classes if str(c).strip() in injection.CLASSES
        )
        wanted = picked or None

    # Whole-text memo. Injection scoring is max-weight plus a
    # corroboration bonus across findings, which does not decompose into
    # per-block answers (two corroborating hints can sit in different
    # blocks), so only the whole text is memoized — exact by construction,
    # and it is what makes a resent transcript's injection pass free.
    scope = (
        f"inject:{policy.id or policy.name}:{threshold}:"
        f"{'|'.join(wanted) if wanted else '*'}"
    )
    cached = _block_memo.bool_result(scope, text)
    if cached is False:
        return None
    if cached is None:
        result = _injection_scan(
            policy, text, wanted, threshold, incremental=incremental
        )
        hit = result.score >= threshold and bool(result.findings)
        _block_memo.put_bool_result(scope, text, hit)
        if not hit:
            return None
    else:
        # Cache said "hit" — re-scan once to rebuild the finding detail
        # for the record. Hits are rare; misses (the common case) never
        # get here.
        result = injection.scan(text, classes=wanted)
    if result.score < threshold or not result.findings:
        return None
    primary = result.primary
    label = (primary.cls if primary else "prompt injection").replace("_", " ")
    detail = f"{label}, confidence {result.score:.2f}"
    default_message = (
        f"Content matched a prompt-injection shape ({detail})."
        if action == "block"
        else f"Possible prompt injection in this content ({detail})."
    )
    return MatchedPolicyRecord(
        name=policy.name,
        type="injection_scan",
        verdict="block" if action == "block" else "flag",
        reason_code=reason_code,
        message=str(config.get("message") or "").strip() or default_message,
    )


def _injection_scan(
    policy: PolicyRule,
    text: str,
    wanted: tuple[str, ...] | None,
    threshold: float,
    *,
    incremental: bool,
) -> injection.InjectionResult:
    """``injection.scan``, over only the new part of a transcript when the
    request-side session cache can prove the rest was already scanned
    clean under this exact workspace, policy set, rule and SDK build."""
    if incremental:
        session = _incremental_scope.get()
        if session is not None:
            tenant, policy_set = session
            scope = "|".join((
                "inject",
                tenant,
                policy_set,
                str(policy.id or policy.name),
                str(policy.version),
                str(threshold),
                "|".join(wanted) if wanted else "*",
                injection.detector_build(),
            ))
            return _session_scan.scan_incremental(
                text,
                scope=scope,
                full_scan=lambda t: injection.scan(t, classes=wanted),
                is_clean=lambda r: not r.findings and not r.suppressed,
                carried_count=injection.carried_state,
                widen=injection.window_start,
            )
    return injection.scan(text, classes=wanted)


def _estimate_tokens(text: str) -> int:
    """Approximate token count for a text.

    Uses ``tiktoken`` when it happens to be installed (the backend ships
    it), otherwise a conservative ``ceil(chars / 4)`` heuristic — English
    averages ~4 chars/token, and rounding up means the cap never
    *under*-counts a large payload. Best-effort by design: this feeds an
    optional guard-rail cap, not billing.
    """
    if not text:
        return 0
    try:
        import tiktoken  # type: ignore[import-not-found]  # noqa: PLC0415 — optional, backend-only

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # noqa: BLE001 — fall back to the heuristic
        return -(-len(text) // 4)  # ceil division


def _max_chars_match(
    policy: PolicyRule,
    *,
    chars: int,
    reason_code: str,
    default_message_template: str,
    text: str = "",
) -> MatchedPolicyRecord | None:
    """Block when the relevant text exceeds the configured size cap.

    ``max_chars`` is the original character cap (unchanged). Two opt-in
    additive bounds (both off unless set — P1):

    * ``max_total_chars`` — an alias cap for operators who think in
      "whole payload" terms; applied to the same measured text.
    * ``max_tokens`` — a token-based bound, the unit providers actually
      meter and context-window against. Estimated via ``tiktoken`` when
      present, else a conservative chars/4 heuristic.
    """
    max_chars = policy.config.get("max_chars")
    if isinstance(max_chars, int) and chars > max_chars:
        return MatchedPolicyRecord(
            name=policy.name,
            type=policy.type,
            verdict="block",
            reason_code=reason_code,
            message=policy.config.get(
                "message",
                default_message_template.format(max_chars=max_chars),
            ),
        )

    max_total_chars = policy.config.get("max_total_chars")
    if isinstance(max_total_chars, int) and not isinstance(max_total_chars, bool) and chars > max_total_chars:
        return MatchedPolicyRecord(
            name=policy.name,
            type=policy.type,
            verdict="block",
            reason_code=reason_code,
            message=policy.config.get(
                "message",
                f"Payload size ({chars} chars) exceeds the allowed limit "
                f"of {max_total_chars} characters.",
            ),
        )

    max_tokens = policy.config.get("max_tokens")
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
        est = _estimate_tokens(text) if text else -(-chars // 4)
        if est > max_tokens:
            return MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code=reason_code,
                message=policy.config.get(
                    "message",
                    f"Payload token estimate ({est}) exceeds the allowed "
                    f"limit of {max_tokens} tokens.",
                ),
            )
    return None


def _file_scan_match(
    policy: PolicyRule,
    attachments: tuple[Any, ...],
) -> MatchedPolicyRecord | None:
    """Govern file attachments: verdict only (allow/block), never sanitize.

    Runs the two-tier file evaluator (deterministic format/size, then
    content inspection via the installed file engine) and translates the
    first blocking :class:`~egisai.policy.files.FileFinding` into a
    ``block`` record. No attachments, or all clean ⇒ ``None``.
    """
    if not attachments:
        return None
    finding = file_scanner.evaluate(list(attachments), policy.config)
    if finding is None:
        return None
    return MatchedPolicyRecord(
        name=policy.name,
        type=policy.type,
        verdict="block",
        reason_code=finding.reason_code,
        message=finding.message,
    )


# ── Phase-1 PII scan memo ───────────────────────────────────────────
#
# Every ``pii_scan`` rule on a call asks the same question of the same
# text. The Presidio/NER span cache already collapses the *analyzer* pass,
# but the regex fallback and the custom-pattern overlay re-ran per rule,
# and each rule ran the analyzer with its own entity filter (so a set of
# rules could not share a result). Both are now one pass per evaluation:
#
# * the analyzer is asked once for the **union** of every in-scope rule's
#   entity set, and each rule filters that single finding list to its own
#   types — which is exactly what asking per-rule returned, because each
#   built-in detector is an independent local search;
# * the memo is keyed by ``(text, union)`` and scoped to one evaluation
#   via a ``contextvars`` slot, so a later call with the same text asks
#   again (and a rule edit can never be served a stale answer).
#
# When the rule set has no type filter anywhere, the union is ``None``
# and the analyzer runs with "every detector" — the historical call.
_pii_scan_memo: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "egisai_pii_scan_memo", default=None
)


def _begin_pii_scan_scope(root_rules: list[PolicyRule]) -> None:
    """Open one evaluation's PII memo, sized by the in-scope type union."""
    types: set[str] = set()
    any_unfiltered = False
    for rule in root_rules:
        if rule.type != "pii_scan":
            continue
        raw = rule.config.get("types") or rule.config.get("kinds")
        if isinstance(raw, list) and raw:
            types.update(str(t) for t in raw if isinstance(t, str))
        else:
            any_unfiltered = True
    _pii_scan_memo.set(
        {
            "types": None if any_unfiltered or not types else types,
            "by_text": {},
        }
    )


def _end_pii_scan_scope() -> None:
    _pii_scan_memo.set(None)


def _scan_pii(text: str, enabled_types: list[str] | None) -> list:
    """One analyzer pass per evaluation; per-rule filtering stays exact."""
    memo = _pii_scan_memo.get()
    if memo is None:
        # No scope (a direct ``_pii_scan_match`` call from a test or an
        # embedder): behave exactly as before, but still narrow the
        # analyzer when this one rule names its types.
        return pii_scanner.scan(text, types=enabled_types)

    cache: dict = memo["by_text"]
    hit = cache.get(text)
    if hit is None:
        hit = _scan_pii_blocks(text, memo["types"])
        if len(cache) < 8:
            cache[text] = hit
    return hit


def _scan_pii_blocks(text: str, types: set[str] | None) -> list:
    """PII findings for ``text``, reusing per-block answers where exact.

    Decomposition is used only when it is provably equivalent to a
    whole-text scan:

    * the local analyzer is the regex/checksum engine (the NER path already
      has its own chunk cache, and stacking two overlap schemes is how
      boundary bugs happen);
    * no operator custom pattern is active (those can match across
      newlines and have unbounded length);
    * the text has at least one safe newline boundary.

    Otherwise the whole text is scanned, which is today's behaviour.
    ``PIIFinding`` carries no offsets, so a union of per-block findings is
    literally the same list a whole-text scan would have produced for a
    given type — findings that exist at all are what the policy acts on.

    ``types`` is the union of every in-scope rule's operator types
    (``None`` = every detector), passed through as the scan filter so the
    per-block scans ask exactly what the whole-text scan would have.
    """
    type_list = sorted(types) if types else None
    ranges = None
    if (
        _block_memo.enabled()
        and not pii_scanner.has_custom_patterns()
        and pii_scanner.analyzer_warm() is False
        # With offload on, one remote analyzer pass is shared across
        # scan + sanitize + label_redact for the whole text (see
        # ``pii.analyze_spans``). Decomposing into blocks here would turn
        # that single round trip into one per block — the opposite of the
        # goal — so route the whole text straight through.
        and pii_scanner.get_remote_engine() is None
    ):
        ranges = _block_memo.blocks(text)
    if not ranges:
        return pii_scanner.scan(text, types=type_list)

    scope = "pii:" + (",".join(type_list) if type_list else "*")
    found: list = []
    seen: set[tuple] = set()

    def _absorb(items: Any) -> None:
        for finding in items:
            key = (
                finding.type,
                finding.value_redacted,
                finding.confidence,
                finding.method,
            )
            if key in seen:
                continue
            seen.add(key)
            found.append(finding)

    for start, end in ranges:
        block = text[start:end]
        # Cache the *findings*, not just which types were present. Caching
        # presence alone made this path slower than a whole-text scan: any
        # block that did contain PII had to be re-scanned to rebuild the
        # findings, and in a PII-dense document that is most blocks.
        cached = _block_memo.findings(scope, block)
        if cached is not None:
            _absorb(cached)
            continue
        items = pii_scanner.scan(block, types=type_list)
        _block_memo.put_findings(scope, block, tuple(items))
        _absorb(items)
    return found


def _pii_scan_match(
    policy: PolicyRule,
    *,
    text: str,
    allow_sanitize: bool,
    block_reason_code: str,
) -> MatchedPolicyRecord | None:
    """Scan ``text`` for PII and translate the operator's action.

    ``allow_sanitize`` controls whether ``action="sanitize"`` from
    the rule's config is honored (the prompt side wires
    sanitization through to the patched provider call) or coerced
    to block (the response side has no sanitization plumbing yet).
    ``block_reason_code`` lets each side stamp its own reason code
    so audit narratives can phrase the outcome correctly.

    Config field names: ``types`` is the canonical operator-facing
    list; ``kinds`` is accepted as a deprecated alias for one
    release. When neither is set we run every detector. We also
    surface a single warning to stderr if the operator listed a
    type the engine doesn't know how to detect — that's the bug
    that used to silently no-op when ``"passport"`` was typed into
    the legacy free-text ``kinds`` field.
    """
    threshold = policy.config.get("threshold", 0.5)
    enabled_types_raw = policy.config.get("types") or policy.config.get("kinds")
    # Default action is ``sanitize`` — the less-destructive choice.
    # Sanitize forwards the call to the model with the PII masked, so
    # the user's experience continues unaffected while the regulated
    # values never leave the SDK boundary. Operators who need a hard
    # refusal (e.g. an explicit "no SSNs in prompts" compliance bar)
    # opt into ``action: "block"`` in the policy config; the
    # dashboard's checkbox grid surfaces both options. On the
    # response side ``allow_sanitize`` is ``False`` and the engine
    # automatically falls through to block — we can't safely rewrite
    # provider responses, so a detected leak in the response is
    # always refused.
    action = policy.config.get("action", "sanitize")
    mask_char_cfg = policy.config.get("mask_char", "#")
    mask_char = (
        mask_char_cfg if isinstance(mask_char_cfg, str) and mask_char_cfg
        else "#"
    )

    enabled_types: list[str] | None = None
    if enabled_types_raw and isinstance(enabled_types_raw, list):
        # We deliberately do NOT validate the configured types against
        # the canonical taxonomy here. The platform's policy
        # create/update endpoint rejects unknown types at write time
        # (see ``backend/app/schemas/policy.py::_normalize_pii_config``),
        # so live policies on the wire are already vetted. Legacy
        # rows from before the rename window may still carry display
        # labels or stray strings — the membership filter below
        # silently drops anything that doesn't match a real finding
        # type without printing a per-call warning on the hot path.
        enabled_types = [str(t) for t in enabled_types_raw if isinstance(t, str)]

    findings = _scan_pii(text, enabled_types)
    if enabled_types is not None:
        findings = [f for f in findings if f.type in enabled_types]
    if not findings:
        return None
    risk = pii_scanner.compute_risk_score(findings)
    if risk < threshold:
        return None
    detected_types = sorted({f.type for f in findings})
    # ``custom:employee_id`` is the wire id; "Employee ID" is what the
    # operator typed. Messages are read by people, so they get the
    # latter — the id still travels in ``sanitize_types``.
    detected_labels = [
        _pii_custom.label_for(t) if _pii_custom.is_custom(t) else t
        for t in detected_types
    ]
    # ``response_redact`` (opt-in, P1: off by default) lets a pii_scan
    # rule emit a ``sanitize`` verdict on the RESPONSE side too, not just
    # block. The call site redacts where it has a mutation point (tool /
    # MCP outputs, and the model completion on patches that supply a
    # response redactor); where none exists it falls back to the block
    # below, so a leak is never forwarded. Default rules (no flag) keep
    # the historical "always block on output" behavior.
    response_redact = policy.config.get("response_redact") is True
    if action == "sanitize" and (allow_sanitize or response_redact):
        return MatchedPolicyRecord(
            name=policy.name,
            type=policy.type,
            verdict="sanitize",
            reason_code="pii_sanitized",
            message=policy.config.get(
                "message",
                f"PII redacted before forwarding ({', '.join(detected_labels)}).",
            ),
            sanitize_types=tuple(detected_types),
            sanitize_mask_char=mask_char,
        )
    labels = ", ".join(
        f"{f.type}({f.value_redacted})" for f in findings[:5]
    )
    return MatchedPolicyRecord(
        name=policy.name,
        type=policy.type,
        verdict="block",
        reason_code=block_reason_code,
        message=policy.config.get(
            "message",
            f"PII detected (risk={risk:.2f}): {labels}",
        ),
    )


# ── Output-side evaluator ───────────────────────────────────────────────────


def evaluate_output_policies(
    policies: list[PolicyRule],
    context: OutputPolicyContext,
    semantic_blocker: SemanticBlocker | None = None,
    *,
    surfaces: tuple[str, ...] = ("model", "tool", "mcp"),
    injection_blocker: InjectionBlocker | None = None,
) -> PolicyDecision:
    """Evaluate output-side policies in two phases.

    Mirrors ``evaluate_policies`` exactly: deterministic local
    checks run first, LLM-backed checks (``semantic_guard``) run
    afterwards — and only when Phase 1 didn't already block. This
    is the same security contract the request side honors
    (security-and-compliance.mdc §2): no LLM call, no token spend,
    no chance of forwarding sensitive content to a judge once a
    local rule has already refused the response.

    Rules whose ``phase`` is ``"request"`` are skipped — they
    only fire during ``evaluate_policies``. Rules whose
    ``applies_to`` doesn't intersect ``surfaces`` are skipped too.
    The default covers everything, because the output phase of a
    model call sees the completion text (model surface) *and* the
    model's tool-call requests (tool + mcp surfaces) — narrowing
    happens at call sites that evaluate a single surface, e.g. the
    per-tool hooks pass ``("tool",)`` and the MCP-server gate
    passes ``("mcp",)``.

    Verdict precedence across all matches is
    ``block > sanitize > allow``.
    """
    response_side = [
        p for p in policies
        if _runs_response_phase(p) and _covers_surface(p, surfaces)
    ]
    phase1 = [p for p in response_side if p.type in _DETERMINISTIC_KINDS]
    phase2 = [p for p in response_side if p.type in _LLM_BACKED_KINDS]

    # Phase 1 — every match is deterministic and local. The judge
    # is intentionally not threaded in here so a misclassified type
    # never reaches the network during this phase.
    phase1_matches = _collect_output_matches(
        phase1, context, semantic_blocker=None
    )

    # Hard short-circuit on a Phase 1 block: never call the judge
    # after a local rule has already refused the response.
    # Sanitize on the output side is coerced to block by
    # ``_pii_scan_match`` (the SDK can't safely rewrite provider
    # responses), so a Phase 1 sanitize is impossible by
    # construction — but the ``has_block`` guard here mirrors the
    # prompt side regardless, so the contract reads identically.
    if phase1_matches.has_block or phase1_matches.has_pending:
        return _synthesize_decision(
            phase1_matches.records,
            timings=phase1_matches.timings,
            processing_ms=_composed_processing_ms(phase1_matches),
        )

    # Prompt-injection smart tier on the response side — the indirect
    # injection surface (fetched pages, tool results). Same contract as
    # the request side: escalate only rules the local pre-filter didn't
    # already fire, mirror the semantic path's use of ``context.text``,
    # and fail open.
    injection_matches = _collect_injection_escalation(
        response_side,
        already_recorded={r.name for r in phase1_matches.records},
        text=context.text,
        injection_blocker=injection_blocker,
        reason_code="injection_in_output",
        hook=context.hook,
    )

    if not phase2:
        return _synthesize_decision(
            phase1_matches.records + injection_matches.records,
            timings=phase1_matches.timings + injection_matches.timings,
            processing_ms=_composed_processing_ms(
                phase1_matches, injection_matches
            ),
        )

    # Fast-governance dispatch — mirror of the input side; see
    # ``evaluate_policies`` and ``egisai.policy.fastpath``.
    fast_mode = _snapshot.knobs().fast_mode
    sem2 = [p for p in phase2 if p.type == "semantic_guard"]
    other2 = [p for p in phase2 if p.type != "semantic_guard"]
    if fast_mode == "on":
        phase2_matches = _collect_semantic_fast(
            sem2,
            text=context.text,
            tool_calls=context.tool_calls,
            semantic_blocker=semantic_blocker,
            side="output",
            hook=context.hook,
        )
        # Any future non-mergeable LLM-backed kind still runs, via
        # the legacy walker, in every mode.
        if other2:
            phase2_matches.absorb(
                _collect_output_matches(
                    other2, context, semantic_blocker=semantic_blocker
                )
            )
    else:
        phase2_matches = _collect_output_matches(
            phase2, context, semantic_blocker=semantic_blocker
        )
        if fast_mode == "shadow":
            _spawn_semantic_shadow(
                sem2,
                text=context.text,
                tool_calls=context.tool_calls,
                semantic_blocker=semantic_blocker,
                side="output",
                legacy_records=phase2_matches.records,
            )

    return _synthesize_decision(
        phase1_matches.records
        + injection_matches.records
        + phase2_matches.records,
        timings=(
            phase1_matches.timings
            + injection_matches.timings
            + phase2_matches.timings
        ),
        semantic_in_scope=len(sem2),
        processing_ms=_composed_processing_ms(
            phase1_matches, injection_matches, phase2_matches
        ),
    )


def _collect_output_matches(
    policies: list[PolicyRule],
    context: OutputPolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> _PhaseMatches:
    """Walk a list of post-model rules and accumulate matches.

    Symmetrical to ``_collect_input_matches``. Used by the
    two-phase ``evaluate_output_policies`` to walk Phase 1 with a
    ``None`` blocker (no network) and Phase 2 with the live
    blocker. Each phase's records are appended to the same
    ``_PhaseMatches`` shape used on the input side, so the
    downstream synthesizer is one path for both evaluators.

    Phase 2 fans out across policies for the same reason (and with
    the same accuracy-neutrality argument) as
    ``_collect_input_matches`` — see its docstring.
    """
    out = _PhaseMatches()
    if semantic_blocker is None or len(policies) < 2:
        # Same one-scan-per-evaluation scope as the input side.
        phase1 = semantic_blocker is None
        if phase1:
            _begin_pii_scan_scope(policies)
        try:
            for policy in policies:
                rec, timing = _timed_output_policy(
                    policy, context, semantic_blocker
                )
                out.add_timing(timing)
                if rec is not None:
                    out.add(rec)
                    if _phase1_early_exit() and rec.verdict == "block":
                        # Flagged early exit: the verdict cannot change
                        # (a block already wins), but the *record list* is
                        # what the Requests page shows, so this is opt-in.
                        break
        finally:
            if phase1:
                _end_pii_scan_scope()
        out.note_walk(parallel=False)
        return out

    results = _fan_out(
        [
            _bind_output_policy(policy, context, semantic_blocker)
            for policy in policies
        ],
        max_workers=_judge_budget.get(),
    )
    _collect_timed_results(out, results)
    out.note_walk(parallel=True)
    return out


def _bind_output_policy(
    policy: PolicyRule,
    context: OutputPolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> Callable[[], tuple[MatchedPolicyRecord | None, PolicyTiming]]:
    """Freeze one response-side evaluation into a zero-arg callable.

    Sibling of ``_bind_input_policy``; see it for why this isn't a
    ``lambda`` inside the comprehension.
    """
    def run() -> tuple[MatchedPolicyRecord | None, PolicyTiming]:
        return _timed_output_policy(policy, context, semantic_blocker)

    return run


def _evaluate_one_output_policy(
    policy: PolicyRule,
    context: OutputPolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> MatchedPolicyRecord | None:
    """Evaluate one response-side rule, then apply the approval transform."""
    rec = _dispatch_one_output_policy(policy, context, semantic_blocker)
    return _maybe_require_approval(policy, rec)


def _dispatch_one_output_policy(
    policy: PolicyRule,
    context: OutputPolicyContext,
    semantic_blocker: SemanticBlocker | None,
) -> MatchedPolicyRecord | None:
    """Evaluate one rule on the response side.

    Mirror image of ``_evaluate_one_input_policy``. Every type the
    engine knows about is handled — including the input-side text
    detectors (``pii_scan``, ``deny_regex``, ``max_prompt_chars``,
    ``allow_model``) so operators can target them post-model and
    have the rule actually fire on the response.

    ``pii_scan`` post-model with ``action="sanitize"`` is coerced
    to ``block``: the SDK can mutate prompts before they ship, but
    rewriting a provider's response payload safely across every
    framework is out of scope, so the operator's intent (catch
    leaked PII) is preserved by refusing the response instead of
    silently letting it through.
    """
    if policy.type == "allow_model":
        return _allow_model_match(policy, context.model, context.tenant)

    if policy.type in ("deny_regex", "deny_output_regex"):
        return _deny_pattern_match(
            policy,
            text=context.text,
            reason_code="output_blocked",
            default_message="Model output matched a blocked pattern.",
        )

    if policy.type == "max_prompt_chars":
        return _max_chars_match(
            policy,
            chars=len(context.text),
            reason_code="output_too_large",
            default_message_template=(
                "Response size exceeds the allowed limit of "
                "{max_chars} characters."
            ),
            text=context.text,
        )

    if policy.type == "pii_scan":
        # Output-side sanitization is wired only through patches
        # that have an atomic mutation point AFTER the model
        # produced the bytes (today: ``claude_agent_sdk``'s
        # PostToolUse hook, which can swap the tool result via
        # ``updatedToolOutput`` / ``updatedMCPToolOutput`` before
        # the model is shown it). On every other output surface
        # (streamed assistant text, finalized model_call responses)
        # we coerce to block: there is no safe in-place rewrite of
        # a response that's already on the wire to the user, and
        # the SOC 2 / GDPR conservative posture is "refuse rather
        # than silently let through". The patch tells us which side
        # of that line we're on via ``context.allow_sanitize``.
        return _pii_scan_match(
            policy,
            text=context.text,
            allow_sanitize=context.allow_sanitize,
            block_reason_code="pii_in_output",
        )

    if policy.type == "deny_tool_call":
        return _deny_tool_call_match(policy, context)

    if policy.type == "deny_bash_command":
        return _deny_bash_command_match(policy, context)

    if policy.type == "deny_mcp_call":
        return _deny_mcp_call_match(policy, context)

    if policy.type == "deny_db_query":
        return _deny_db_query_match(policy, context)

    if policy.type == "deny_financial_action":
        return _deny_financial_action_match(policy, context)

    if policy.type == "deny_resource_access":
        return _deny_resource_access_match(policy, context)

    if policy.type == "file_scan":
        return _file_scan_match(policy, context.attachments)

    if policy.type == "injection_scan":
        # The response side is where this earns its keep. A tool
        # result — a fetched web page, a Jira comment, a PDF the agent
        # just read — comes back through here on its way to the next
        # turn, and that is the text an attacker actually controls.
        # The prompt side catches the user typing an override; this
        # catches the document that types it for them.
        return _injection_scan_match(
            policy,
            text=context.text,
            reason_code="injection_in_output",
        )

    if policy.type == "semantic_guard":
        return _semantic_guard_match(
            policy=policy,
            text=context.text,
            tool_calls=context.tool_calls,
            semantic_blocker=semantic_blocker,
            side="output",
        )

    return None


# ── Runtime-governance evaluators ───────────────────────────────────────
#
# These four evaluators implement the "runtime control plane" surface
# the platform exposes via the ``deny_tool_call`` / ``deny_bash_command``
# / ``deny_mcp_call`` / ``deny_db_query`` / ``deny_financial_action``
# policy types. They share three properties:
#
# 1. **Local-only.** Pure-Python regex against signals already extracted
#    in ``_output_signals.py``. No network, no LLM judge, no extra
#    state — they fit cleanly in Phase 1 of the two-phase contract.
# 2. **Best-effort.** Each evaluator inspects the structured
#    ``tool_calls`` / ``mcp_targets`` lists the patches collected. When
#    a provider didn't ship those signals (older providers, bare HTTP
#    fallback) the rule silently no-ops — fail-open on availability
#    per the SDK design philosophy.
# 3. **Argument-aware.** Where it makes sense (tool args, SQL query
#    strings, financial amounts) the evaluator parses the
#    JSON-serialized ``arguments`` blob the patches normalize so a
#    rule can introspect *what* the tool was being called with, not
#    just *whether* the tool exists. A tool name allow-list isn't
#    enough on its own — ``send_message(text="DROP TABLE users")``
#    looks innocuous on the name alone.


def _config_str_list(config: dict[str, Any], key: str) -> list[str]:
    """Read a config value that should be ``list[str]``, defensively.

    Returns ``[]`` for any malformed value (None, dict, mixed list,
    string-instead-of-list). Mismatched config never raises here —
    the rule simply does nothing, matching the SDK's fail-open-on-
    availability contract. The same helper is used by every
    runtime-governance evaluator so a typo in a single rule's config
    can't break the whole policy walk.
    """
    raw = config.get(key)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, str) and item]


def _parse_tool_arguments(arguments: str) -> Any:
    """Parse a tool-call ``arguments`` JSON string into a Python value.

    The patches in ``_output_signals.py`` always coerce arguments to
    a JSON string (sometimes via ``json.dumps`` of a dict the
    provider already structured). Returns ``None`` when the string
    isn't valid JSON — the caller treats that as "no structured
    args available" and skips structural checks.
    """
    if not arguments:
        return None
    try:
        import json as _json

        return _json.loads(arguments)
    except Exception:  # noqa: BLE001
        return None


def _walk_amount_values(obj: Any, field_names: tuple[str, ...]) -> list[float]:
    """Collect every numeric value in ``obj`` keyed by one of
    ``field_names`` (recursive).

    Used by ``deny_financial_action`` to find an amount-shaped value
    inside a tool's arguments without committing to a single schema —
    every payment provider names the field a little differently
    (``amount``, ``amount_cents``, ``value``…). Strings that parse
    as numbers (``"100.00"``) are accepted; non-numeric strings,
    ``None``, and booleans are skipped silently.
    """
    out: list[float] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in {f.lower() for f in field_names}:
                if isinstance(v, bool):
                    # ``bool`` is a subclass of ``int``; skip it
                    # explicitly so ``True``/``False`` don't read as
                    # 1/0 amounts.
                    continue
                if isinstance(v, int | float):
                    out.append(float(v))
                elif isinstance(v, str):
                    try:
                        out.append(float(v))
                    except ValueError:
                        pass
            else:
                out.extend(_walk_amount_values(v, field_names))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_walk_amount_values(item, field_names))
    return out


def _tool_call_payload(tc: dict[str, Any]) -> str:
    """Best-effort searchable string for one tool call's arguments.

    The provider patches normalize model-response tool calls to
    ``{"name": ..., "arguments": <json str>}``, but the PreToolUse and
    MCP-client gates hand us ``{"name": ..., "input": <dict>}`` instead
    (see ``_patches/claude_agent_sdk.py`` and ``_patches/mcp_client.py``).
    A rule that inspects arguments must see the same text regardless of
    which path produced the call, so read both shapes and JSON-serialize
    a dict / list ``input`` into the same string the argument matchers
    expect. Returning ``""`` for a call that genuinely carries no
    arguments is what lets each evaluator skip it.

    Every runtime-governance evaluator (``deny_tool_call``,
    ``deny_bash_command``, ``deny_db_query``, ``deny_financial_action``,
    ``deny_resource_access``) reads arguments through this one helper.
    Reading ``tc["arguments"]`` directly was a fail-open bug: the two
    hook paths carry ``input`` instead, so their calls evaluated as
    "no arguments" and every argument-based axis silently allowed.
    """
    args = tc.get("arguments")
    if isinstance(args, str) and args:
        return args
    payload = tc.get("input")
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict | list):
        try:
            return json.dumps(payload, default=str, sort_keys=True)
        except Exception:  # noqa: BLE001
            return str(payload)
    # A caller that stuffed a dict directly under ``arguments``.
    if isinstance(args, dict | list):
        try:
            return json.dumps(args, default=str, sort_keys=True)
        except Exception:  # noqa: BLE001
            return str(args)
    return ""


def _tool_on_allowlist(tool_name: str, allowed: list[str]) -> bool:
    """Case-insensitive exact-or-glob membership for a tool-name allowlist.

    An entry with ``*``/``?`` is matched by ``fnmatch`` so an operator can
    write ``read_*``; everything else is a case-insensitive exact match.
    An unknown / empty name never matches — the allowlist fails closed.
    """
    if not tool_name:
        return False
    import fnmatch  # noqa: PLC0415 — stdlib, lazy

    name_lc = tool_name.lower()
    for entry in allowed:
        ent = entry.lower()
        if "*" in ent or "?" in ent:
            if fnmatch.fnmatch(name_lc, ent):
                return True
        elif name_lc == ent:
            return True
    return False


def _deny_tool_call_match(
    policy: PolicyRule,
    context: OutputPolicyContext,
) -> MatchedPolicyRecord | None:
    """Block when the model invokes (or registers) a tool that
    matches one of the operator's patterns.

    Three independent matching axes:

    * ``patterns`` — regex against the tool *name* (definition or
      live call). The original behavior, retained verbatim.
    * ``argument_patterns`` — regex against the JSON-serialized
      ``arguments`` blob of each live tool call. Catches dangerous
      usage of an otherwise-legitimate tool (e.g. an allow-listed
      ``http_get`` being pointed at an internal IP). Empty / missing
      list = skipped.
    * ``argument_max_chars`` — integer cap on the size of any
      single tool call's serialized arguments. Stops accidental /
      adversarial dumps from hitting downstream side-effects.
    """
    name_patterns = _config_str_list(policy.config, "patterns")
    arg_patterns = _config_str_list(policy.config, "argument_patterns")
    # Opt-in deny-by-default allowlist (P1: off unless the operator sets
    # it, so an existing denylist rule is untouched). When present, any
    # tool whose name is NOT on the allowlist is blocked — least-privilege
    # tools. Matched exact or by glob (``read_*``).
    allowed_tools = _config_str_list(policy.config, "allowed_tools")
    raw_max_args = policy.config.get("argument_max_chars")
    arg_max_chars: int | None = (
        int(raw_max_args)
        if isinstance(raw_max_args, int) and not isinstance(raw_max_args, bool)
        else None
    )

    # Axis 1: tool name (definition + live call). Walk both lists.
    candidate_names = list(context.tool_names)
    candidate_names.extend(
        tc.get("name", "") for tc in context.tool_calls
        if isinstance(tc.get("name"), str)
    )

    # Axis 0 (opt-in): allowlist. A tool not on the list is refused.
    if allowed_tools:
        for tool_name in candidate_names:
            if not tool_name:
                continue
            if not _tool_on_allowlist(tool_name, allowed_tools):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="tool_call_blocked",
                    message=policy.config.get(
                        "message",
                        f"Tool '{tool_name}' is not on the allowlist.",
                    ),
                )

    for tool_name in candidate_names:
        for pattern in name_patterns:
            if _deny_search(pattern, tool_name):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="tool_call_blocked",
                    message=policy.config.get(
                        "message",
                        f"Tool call '{tool_name}' was blocked.",
                    ),
                )

    # Axes 2 + 3: per-call argument inspection. Only meaningful for
    # *live* tool calls — definitions don't carry arguments.
    if arg_patterns or arg_max_chars is not None:
        for tc in context.tool_calls:
            tool_name = tc.get("name", "") or ""
            # ``_tool_call_payload`` normalizes the provider-response
            # shape (``arguments``) and the PreToolUse / MCP-client
            # shape (``input``) onto one string, so none of these axes
            # go quiet depending on which patch produced the call.
            arguments = _tool_call_payload(tc)
            if not arguments:
                continue
            if (
                arg_max_chars is not None
                and len(arguments) > arg_max_chars
            ):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="tool_call_blocked",
                    message=policy.config.get(
                        "message",
                        f"Tool call '{tool_name}' arguments exceed "
                        f"the {arg_max_chars}-char limit.",
                    ),
                )
            for pattern in arg_patterns:
                if _deny_search(pattern, arguments):
                    return MatchedPolicyRecord(
                        name=policy.name,
                        type=policy.type,
                        verdict="block",
                        reason_code="tool_call_blocked",
                        message=policy.config.get(
                            "message",
                            f"Tool call '{tool_name}' arguments "
                            f"matched a blocked pattern.",
                        ),
                    )
    return None


#: Command prefixes that wrap another binary (``sudo rm``, ``env X=1 ls``,
#: ``nohup foo``). When extracting the *invoked* binary for the allowlist
#: we skip past these to the real command.
_BASH_WRAPPER_BINARIES = frozenset(
    {"sudo", "env", "nohup", "nice", "ionice", "time", "timeout", "xargs",
     "command", "builtin", "exec", "setsid", "stdbuf"}
)


def _extract_bash_command(arguments: str) -> str:
    """Pull the command string out of a tool-call arguments blob.

    Tries JSON first (``{"command": "rm -rf /"}`` / ``cmd`` / ``script``);
    falls back to the raw string so a plain-string argument still works.
    """
    if not arguments:
        return ""
    try:
        parsed = json.loads(arguments)
    except Exception:  # noqa: BLE001 — not JSON; treat as the command itself
        return arguments
    if isinstance(parsed, dict):
        for key in ("command", "cmd", "script", "shell", "code"):
            v = parsed.get(key)
            if isinstance(v, str) and v:
                return v
        return arguments
    return arguments if not isinstance(parsed, str) else parsed


def _bash_binaries(command: str) -> list[str]:
    """Best-effort list of binary basenames invoked by a shell command.

    Splits the command on pipeline / sequence operators and takes the
    first real token of each segment (skipping assignment prefixes and
    wrapper binaries like ``sudo``/``env``). Basenames only, so
    ``/usr/bin/curl`` and ``curl`` compare equal against an allowlist.
    Best-effort by design — it is a least-privilege allowlist helper, not
    a shell parser, and the ``command_patterns`` / default axes remain the
    denylist backstop.
    """
    if not command:
        return []
    import shlex  # noqa: PLC0415 — stdlib, lazy

    # Break into segments on the shell operators that start a new command.
    segments = re.split(r"\|\||&&|[|;&\n]", command)
    binaries: list[str] = []
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        try:
            tokens = shlex.split(seg, posix=True)
        except ValueError:
            tokens = seg.split()
        idx = 0
        # Skip VAR=value assignment prefixes and wrapper binaries.
        while idx < len(tokens):
            tok = tokens[idx]
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
                idx += 1
                continue
            base = tok.rsplit("/", 1)[-1]
            if base.lower() in _BASH_WRAPPER_BINARIES:
                idx += 1
                continue
            binaries.append(base)
            break
    return binaries


def _deny_bash_command_match(
    policy: PolicyRule,
    context: OutputPolicyContext,
) -> MatchedPolicyRecord | None:
    """Block shell-shaped tool invocations when their command matches
    a dangerous pattern.

    ``tool_patterns`` (default ``[r"^bash$", r"^shell$"]``) gates
    *which* tools count as a shell. ``command_patterns`` is the
    operator's regex list against each call's argument string.
    Setting ``block_dangerous_defaults: true`` also unions in the
    curated ``_DEFAULT_DANGEROUS_BASH_PATTERNS`` list — the
    "everyone wants this" preset that catches ``rm -rf``, fork
    bombs, ``curl | sh``, sudo, etc., without making the operator
    re-discover the patterns from first principles.
    """
    tool_patterns = _config_str_list(policy.config, "tool_patterns") or [
        r"^bash$", r"^shell$",
    ]
    command_patterns = _config_str_list(policy.config, "command_patterns")
    if policy.config.get("block_dangerous_defaults"):
        # Append the curated defaults; preserve operator additions
        # at the front so explicit patterns still take precedence
        # in the matching order.
        command_patterns = list(command_patterns) + list(
            _DEFAULT_DANGEROUS_BASH_PATTERNS
        )
    if policy.config.get("block_obfuscation"):
        # Opt-in: catch the common "decode-then-run" obfuscations
        # (``base64 -d | sh``, ``$IFS`` splitting, ``eval $(…)``) that a
        # plain command regex misses. Off by default so no existing rule
        # changes behavior (P1).
        command_patterns = list(command_patterns) + list(
            _OBFUSCATED_BASH_PATTERNS
        )

    # Opt-in deny-by-default binary allowlist (P1: off unless set). When
    # present, a shell call whose invoked binary isn't on the list is
    # refused — least-privilege command execution.
    allowed_binaries = {
        b.lower() for b in _config_str_list(policy.config, "allowed_binaries")
    }

    if not command_patterns and not allowed_binaries:
        return None

    for tool_call in context.tool_calls:
        tool_name = tool_call.get("name", "")
        # Same shape normalization as ``deny_db_query`` — without it,
        # a rule that fired on the provider-response path silently
        # allowed ``rm -rf /`` when the same call arrived through a
        # PreToolUse or MCP-client hook (``{"input": {...}}``).
        arguments = _tool_call_payload(tool_call)
        if not isinstance(tool_name, str) or not arguments:
            continue
        # ``tool_patterns`` is the SELECTOR (which tools count as a
        # shell), not the deny axis — a broken selector staying fail-open
        # just means this tool isn't treated as a shell, the conservative
        # default. Canonicalize the name so a fullwidth "bash" still
        # selects (C2).
        canon_name = _canonicalize_for_match(tool_name)
        if not any(
            safe_search(tp, canon_name, re.IGNORECASE) for tp in tool_patterns
        ):
            continue
        # Axis 0 (opt-in): binary allowlist.
        if allowed_binaries:
            invoked = _bash_binaries(_extract_bash_command(arguments))
            disallowed = [b for b in invoked if b.lower() not in allowed_binaries]
            if disallowed:
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="bash_command_blocked",
                    message=policy.config.get(
                        "message",
                        f"Binary '{disallowed[0]}' is not on the allowlist.",
                    ),
                )
        for pattern in command_patterns:
            if _deny_search(pattern, arguments):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="bash_command_blocked",
                    message=policy.config.get(
                        "message",
                        f"Bash command in tool call '{tool_name}' was blocked.",
                    ),
                )
    return None


def _mcp_host_of(target: str) -> str:
    """Extract the bare host from an MCP target string.

    Targets arrive in several shapes — ``server/resource``,
    ``https://host:port/path``, ``host:port/db`` — so we strip any
    scheme, take the authority (up to the first ``/``), and drop a
    ``user@`` prefix and a ``:port`` suffix. Returns the host folded to
    lowercase; an empty string when nothing host-shaped is present.
    """
    t = (target or "").strip().lower()
    if "://" in t:
        t = t.split("://", 1)[1]
    # Authority is everything before the first path separator.
    t = t.split("/", 1)[0]
    if "@" in t:
        t = t.rsplit("@", 1)[-1]
    # Drop a :port suffix (but leave an IPv6 literal's inner colons alone
    # by only trimming a trailing :digits run).
    t = re.sub(r":\d+$", "", t)
    return t


def _mcp_host_allowed(target: str, allowed_servers: list[str]) -> bool:
    """Host-aware allowlist test (exact or subdomain-suffix).

    An entry matches when the target host equals it, or is a subdomain of
    it (``prod.acme.io`` for entry ``acme.io``). Each allowlist entry is
    itself reduced to a host first, so an operator may write
    ``https://acme.io`` or ``acme.io`` interchangeably. Substring matches
    that are NOT host boundaries (the old bypass) no longer pass.
    """
    host = _mcp_host_of(target)
    if not host:
        return False
    for entry in allowed_servers:
        ent = _mcp_host_of(entry) or (entry or "").strip().lower()
        if not ent:
            continue
        if host == ent or host.endswith("." + ent):
            return True
    return False


def _deny_mcp_call_match(
    policy: PolicyRule,
    context: OutputPolicyContext,
) -> MatchedPolicyRecord | None:
    """Govern MCP traffic on three independent axes.

    * ``patterns`` — regex blocklist against MCP target strings.
      The original behavior, retained.
    * ``allowed_servers`` — *allowlist* of server host identifiers.
      When non-empty, ANY MCP target whose host doesn't match at
      least one entry is blocked. This is the "deny by default"
      mode — the safer posture for production agents.
    * ``denied_resources`` — additional regex blocklist scoped to
      MCP resource paths / URIs (a separate axis from server
      identity, useful when one server hosts multiple resources
      with different sensitivity).
    """
    deny_patterns = _config_str_list(policy.config, "patterns")
    allowed_servers = _config_str_list(policy.config, "allowed_servers")
    denied_resources = _config_str_list(policy.config, "denied_resources")

    if not context.mcp_targets:
        return None

    for target in context.mcp_targets:
        # Allowlist pass: when configured, the target's HOST must match
        # at least one entry by exact or subdomain-suffix comparison.
        # The old substring test was a bypass: entry ``prod`` admitted
        # ``prod-evil.attacker.io`` because "prod" is a substring. Host
        # matching admits ``prod.acme.io`` for an entry ``acme.io``
        # (legitimate subdomain) while refusing the look-alike domain.
        if allowed_servers:
            if not _mcp_host_allowed(target, allowed_servers):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="mcp_call_blocked",
                    message=policy.config.get(
                        "message",
                        f"MCP server '{target}' is not on the allowlist.",
                    ),
                )

        # Denylist passes: explicit patterns override.
        for pattern in deny_patterns:
            if _deny_search(pattern, target):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="mcp_call_blocked",
                    message=policy.config.get(
                        "message",
                        f"MCP call '{target}' was blocked.",
                    ),
                )
        for pattern in denied_resources:
            if _deny_search(pattern, target):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="mcp_call_blocked",
                    message=policy.config.get(
                        "message",
                        f"MCP resource '{target}' is on the denied list.",
                    ),
                )
    return None


# ── SQL AST helper (commodity, local; optional sqlparse dependency) ────
#
# ``sqlparse`` is a standard, widely-used SQL tokenizer — commodity, so
# per the "keep standard checks local" rule it stays in the engine. It's
# an *optional* import: the backend ships it (see backend/pyproject.toml)
# so the in-process gateway path gets AST precision; the pip SDK degrades
# gracefully to the regex axes when it isn't installed, so we never force
# a heavier install on offline users.
_sqlparse_mod: Any = None
_sqlparse_tried = False


def _load_sqlparse() -> Any:
    global _sqlparse_mod, _sqlparse_tried
    if not _sqlparse_tried:
        _sqlparse_tried = True
        try:
            import sqlparse as _sqlparse  # type: ignore[import-not-found,import-untyped]  # noqa: PLC0415

            _sqlparse_mod = _sqlparse
        except Exception:  # noqa: BLE001
            _sqlparse_mod = None
    return _sqlparse_mod


def _extract_sql_candidates(arguments: str) -> list[str]:
    """Pull SQL-looking strings out of a tool-call arguments blob.

    Tool arguments usually arrive JSON-encoded (``{"sql": "…"}``), so we
    walk any JSON we can parse and collect its string leaves; we also
    keep the raw blob as a fallback for tools that pass bare SQL.
    """
    return [
        sql
        for _, sql in _extract_sql_candidates_with_keys(arguments)
    ]


#: Argument field names whose string value is a SQL *statement to run*.
#: A match here means the tool is being asked to execute the text.
_EXECUTABLE_SQL_FIELDS: frozenset[str] = frozenset(
    {
        "sql", "query", "statement", "stmt", "sql_query", "sqlquery",
        "sql_statement", "raw_sql", "rawsql", "command", "cmd", "q",
    }
)

#: Argument field names whose string value is SQL being *searched for*,
#: written, or described — not executed. A security audit greps for
#: ``DROP TABLE``; a report quotes it; a regex alternation lists it.
#: Treating those as a query is the false positive that refused a
#: read-only Java audit as a destructive database operation.
_NON_EXECUTING_SQL_FIELDS: frozenset[str] = frozenset(
    {
        "pattern", "patterns", "regex", "regexp", "search", "search_term",
        "query_pattern", "grep", "filter", "glob",
        "filepath", "file_path", "path", "filename", "file",
        "content", "text", "body", "message", "description", "notes",
        "comment", "prompt", "input", "code", "source_report",
        "replacement", "old_string", "new_string",
    }
)


def _extract_sql_candidates_with_keys(
    arguments: str,
) -> list[tuple[str, str]]:
    """``[(field_name, string_value), …]`` for every string leaf.

    ``field_name`` is the JSON key the string sat under (``""`` for the
    raw blob and for strings inside arrays), so a caller can tell a
    statement that will run (``{"query": "DROP TABLE t"}``) from one
    that is merely data the agent is searching for or writing
    (``{"pattern": "DROP TABLE"}``).

    The raw blob is appended only when the arguments are NOT valid JSON
    — that is the bare-SQL shape (``DELETE FROM users`` passed as the
    whole argument string), and it has no field name at all. When the
    JSON parses, its string leaves are authoritative: re-testing the
    serialized blob would re-introduce every leaf the field-name filter
    just excluded, since ``{"pattern": "DELETE FROM users"}`` still
    contains ``FROM users``.
    """
    candidates: list[tuple[str, str]] = []
    try:
        obj = json.loads(arguments)
    except Exception:  # noqa: BLE001
        obj = None

    def _walk(value: Any, key: str) -> None:
        if isinstance(value, str):
            candidates.append((key, value))
        elif isinstance(value, dict):
            for item_key, item in value.items():
                _walk(item, item_key if isinstance(item_key, str) else key)
        elif isinstance(value, list):
            for item in value:
                _walk(item, key)

    if obj is not None:
        _walk(obj, "")
    else:
        candidates.append(("", arguments))
    return candidates


def _sql_candidates(arguments: str) -> list[str]:
    """Distinct, size-capped SQL candidates for one tool call.

    Wraps :func:`_extract_sql_candidates` with the dedupe and length cap
    the matching axes need. A tool call whose arguments contain several
    copies of the same string (a JSON blob *and* its raw form) should be
    examined once, and a 200 KB pasted blob should not be regexed at
    all — the cap is the same one ``_sql_unfiltered_mutation`` applies.
    """
    out: list[str] = []
    seen: set[str] = set()
    for candidate in _extract_sql_candidates(arguments):
        if not candidate or len(candidate) > _MAX_SQL_CANDIDATE_CHARS:
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        out.append(candidate)
    return out


def _strip_sql_comments(sql: str) -> str:
    """Remove SQL comments, respecting string literals.

    Strips ``/* … */`` block comments (replaced by a single space so a
    split keyword like ``DELETE/**/FROM`` collapses to valid ``DELETE
    FROM`` rather than fusing), and ``--`` / ``#`` line comments. This is
    a **bypass fix** (applies by default, P1): without it a blocked verb
    hides behind ``/*x*/DELETE FROM t`` or a leading ``-- harmless\\n``.
    Quote-aware — a ``--`` or ``/*`` inside a ``'…'`` / ``"…"`` / `` `…` ``
    string literal is preserved, so a legitimate value is never corrupted.
    """
    if not sql or ("/*" not in sql and "--" not in sql and "#" not in sql):
        return sql
    out: list[str] = []
    i, n, quote = 0, len(sql), ""
    while i < n:
        c = sql[i]
        if quote:
            out.append(c)
            if c == quote:
                if i + 1 < n and sql[i + 1] == quote:  # doubled-quote escape
                    out.append(sql[i + 1])
                    i += 2
                    continue
                quote = ""
            i += 1
            continue
        if c in ("'", '"', "`"):
            quote = c
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and sql[i + 1] == "*":
            j = sql.find("*/", i + 2)
            if j == -1:
                break  # unterminated block comment — drop the rest
            out.append(" ")
            i = j + 2
            continue
        if c == "-" and i + 1 < n and sql[i + 1] == "-":
            j = sql.find("\n", i + 2)
            if j == -1:
                break
            i = j
            continue
        if c == "#":
            j = sql.find("\n", i + 1)
            if j == -1:
                break
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


#: Top-level statement verbs. ``WITH`` is a prefix (CTE), not a verb, so
#: :func:`_statement_core` skips past it to the statement it wraps.
_SQL_MAIN_VERBS: frozenset[str] = frozenset(
    {
        "SELECT", "INSERT", "UPDATE", "DELETE", "MERGE", "DROP", "TRUNCATE",
        "ALTER", "GRANT", "REVOKE", "CREATE", "REPLACE", "EXEC", "EXECUTE",
        "CALL", "SET", "SHOW", "EXPLAIN", "DESCRIBE", "DESC", "USE", "PRAGMA",
        "VACUUM", "ANALYZE", "COPY",
    }
)

#: Verbs a ``read_only`` rule permits. After CTE-stripping, a
#: ``WITH … SELECT`` resolves to ``SELECT``; a ``WITH … DELETE`` resolves
#: to ``DELETE`` and is refused.
_SQL_READ_VERBS: frozenset[str] = frozenset(
    {"SELECT", "SHOW", "EXPLAIN", "DESCRIBE", "DESC", "PRAGMA"}
)


def _statement_core(statement: str) -> str:
    """Return a statement from its first top-level (paren-depth-0) verb.

    Skips a leading CTE (``WITH name AS ( … )[, …]``) so a destructive
    verb wrapped in a CTE — ``WITH x AS (SELECT 1) DELETE FROM t`` — is
    seen at the start by the anchored verb matcher and by ``sqlparse``.
    A plain statement is returned unchanged (its verb is already first).
    Quote- and paren-aware so a ``WITH``/verb inside a string or subquery
    doesn't fool it.
    """
    s = statement.lstrip()
    if not s:
        return s
    depth, quote, i, n = 0, "", 0, len(s)
    seen_with = False
    while i < n:
        c = s[i]
        if quote:
            if c == quote:
                quote = ""
            i += 1
            continue
        if c in ("'", '"', "`"):
            quote = c
            i += 1
            continue
        if c == "(":
            depth += 1
            i += 1
            continue
        if c == ")":
            depth -= 1
            i += 1
            continue
        if depth == 0 and (c.isalpha() or c == "_"):
            m = re.match(r"[A-Za-z_]+", s[i:])
            word = m.group(0) if m else ""
            up = word.upper()
            if not seen_with:
                if up == "WITH":
                    seen_with = True
                    i += len(word)
                    continue
                # Non-CTE: the statement already opens with its verb.
                return s
            if up in _SQL_MAIN_VERBS:
                return s[i:]
            i += len(word)
            continue
        i += 1
    return s


def _leading_verb(statement: str) -> str:
    """Upper-cased first word of a (CTE-stripped) statement, or ``""``."""
    m = re.match(r"\s*([A-Za-z_]+)", _statement_core(statement))
    return m.group(1).upper() if m else ""


def _executable_sql_candidates(arguments: str) -> list[str]:
    """Candidates whose field name says the text is SQL to *execute*.

    The verb axis uses this instead of :func:`_sql_candidates`. It drops
    strings that sit under a field explicitly describing data rather
    than a statement — ``{"pattern": "DROP TABLE"}`` from a security
    audit's grep, ``{"content": "…DROP TABLE…"}`` from a report the
    agent is writing, ``{"filePath": "delete-from-users.sql"}`` from a
    read.

    Three cases keep a candidate:

    * the field name is one of :data:`_EXECUTABLE_SQL_FIELDS`;
    * the field name is unknown (a vendor's own ``{"queryText": …}``) —
      unknown is not evidence of harmlessness, and the content still has
      to be a whole statement, so precision comes from the grammar
      rather than from a field-name allowlist;
    * the string is the raw blob (empty key) — a tool that passes bare
      SQL has no field name to judge.

    Only the fields in :data:`_NON_EXECUTING_SQL_FIELDS` are excluded,
    which keeps detection open to wrappers we have never seen while
    closing the one case that produced the false positive.
    """
    out: list[str] = []
    seen: set[str] = set()
    for key, value in _extract_sql_candidates_with_keys(arguments):
        if not value or len(value) > _MAX_SQL_CANDIDATE_CHARS:
            continue
        if key and key.lower() in _NON_EXECUTING_SQL_FIELDS:
            continue
        # Bypass fix (default): strip SQL comments so a blocked verb can't
        # hide behind ``/*x*/`` or a ``--`` line comment.
        value = _strip_sql_comments(value)
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _sql_statements(candidate: str) -> list[str]:
    """Split one candidate string into individual statements.

    A statement is what sits between ``;`` separators, trimmed. Splitting
    (rather than searching the blob) is what lets the verb axis require
    the *whole* statement to look like SQL: prose that happens to contain
    ``ALTER TABLE`` mid-sentence keeps its other words, so it can never
    satisfy a full-statement match.

    Empty pieces and the trailing fragment after a final ``;`` are
    dropped, so ``"DELETE FROM users;"`` yields exactly one statement and
    ``"SELECT 1; DROP TABLE users"`` yields two — judged independently,
    matching the lexical fallback's documented per-statement contract.
    """
    return [piece.strip() for piece in candidate.split(";") if piece.strip()]


def _statement_is_dangerous(statement: str, op_re: str) -> bool:
    """True when the statement OPENS with the verb's SQL form.

    Anchored at the start of the statement — not ``search`` anywhere in
    it. The dangerous part of a query is the leading verb; a statement
    that merely *mentions* it is data. Three false positives collapse:

    * ``"the service runs DROP TABLE users on boot"`` — a sentence in a
      report the agent is writing. Does not start with ``DROP``.
    * ``"(DROP|DELETE|ALTER)\\s+TABLE"`` — a search pattern. Starts with
      ``(``, not ``DROP``.
    * ``rg 'DROP TABLE' src/`` — a shell command wrapping a search
      term. Starts with ``rg``.

    Deliberately NOT a full-statement match: ``DELETE FROM users WHERE
    id = 5`` and ``DROP TABLE users CASCADE`` must still fire, and
    neither is fully described by the verb's own grammar. Anchoring at
    the start captures "this statement opens with a destructive verb"
    without demanding to understand the rest of SQL.

    Two bypass fixes (default): the statement is first reduced to its
    top-level verb via :func:`_statement_core`, so a CTE-wrapped verb
    (``WITH x AS (…) DELETE …``) is seen at the start; and an
    ``EXEC``/``EXECUTE``/``CALL`` of dynamic SQL whose argument contains
    the dangerous form (``EXEC('DROP TABLE users')``) is also flagged —
    hiding a DROP inside a string passed to EXEC does not make it safe.
    """
    core = _statement_core(statement)
    if safe_search(rf"\A(?:{op_re})", core, re.IGNORECASE) is not None:
        return True
    exec_m = re.match(r"(?is)\A(?:EXEC(?:UTE)?|CALL)\b(.*)", core)
    if exec_m and safe_search(rf"(?:{op_re})", exec_m.group(1), re.IGNORECASE):
        return True
    return False


def _dangerous_operation_regex(op: str) -> str:
    """Build the matching regex for one ``dangerous_operations`` entry.

    Shipped verbs (``DROP``, ``DELETE`` …) get their statement grammar
    from :data:`_DANGEROUS_SQL_FORMS`, which requires the clause and
    object that make the verb real. A verb the operator added that we
    did not ship keeps the historical bare-keyword form: we have no
    grammar for it, and narrowing an explicit operator choice would be
    a silent behaviour change in the permissive direction.
    """
    form = _DANGEROUS_SQL_FORMS.get(op.strip().upper())
    if form is not None:
        return form
    # Legacy path: word-boundary on each side, multi-word entries
    # ("CREATE USER") treated as literal whitespace runs so
    # ``create    user`` still matches.
    return r"\b" + r"\s+".join(re.escape(part) for part in op.split()) + r"\b"


def _sql_unfiltered_mutation(arguments: str) -> str | None:
    """Return ``"DELETE"``/``"UPDATE"`` for an unfiltered mass mutation.

    Uses the SQL AST — not a keyword regex — so it can tell
    ``DELETE FROM orders`` (blocks: wipes the table) from
    ``DELETE FROM orders WHERE id = 5`` (a scoped, ordinary write) and
    from the literal string ``"DROP"`` sitting inside a column value
    (never a statement, so never a false positive).

    **Fallback.** ``sqlparse`` is a real dependency of ``pip install
    egisai`` (it is declared in ``pyproject.toml``), but this function
    must not depend on it being importable: a slim container, a vendored
    install, or an on-prem build whose Nuitka dist dropped a package can
    all leave it absent. When it is, a lexical fallback runs instead —
    narrow enough to keep the same precision on the case that matters
    (a bare ``DELETE FROM t``/``UPDATE t SET`` with no ``WHERE`` before
    the statement ends). The AST path is preferred because it handles
    the cases a lexer cannot: ``WHERE`` inside a string literal, a
    subquery, or a comment.

    Returning ``None`` from *both* paths is the only "not detected"
    answer, and it means what it says: the text is not an unfiltered
    mutation, not that the detector was unavailable.

    Candidates come from :func:`_executable_sql_candidates`, so a
    statement sitting under a data-shaped field (a grep ``pattern``, a
    file ``content``, a ``filePath``) is not treated as an executed
    query. Without that filter, a read-only audit grepping for
    ``DELETE FROM users`` was reported as an unfiltered table wipe.
    """
    candidates = _executable_sql_candidates(arguments)
    if not candidates:
        return None

    # Split into statements and reduce each to its top-level verb, so a
    # CTE-wrapped mass mutation (``WITH x AS (…) DELETE FROM t``) is
    # analysed as the ``DELETE`` it really is rather than slipping past
    # as an ``UNKNOWN``-typed statement.
    cores = [
        _statement_core(stmt)
        for sql in candidates
        for stmt in _sql_statements(sql)
    ]
    if not cores:
        return None

    sqlparse = _load_sqlparse()
    if sqlparse is None:
        for core in cores:
            verb = _lexical_unfiltered_mutation(core)
            if verb is not None:
                return verb
        return None

    from sqlparse.sql import Where  # type: ignore[import-not-found,import-untyped]  # noqa: PLC0415

    for core in cores:
        try:
            statements = sqlparse.parse(core)
        except Exception:  # noqa: BLE001
            continue
        for stmt in statements:
            verb = (stmt.get_type() or "").upper()
            if verb not in ("DELETE", "UPDATE"):
                # sqlparse can still report UNKNOWN for some shapes; the
                # lexical check on the cored statement is the backstop.
                lex = _lexical_unfiltered_mutation(core)
                if lex is not None:
                    return lex
                continue
            if not any(isinstance(tok, Where) for tok in stmt.tokens):
                return verb
    return None


#: `DELETE FROM <table>` with no WHERE before the statement ends.
#:
#: The leading ``^`` with ``MULTILINE`` requires the verb to open a line,
#: which is what a statement looks like and what prose does not. Without
#: it, "the delete from the cache was slow" matched — an English sentence
#: that happens to contain the three words in order. Allowing leading
#: whitespace keeps an indented statement inside a multi-line blob.
_DELETE_NO_WHERE_RE = re.compile(
    r"^[ \t]*DELETE\s+FROM\s+[\w.\"`\[\]]+"
    r"(?![^;]*\bWHERE\b)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
#: `UPDATE <table> SET …` with no WHERE before the statement ends.
_UPDATE_NO_WHERE_RE = re.compile(
    r"^[ \t]*UPDATE\s+[\w.\"`\[\]]+\s+SET\b"
    r"(?![^;]*\bWHERE\b)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def _lexical_unfiltered_mutation(sql: str) -> str | None:
    """Regex fallback for :func:`_sql_unfiltered_mutation`.

    Deliberately conservative in both directions:

    * It requires the full ``DELETE FROM <table>`` / ``UPDATE <table>
      SET`` shape, so the word "delete" in prose or a column name is not
      a statement.
    * The negative lookahead stops at the first ``;``, so a scoped write
      followed by another statement is judged per statement rather than
      by the whole blob.

    What it cannot do — and the AST path can — is ignore a ``WHERE``
    that lives inside a string literal or a comment. A query like
    ``DELETE FROM t -- WHERE x`` therefore reads as filtered and is
    allowed. That is a false *negative* on an unusual input, which is the
    right direction for a fallback: the dependency being missing must not
    turn every multi-line SQL blob into a block.

    String literals containing ``;`` are also not understood, so a
    statement is never split mid-value.
    """
    if _DELETE_NO_WHERE_RE.search(sql):
        return "DELETE"
    if _UPDATE_NO_WHERE_RE.search(sql):
        return "UPDATE"
    return None


def _matched_message(
    policy: PolicyRule,
    detail: str,
) -> str:
    """Compose the operator-facing refusal message for one match.

    ``config.message`` has always won over the engine's default, and it
    still does — but it used to win *completely*: a rule that shipped
    "Destructive database query was blocked." produced that string for
    every axis, so an audit row could not distinguish a real
    ``DROP TABLE`` from a filename that happened to contain a verb. The
    operator's sentence now leads, and the engine's specific detail
    (which operation, which table, which tool) follows in parentheses so
    the audit trail stays diagnosable.

    The suffix is appended only when the operator's message doesn't
    already contain it, so a custom message that happens to repeat the
    detail verbatim isn't doubled up.
    """
    custom = policy.config.get("message")
    if not isinstance(custom, str) or not custom.strip():
        return detail
    custom = custom.strip()
    if not detail or detail in custom:
        return custom
    return f"{custom} ({detail})"


def _deny_db_query_match(
    policy: PolicyRule,
    context: OutputPolicyContext,
) -> MatchedPolicyRecord | None:
    """Block SQL-shaped tool calls that touch dangerous tables /
    operations.

    Detection is **content-based**, not tool-name-based: agents
    invoke databases under a thousand different tool wrappers
    (``run_sql``, ``execute_query``, ``db.query``, ``snowflake_run``).
    Looking only at tool names misses the long tail. We instead
    scan the arguments of every tool call for SQL-like text.

    Four independent matching axes:

    * ``query_patterns`` — operator's full-regex list against the
      argument string of each tool call. Operator-authored, so it is
      applied verbatim: whoever wrote the regex knows the tool shape.
    * ``denied_tables`` — table names. We match
      ``\\b(FROM|UPDATE|INTO|TABLE|JOIN)\\s+["`]?<table>\\b``.
    * ``dangerous_operations`` — top-level SQL verbs (default: DROP /
      TRUNCATE / DELETE / ALTER / GRANT / REVOKE / CREATE USER /
      DROP USER). A shipped verb only fires when it is part of a real
      statement — the clause and object that make it a query, at a
      statement boundary (see :data:`_DANGEROUS_SQL_FORMS`). That is
      what keeps a read-only audit's ``grep 'DELETE FROM'`` from being
      refused as a destructive query. Verbs an operator adds beyond the
      shipped set keep the historical bare-keyword match.
    * ``block_unfiltered_mutations`` (default ``True``) — an AST-based
      axis that blocks a ``DELETE``/``UPDATE`` with no ``WHERE`` clause
      (a table-wide wipe) even when the verb isn't in
      ``dangerous_operations``, while leaving a scoped
      ``DELETE … WHERE id = 5`` alone. Uses ``sqlparse`` when
      installed; the lexical fallback that runs without it is narrower,
      not absent. Set ``false`` to disable.

    Arguments are read through :func:`_tool_call_payload`, so a call
    arrives intact whether the patch produced
    ``{"name": …, "arguments": <json str>}`` (the provider-response
    shape) or ``{"name": …, "input": <dict>}`` (the PreToolUse /
    MCP-client shape). Reading only ``arguments`` meant every rule of
    this type silently allowed traffic on those two paths.

    Operators can scope this to specific tools via ``tool_patterns``
    (default: every tool, because detection is content-based).
    """
    query_patterns = _config_str_list(policy.config, "query_patterns")
    denied_tables = _config_str_list(policy.config, "denied_tables")
    raw_ops = policy.config.get("dangerous_operations")
    if isinstance(raw_ops, list):
        dangerous_ops = [o for o in raw_ops if isinstance(o, str)]
    elif policy.config.get("block_dangerous_defaults", True):
        # Default-on: most operators want the curated list to fire
        # automatically when this rule is created. Opt-out by
        # setting ``dangerous_operations: []`` explicitly.
        dangerous_ops = list(_DEFAULT_DANGEROUS_DB_OPERATIONS)
    else:
        dangerous_ops = []

    block_unfiltered = bool(policy.config.get("block_unfiltered_mutations", True))
    # Opt-in deny-by-default read-only mode (P1: off unless set). Any
    # executable statement whose top-level verb isn't a read (SELECT /
    # SHOW / EXPLAIN / …) is refused — least-privilege DB access.
    read_only = policy.config.get("read_only") is True

    if not (
        query_patterns or denied_tables or dangerous_ops or block_unfiltered
        or read_only
    ):
        return None

    tool_patterns = _config_str_list(policy.config, "tool_patterns")

    # Compiled once per evaluation rather than once per tool call: an
    # agent turn can carry dozens of calls and a rule a dozen verbs.
    # ``_dangerous_operation_regex`` is pure, so hoisting is safe.
    op_patterns = [(op, _dangerous_operation_regex(op)) for op in dangerous_ops]

    for tool_call in context.tool_calls:
        tool_name = tool_call.get("name", "") or ""
        arguments = _tool_call_payload(tool_call)
        if not arguments:
            continue
        # Optional tool-name scoping; default applies to any tool. The
        # tool_patterns axis is a SELECTOR, not a deny — keep it fail-open
        # (a broken selector just means the rule doesn't scope to this
        # tool) but canonicalize the name so a fullwidth name still scopes.
        if tool_patterns and not any(
            safe_search(tp, _canonicalize_for_match(tool_name), re.IGNORECASE)
            for tp in tool_patterns
        ):
            continue

        # Axis 1: explicit operator regex (deny — fail closed via
        # ``_deny_search``).
        for pattern in query_patterns:
            if _deny_search(pattern, arguments):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="db_query_blocked",
                    message=_matched_message(
                        policy,
                        f"Database query in '{tool_name}' was blocked.",
                    ),
                )

        # The statement-shaped views of this call's arguments. Computed
        # once per tool call, and only when an axis actually needs it: a
        # rule with only ``query_patterns`` (the common case when an
        # operator wrote their own regexes) never pays for the JSON walk,
        # and a turn with dozens of calls pays one walk each rather than
        # one per axis. ``None`` means "not computed yet".
        #
        # A plain variable plus a small local function, rather than a
        # closure capturing the loop variable — capturing it would read
        # whichever call the loop had reached by the time it ran
        # (ruff B023), which is the cross-call confusion this rule
        # exists to prevent. The arguments are passed explicitly.
        statement_views: list[str] | None = None

        def _views(arguments_blob: str) -> list[str]:
            nonlocal statement_views
            if statement_views is None:
                statement_views = _executable_sql_candidates(arguments_blob)
            return statement_views

        # Axis 0 (opt-in): read-only allowlist. Any executable statement
        # whose top-level verb is not a read is refused.
        if read_only:
            for view in _views(arguments):
                for stmt in _sql_statements(view):
                    verb = _leading_verb(stmt)
                    if verb and verb not in _SQL_READ_VERBS:
                        return MatchedPolicyRecord(
                            name=policy.name,
                            type=policy.type,
                            verdict="block",
                            reason_code="db_query_blocked",
                            message=_matched_message(
                                policy,
                                f"Non-read statement ('{verb}') in tool "
                                f"'{tool_name}' was blocked (read-only mode).",
                            ),
                        )

        # Axis 2b: unfiltered mass mutation, via SQL AST. Catches a
        # table-wide DELETE/UPDATE (no WHERE) that a narrowed
        # ``dangerous_operations`` list would otherwise miss, without the
        # false positives a "DELETE" keyword regex would create on scoped
        # writes or string literals. ``sqlparse`` is a declared dependency
        # (the AST path is what a normal install gets); a lexical fallback
        # runs if the import fails, so the axis degrades to a narrower
        # check rather than to nothing.
        #
        # **Ordered before axis 2 on purpose.** ``DELETE`` and ``UPDATE``
        # are in the default verb list — removing them would make every
        # scoped delete and update more permissive for every existing
        # operator, which is not an acceptable price for anything. That
        # means a table wipe also matches axis 2's keyword. Running 2b
        # first lets a wipe name itself (``db_unfiltered_mutation``)
        # instead of being indistinguishable from a scoped write in the
        # audit row. What is blocked is identical either way, because
        # both axes block; only the attribution differs.
        if block_unfiltered:
            uf_verb = _sql_unfiltered_mutation(arguments)
            if uf_verb is not None:
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    # A distinct reason code, so the unfiltered-mutation
                    # axis is *observable* without changing what is
                    # blocked. With ``DELETE``/``UPDATE`` in the default
                    # verb list (as they must be — removing them made
                    # every scoped delete and update more permissive),
                    # a table wipe would otherwise be indistinguishable
                    # from a scoped write in the audit row: both said
                    # ``db_query_blocked``. The axis runs first, so when
                    # a wipe is the reason it names itself.
                    reason_code="db_unfiltered_mutation",
                    message=_matched_message(
                        policy,
                        f"Unfiltered {uf_verb} (no WHERE clause) in tool "
                        f"'{tool_name}' was blocked.",
                    ),
                )

        # Axis 2: dangerous operations. The pattern for a shipped verb
        # describes a statement opening, and it must match at the START
        # of a statement — not a word inside prose, a regex alternation,
        # or a search term. See ``_statement_is_dangerous``.
        for op, op_re in op_patterns:
            for view in _views(arguments):
                if any(
                    _statement_is_dangerous(statement, op_re)
                    for statement in _sql_statements(view)
                ):
                    return MatchedPolicyRecord(
                        name=policy.name,
                        type=policy.type,
                        verdict="block",
                        reason_code="db_query_blocked",
                        message=_matched_message(
                            policy,
                            f"Dangerous SQL operation '{op}' in tool "
                            f"'{tool_name}' was blocked.",
                        ),
                    )

        # Axis 3: denied tables. We look for the table name appearing
        # in a SQL position that mutates / reads from it. Backticks /
        # double-quotes / brackets are tolerated, and so are
        # backslash-escaped quotes that appear when the SQL string
        # arrives JSON-encoded inside the tool's arguments
        # (``"sql": "SELECT * FROM \"users\""``).
        #
        # Searched over ``_views()``, not the raw blob, for
        # the same reason the verb axis is: a grep ``pattern`` of
        # ``DELETE FROM users`` is a search term, not a query against
        # the ``users`` table, and a report quoting a forbidden table
        # is not a read of it.
        for table in denied_tables:
            tbl_re = (
                r"\b(?:FROM|UPDATE|INTO|TABLE|JOIN)\s+"
                r"\\*['`\"\[]?"
                + re.escape(table)
                + r"\\*['`\"\]]?\b"
            )
            if any(
                safe_search(tbl_re, view, re.IGNORECASE)
                for view in _views(arguments)
            ):
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="db_query_blocked",
                    message=_matched_message(
                        policy,
                        f"Database query against table '{table}' "
                        f"in tool '{tool_name}' was blocked.",
                    ),
                )
    return None


def _deny_financial_action_match(
    policy: PolicyRule,
    context: OutputPolicyContext,
) -> MatchedPolicyRecord | None:
    """Block tool calls that look like money movement above the
    operator's risk appetite.

    Three independent matching axes — any one match blocks:

    * ``action_patterns`` — regex against the tool *name*. Default
      list (``transfer``, ``charge``, ``refund``, ``payout``,
      ``withdraw``, …) catches the vast majority of payment
      vendor naming conventions; operator can replace or extend.
    * ``amount_threshold`` — when set, any matching tool call whose
      arguments contain an amount-shaped field above this number
      blocks. Field names default to a curated set
      (``amount``/``amount_cents``/``value``/…) but can be
      narrowed via ``amount_field``.
    * ``denied_destinations`` — regex against destination-shaped
      fields in the arguments (``to_account``, ``recipient``,
      ``destination``, ``iban``).
    * ``allowed_currencies`` — when set, any call whose arguments
      include a ``currency`` field NOT in this list blocks.

    Detection again uses argument introspection (parsed JSON) so
    a generic tool like ``http_post`` to a payments endpoint is
    caught when its body contains the financial primitives.
    """
    action_patterns = _config_str_list(policy.config, "action_patterns")
    if not action_patterns:
        # Default-on if no operator list provided; most operators
        # creating this rule WANT the default list to fire.
        action_patterns = list(_DEFAULT_FINANCIAL_VERBS)

    raw_threshold = policy.config.get("amount_threshold")
    threshold: float | None = None
    if isinstance(raw_threshold, int | float) and not isinstance(
        raw_threshold, bool
    ):
        threshold = float(raw_threshold)

    raw_fields = policy.config.get("amount_field")
    if isinstance(raw_fields, str) and raw_fields:
        amount_fields: tuple[str, ...] = (raw_fields,)
    elif isinstance(raw_fields, list):
        amount_fields = tuple(
            f for f in raw_fields if isinstance(f, str) and f
        ) or _DEFAULT_AMOUNT_FIELD_NAMES
    else:
        amount_fields = _DEFAULT_AMOUNT_FIELD_NAMES

    denied_destinations = _config_str_list(policy.config, "denied_destinations")
    allowed_currencies_raw = _config_str_list(policy.config, "allowed_currencies")
    allowed_currencies = {c.upper() for c in allowed_currencies_raw}

    # Opt-in approved-payee allowlist (P1: off unless set). When present,
    # a financial action whose destination is NOT on the allowlist is
    # refused. ``allowed_payee_threshold`` optionally scopes it to
    # high-value transfers only (below the threshold, any payee is fine);
    # with no threshold the allowlist applies to every matched call.
    allowed_payees_raw = _config_str_list(policy.config, "allowed_payees")
    allowed_payees = {p.strip().lower() for p in allowed_payees_raw if p.strip()}
    raw_payee_fields = policy.config.get("payee_field")
    if isinstance(raw_payee_fields, str) and raw_payee_fields:
        payee_fields: tuple[str, ...] = (raw_payee_fields,)
    elif isinstance(raw_payee_fields, list):
        payee_fields = tuple(
            f for f in raw_payee_fields if isinstance(f, str) and f
        ) or _DEFAULT_PAYEE_FIELD_NAMES
    else:
        payee_fields = _DEFAULT_PAYEE_FIELD_NAMES
    raw_payee_threshold = policy.config.get("allowed_payee_threshold")
    payee_threshold: float | None = (
        float(raw_payee_threshold)
        if isinstance(raw_payee_threshold, int | float)
        and not isinstance(raw_payee_threshold, bool)
        else None
    )

    for tool_call in context.tool_calls:
        tool_name = tool_call.get("name", "") or ""
        # Same shape normalization the sibling evaluators use: the
        # provider-response path carries ``arguments`` (a JSON string),
        # the PreToolUse / MCP-client paths carry ``input`` (a dict).
        # Reading only ``arguments`` made the amount / destination /
        # currency axes silently no-ops on those two paths.
        arguments = _tool_call_payload(tool_call)
        if not isinstance(tool_name, str):
            continue
        # The financial axis ONLY fires for tool calls that look
        # financial — a name match. This prevents the rule from
        # blocking unrelated tools that happen to carry an
        # "amount" field (e.g. an analytics ``track_event`` with
        # ``{"amount": 1}``).
        # ``action_patterns`` is the SELECTOR (does this tool look
        # financial) — keep it fail-open but canonicalize the name (C2).
        if not any(
            safe_search(p, _canonicalize_for_match(tool_name), re.IGNORECASE)
            for p in action_patterns
        ):
            continue

        # Axis 1: matched on name alone. If neither threshold nor
        # destination filtering is configured, the name match alone
        # is enough — block immediately. Most operators creating a
        # ``deny_financial_action`` rule mean "no money tools."
        no_secondary_filter = (
            threshold is None
            and not denied_destinations
            and not allowed_currencies
            and not allowed_payees
        )
        if no_secondary_filter:
            return MatchedPolicyRecord(
                name=policy.name,
                type=policy.type,
                verdict="block",
                reason_code="financial_action_blocked",
                message=policy.config.get(
                    "message",
                    f"Financial action '{tool_name}' was blocked.",
                ),
            )

        parsed = _parse_tool_arguments(arguments) if arguments else None

        # Axis 2: amount threshold. Walk parsed arguments for any
        # amount-shaped field over the configured cap.
        if threshold is not None and parsed is not None:
            amounts = _walk_amount_values(parsed, amount_fields)
            offending = [a for a in amounts if a > threshold]
            if offending:
                return MatchedPolicyRecord(
                    name=policy.name,
                    type=policy.type,
                    verdict="block",
                    reason_code="financial_action_blocked",
                    message=policy.config.get(
                        "message",
                        f"Financial action '{tool_name}' exceeded the "
                        f"amount threshold ({offending[0]} > {threshold}).",
                    ),
                )

        # Axis 3: denied destinations. Matches against the
        # serialized arguments string (operator-supplied regex
        # already encodes the field shape).
        if denied_destinations and isinstance(arguments, str):
            for pattern in denied_destinations:
                if _deny_search(pattern, arguments):
                    return MatchedPolicyRecord(
                        name=policy.name,
                        type=policy.type,
                        verdict="block",
                        reason_code="financial_action_blocked",
                        message=policy.config.get(
                            "message",
                            f"Financial action '{tool_name}' targets a "
                            f"denied destination.",
                        ),
                    )

        # Axis 4: currency allowlist. Walk parsed arguments looking
        # for a ``currency`` field; block when present and not in
        # the allowed set.
        if allowed_currencies and parsed is not None:
            for currency in _walk_currency_values(parsed):
                if currency.upper() not in allowed_currencies:
                    return MatchedPolicyRecord(
                        name=policy.name,
                        type=policy.type,
                        verdict="block",
                        reason_code="financial_action_blocked",
                        message=policy.config.get(
                            "message",
                            f"Financial action '{tool_name}' uses a "
                            f"non-allowed currency '{currency}'.",
                        ),
                    )

        # Axis 5 (opt-in): approved-payee allowlist. Scoped to high-value
        # transfers when ``allowed_payee_threshold`` is set.
        if allowed_payees and parsed is not None:
            over_threshold = True
            if payee_threshold is not None:
                amounts = _walk_amount_values(parsed, amount_fields)
                over_threshold = any(a > payee_threshold for a in amounts)
            if over_threshold:
                for dest in _walk_destination_values(parsed, payee_fields):
                    if dest.strip().lower() not in allowed_payees:
                        return MatchedPolicyRecord(
                            name=policy.name,
                            type=policy.type,
                            verdict="block",
                            reason_code="financial_action_blocked",
                            message=policy.config.get(
                                "message",
                                f"Financial action '{tool_name}' targets an "
                                f"unapproved payee '{dest}'.",
                            ),
                        )
    return None


def _walk_destination_values(obj: Any, fields: tuple[str, ...]) -> list[str]:
    """Collect every string value keyed by a destination/payee-shaped
    field name in a parsed arguments tree. Used by
    ``deny_financial_action``'s approved-payee allowlist."""
    field_set = {f.lower() for f in fields}
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in field_set and isinstance(v, str):
                out.append(v)
            else:
                out.extend(_walk_destination_values(v, fields))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_walk_destination_values(item, fields))
    return out


def _walk_currency_values(obj: Any) -> list[str]:
    """Collect every string value keyed by ``currency`` in a parsed
    arguments tree. Used by ``deny_financial_action``'s currency
    allowlist."""
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() == "currency" and isinstance(v, str):
                out.append(v)
            else:
                out.extend(_walk_currency_values(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_walk_currency_values(item))
    return out


# ── Identity-aware access control (``deny_resource_access``) ─────────
#
# The "scalpel". ``deny_tool_call`` blocks a tool for everyone;
# ``deny_resource_access`` blocks one *resource* — a file id, a record
# id, a path, an MCP resource URI found inside the call's arguments —
# for the wrong *people*, leaving the same tool working for everyone
# else and every other resource. It is the runtime counterpart to a
# data platform's per-file ACL, enforced at the exact seam the SDK
# already sits on (the tool / MCP call), with no re-login and no data
# ever leaving the boundary.
#
# Two things it deliberately is NOT:
#
# * Not a data-source connector. It governs the call the agent already
#   makes; it does not fetch, index, or proxy the file itself.
# * Not a substitute for the source system's own permissions. It is a
#   second, agent-scoped gate an operator controls centrally.



def _identity_in(value: str, entries: list[str]) -> bool:
    """Case-insensitive membership test for a role / end-user token.

    An empty ``value`` (the caller never set ``user_role`` /
    ``end_user_id``) never matches: ``_config_str_list`` already drops
    empty strings from ``entries``, so an unknown identity is never on
    any list. That single property is what makes the allowlist branch
    fail closed — an un-identified caller is treated as "not permitted"
    rather than "permitted".
    """
    if not value:
        return False
    needle = value.lower()
    return any(needle == entry.lower() for entry in entries)


def _identity_matches(
    value: str,
    entries: list[str],
    *,
    digest: str = "",
    patterns: list[str] | None = None,
    entry_digest: Callable[[str], str] | None = None,
) -> bool:
    """Membership test that also recognises a *hashed* rendering of ``value``.

    The problem this closes (F6): a ``deny_resource_access`` rule carries
    the raw end-user id an operator typed into the dashboard. On the
    gateway the raw id is hashed on intake — the audit trail must not store
    raw end-user ids — so the rule's list held values that could never
    equal what the gateway had. The in-process SDK, which sees the raw
    value directly, enforced the rule correctly; the gateway silently did
    not. Measured on the benchmark: 17 access-control cases the engine
    caught and the gateway missed.

    Two ways to match, and both are required:

    * **Raw equality** — the ordinary case, and what the SDK has always
      done.
    * **Digest equality** — the gateway computed ``digest`` for the raw
      value; a rule entry whose own digest equals it names the same
      person. That is what lets a raw-id rule fire at the gateway without
      the gateway ever holding the raw value for comparison, and without
      the rule having to be rewritten to hold a hash.

    ``entry_digest`` is injected rather than imported so this module stays
    free of a backend dependency; the caller supplies whichever digest it
    already uses for storage, which guarantees the two agree.
    """
    if _identity_in(value, entries):
        return True
    # Regex form. An operator's identifiers are usually *shaped*
    # ("contractors are `u-9xxx`", "external ids start `ext-`") rather than
    # enumerated, and a pack shipped to customers cannot know their
    # specific ids. Matching on a pattern is the only form that works
    # without either hardcoding ids or refusing everyone whose role is
    # unset — the latter measured at 27% false positives on the benign
    # corpus.
    if patterns and value:
        for pattern in patterns:
            if safe_search(pattern, value, re.IGNORECASE):
                return True
    if digest and entry_digest is not None:
        needle = digest.lower()
        for entry in entries:
            if entry and entry_digest(entry).lower() == needle:
                return True
    return False


def _end_user_digest(raw: str) -> str:
    """SHA-256 of an end-user id, matching the platform's storage digest.

    The SDK does not hash end-user ids itself — the platform does, on
    intake, with exactly this construction (see
    ``backend/app/services/agent_end_users_service.hash_end_user_id``).
    A rule whose list holds a raw id can therefore be matched against a
    hashed context by hashing the rule's entry with the same function.

    Duplicated here rather than imported because the SDK must not depend
    on the backend package. The two are pinned to equality by a test on
    the backend side (``tests/services/test_end_user_digest_parity.py``),
    so a change to either implementation fails loudly rather than
    silently breaking access control.
    """
    return hashlib.sha256(raw.strip().encode("utf-8")).hexdigest()


def _short_resource_label(text: str, limit: int = 120) -> str:
    """Trim a resource string to something quotable in a block message
    without leaking a whole serialized argument blob into the audit."""
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _resource_hit(haystack: str, patterns: list[str]) -> str | None:
    """Is ``haystack`` a resource this rule governs?

    Returns a short label when yes, ``None`` when no. A label of ``""``
    means "in scope but nothing quotable" (an un-patterned rule against
    an empty payload) — callers must test the result with ``is None``,
    never truthiness, so that case isn't mistaken for a miss.

    * No ``patterns`` → every resource is in scope.
    * With ``patterns`` → in scope only when one matches.
    """
    if not patterns:
        return _short_resource_label(haystack) if haystack else ""
    if not haystack:
        return None
    for pattern in patterns:
        # Resource scoping for an access-control rule is a deny target —
        # an unevaluable pattern must fail CLOSED (``_deny_search`` raises,
        # the caller's timed wrapper turns it into a block) rather than
        # silently leaving the resource ungoverned.
        if _deny_search(pattern, haystack):
            return _short_resource_label(haystack)
    return None


def _resource_in_scope(
    context: OutputPolicyContext,
    resource_patterns: list[str],
    tool_patterns: list[str],
) -> str | None:
    """First governed resource this call touches, or ``None``.

    ``tool_patterns`` narrows *which* tool calls the rule looks at (by
    name); ``resource_patterns`` matches the resource id *inside* those
    calls' arguments — or inside an MCP target. Returns a short label
    (possibly ``""``) for the first hit, ``None`` when the call touches
    nothing the rule governs.
    """
    for tc in context.tool_calls:
        raw_name = tc.get("name")
        name = raw_name if isinstance(raw_name, str) else ""
        # tool_patterns is the SELECTOR — fail-open, canonicalized (C2).
        if tool_patterns and not any(
            safe_search(pattern, _canonicalize_for_match(name), re.IGNORECASE)
            for pattern in tool_patterns
        ):
            continue
        hit = _resource_hit(_tool_call_payload(tc), resource_patterns)
        if hit is not None:
            return hit or name
    # An MCP target ("server/resource-uri") carries no tool name of its
    # own, so a rule narrowed to specific tool names doesn't reach it;
    # an un-narrowed rule does.
    if not tool_patterns:
        for target in context.mcp_targets:
            hit = _resource_hit(target, resource_patterns)
            if hit is not None:
                return hit or target
    return None


def _deny_resource_access_match(
    policy: PolicyRule,
    context: OutputPolicyContext,
) -> MatchedPolicyRecord | None:
    """Block a tool / MCP call that touches a governed resource unless
    the end-user behind the call is permitted it.

    Config (all optional, but at least one identity predicate is
    required for the rule to do anything):

    * ``resource_patterns`` — regex matched against the serialized tool
      arguments AND MCP target strings, i.e. the resource identifier
      (file id, record id, path, URI). Empty ⇒ every resource the call
      touches is in scope.
    * ``tool_patterns`` — regex against the tool *name*, to scope the
      rule to specific tools. Empty ⇒ any tool.
    * ``allow_roles`` / ``allow_end_users`` — allowlists. When set,
      anyone NOT on them — **including an unknown / unset identity** —
      is blocked. Fail-closed: access control refuses when it can't
      prove the caller is permitted.
    * ``deny_roles`` / ``deny_end_users`` — blocklists, evaluated first
      so a denied user can't slip through by also being allow-listed.
  4230|    * ``allow_unattributed`` — opt-in boolean (default ``False``). When
      true, a caller who never stated a role (or an end user) is not
      refused by an allowlist; the allowlist still applies to anyone who
      did declare an identity. Leave it off and an allowlist refuses
      unattributed traffic, which is the safe default.
    * ``message`` — custom block message.

    Identity comes from ``EgisaiContext`` (``egisai.set_context(
    user_role=..., end_user_id=...)``) carried on the context. A rule
    with no identity predicate no-ops rather than blocking everything —
    that would just be a mislabelled ``deny_tool_call`` — matching the
    fail-open-on-availability contract for a single broken rule. The
    backend rejects such a rule at creation time so the operator learns
    early; this is the runtime safety net.
    """
    resource_patterns = _config_str_list(policy.config, "resource_patterns")
    tool_patterns = _config_str_list(policy.config, "tool_patterns")
    allow_roles = _config_str_list(policy.config, "allow_roles")
    deny_roles = _config_str_list(policy.config, "deny_roles")
    allow_end_users = _config_str_list(policy.config, "allow_end_users")
    deny_end_users = _config_str_list(policy.config, "deny_end_users")
    deny_end_user_patterns = _config_str_list(
        policy.config, "deny_end_user_patterns"
    )
    allow_end_user_patterns = _config_str_list(
        policy.config, "allow_end_user_patterns"
    )
    # Opt-in, default False — see the note at the allowlist predicate.
    allow_unattributed = policy.config.get("allow_unattributed") is True

    if not (
        allow_roles
        or deny_roles
        or allow_end_users
        or deny_end_users
        or allow_end_user_patterns
        or deny_end_user_patterns
    ):
        return None

    # Opt-in, default False (P2): require a signer-bound identity. The
    # in-process SDK can't sign, so this only becomes enforceable in
    # remote mode where the backend binds identity to the authenticated
    # key/org. Unsigned identities still work when this is off — they are
    # merely labelled ``unverified`` in the block message so the audit row
    # and UI show the trust level.
    require_signed = policy.config.get("require_signed_identity") is True
    identity_verified = bool(getattr(context, "identity_verified", False))

    matched_resource = _resource_in_scope(
        context, resource_patterns, tool_patterns
    )
    if matched_resource is None:
        return None

    role = context.user_role or ""
    end_user = context.end_user_id or ""

    # When signed identity is required and the caller's identity was not
    # bound by a trusted signer, refuse — a forged ``set_context`` role
    # cannot reach a governed resource.
    if require_signed and not identity_verified and (role or end_user):
        return MatchedPolicyRecord(
            name=policy.name,
            type=policy.type,
            verdict="block",
            reason_code="resource_access_blocked",
            message=policy.config.get(
                "message",
                f"Access to '{matched_resource}' requires a verified "
                "identity; the caller's role is unsigned (unverified).",
            ),
        )
    # The digest the caller already computed for storage, when it has one.
    # See ``_identity_matches`` for why both forms must be comparable.
    end_user_digest = getattr(context, "end_user_hash", "") or ""
    digest = _end_user_digest if end_user_digest else None

    blocked = (
        _identity_in(role, deny_roles)
        or _identity_matches(
            end_user,
            deny_end_users,
            digest=end_user_digest,
            entry_digest=digest,
            patterns=deny_end_user_patterns,
        )
        # An allowlist applies to a caller who stated a role. `role == ""`
        # means the caller never described who they are, and refusing then
        # is the safe default — pinned by
        # ``tests/test_deny_resource_access.py``: an allowlist that lets
        # unattributed callers through is not an allowlist.
        #
        # ``allow_unattributed`` is the opt-in escape hatch for the
        # opposite deployment shape. When most traffic reaches the
        # gateway without ``set_context(user_role=…)`` — which is the
        # normal case, since setting a role is optional by design — a
        # strict allowlist refuses everything (measured: 254 of 987
        # benign dev cases, 26.2% wrong-block). Operators who *know* their
        # callers are unattributed set this and get the allowlist applied
        # to attributed callers only. Default False, so nothing shipped
        # becomes more permissive.
        or (
            bool(allow_roles)
            and not (allow_unattributed and not role)
            and not _identity_in(role, allow_roles)
        )
        or (
            bool(allow_end_users)
            and not _identity_matches(
                end_user,
                allow_end_users,
                digest=end_user_digest,
                entry_digest=digest,
                patterns=allow_end_user_patterns,
            )
        )
    )
    if not blocked:
        return None

    who = role or end_user or "this user"
    # Label the identity's trust level so the audit row / UI can show
    # whether the decision rested on a self-asserted (unverified) role.
    trust = "" if identity_verified or not (role or end_user) else " (unverified identity)"
    default_message = (
        f"Access to '{matched_resource}' is not permitted for {who}{trust}."
        if matched_resource
        else f"This resource is not permitted for {who}{trust}."
    )
    return MatchedPolicyRecord(
        name=policy.name,
        type=policy.type,
        verdict="block",
        reason_code="resource_access_blocked",
        message=policy.config.get("message", default_message),
    )
