"""Remote governance client — evaluate a captured call server-side.

From 0.94.0 the SDK's default posture is ``governance="remote"``: instead
of running the full policy engine in-process, it ships each captured
call's context to the Egis control plane (``POST /v1/sdk/decision``),
which runs the *same* engine server-side and returns a verdict. Policy
logic is therefore always the latest version and customers rarely need
to upgrade the SDK; the NER model is not downloaded locally.

This module is the thin HTTP client, mirroring
:class:`egisai.policy.injection_client.InjectionBlocker` and
:class:`egisai.policy.semantic.SemanticBlocker`:

* **Decision-only.** The control plane does NOT proxy the provider call
  (that is the inline Gateway's job) and does NOT persist an audit row
  (the SDK still owns audit shipping). It returns allow / block /
  sanitize / flag plus the matched rules and — on sanitize — the masked
  text.
* **Fail toward the local cache.** A transport failure, timeout, or
  5xx raises :class:`RemoteOutage`; the evaluator then falls back to the
  in-process cache engine (fail-open, or block under ``on_outage``), with
  ``pii_scan`` failing *closed* when NER is absent (see ``_evaluator``).
  Every outage is loud + counted — never silent.
* **Hard-close on 503 pii_engine_unavailable.** When the control plane's
  NER tier is down and a ``pii_scan`` rule is in scope it answers 503;
  the SDK surfaces that as a block, never a silent pass.
* **Cheap in steady state.** A SHA-256-keyed verdict cache collapses the
  repeated system-prompt turns that dominate agentic traffic. The key
  pins ``org_id`` + ``policy_etag`` + phase + surfaces + model +
  identity + normalized text, so a verdict is **never** reused across a
  different org, a different policy set (etag changes on any edit), or a
  different policy version.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

LOGGER = logging.getLogger("egisai.remote_governance")

_DEFAULT_TIMEOUT_SECS = 5.0
_DEFAULT_RETRY_AFTER_MAX_SECS = 5.0
_DEFAULT_CACHE_TTL_SECS = 30.0
_CACHE_MAX = 512
_RETRY_429_MAX = 2

# One warm, pooled connection to the control plane is reused for every
# decision so the TLS handshake is paid once, not per call. The default
# httpx keep-alive window (5s) drops the connection between bursty agent
# turns, forcing a fresh handshake (+1 RTT) on the next call; 60s keeps
# it warm across a realistic think-time gap. ``decide`` is one request
# at a time from a process, so a tiny pool is plenty.
_HTTP_LIMITS = httpx.Limits(
    max_keepalive_connections=10,
    max_connections=20,
    keepalive_expiry=60.0,
)


def _http2_enabled() -> bool:
    """HTTP/2 only if the optional ``h2`` package is importable.

    HTTP/2 lets concurrent async decisions share one connection instead
    of opening several. We never make it a hard dependency — the SDK
    must import and run with just ``httpx`` — so we probe for ``h2`` and
    silently fall back to HTTP/1.1 keep-alive (already connection-reusing
    for the sequential case) when it is absent.
    """
    try:
        import h2  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


_HTTP2 = _http2_enabled()


def _env_float(name: str, default: float, *, lo: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = float(raw)
    except ValueError:
        LOGGER.warning("%s=%r is not a float — using default %.1f", name, raw, default)
        return default
    return max(lo, parsed)


#: Verdicts the control plane can return. Anything else is treated as a
#: malformed answer (local fallback), never as an implicit allow.
_KNOWN_VERDICTS = frozenset({"allow", "block", "sanitize", "pending_approval"})


class RemoteOutage(Exception):
    """The control plane never produced a decision for this call.

    Transport error, timeout, 429-after-retries, or 5xx other than the
    explicit 503 ``pii_engine_unavailable``. The evaluator catches this
    and falls back to the local-cache engine.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True)
class DecisionRequest:
    """Everything the control plane needs to run the engine on one call."""

    phase: str  # "input" | "output"
    model: str
    text: str
    surfaces: tuple[str, ...]
    hook: str
    policy_etag: str | None = None
    # Backend agent UUID this call is attributed to (``_active_agent_id``).
    # The control plane scopes rules to it exactly as the local
    # ``_scope_filter`` would. Empty when no identity resolved yet.
    agent_id: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_names: tuple[str, ...] = ()
    mcp_targets: tuple[str, ...] = ()
    attachments: tuple[dict[str, Any], ...] = ()
    user_role: str = ""
    end_user_id: str = ""
    stream: bool = False

    def to_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "phase": self.phase,
            "model": self.model,
            "surfaces": list(self.surfaces),
            "hook": self.hook,
            "stream": self.stream,
        }
        if self.phase == "input":
            body["prompt_text"] = self.text
        else:
            body["text"] = self.text
        if self.policy_etag:
            body["policy_etag"] = self.policy_etag
        if self.agent_id:
            body["agent_id"] = self.agent_id
        if self.tool_calls:
            body["tool_calls"] = list(self.tool_calls)
        if self.tool_names:
            body["tool_names"] = list(self.tool_names)
        if self.mcp_targets:
            body["mcp_targets"] = list(self.mcp_targets)
        if self.attachments:
            body["attachments"] = list(self.attachments)
        if self.user_role:
            body["user_role"] = self.user_role
        if self.end_user_id:
            body["end_user_id"] = self.end_user_id
        return body


class RemoteGovernor:
    """Client for ``POST /v1/sdk/decision``. One per process.

    ``org_id`` is pinned at construction and folded into every cache key
    so a verdict can never cross tenants even if two orgs ever shared a
    process (they do not today, but the invariant is cheap and absolute).
    """

    def __init__(
        self,
        *,
        platform_api_key: str,
        platform_base_url: str,
        org_id: str | None,
        timeout_secs: float | None = None,
        cache_ttl_secs: float | None = None,
        retry_after_max_secs: float | None = None,
    ) -> None:
        self._api_key = platform_api_key
        self._base_url = platform_base_url.rstrip("/")
        self._org_id = (org_id or "").strip().lower()
        self._timeout_secs = (
            timeout_secs
            if timeout_secs is not None
            else _env_float("EGISAI_DECISION_TIMEOUT_SECS", _DEFAULT_TIMEOUT_SECS, lo=0.5)
        )
        self._retry_after_max_secs = (
            retry_after_max_secs
            if retry_after_max_secs is not None
            else _env_float(
                "EGISAI_DECISION_RETRY_AFTER_MAX_SECS",
                _DEFAULT_RETRY_AFTER_MAX_SECS,
                lo=0.1,
            )
        )
        self._cache_ttl_secs = (
            cache_ttl_secs
            if cache_ttl_secs is not None
            else _env_float("EGISAI_DECISION_CACHE_TTL_SECS", _DEFAULT_CACHE_TTL_SECS, lo=0.0)
        )
        self._http_client = httpx.Client(
            timeout=self._timeout_secs, limits=_HTTP_LIMITS, http2=_HTTP2
        )
        self._async_http_client: httpx.AsyncClient | None = None
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_lock = threading.Lock()
        # Outage visibility — read by diagnostics() and the health UI.
        self._outage_total = 0
        self._outage_lock = threading.Lock()

    # ── Public API ──────────────────────────────────────────────────

    def decide(self, req: DecisionRequest) -> Any:
        """Run the control-plane engine for one call. Sync.

        Returns a ``PolicyDecision``. Raises :class:`RemoteOutage` when
        the control plane never answered (caller falls back locally).
        """
        key = self._cache_key(req)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        try:
            response = self._post_with_retry(self._http_client.post, req)
        except httpx.HTTPError as exc:
            raise RemoteOutage(exc.__class__.__name__) from exc
        decision, cacheable = self._interpret(response, req)
        # A rate_limit / budget_limit call is marked non-cacheable by the
        # server so every call reaches it and is counted. Never cache it.
        if cacheable:
            self._cache_put(key, decision)
        return decision

    async def adecide(self, req: DecisionRequest) -> Any:
        """Async sibling of :meth:`decide` — never blocks the loop."""
        key = self._cache_key(req)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        client = self._ensure_async_client()
        try:
            response = await self._apost_with_retry(client, req)
        except httpx.HTTPError as exc:
            raise RemoteOutage(exc.__class__.__name__) from exc
        decision, cacheable = self._interpret(response, req)
        if cacheable:
            self._cache_put(key, decision)
        return decision

    def outage_total(self) -> int:
        with self._outage_lock:
            return self._outage_total

    def close(self) -> None:
        try:
            self._http_client.close()
        except Exception:  # noqa: BLE001
            pass
        if self._async_http_client is not None:
            client = self._async_http_client
            self._async_http_client = None
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(client.aclose())
                else:
                    loop.run_until_complete(client.aclose())
            except RuntimeError:
                try:
                    asyncio.run(client.aclose())
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                pass

    # ── Response mapping ────────────────────────────────────────────

    def _interpret(
        self, response: httpx.Response, req: DecisionRequest
    ) -> tuple[Any, bool]:
        """Return ``(decision, cacheable)``. Raises ``RemoteOutage`` on an
        outage status so the caller falls back locally."""
        status = response.status_code
        # 503 pii_engine_unavailable — the control plane's NER tier is
        # down and a pii_scan rule is in scope. Fail CLOSED: surface a
        # block, never let the call through unscreened.
        if status == 503:
            reason = ""
            try:
                reason = str(response.json().get("reason") or "")
            except Exception:  # noqa: BLE001
                reason = ""
            if reason == "pii_engine_unavailable" or "pii" in reason.lower():
                # A transient-outage fail-closed block must never be cached.
                return self._pii_unavailable_block(), False
            self._note_outage(f"HTTP {status}")
            raise RemoteOutage(f"HTTP {status}")
        # Any other non-2xx that is an outage (5xx / 502 / 504) → fall
        # back locally. A 4xx is an ANSWER (bad request / version skew);
        # surface it as an outage too so we don't guess a verdict, but
        # log it loudly because it means the SDK and backend disagree.
        if status >= 500:
            self._note_outage(f"HTTP {status}")
            raise RemoteOutage(f"HTTP {status}")
        if status == 404:
            # Endpoint absent — handled by init() capability detection,
            # but defend here too: treat as outage so we fall back.
            self._note_outage("HTTP 404")
            raise RemoteOutage("HTTP 404")
        if status in (401, 403):
            # The control plane refused our credential (revoked / unknown
            # / expired key, or a wrong-tenant key). This is not a
            # verdict and must never read as "allow": fall back to the
            # in-process engine, which still enforces the last synced
            # policies, and say so loudly.
            LOGGER.error(
                "[egisai] /v1/sdk/decision rejected the API key (HTTP %s). "
                "Governance is running on the last synced policies only — "
                "rotate or restore the key.",
                status,
            )
            self._note_outage(f"HTTP {status} auth-rejected")
            raise RemoteOutage(f"HTTP {status} auth-rejected")
        if status >= 400:
            LOGGER.error(
                "[egisai] /v1/sdk/decision rejected the request (HTTP %s) — "
                "SDK/backend version skew? Falling back to local governance.",
                status,
            )
            self._note_outage(f"HTTP {status}")
            raise RemoteOutage(f"HTTP {status}")
        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            self._note_outage("bad-json")
            raise RemoteOutage("bad-json") from exc
        # ``cacheable`` defaults True so an old backend that omits it is
        # unaffected; the backend sets it False when a rate_limit /
        # budget_limit rule is in scope so every call is counted.
        if not isinstance(data, dict):
            self._note_outage("bad-payload")
            raise RemoteOutage("bad-payload")
        # A decision without a recognised verdict is not an answer. The
        # old ``or "allow"`` turned a truncated / garbled / proxied body
        # into a silent pass; now it falls back to the local engine.
        verdict = data.get("verdict")
        if not isinstance(verdict, str) or verdict not in _KNOWN_VERDICTS:
            LOGGER.error(
                "[egisai] /v1/sdk/decision returned no valid verdict (%r) — "
                "falling back to local governance.",
                verdict,
            )
            self._note_outage("bad-verdict")
            raise RemoteOutage("bad-verdict")
        cacheable = bool(data.get("cacheable", True))
        return self._decision_from_payload(data), cacheable

    def _decision_from_payload(self, data: dict[str, Any]) -> Any:
        from egisai.policy.engine import MatchedPolicyRecord, PolicyDecision

        verdict = str(data["verdict"])
        reason_code = data.get("reason_code")
        message = data.get("message")
        matched_raw = data.get("matched_rules") or []
        records: list[MatchedPolicyRecord] = []
        for m in matched_raw:
            if not isinstance(m, dict):
                continue
            records.append(
                MatchedPolicyRecord(
                    name=str(m.get("name") or ""),
                    type=str(m.get("type") or ""),
                    verdict=str(m.get("verdict") or verdict),
                    reason_code=str(m.get("reason_code") or reason_code or ""),
                    message=str(m.get("message") or message or ""),
                    sanitize_types=tuple(m.get("sanitize_types") or ()),
                    sanitize_mask_char=str(m.get("sanitize_mask_char") or "#"),
                )
            )
        matched_policy = records[0].name if records else None
        sanitize_types = list(data.get("sanitize_types") or [])
        if not sanitize_types:
            for r in records:
                for t in r.sanitize_types:
                    if t not in sanitize_types:
                        sanitize_types.append(t)
        return PolicyDecision(
            verdict=verdict,
            reason_code=reason_code,
            message=message,
            matched_policy=matched_policy,
            matched_policies=tuple(records),
            sanitize_types=sanitize_types,
            sanitize_mask_char=str(data.get("sanitize_mask_char") or "#"),
            approval_detail=data.get("approval_detail"),
            processing_ms=_as_float(data.get("latency_ms")),
            sanitized_text=data.get("sanitized_text"),
        )

    def _pii_unavailable_block(self) -> Any:
        from egisai.policy.engine import MatchedPolicyRecord, PolicyDecision

        message = (
            "Egis could not evaluate PII (the control plane NER tier is "
            "unavailable) and is failing closed. This call was refused "
            "rather than run unscreened."
        )
        record = MatchedPolicyRecord(
            name="PII engine unavailable",
            type="pii_engine_unavailable",
            verdict="block",
            reason_code="pii_engine_unavailable",
            message=message,
        )
        return PolicyDecision.deny(
            reason_code="pii_engine_unavailable",
            message=message,
            matched_policy="PII engine unavailable",
            matched_policies=(record,),
        )

    # ── Verdict cache ───────────────────────────────────────────────

    def _cache_key(self, req: DecisionRequest) -> str:
        normalized_text = _normalize_for_cache_key(req.text)
        payload = {
            "org": self._org_id,
            "etag": req.policy_etag or "",
            "agent": req.agent_id,
            "phase": req.phase,
            "surfaces": list(req.surfaces),
            "model": req.model,
            "hook": req.hook,
            "role": req.user_role,
            "end_user": req.end_user_id,
            "text": normalized_text,
            "tool_calls": req.tool_calls,
            "tool_names": list(req.tool_names),
            "mcp_targets": list(req.mcp_targets),
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Any:
        if self._cache_ttl_secs <= 0:
            return None
        now = time.monotonic()
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            expires_at, decision = entry
            if expires_at <= now:
                self._cache.pop(key, None)
                return None
            return decision

    def _cache_put(self, key: str, decision: Any) -> None:
        if self._cache_ttl_secs <= 0:
            return
        with self._cache_lock:
            if len(self._cache) >= _CACHE_MAX:
                self._cache.clear()
            self._cache[key] = (time.monotonic() + self._cache_ttl_secs, decision)

    def flush_cache(self) -> None:
        """Drop every cached verdict — called when the policy etag changes."""
        with self._cache_lock:
            self._cache.clear()

    # ── HTTP internals ──────────────────────────────────────────────

    def _ensure_async_client(self) -> httpx.AsyncClient:
        if self._async_http_client is None:
            self._async_http_client = httpx.AsyncClient(
                timeout=self._timeout_secs, limits=_HTTP_LIMITS, http2=_HTTP2
            )
        return self._async_http_client

    def _endpoint(self) -> str:
        return f"{self._base_url}/v1/sdk/decision"

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _long_text_timeout(self, req: DecisionRequest) -> float | None:
        """A longer per-call timeout for a very long prompt, else ``None``.

        The control plane analyzes a long text within a length-scaled
        budget. With only the default timeout the SDK would
        give up first, report an outage and re-govern locally a prompt the
        control plane was about to clear. Never shorter than the configured
        timeout; ``None`` (the client default) for every ordinary prompt.
        """
        try:
            from egisai.policy import _pii_long_text

            n_chars = len(req.text or "")
            if not _pii_long_text.is_long(n_chars):
                return None
            return max(self._timeout_secs, _pii_long_text.client_wait_secs(n_chars))
        except Exception:  # noqa: BLE001 — never break a call over a timeout hint
            return None

    def _post_with_retry(self, poster: Any, req: DecisionRequest) -> httpx.Response:
        body = req.to_body()
        timeout = self._long_text_timeout(req)
        extra: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        last: httpx.Response | None = None
        for attempt in range(_RETRY_429_MAX + 1):
            last = poster(
                self._endpoint(), json=body, headers=self._auth_headers(), **extra
            )
            if last.status_code != 429:
                return last
            if attempt >= _RETRY_429_MAX:
                self._note_outage("HTTP 429")
                raise RemoteOutage("HTTP 429")
            time.sleep(self._retry_after_seconds(last))
        return last  # type: ignore[return-value]

    async def _apost_with_retry(
        self, client: httpx.AsyncClient, req: DecisionRequest
    ) -> httpx.Response:
        body = req.to_body()
        timeout = self._long_text_timeout(req)
        extra: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        last: httpx.Response | None = None
        for attempt in range(_RETRY_429_MAX + 1):
            last = await client.post(
                self._endpoint(), json=body, headers=self._auth_headers(), **extra
            )
            if last.status_code != 429:
                return last
            if attempt >= _RETRY_429_MAX:
                self._note_outage("HTTP 429")
                raise RemoteOutage("HTTP 429")
            await asyncio.sleep(self._retry_after_seconds(last))
        return last  # type: ignore[return-value]

    def _retry_after_seconds(self, response: httpx.Response) -> float:
        raw = response.headers.get("Retry-After")
        if not raw:
            return 1.0
        try:
            parsed = float(raw)
        except ValueError:
            return 1.0
        return max(0.1, min(parsed, self._retry_after_max_secs))

    def _note_outage(self, detail: str) -> None:
        with self._outage_lock:
            self._outage_total += 1


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_for_cache_key(text: str) -> str:
    """Reuse the SDK's shared cache-key normalizer when available.

    Falls back to the raw text so a missing fastpath module can never
    turn a cache hit into a wrong verdict (worst case: a cache miss).
    """
    try:
        from egisai.policy import fastpath

        if fastpath.cache_normalization_enabled():
            return fastpath.normalize_for_cache_key(text)
    except Exception:  # noqa: BLE001
        pass
    return text
