"""One definition of "the same judge question", for every judge cache.

A semantic-judge verdict is a function of the question: the text, the
intents, the threshold and the operator's example patterns, as answered
by one judge model. The SDK's ``SemanticBlocker`` and the server's
``judge_sync`` (cloud gateway and on-prem) each keep a verdict cache;
both build their keys here, so they cannot drift apart.

With ``EGISAI_INCREMENTAL_SCAN`` on (the default):

* The key is a SHA-256 over the content hash, the judge model (the
  configured chain on the server, the judge endpoint in the SDK), the
  SDK build, the intents, the threshold, and the semantic patterns and
  pattern groups. The server's previous key left the patterns out, so an
  operator's pattern edit could be answered from a verdict made under the
  old patterns for up to a minute. That can no longer happen.
* The policy's id and version are deliberately not in the key. Any edit
  that changes what the judge is asked (intents, threshold, patterns)
  changes the key; an edit that does not change the question cannot
  change the answer. And two guards asking the identical question must
  keep sharing one verdict and one in-flight call, as they do today.
* A verdict lives for ``EGISAI_JUDGE_VERDICT_TTL_SECS`` (default 30 min)
  instead of 60 s, so content already judged in a session is not sent to
  the judge again.
* Only genuine verdicts are stored (the callers' existing rule): a
  provider failure or fail-open answer is never cached. A cache miss —
  restart, another instance, eviction, expiry — asks the judge.

Off, callers use their previous key and TTL exactly.

Nothing here stores text: keys are digests.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from egisai.policy import _session_scan

__all__ = ["enabled", "key", "ttl_secs"]

_DEFAULT_TTL_SECS = 1_800.0


def enabled() -> bool:
    return _session_scan.enabled()


def ttl_secs(legacy: float) -> float:
    """Verdict lifetime. ``legacy`` is the caller's previous TTL; a
    caller that disabled its cache (``<= 0``) stays disabled."""
    if legacy <= 0 or not enabled():
        return legacy
    raw = (os.environ.get("EGISAI_JUDGE_VERDICT_TTL_SECS") or "").strip()
    try:
        value = float(raw) if raw else _DEFAULT_TTL_SECS
    except ValueError:
        value = _DEFAULT_TTL_SECS
    return max(legacy, value)


def _sdk_version() -> str:
    try:
        from egisai import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def key(
    *,
    prompt_text: str,
    intents: list[str],
    threshold: Any,
    model: str,
    semantic_patterns: Any = None,
    semantic_pattern_groups: Any = None,
) -> str:
    """Digest of every input a verdict depends on."""
    material = {
        "v": 1,
        "content": hashlib.sha256(prompt_text.encode("utf-8", "surrogatepass")).hexdigest(),
        "intents": list(intents),
        "threshold": threshold,
        "model": model,
        "sdk": _sdk_version(),
        "patterns": semantic_patterns or None,
        "pattern_groups": semantic_pattern_groups or None,
    }
    return hashlib.sha256(
        json.dumps(material, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()
