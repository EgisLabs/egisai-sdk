"""Long-text rules for remote PII analysis: when to split, and how long to wait.

A remote PII pass (on the control plane, cloud or on-prem) costs time
roughly linear in the text's length. One fixed read timeout therefore turns a very long prompt — a big
document, or an agent conversation that has grown over many turns — into
a timeout, and a timeout on a ``pii_scan``-governed call is a fail-closed
block ("PII check unavailable"), not a slow success.

Two things fix that, and every caller shares this module so they agree:

* **Split.** Text longer than :func:`split_min_chars` is cut into batches
  of about :func:`batch_target_chars`, each one a run of whole chunks from
  :func:`egisai.policy._pii_chunker.chunk_ranges` — the same stable,
  newline-preferring boundaries the analyzer already uses internally — so
  the batches can be analyzed in parallel and each request stays small. Leading batches of an append-only conversation are
  identical from call to call, which is what lets them be cached.
* **Budget.** :func:`remote_budget_secs` scales the overall wait with the
  text length (capped), so the control plane gives a long prompt the time
  it needs, and an SDK waiting on the control plane waits a little longer
  than that (:func:`client_wait_secs`), never less.

Texts at or under :func:`split_min_chars` are unaffected: one request, the
historical 10 s read timeout.
"""

from __future__ import annotations

import os

from egisai.policy import _pii_chunker

__all__ = [
    "BASE_TIMEOUT_SECS",
    "batch_ranges",
    "batch_target_chars",
    "client_wait_secs",
    "is_long",
    "remote_budget_secs",
    "split_min_chars",
]

#: Read timeout for one remote PII request (unchanged historical value).
BASE_TIMEOUT_SECS = 10.0

_DEFAULT_SPLIT_MIN_CHARS = 32_000
_DEFAULT_BATCH_CHARS = 32_000
# Extra overall budget per million characters, with room for queueing
# behind other traffic. Capped by ``_DEFAULT_MAX_BUDGET_SECS``.
_SECS_PER_MILLION_CHARS = 45.0
_DEFAULT_MAX_BUDGET_SECS = 90.0
# How much longer a client waits than the server it is waiting on, so the
# server's own (more precise) verdict always arrives first.
_CLIENT_MARGIN_SECS = 5.0


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return default


def split_min_chars() -> int:
    """Texts longer than this are split (``EGISAI_PII_SPLIT_MIN_CHARS``).

    Never below the analyzer's own chunking threshold, so a split text is
    always one the analyzer would have chunked anyway.
    """
    return max(
        _pii_chunker.min_chunkable_chars(),
        _env_int("EGISAI_PII_SPLIT_MIN_CHARS", _DEFAULT_SPLIT_MIN_CHARS),
    )


def batch_target_chars() -> int:
    """Approximate size of one split batch (``EGISAI_PII_SPLIT_BATCH_CHARS``)."""
    return max(
        _pii_chunker.min_chunkable_chars(),
        _env_int("EGISAI_PII_SPLIT_BATCH_CHARS", _DEFAULT_BATCH_CHARS),
    )


def is_long(n_chars: int) -> bool:
    """True when a text of ``n_chars`` is past the split threshold."""
    return n_chars > split_min_chars()


def remote_budget_secs(n_chars: int) -> float:
    """Overall time a remote PII pass over ``n_chars`` may take.

    ``BASE_TIMEOUT_SECS`` for ordinary texts; for long ones it grows with
    the length, capped at ``EGISAI_PII_REMOTE_MAX_SECS`` (default 90 s).
    """
    if not is_long(n_chars):
        return BASE_TIMEOUT_SECS
    cap = max(
        BASE_TIMEOUT_SECS,
        _env_float("EGISAI_PII_REMOTE_MAX_SECS", _DEFAULT_MAX_BUDGET_SECS),
    )
    scaled = BASE_TIMEOUT_SECS + _SECS_PER_MILLION_CHARS * (n_chars / 1_000_000)
    return min(cap, scaled)


def client_wait_secs(n_chars: int) -> float:
    """How long a client should wait on a server doing a remote PII pass.

    Only meaningful for long texts: the server's budget plus a margin, so
    the server's verdict (block / allow / sanitize) always wins the race
    against the client's own timeout.
    """
    return remote_budget_secs(n_chars) + _CLIENT_MARGIN_SECS


def batch_ranges(text: str) -> list[tuple[int, int]]:
    """Cut ``text`` into ``(start, end)`` batches of whole analyzer chunks.

    Each batch is a run of consecutive ranges from
    :func:`_pii_chunker.chunk_ranges`, closed once it reaches
    :func:`batch_target_chars`. Batches therefore inherit the chunker's
    guarantees: they cover the whole text, cut at newlines where possible
    (no PII value contains one), and overlap by the chunker's margin after
    a forced mid-line cut, so a value crossing a cut is whole in one batch.

    Greedy and left-to-right, so an append-only text keeps identical
    leading batches from call to call.
    """
    if not text:
        return []
    ranges = _pii_chunker.chunk_ranges(text)
    target = batch_target_chars()
    batches: list[tuple[int, int]] = []
    start, end = ranges[0]
    for r_start, r_end in ranges[1:]:
        if end - start >= target:
            batches.append((start, end))
            start, end = r_start, r_end
        else:
            # ``max``: after a forced mid-line cut a range overlaps into
            # the next one, so its end can exceed the next range's end.
            end = max(end, r_end)
    batches.append((start, end))
    return batches
