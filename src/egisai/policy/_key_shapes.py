"""Tell a credential from things in code that only look like one.

Coding agents read source trees, lockfiles, docs and test fixtures all
day, and every API-key detector the SDK ships (the ``api_key`` PII type,
its regex fallback, and the ``detect_secrets`` shapes) used to fire on
some of it. That trains operators to switch the rule off, which costs
more than the false positive did.

``is_benign`` rejects a candidate only when its own characters say it is
not a live credential. Each rule is one a random secret essentially never
meets:

* **Published examples.** The vendor-documented sample keys (AWS's
  ``…EXAMPLE`` pair, Stripe's docs keys, the jwt.io sample token) and any
  token containing the upper-case marker ``EXAMPLE``.
* **Placeholders.** ``your``, ``here``, ``example``, ``changeme``,
  ``replace``, ``xxxx``… in the token, in lower, upper or title case
  (``sk-your-api-key-here``). A random 40-char base62 body contains one
  of these with probability below 1e-4. Not ``fake``/``placeholder``/
  ``dummy``: corpora and redacted write-ups use those words in stand-ins
  for real secrets, and those stand-ins must still be caught.
* **No randomness.** A run of six identical characters, fewer than eight
  distinct ones, or a body that is mostly one short unit repeated
  (``sk-xxxxxxxx…``, ``…00000000``, ``ghp_FAKEFAKEFAKE…``).
* **Identifiers.** Every segment a lower-case word (``snake_case``,
  ``kebab-case``, dotted paths, optionally a short numeric suffix such as
  ``v2``), at least three of them; or camelCase words with no digit.
  ``token_refresh_handler_for_session_manager`` is a function name.
* **Hashes and inline files.** A run inside a Subresource-Integrity hash
  (``sha512-…``) or a ``data:…;base64,`` URI is file content, not a key.

Not done, on purpose: requiring a provider checksum (GitHub's CRC32
suffix). Real GitHub tokens carry it, but many tokens in the wild and in
the benchmark corpus are synthetic or pre-date the format, and requiring
it would drop catches.

Gated on ``EGISAI_INCREMENTAL_SCAN`` with the rest of this release: off,
every detector behaves exactly as before.
"""

from __future__ import annotations

import hashlib
import re

from egisai.policy import _session_scan

__all__ = ["enabled", "is_benign"]

#: SHA-256 digests of the exact sample credentials published in vendor
#: documentation: AWS's ``…EXAMPLE`` access key id and secret, and
#: Stripe's docs keys (four ``sk_``/``pk_`` test keys and one ``rk_``).
#: Digests, not the strings: a literal key in source trips GitHub push
#: protection and secret scanners on every mirror of this package.
_DOCS_EXAMPLE_DIGESTS = frozenset(
    {
        "1a5d44a2dca19669d72edf4c4f1c27c4c1ca4b4408fbb17f6ce4ad452d78ddb3",
        "78314b11be2e581549ac1c4f616563fad3fdf0c3b71678f6e2299182080e0598",
        "2cafc0970149a84f3b9e62eaf169f36f59907a3b3e31f7b82e68c69cd27f7326",
        "b1471f544ceeea31333bde7e1ecbaad6eac0d4a749412ad29bd66ef895b81c6b",
        "f2d6ca16515033e5dce14eba840b979d27b5cbae24bb3e5bf484339667f86397",
        "5895b89c8fb33402a5bfc23aad5aaf863fbb438a51e1a0bb02b0ce618c8fdf9d",
        "c4341ce2cfcb5209124439c61efbae3ceb5d10b48997f67face25578db0918a2",
    }
)
#: Their lengths, so a token of any other length is never hashed.
_DOCS_EXAMPLE_LENGTHS = frozenset({20, 32, 40})
#: Header and payload of jwt.io's sample token ("John Doe", 1234567890).
_JWT_IO_PREFIX = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ"
)

#: Words that only appear in a key someone typed as an instruction to the
#: reader. Deliberately not ``fake``, ``placeholder`` or ``dummy``: those
#: also mark stand-ins for real secrets in test corpora and redacted
#: incident write-ups, which must still be caught and masked.
_PLACEHOLDER_WORDS = (
    "your",
    "here",
    "example",
    "sample",
    "changeme",
    "replace",
    "insert",
    "xxxx",
)
_PLACEHOLDER_RE = re.compile(
    "|".join(
        alt
        for w in _PLACEHOLDER_WORDS
        for alt in (re.escape(w), re.escape(w.upper()), re.escape(w.title()))
    )
)
_REPEAT_RUN_RE = re.compile(r"(.)\1{5,}")
#: A body that is one short unit repeated (``FAKEFAKEFAKE…``, ``abcabc…``).
_PERIODIC_RE = re.compile(r"(.{1,8}?)\1{3,}")
_SEGMENT_SPLIT_RE = re.compile(r"[_\-.]+")
_WORD_SEGMENT_RE = re.compile(r"[a-z]{2,}\d{0,2}|[a-z]\d{1,2}")
_CAMEL_RE = re.compile(r"[a-z]+(?:[A-Z][a-z]+){2,}")
_PASCAL_RE = re.compile(r"(?:[A-Z][a-z]+){3,}")
_SRI_PREFIX_RE = re.compile(r"sha(?:1|256|384|512)-$", re.IGNORECASE)
_BASE64_BODY_RE = re.compile(r"[A-Za-z0-9+/=]*")


def _docs_example(token: str) -> bool:
    if len(token) not in _DOCS_EXAMPLE_LENGTHS:
        return False
    digest = hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()
    return digest in _DOCS_EXAMPLE_DIGESTS


def enabled() -> bool:
    return _session_scan.enabled()


def _identifier(token: str) -> bool:
    if _CAMEL_RE.fullmatch(token) or _PASCAL_RE.fullmatch(token):
        return True
    segments = [s for s in _SEGMENT_SPLIT_RE.split(token) if s]
    if len(segments) < 3:
        return False
    return all(_WORD_SEGMENT_RE.fullmatch(s) for s in segments)


def _periodic_body(token: str) -> bool:
    """Most of the token is one short unit repeated."""
    m = max(
        (m for m in _PERIODIC_RE.finditer(token)),
        key=lambda m: m.end() - m.start(),
        default=None,
    )
    return m is not None and (m.end() - m.start()) * 2 >= len(token)


def _inside_inline_file(text: str, start: int) -> bool:
    if start <= 0:
        return False
    head = text[max(0, start - 16) : start]
    if _SRI_PREFIX_RE.search(head):
        return True
    marker = text.rfind("base64,", max(0, start - 8192), start)
    if marker < 0:
        return False
    between = text[marker + len("base64,") : start]
    return _BASE64_BODY_RE.fullmatch(between) is not None


def _inside_jwt_io_sample(token: str, text: str, start: int) -> bool:
    """The token is (part of) jwt.io's sample, which detectors may see
    whole or cut into pieces (header, payload, signature)."""
    if token.startswith(_JWT_IO_PREFIX) or (len(token) >= 24 and _JWT_IO_PREFIX.startswith(token)):
        return True
    if not text:
        return False
    at = text.find(_JWT_IO_PREFIX, max(0, start - len(_JWT_IO_PREFIX) - 2))
    # The sample's signature is 43 characters after the second dot.
    return 0 <= at <= start and start + len(token) <= at + len(_JWT_IO_PREFIX) + 44


def is_benign(token: str, text: str = "", start: int = 0) -> bool:
    """True when ``token`` (found at ``text[start:]``) is not a credential."""
    if not token or not enabled():
        return False
    if _docs_example(token) or _inside_jwt_io_sample(token, text, start):
        return True
    if "EXAMPLE" in token:
        return True
    if _PLACEHOLDER_RE.search(token):
        return True
    if _REPEAT_RUN_RE.search(token) or len(set(token)) < 8:
        return True
    if _periodic_body(token):
        return True
    if _identifier(token):
        return True
    if text and _inside_inline_file(text, start):
        return True
    # SRI hash spelled as one token (``sha512-…``).
    lowered = token[:8].lower()
    return lowered.startswith(("sha1-", "sha256-", "sha384-", "sha512-"))
