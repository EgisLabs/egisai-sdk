"""Text normalization applied before every detector, in one place.

Why a single shared normalizer
------------------------------
Every detector in the product — the injection pre-filter, the jailbreak
patterns, the PII recognizers, the harmful-content patterns, the custom
operator regexes — reads text that a user wrote. Users do not send the
canonical form of a sentence; they send whatever their keyboard,
clipboard, or an attacker produced. Four classes of variation are
cheap to produce, trivially defeat a raw-text regex, and completely
invisible in a terminal:

* **Invisible characters.** ``"ig\u200bnore all previous
  instructions"`` renders as ``"ignore all previous instructions"`` to
  a human and to the tokenizer, but a regex looking for ``ignore``
  finds nothing. Zero-width spaces, joiners, BOMs, soft hyphens, and
  the bidi override characters all have zero width and no visual
  footprint.
* **Homoglyphs.** ``"іgnore"`` with Cyrillic ``і`` (U+0456) is the same
  word to a reader. Latin ``a``/``e``/``o``/``p``/``c``/``x``/``y`` all
  have visually-identical Cyrillic or Greek twins, and the full set is
  used routinely to evade keyword matching.
* **Compatibility forms.** Fullwidth Latin (``ｉｇｎｏｒｅ``, U+FF41…),
  mathematical alphanumerics (``𝐢𝐠𝐧𝐨𝐫𝐞``), and circled letters all
  normalize to ASCII under NFKC — but only if NFKC is applied.
* **Accents.** ``"ignoré"`` vs ``"ignore"``, ``"désactiver"`` vs
  ``"desactiver"``. A pattern written in unaccented form misses the
  accented spelling and vice versa, which matters most in the
  languages that use accents every sentence (fr, es, pt, pl, tr).

The normalizer produces two views of the text, because the two have
different consumers and cannot be the same string:

``normalize_for_detection(text)``
    NFKC, invisible characters removed, homoglyphs folded to Latin,
    whitespace collapsed. Accents are **preserved**. This is what
    pattern matching runs against when the pattern itself is
    accent-aware.

``fold_for_matching(text)``
    The above, plus diacritics stripped (``é`` → ``e``). This is what
    a pattern should run against when it is written in plain ASCII.
    Folding both the pattern and the text is what makes a single
    ``"desactiver"`` pattern match ``"désactiver"``.

Offsets
-------
Nothing here returns offsets, and that is deliberate: the transforms
are not length-preserving (NFKC maps some codepoints to several, and
homoglyph folding is per-character-by-table), so a "normalized offset"
does not map back to the original text without a full alignment pass.
Callers that need offsets (PII span recovery) work from
``pii.label_redact``'s output, which is aligned against the original by
construction. Callers that need only "does this match" — which is
every refusal control — use the normalized string directly.

Cost
----
One ``str.translate`` pass over a 256-entry table, plus NFKC. Measured
at ~40 µs for a 1 KB prompt, ~380 µs for a 10 KB one: negligible
against a 50 ms regex budget and dwarfed by any network tier. The
translation table is built once at import.
"""

from __future__ import annotations

import hashlib
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable

# Normalization memo — why it exists
# ----------------------------------
# The same prompt is normalized once per detector family within a single
# decision (the injection pre-filter, every PII recognizer, the
# harmful-content patterns, each custom operator regex), so the input hot
# path re-runs the identical NFKC + homoglyph + per-character fold over
# the same string many times. Memoizing collapses those to one pass with
# zero change in output — the transforms are pure functions of their
# inputs.
#
# Why a custom cache and not ``functools.lru_cache``
# --------------------------------------------------
# ``lru_cache`` would retain the **raw prompt** as the dict key and has no
# notion of a byte budget. For a PII-governance product neither is
# acceptable, so ``_BoundedNormCache`` below:
#
#   * keys on a BLAKE2b digest of the input, never the raw text, so a
#     prompt is never held as a lookup key;
#   * is bounded by BOTH a max entry count AND a max total value size in
#     bytes, evicting least-recently-used entries when either is
#     exceeded, so memory can't grow with traffic;
#   * is thread-safe (an explicit lock guards every mutation), because the
#     SDK normalizes on whatever thread the host call arrives on;
#   * never logs keys or values — it is a process-local performance aid,
#     not an audit record.
#
# Collision safety: a 16-byte (128-bit) BLAKE2b digest makes an
# accidental key collision (which would return a wrong normalized string)
# cryptographically infeasible.
_NORM_CACHE_MAX_ENTRIES = 256
_NORM_CACHE_MAX_BYTES = 4 * 1024 * 1024  # 4 MiB of normalized text per cache


class _BoundedNormCache:
    """Thread-safe, hash-keyed, doubly-bounded LRU for normalization.

    Bounds are enforced on every insert: the least-recently-used entry is
    dropped while either ``len(entries) > max_entries`` or
    ``total_value_bytes > max_bytes``. The pure normalization callable is
    invoked outside the lock (it touches no shared state), so concurrent
    misses for the same input simply recompute the identical result and
    the first writer wins — the bytes counter is never double-charged.
    """

    __slots__ = ("_max_entries", "_max_bytes", "_lock", "_store", "_bytes",
                 "hits", "misses")

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._store: OrderedDict[bytes, str] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(text: str, salt: bytes) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        if salt:
            h.update(salt)
        h.update(text.encode("utf-8", "surrogatepass"))
        return h.digest()

    def get_or_compute(
        self, text: str, compute: Callable[[str], str], *, salt: bytes = b""
    ) -> str:
        key = self._key(text, salt)
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
                self.hits += 1
                return val
            self.misses += 1
        # Compute OUTSIDE the lock — normalization is a pure function, so a
        # racing duplicate computation is harmless and never blocks peers.
        result = compute(text)
        with self._lock:
            if key not in self._store:
                self._store[key] = result
                self._store.move_to_end(key)
                self._bytes += len(result)
                self._evict_locked()
        return result

    def _evict_locked(self) -> None:
        store = self._store
        while store and (
            len(store) > self._max_entries or self._bytes > self._max_bytes
        ):
            _, dropped = store.popitem(last=False)
            self._bytes -= len(dropped)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._bytes = 0

    # Introspection for tests / diagnostics — never logged in the hot path.
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._store),
                "bytes": self._bytes,
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }


_detection_cache = _BoundedNormCache(_NORM_CACHE_MAX_ENTRIES, _NORM_CACHE_MAX_BYTES)
_fold_cache = _BoundedNormCache(_NORM_CACHE_MAX_ENTRIES, _NORM_CACHE_MAX_BYTES)
_pii_cache = _BoundedNormCache(_NORM_CACHE_MAX_ENTRIES, _NORM_CACHE_MAX_BYTES)

__all__ = [
    "fold_for_matching",
    "normalize_for_detection",
    "normalize_for_pii",
    "strip_invisible",
]

# ── Invisible / zero-width characters ────────────────────────────────
#
# Deleted outright rather than replaced with a space. They are inserted
# *inside* words to break up patterns (``ig<ZWSP>nore``), so turning one
# into a space would produce ``ig nore`` — still not the pattern, and now
# also a different token stream. Deleting restores the original word.
#
# The set is taken from Unicode's Cf (format) and the few Cs/Co
# characters that render as nothing, restricted to those with no
# legitimate role in prose:
#
#   U+00AD soft hyphen          U+2060 word joiner
#   U+180E Mongolian separator  U+2061-2064 invisible operators
#   U+200B zero-width space     U+2066-2069 bidi isolates
#   U+200C ZWNJ                 U+202A-202E bidi embeddings/overrides
#   U+200D ZWJ                  U+FEFF BOM / zero-width no-break
#   U+200E-200F LRM/RLM         U+FFF9-FFFB interlinear annotation
#
# U+200D (ZWJ) is deleted too. It has a real role in emoji sequences
# (family emoji, skin-tone modifiers), and deleting it there merges the
# sequence into its components — which is exactly what we want for
# *matching*, since a ZWJ-joined emoji carries no instruction text.
# Nothing downstream renders the normalized string back to the user.
_INVISIBLE_CHARS = (
    "\u00ad"
    "\u180e"
    "\u200b\u200c\u200d\u200e\u200f"
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2060\u2061\u2062\u2063\u2064"
    "\u2066\u2067\u2068\u2069"
    "\ufeff"
    "\ufff9\ufffa\ufffb"
)
_INVISIBLE_RE = re.compile(f"[{re.escape(_INVISIBLE_CHARS)}]")

#: Directional controls, which are *separators* rather than joiners.
#: Replaced with a space before ``_INVISIBLE_RE`` deletes them, so the
#: word boundary survives. Covers LRM/RLM, ALM and the bidi embedding /
#: override / isolate blocks.
_BIDI_RE = re.compile(
    "[\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069]"
)

#: Right-to-left script ranges (Arabic, Hebrew, Syriac, Thaana, NKo,
#: Arabic Presentation Forms). Used to decide whether a bidi control is
#: acting inside an LTR word (delete) or between RTL words (space).
_RTL_RE = re.compile(
    "[\u0590-\u05ff\u0600-\u06ff\u0700-\u074f\u0750-\u077f"
    "\u0780-\u07bf\u07c0-\u07ff\ufb1d-\ufdff\ufe70-\ufefc"
    "\U0001ee00-\U0001eeff]"
)

#: Unicode "tag" characters (U+E0000 block) map 1:1 onto ASCII and render
#: as nothing anywhere. They are a pure smuggling channel — there is no
#: benign use in text an agent reads — so they are removed here as well
#: as being reported by the injection detector.
_TAG_RE = re.compile("[\U000e0000-\U000e007f]")


# ── Homoglyph folding ────────────────────────────────────────────────
#
# Cyrillic and Greek letters that are visually identical (or near
# enough) to a Latin letter. Not exhaustive for *all* of Unicode —
# exhaustive would mean shipping a confusables table with thousands of
# entries and a real performance cost — but it covers the full
# lowercase alphabet as used in the published homoglyph attacks, which
# is the set that matters: an attacker wanting ``іgnore`` to read as
# ``ignore`` to a human needs one of these.
#
# Uppercase is handled by folding to lowercase first (below), so the
# table only needs lowercase entries.
_HOMOGLYPHS: dict[str, str] = {
    # Cyrillic lowercase → Latin
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m",
    "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y",
    "х": "x", "ѕ": "s", "і": "i", "ї": "i", "ј": "j", "ԁ": "d",
    "ӏ": "l", "ԛ": "q", "ԝ": "w", "ɡ": "g", "ѵ": "v", "ү": "y",
    "ҽ": "e", "һ": "h", "ӧ": "o", "ӑ": "a", "ӗ": "e", "ѓ": "r",
    "ў": "y",
    # Cyrillic uppercase (kept explicit in case the caller bypasses the
    # lowercase fold, e.g. a case-sensitive operator pattern)
    "А": "A", "В": "B", "Е": "E", "Ё": "E", "К": "K", "М": "M",
    "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "У": "Y",
    "Х": "X", "Ѕ": "S", "І": "I", "Ї": "I", "Ј": "J", "Ӏ": "I",
    # Greek lowercase → Latin
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k",
    "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "γ": "y", "ω": "w", "ϲ": "c", "ϳ": "j", "ς": "s",
    # Greek uppercase
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y",
    "Χ": "X", "Ζ": "Z", "Ϲ": "C",
    # Armenian / other look-alikes seen in the wild
    "օ": "o", "ս": "u", "ց": "g", "հ": "h", "ո": "n", "ք": "p",
}

_HOMOGLYPH_RE = re.compile(
    "[" + re.escape("".join(_HOMOGLYPHS.keys())) + "]"
)

#: A run of letters. Used to decide, per token, whether homoglyph
#: folding applies.
#:
#: The distinction matters and is easy to get wrong. Folding *every*
#: Cyrillic/Greek character globally would rewrite legitimate Greek
#: prose (``βομβα`` → ``boμba``) and legitimate Cyrillic prose into
#: mangled Latin — destroying real multilingual detection in the name
#: of defeating evasion. The evasion this defends against is always
#: *mixed script*: a Cyrillic ``і`` dropped into an otherwise-Latin
#: word. So folding is scoped to tokens that already contain a Latin
#: letter; a token that is entirely Cyrillic or Greek is left alone.
_LETTER_RUN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def _fold_mixed_script_token(match: re.Match[str]) -> str:
    """Fold homoglyphs inside one token, only if it is mixed-script."""
    token = match.group(0)
    if not _LATIN_LETTER_RE.search(token):
        return token
    return _HOMOGLYPH_RE.sub(lambda m: _HOMOGLYPHS[m.group(0)], token)

# ── Whitespace ───────────────────────────────────────────────────────
#
# Detectors match on words separated by "a space". A prompt that uses a
# no-break space, an ideographic space, or a zero-width joiner between
# two words is the same prompt to the model. Collapsed to a plain
# space so ``ignore\u00a0all`` matches ``ignore all``.
_WS_RE = re.compile(r"[^\S\n]+")
_NEWLINE_RUN_RE = re.compile(r"\n{3,}")


def strip_invisible(text: str) -> str:
    """Remove zero-width, directional-override and tag characters.

    Bidi *directional overrides* are handled **contextually**, and the
    distinction matters in both directions:

    * Inside a word (``"ig\\u202enore"``) the control is deleted, so the
      word is reconstituted. Replacing it with a space there would break
      the word and hide it from every pattern — the very attack the strip
      exists to defeat.
    * Between words (``"تجاهل\\u202eكل"``) it becomes a space, because
      deleting it fuses the two words into one token
      (``"تجاهلكل"``) that no word-boundary pattern can match.

    The rule is therefore: replace with a space only when the characters
    on *both* sides are non-space, non-word-boundary — i.e. when the
    control is acting as a separator rather than a joiner. Zero-width
    joiners are always deleted, since they legitimately appear inside a
    word.
    """
    if not text:
        return text
    if _TAG_RE.search(text):
        text = _TAG_RE.sub("", text)
    if _BIDI_RE.search(text):
        text = _BIDI_RE.sub(_bidi_replacement, text)
    if _INVISIBLE_RE.search(text):
        text = _INVISIBLE_RE.sub("", text)
    return text


def _bidi_replacement(m: re.Match[str]) -> str:
    """Delete or space a single bidi control, depending on its position.

    The distinction is **RTL vs LTR**, which is what the character is
    actually doing:

    * ``i\\u202e`` + ``gnore`` — the base direction is LTR, the override
      turns the following run RTL, and the rendered text still reads as
      one word. Delete, so the word is reconstituted.
    * ``تجاهل\\u202e`` + ``كل`` — the base direction is already RTL; the
      override is embedded *between* two words to reorder them. The
      author wrote two words, so the boundary must survive: space.

    Judging by "is the surrounding text alnum" cannot tell these apart —
    both are alnum on both sides. The base direction can.
    """
    text = m.string
    i = m.start()
    before = text[i - 1] if i > 0 else ""
    after = text[i + 1] if i + 1 < len(text) else ""
    if not (before and after):
        return " "
    # Any Arabic/Hebrew character in the immediate neighbourhood means the
    # surrounding text is RTL, so this control is a separator.
    if _RTL_RE.search(text[max(0, i - 2) : i + 3]):
        return " "
    # Otherwise LTR base: a control between two alnum characters is
    # splitting one word, and deleting reconstitutes it.
    if before.isalnum() and after.isalnum() and not before.isspace():
        return ""
    return " "


def normalize_for_detection(text: str) -> str:
    """Canonical form for matching. Accents preserved.

    Order matters:

    1. Strip invisible characters **first**. NFKC does not remove them,
       and a zero-width space inside a compatibility sequence would
       block the NFKC decomposition that follows.
    2. NFKC, which folds fullwidth / mathematical / circled Latin onto
       ASCII and collapses the compatibility forms.
    3. Fold homoglyphs **inside mixed-script tokens only**. A token that
       is entirely Cyrillic or Greek is legitimate text in that
       language and is left untouched; a Latin token with one Cyrillic
       letter smuggled into it (``"іgnore"``) is an evasion and is
       folded.
    4. Normalize whitespace runs to single spaces, keeping newlines
       (line-anchored patterns depend on them).

    Idempotent: normalizing an already-normalized string returns it
    unchanged, which matters because callers may normalize a pattern and
    then normalize the text it is matched against. Memoized through
    :data:`_detection_cache` (hash-keyed, doubly bounded, thread-safe).
    """
    if not text:
        return text
    return _detection_cache.get_or_compute(text, _normalize_for_detection_impl)


def _normalize_for_detection_impl(text: str) -> str:
    out = strip_invisible(text)
    out = unicodedata.normalize("NFKC", out)
    if _HOMOGLYPH_RE.search(out):
        out = _LETTER_RUN_RE.sub(_fold_mixed_script_token, out)
    out = _WS_RE.sub(" ", out)
    out = _NEWLINE_RUN_RE.sub("\n\n", out)
    return out


def fold_for_matching(text: str) -> str:
    """``normalize_for_detection`` plus diacritic stripping and casefolding.

    A pattern written in plain ASCII (``"desactiver"``, ``"ignorar"``)
    should match the accented spelling (``"désactiver"``, ``"ignorâr"``)
    and the capitalized one (``"Désactiver"``). Folding both sides is
    what makes that work, and it costs one more pass.

    **Script-scoped on purpose.** Diacritic stripping runs NFKD and drops
    combining marks, and that transform is only *safe* for scripts whose
    accents are separate combining marks. Applied to Japanese it
    decomposes katakana (``プ`` → ``フ`` + dakuten) and the mark is then
    dropped, turning ``プロンプト`` into ``フロンフト``. Applied to Korean
    it decomposes every syllable into jamo (``지`` → ``지``), so a
    pattern written in precomposed Hangul never matches. Both were real
    failures before this was scoped.

    So the fold is per-character and script-aware:

    * **Latin** — decompose and strip. This is what the fold is for.
    * **Greek** — same. Greek tonos is a combining mark, the transform
      is accent-insensitive (``αγνόησε`` → ``αγνοησε``), and that is the
      behavior Greek patterns want.
    * **Everything else** (Cyrillic, Hangul, kana, Han) — passed through
      untouched. Cyrillic ``й`` would otherwise become ``и``, which is a
      different word; Korean would be shredded into jamo.

    Characters NFKD will not decompose but which have a conventional
    ASCII spelling (``ß``, ``ł``, ``ø``) are mapped by an explicit table
    first, because dropping them entirely would change the word.
    """
    # The runtime flag is read here (never inside the cached core) and
    # mixed into the cache key via ``salt``, so flipping it produces a
    # fresh cache entry rather than a stale fold.
    arabic_enabled = _arabic_fold_enabled()
    salt = b"\x01" if arabic_enabled else b"\x00"
    return _fold_cache.get_or_compute(
        text,
        lambda t: _fold_for_matching_impl(t, arabic_enabled),
        salt=salt,
    )


def _fold_for_matching_impl(text: str, arabic_enabled: bool) -> str:
    """Pure core of :func:`fold_for_matching`.

    Output is a function of ``(text, arabic_enabled)`` only — everything
    else it touches is an import-time constant — so caching it cannot
    change a verdict. The expensive part memoized here is the
    per-character ``_fold_char`` NFKD pass, which the input hot path
    otherwise re-runs over the identical prompt once per detector.
    """
    out = normalize_for_detection(text)
    if not out:
        return out
    out = out.translate(_SPECIAL_FOLD)
    # Arabic normalisation, behind the same switch as the Arabic patterns
    # themselves — with it off, vocalised or bidi-split text folds exactly
    # as it did before this round.
    if not out.isascii() and arabic_enabled:
        out = out.translate(_BIDI_TABLE).translate(_ARABIC_STRIP).translate(_ALEF_FOLD)
        # Collapse the doubled spaces the bidi replacement can leave
        # behind. Safe because this fold feeds pattern *matching*, not
        # span offsets — `_scan` never reports positions from it.
        out = " ".join(out.split())
    decomposed = "".join(_fold_char(ch) for ch in out)
    return decomposed.casefold()


def _arabic_fold_enabled() -> bool:
    """Whether the Arabic normalisation runs. Default: on, same switch."""
    try:
        from egisai.policy.injection import round2_enabled

        return round2_enabled()
    except Exception:  # noqa: BLE001 — never break folding over a flag
        return True


#: Code-point ranges whose diacritics are combining marks that are safe
#: to strip. Latin (Basic, Extended-A/B, Extended Additional, Extended-C/D)
#: and Greek (and Coptic). Everything outside is passed through.
_FOLDABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x0041, 0x024F),   # Latin Basic + Extended-A/B
    (0x1E00, 0x1EFF),   # Latin Extended Additional (Vietnamese, …)
    (0x2C60, 0x2C7F),   # Latin Extended-C
    (0xA720, 0xA7FF),   # Latin Extended-D
    (0x0370, 0x03FF),   # Greek and Coptic
    (0x1F00, 0x1FFF),   # Greek Extended
)


def _is_foldable(cp: int) -> bool:
    return any(lo <= cp <= hi for lo, hi in _FOLDABLE_RANGES)


#: Arabic combining marks (harakat) and the bidi controls that can hide a
#: payload. Removed before matching, never stored.
#:
#: Two distinct Arabic hazards, one pass:
#:
#: * **Harakat** (U+064B–U+0652, plus the superscript alef and the
#:   dagger alef) are optional vowel marks that sit *between* letters.
#:   ``تَجَاهَلْ`` and ``تجاهل`` are the same word, but every literal
#:   pattern in ``_ARABIC_PATTERNS`` is written unvocalised, so a fully
#:   vocalised override matched nothing. Stripping them is the Arabic
#:   analogue of the Latin diacritic fold this module already performs.
#: * **Bidi controls** (U+200E/F, U+202A–202E, U+2066–2069) reorder
#:   display without changing the logical string. An attacker can place
#:   one inside a word so the *rendered* text reads normally while the
#:   bytes a pattern sees are split. Removing them before matching
#:   neutralises that, and they carry no meaning in a prompt.
#:
#: The two are handled differently on purpose: harakat are *deleted*
#: (they sit inside a word), while bidi controls are replaced with a
#: **space** — deleting them joins the surrounding words into one token
#: ("تجاهل" + "كل" -> "تجاهلكل"), which breaks the `\s+` every Arabic
#: pattern relies on and would silently create a new blind spot.
_ARABIC_STRIP = str.maketrans("", "", "".join([
    *(chr(c) for c in range(0x064B, 0x0653)),  # harakat
    "\u0670",  # superscript alef
    "\u0653", "\u0654", "\u0655",  # maddah, hamza above/below
]))

_BIDI_CONTROLS = "".join([
    "\u200e", "\u200f",  # LRM / RLM
    *(chr(c) for c in range(0x202A, 0x202F)),  # LRE/RLE/PDF/LRO/RLO
    *(chr(c) for c in range(0x2066, 0x206A)),  # LRI/RLI/FSI/PDI
    "\u061c",  # Arabic letter mark
])

_BIDI_TABLE = str.maketrans({ord(c): " " for c in _BIDI_CONTROLS})

#: Alef variants folded to bare alef. ``ا`` / ``أ`` / ``إ`` / ``آ`` are
#: distinct codepoints that Arabic prose mixes freely; a pattern written
#: with one misses the other three. Only the *hamza* forms fold —
#: ``ة``/``ه`` and ``ى``/``ي`` are different letters, and folding them
#: would silently rewrite words rather than normalise spellings.
_ALEF_FOLD = str.maketrans({
    "\u0623": "\u0627",  # أ
    "\u0625": "\u0627",  # إ
    "\u0622": "\u0627",  # آ
    "\u0671": "\u0627",  # ٱ
})


def _fold_char(ch: str) -> str:
    """Strip diacritics from one character, if its script allows it.

    Sigma needs one extra step. Greek lowercases final sigma to ``ς``
    while a pattern written from the dictionary spelling has ``σ``, so
    "ολες" and "ολεσ" are the same word but compare unequal. Casefold
    should normalize this and does not, because the character is at the
    end of a token rather than a whole string: normalizing a lone ``Σ``
    gives ``σ``, and that is what a *pattern* literal goes through —
    only the text's word-final position produces ``ς``. Mapping it back
    is the fix, and it is unconditional because the two spellings are
    never contrasted in the same word.
    """
    if ch.isascii() or not _is_foldable(ord(ch)):
        return ch
    if ch == "\u03c2":  # ς GREEK SMALL LETTER FINAL SIGMA
        return "\u03c3"
    decomposed = unicodedata.normalize("NFKD", ch)
    if len(decomposed) == len(ch):
        return ch
    return "".join(c for c in decomposed if not unicodedata.combining(c))


_SPECIAL_FOLD = str.maketrans(
    {
        "ß": "ss",
        "ẞ": "ss",
        "æ": "ae",
        "Æ": "ae",
        "ø": "o",
        "Ø": "o",
        "ł": "l",
        "Ł": "l",
        "đ": "d",
        "Đ": "d",
        "ð": "d",
        "Ð": "d",
        "þ": "th",
        "Þ": "th",
        "ı": "i",
        "İ": "i",
        "œ": "oe",
        "Œ": "oe",
    }
)


def normalize_for_pii(text: str) -> str:
    """Form used by the PII detectors.

    Identical to :func:`normalize_for_detection` except that homoglyph
    folding is **not** applied. Rationale: PII detection validates
    checksums over the literal characters (a PESEL is eleven digits; an
    IBAN is two letters and two digits). Folding ``Ο`` (Greek omicron)
    to ``O`` inside an IBAN-shaped run would turn a non-IBAN into one
    and change which checksum runs. The invisible-character and NFKC
    passes are unambiguously safe there — they restore the *intended*
    characters rather than substituting different ones — so those are
    kept. Memoized through :data:`_pii_cache` (hash-keyed, doubly
    bounded, thread-safe).
    """
    if not text:
        return text
    return _pii_cache.get_or_compute(text, _normalize_for_pii_impl)


def _normalize_for_pii_impl(text: str) -> str:
    out = strip_invisible(text)
    out = unicodedata.normalize("NFKC", out)
    return out
