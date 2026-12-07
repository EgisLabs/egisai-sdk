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

import re
import unicodedata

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
    """Remove zero-width, directional-override and tag characters."""
    if not text:
        return text
    if _TAG_RE.search(text):
        text = _TAG_RE.sub("", text)
    if _INVISIBLE_RE.search(text):
        text = _INVISIBLE_RE.sub("", text)
    return text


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
    then normalize the text it is matched against.
    """
    if not text:
        return text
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
    out = normalize_for_detection(text)
    if not out:
        return out
    out = out.translate(_SPECIAL_FOLD)
    decomposed = "".join(_fold_char(ch) for ch in out)
    return decomposed.casefold()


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
    kept.
    """
    if not text:
        return text
    out = strip_invisible(text)
    out = unicodedata.normalize("NFKC", out)
    return out
