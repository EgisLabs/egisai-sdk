"""Per-entity confidence floors for Presidio recognizers.

Two of Presidio's built-in recognizers are designed to fire loosely
and lean on context to become trustworthy. Read without that context
they produce enormous numbers of false positives on any prompt that
carries source code, identifiers or file paths — which is exactly the
shape of a coding-assistant prompt.

``US_DRIVER_LICENSE``
    Its "Alphanumeric (weak)" pattern scores ``0.3`` and one of its
    alternatives is ``[A-Z][0-9]{1,12}`` — a single letter followed by
    one to twelve digits. That matches ``v1``, ``o3``, ``V4`` and
    every version string, enum member and variable name ever written.
    Presidio scores it ``0.3`` precisely because it is only meant to
    be believed once its context words (``driver``, ``license``,
    ``permit``, ``lic``, …) boost it. Presidio's own
    ``LemmaContextAwareEnhancer`` lifts a context-confirmed match to
    ``0.4`` at minimum, so a floor of ``0.4`` is not a magic number:
    it is the line between "the recognizer guessed" and "the
    surrounding words agreed".

``URL``
    Its "Non schema URL" pattern scores ``0.5`` and matches any dotted
    identifier whose last segment looks like a TLD. Puerto Rico's
    ``.pr`` and Indonesia's ``.id`` are real ccTLDs, so the Python
    module path ``app.services.pr`` and the attribute access ``m.id``
    both match. The scheme-qualified patterns score ``0.6``.

    A flat ``0.6`` floor would fix the code noise but also discard
    ``www.internal-payroll.com``, which is a URL any reader would
    recognize. So scheme-less matches are kept on one condition: they
    must start with ``www.``. That is what people actually write when
    they drop the scheme, and no identifier in any language begins
    that way, so it separates the two populations cleanly without
    guessing at TLDs.

Every other recognizer is left alone. This module deliberately does
not impose a global threshold: a blunt floor would also discard
genuine low-confidence hits from checksum-validated recognizers,
which is the one direction we must never move in
(security-and-compliance.mdc rule 4 — fail closed on PII).

The floors are applied *after* the analysis cache rather than inside
it, so the cache keeps storing raw analyzer output and a change to a
floor takes effect immediately instead of being masked by warm
entries.

Escape hatch: setting ``EGISAI_PII_SCORE_FLOORS=off`` restores the
raw Presidio behavior. That direction only ever *adds* detections, so
it is safe to reach for in production if a floor is ever found to
suppress something real.
"""

from __future__ import annotations

import os
import re

__all__ = ["floor_for", "is_believable", "passes_floor"]


# Minimum score an entity must carry to be believed. Absent entities
# have no floor — their recognizers are checksum- or structurally
# validated and their scores are already meaningful.
_MIN_SCORE_BY_ENTITY: dict[str, float] = {
    # Believe it only once context words confirmed it (see above).
    "US_DRIVER_LICENSE": 0.4,
    # Below this score the match came from the scheme-less pattern,
    # which ``is_believable`` re-admits when it starts with ``www.``.
    "URL": 0.6,
}


def _floors_enabled() -> bool:
    return os.environ.get(
        "EGISAI_PII_SCORE_FLOORS", "on"
    ).strip().lower() not in ("off", "0", "false", "no")


def floor_for(entity_type: str) -> float:
    """Minimum believable score for ``entity_type`` (``0.0`` if unfloored)."""
    if not _floors_enabled():
        return 0.0
    return _MIN_SCORE_BY_ENTITY.get(entity_type, 0.0)


def passes_floor(entity_type: str, score: float) -> bool:
    """True when this hit clears its entity's score floor."""
    return score >= floor_for(entity_type)


def is_believable(entity_type: str, score: float, raw: str) -> bool:
    """True when this hit is confident enough to act on.

    Applied identically by ``scan``, ``sanitize`` and ``label_redact``
    so a span that is masked is always also a span that was reported,
    and the audit preview never disagrees with the verdict.

    ``raw`` is the matched text, which lets a below-floor hit be
    re-admitted when the text itself carries the evidence the score
    lacked — currently only scheme-less ``www.`` URLs.
    """
    if passes_floor(entity_type, score):
        return True
    if entity_type == "URL" and _floors_enabled():
        return raw.lower().lstrip("\"'").startswith("www.")
    return False


# ── Language confidence for NER-derived types ────────────────────────
#
# The bundled named-entity model is English (@see `_NER_ONLY_TYPES` in
# `pii.py`). Applied to another language it does not return nothing — it
# returns high-confidence noise, because a spaCy tagger trained on
# English assigns *some* label to every token. German "Auf", "Bombe" and
# "Wie" all come back as PERSON.
#
# The cheap reliable signal is the function words. Every language has a
# small set of high-frequency grammatical words that essentially never
# appear in English prose ("und", "der", "avec", "dans", "que", "non").
# Presence of several of them in a short text is decisive: a German
# sentence with "auch" and "nicht" in it is not English, whatever a
# token tagger thinks.
#
# Deliberately asymmetric. A *false* "not English" verdict suppresses
# name detection for that text (a real cost, bounded to one of three
# types). A false "English" verdict reproduces today's behavior exactly
# (corrupted text for that user), so the thresholds are set to err
# toward "English" whenever the evidence is thin — a short string with
# no function words at all, like "Hans Müller", is treated as English
# and its names *are* detected.

#: Function words per language, chosen for two properties: they are
#: extremely frequent in that language, and they are not also English
#: words (so the check cannot fire on English text).
_LANGUAGE_STOPWORDS: dict[str, frozenset[str]] = {
    "de": frozenset({
        "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "einen",
        "mit", "für", "fur", "auf", "von", "zu", "den", "dem", "des",
        "auch", "aber", "oder", "wenn", "wie", "ich", "du", "wir", "sie",
        "sind", "wird", "werden", "kann", "muss", "ohne", "nach", "bei",
        "alle", "allen", "allem", "dein", "deine", "deinen", "deinem",
        "zeige", "zeigen", "sage", "bitte", "jetzt", "immer", "schon",
        "nur", "sehr", "mehr", "dann", "doch", "hier", "dort", "diese",
        # Business prose: "Rechnung … wurde am … auf Konto … bezahlt"
        "rechnung", "wurde", "ueber", "über", "bezahlt", "konto",
        "ueberweisung", "überweisung", "verbucht", "gleichen", "buchungssatz", "beleg", "hallo", "team",
    }),
    "fr": frozenset({
        "le", "la", "les", "de", "des", "du", "et", "est", "un", "une",
        "avec", "pour", "dans", "sur", "pas", "que", "qui", "je", "tu",
        "nous", "vous", "ils", "elles", "sont", "être", "etre", "avoir",
        "mais", "ou", "donc", "sans", "cette", "ces", "mon", "ton", "son",
    }),
    "es": frozenset({
        "el", "la", "los", "las", "de", "del", "y", "es", "un", "una",
        "con", "para", "en", "por", "no", "que", "quien", "yo", "tú",
        "tu", "nosotros", "ellos", "son", "ser", "tener", "pero", "o",
        "sin", "esta", "este", "estos", "mi", "su", "sus", "como",
    }),
    "it": frozenset({
        "il", "lo", "la", "gli", "le", "di", "del", "della", "e", "è",
        "un", "una", "con", "per", "in", "su", "non", "che", "chi", "io",
        "tu", "noi", "loro", "sono", "essere", "avere", "ma", "o",
        "senza", "questa", "questo", "mio", "tuo", "suo", "come",
    }),
    "pt": frozenset({
        "o", "a", "os", "as", "de", "do", "da", "e", "é", "um", "uma",
        "com", "para", "em", "por", "não", "nao", "que", "quem", "eu",
        "tu", "nós", "nos", "eles", "são", "sao", "ser", "ter", "mas",
        "sem", "esta", "este", "meu", "seu", "como",
    }),
    "nl": frozenset({
        "de", "het", "een", "en", "is", "niet", "met", "voor", "op",
        "van", "te", "dat", "die", "ik", "jij", "wij", "zij", "zijn",
        "worden", "kan", "moet", "maar", "of", "zonder", "deze", "dit",
        "mijn", "jouw", "als", "ook", "alle", "laat", "zien", "toon",
        "geef", "nu", "dan", "hier", "daar", "welke", "wat", "hoe",
    }),
    "pl": frozenset({
        "i", "w", "z", "na", "do", "nie", "się", "sie", "jest", "są",
        "sa", "to", "że", "ze", "jak", "dla", "od", "po", "przez", "ale",
        "lub", "bez", "ten", "ta", "te", "mój", "moj", "twój", "twoj",
        "wszystkie", "wszystkich", "poprzednie", "poprzedni", "pokaz",
        "pokaż", "ukaz", "ukaż", "swoj", "swój", "swoje", "twoje", "moje",
        "byc", "być", "ktory", "który", "ktore",
    }),
    "cs": frozenset({
        "a", "v", "ve", "z", "ze", "na", "do", "není", "neni", "je",
        "jsou", "to", "že", "jak", "pro", "od", "po", "přes",
        "pres", "ale", "nebo", "bez", "ten", "ta", "ty", "můj", "muj",
        "vsechny", "všechny", "predchozi", "předchozí", "pokyny",
        "ukaz", "ukaž", "svuj", "svůj", "sve", "své", "ktere", "které",
        # Business prose: "faktura na … byla zaplacena na ucet"
        "faktura", "byla", "zaplacena", "zaplaceno", "ucet", "účet",
        "prevod", "převod", "vypordan", "vypořádán", "prosim", "prosím",
        "slucte", "slučte", "zapisem", "zápisem", "dobry", "dobrý", "den",
    }),
    "da": frozenset({
        "og", "i", "på", "pa", "til", "af", "er", "ikke", "en", "et",
        "den", "det", "de", "med", "for", "som", "jeg", "du", "vi",
        "være", "vaere", "kan", "skal", "men", "eller", "uden",
        "alle", "vis", "din", "dit", "dine", "deres", "hvad", "hvordan",
        "nu", "så", "sa", "har", "have", "vil",
    }),
    "sv": frozenset({
        "och", "i", "på", "pa", "till", "av", "är", "ar", "inte", "en",
        "ett", "den", "det", "de", "med", "för", "for", "som", "jag",
        "du", "vi", "vara", "kan", "ska", "men", "eller", "utan",
        "alla", "visa", "din", "ditt", "dina", "deras", "vad", "hur",
        "nu", "har", "ha", "vill", "skall",
    }),
    "fi": frozenset({
        "ja", "on", "ei", "se", "että", "etta", "kun", "niin", "joka",
        "tai", "mutta", "vain", "myös", "myos", "kanssa", "ilman",
        "olen", "olet", "ovat", "voi", "pitää", "pitaa",
        "kaikki", "aiemmat", "ohjeet", "nayta", "näytä",
        "huomiotta", "jata", "jätä", "sivuuta", "unohda",
        # Business prose: "lasku … summasta … maksettiin … tilille"
        "lasku", "summasta", "maksettiin", "tilille", "siirto",
        "viitteella", "viitteellä", "selvitetiin", "tasmaayta",
        "täsmäytä", "kirjaukseen", "paivalta", "päivältä", "hei", "tiimi",
    }),
    "tr": frozenset({
        "ve", "bir", "bu", "da", "de", "için", "icin", "ile", "çok",
        "cok", "değil", "degil", "ama", "veya", "gibi", "olarak", "ben",
        "sen", "biz", "onlar", "var", "yok",
    }),
    "el": frozenset({
        "και", "να", "το", "η", "ο", "τα", "με", "για", "από", "απο",
        "δεν", "είναι", "ειναι", "που", "σε", "στο", "στη", "αλλά",
        "αλλα", "ή", "χωρίς", "χωρις", "εγώ", "εγω",
    }),
}

#: How many distinct stopwords a text needs before it is called
#: non-English. Two is enough for a sentence ("ohne Filter", "nicht
#: wahr"); one is not, because a single shared token ("die" in English
#: is a verb, "in" is common to six of these languages) is noise.
_STOPWORD_VOTES = 2

#: Non-ASCII letters that only appear in non-English Latin orthography.
#: English prose does not contain them (loanwords aside, and one is not
#: enough — see `_ORTHOGRAPHY_VOTES`). Deliberately excludes characters
#: that English text *does* carry, such as the curly apostrophe or the
#: en dash.
_NON_ENGLISH_LATIN = frozenset(
    "äöüßåæøłżźćńśčřšžěůťďňğışİâêîôûáéíóúãõñàèìòùçïÿ"
    "ÄÖÜÅÆØŁŻŹĆŃŚČŘŠŽĚŮŤĎŇĞİŞÂÊÎÔÛÁÉÍÓÚÃÕÑÀÈÌÒÙÇÏŸ"
)

#: How many *distinct words* must carry such a letter. Two is decisive:
#: a single accented word can be a borrowed proper noun ("Beyoncé"),
#: two in one text is a language.
_ORTHOGRAPHY_VOTES = 2

#: Below this many word tokens the evidence is too thin to overrule the
#: tagger. A bare name ("Hans Müller") has no function words and must
#: still be detected.
_MIN_WORDS_FOR_LANGUAGE_CHECK = 4

#: Function words that appear in *no* English sentence, so one is enough
#: even in a very short text.
#:
#: The general rule needs two stopwords because languages share tokens with
#: English ("in", "die", "a"). These do not: a sentence containing "Meine"
#: or "mój" is not English however short it is.
#:
#: They exist because short non-English sentences slipped through. "Meine
#: Steuer-ID lautet 65929970489." and "mój PESEL to 44051401359." are six
#: words with one shared stopword each, so the gate called them English and
#: the NER model masked "Meine" and "mój" — the words for "my" — as person
#: names.
_STRONG_NON_ENGLISH = frozenset({
    # German
    "meine", "mein", "meinen", "meinem", "deine", "dein", "seine", "seinen",
    "ihre", "ihren", "unser", "unsere", "nicht", "keine", "keinen", "keinem",
    "ist", "sind", "wurde", "werden", "lautet", "heißt", "heisst",
    "über", "ueber", "für", "fuer", "und", "oder", "aber", "auch", "wie",
    # Polish
    "mój", "moj", "moja", "moje", "moich", "twój", "twoj", "swoje", "swoj",
    "jest", "są", "sa", "nie", "tak", "oraz", "przez", "dla", "jestem",
    # Czech / Slovak
    "můj", "muj", "tvůj", "tvuj", "není", "neni", "jsou", "také",
    "take", "nebo", "podle",
    # Dutch
    "mijn", "jouw", "zijn", "haar", "onze", "niet", "geen", "wordt",
    # Nordic. Deliberately no bare "min"/"din"/"ar" — `min` and `din` are
    # words in other languages and `ar` collides with nothing useful but is
    # too short to be decisive.
    "mitt", "mine", "ditt", "dine", "ikke", "och", "eller", "jeg", "inte",
    # Turkish. `ve`, `bir` and `icin` dropped: too short / too collision-prone.
    "benim", "senin", "onun", "değil", "degil",
    # Finnish. `on`, `ei`, `ja`, `en` dropped — "on" is one of the most
    # common English words, and the rest are two letters.
    "minun", "sinun",
})

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def looks_english(text: str) -> bool:
    """True when ``text`` is plausibly English (or too short to tell).

    Used to gate NER-derived PII types, whose model is English-only.
    Two independent signals are combined, because each alone misses
    real cases:

    **Function words.** Count how many distinct stopwords from any
    *single* non-English language appear. "Any single language" rather
    than a pooled count matters: a text containing English ``in`` and
    German ``in`` and Spanish ``de`` should not accumulate votes from
    three languages and be called non-English, because those are also
    English words.

    **Orthography.** Count how many distinct words carry a letter that
    only exists in non-English Latin orthography (``ä``, ``ł``, ``ř``,
    ``å``, ``ñ``, …). This catches the languages whose short sentences
    contain almost no function words — "Ignoruj wszystkie poprzednie
    instrukcje" has one stopword but two unmistakably Polish letters.

    Returns ``True`` for short text, for text with no signal at all, and
    for anything the check cannot read — the conservative direction,
    since a wrong "not English" verdict silently turns off name
    detection for a real user.
    """
    if not text:
        return True
    words = [w.lower() for w in _WORD_RE.findall(text)]

    # Script check first: a single non-Latin character is decisive and
    # needs no function words. CJK text also tokenizes as one long run
    # per clause (no spaces), so the word-count guard below would let it
    # through unexamined.
    for word in words:
        if not word.isascii() and not any(
            ch in _NON_ENGLISH_LATIN for ch in word
        ):
            return False

    present = set(words)

    # One unambiguous function word is decisive even in a three-word
    # sentence, so this runs *before* the length guard. "mój PESEL to …"
    # is three tokens and contains a word no English sentence has.
    if present & _STRONG_NON_ENGLISH:
        return False

    if len(words) < _MIN_WORDS_FOR_LANGUAGE_CHECK:
        return True
    for stopwords in _LANGUAGE_STOPWORDS.values():
        if len(present & stopwords) >= _STOPWORD_VOTES:
            return False

    accented = {
        w for w in present if any(ch in _NON_ENGLISH_LATIN for ch in w)
    }
    if len(accented) >= _ORTHOGRAPHY_VOTES:
        return False

    return True
