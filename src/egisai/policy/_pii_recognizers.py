"""Custom Presidio recognizers that fill gaps in Presidio's defaults.

Presidio ships ~60 entity recognizers out of the box, but four pieces
of Behavior from our pre-Presidio engine still belong here because no
upstream recognizer covers them:

* **``EGIS_API_KEY``** — entropy-validated API keys / bearer tokens /
  GitHub PATs / AWS access keys / JWTs. Presidio has no opinion on
  generic high-entropy secrets; we keep our prefix-bank + Shannon
  entropy detector to catch novel formats.
* **``EGIS_PASSWORD``** — plaintext passwords next to a context
  keyword (``password:``, ``passwd``, ``pwd``). Best-effort by design
  — see security-and-compliance.mdc rule 3.
* **``EGIS_DOB``** — date-of-birth narrowing on top of Presidio's
  ``DATE_TIME``. Presidio tags every date; this filter only emits
  when the date is adjacent to a DOB context keyword.
* **``EGIS_WORD_FORM_SSN`` / ``EGIS_WORD_FORM_CC``** — English
  word-form digits (``"one two three four five six seven eight nine"``)
  that decode to an SSN- or credit-card-shape sequence. Catches a
  classic obfuscation Presidio's regex-driven recognizers miss.
* **``EGIS_ES_NIF``** — Spanish DNI / NIF / NIE with mod-23 control-
  letter validation. Presidio's own ``ES_NIF`` / ``ES_NIE``
  recognizers only load under the Spanish NLP engine; our analyzer
  runs the English engine, so without this the ID sails through.

We also patch an **email-domain post-filter** onto Presidio's
``EmailRecognizer`` so RFC-2606 reserved domains (``example.com``,
``*.test``, ``*.invalid``, ``localhost``) don't false-fire on docs.

Every recognizer here is deterministic (regex + math), so per
security-and-compliance.mdc rule 2 they all sit in Phase 1 — they
short-circuit before anything LLM-based runs.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from presidio_analyzer import (
    AnalysisExplanation,
    EntityRecognizer,
    Pattern,
    PatternRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpArtifacts

from egisai.policy import _key_shapes, _pii_eu
from egisai.policy._pii_helpers import (
    is_reserved_email_domain,  # noqa: F401 — re-exported for callers
    is_valid_egypt_nid,
    is_valid_intl_phone,
    is_valid_saudi_id,
    is_valid_spanish_nif,
    is_valid_uae_eid,
    luhn_check,
    shannon_entropy,
    word_run_to_digits,
)

# ── API-key recognizer ─────────────────────────────────────────────
#
# Two-pass: first match known prefix patterns (``sk-``, ``pk-``,
# ``ghp_``, ``AKIA``, ``xox[bpsar]``, ``eyJ`` for JWT, …) then fall
# back to high-entropy hex/base64 blobs of length 32–128. Either path
# requires a Shannon-entropy floor so deterministic-shaped strings
# (UUIDs, phone numbers padded to 32 chars) don't false-fire.

_KEY_PREFIX_RE = re.compile(
    r"(?:"
    # AWS access-key IDs first: total length is fixed at 20 characters
    # (4-char prefix + 16-char body), which is shorter than the generic
    # body floor below. Listing the AWS prefixes in the generic branch
    # looked right and matched nothing — every AWS key fell through and
    # shipped unmasked. See the mirrored note in ``pii._KEY_RE``.
    r"\b(?:AKIA|ASIA|AGPA|AIDA|AIPA|ANPA|ANVA|AROA|APKA)[A-Z0-9]{16}\b"
    r"|"
    # Well-known vendor prefixes. The list is deliberately explicit
    # rather than a generic "word + separator" shape: a bare
    # ``prefix_<random>`` pattern matches file names, env-var names and
    # test IDs, and an api_key detector that fires on those is one an
    # operator turns off.
    #
    # ``hf_`` (Hugging Face), ``npm_`` (npm automation tokens) and
    # ``SG.`` (SendGrid) are here because they are the modern prefixes
    # that appear in agent traffic most often — an agent reading a config
    # file, an MCP tool returning a deployment environment, a support
    # ticket pasted into a chat. All are long, high-entropy and
    # unmistakable once the prefix is recognised.
    r"(?:"
    # ``sk``/``pk`` in any case: an upper-cased secret ("SK-…") is still
    # the secret. The other prefixes stay exact-case on purpose —
    # upper-case ``TOKEN_…`` / ``KEY_…`` are everyday env-var names.
    r"[sS][kK]|[pP][kK]|api|key|token|secret|bearer|ghp|gho|ghu|ghs|ghr|glpat|"
    r"SG\.|xox[bpsar]|eyJ|sl\.|hf|npm|pypi|do|gh|gl|shp|shpat|"
    r"sg|xoxb|xoxp|dt0|ntn|ops_|pat"
    r")"
    r"[\-_]?"
    # Ends on an alphanumeric — see the note in ``pii._KEY_RE``: a greedy
    # class that allows ``.`` swallows the sentence's full stop, so the
    # span ran one character past the key.
    r"[A-Za-z0-9\-_\.]{19,79}[A-Za-z0-9]"
    r")"
)
_KEY_BLOB_RE = re.compile(r"\b[A-Za-z0-9+/\-_]{32,128}={0,2}\b")
_KEY_CONTEXT_KEYWORDS = (
    "key",
    "secret",
    "token",
    "api_key",
    "apikey",
    "password",
    "credential",
    "bearer",
    "authorization",
)


class ApiKeyRecognizer(EntityRecognizer):
    """Detect API keys / secrets via known prefixes + Shannon entropy."""

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["EGIS_API_KEY"],
            name="EgisApiKeyRecognizer",
            supported_language="en",
        )

    def load(self) -> None:  # pragma: no cover - required no-op
        # Required by the EntityRecognizer base class. Nothing to load
        # from disk; all state is captured in the regexes above.
        return

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        if "EGIS_API_KEY" not in entities:
            return []
        results: list[RecognizerResult] = []
        seen_spans: set[tuple[int, int]] = set()

        for match in _KEY_PREFIX_RE.finditer(text):
            raw = match.group()
            entropy = shannon_entropy(raw)
            if entropy < 3.5:
                continue
            if _key_shapes.is_benign(raw, text, match.start()):
                continue
            confidence = min(1.0, 0.75 + (entropy - 3.5) * 0.1)
            confidence += _context_boost(text, match.start(), match.end())
            seen_spans.add((match.start(), match.end()))
            # Presidio's ``AnalysisExplanation.__init__`` only accepts
            # ``original_score``; it sets ``self.score = original_score``
            # internally and exposes ``set_improved_score()`` for later
            # context-based bumps. Passing ``score=`` is a TypeError on
            # current Presidio releases (and a mypy ``[call-arg]`` even
            # before runtime catches it). Don't add it back.
            explanation = AnalysisExplanation(
                recognizer="EgisApiKeyRecognizer",
                pattern_name="prefix+entropy",
                pattern=_KEY_PREFIX_RE.pattern,
                original_score=min(1.0, confidence),
                textual_explanation=(
                    "Matches a known credential prefix and clears the "
                    f"Shannon-entropy floor ({entropy:.2f} bits/char)."
                ),
            )
            results.append(
                RecognizerResult(
                    entity_type="EGIS_API_KEY",
                    start=match.start(),
                    end=match.end(),
                    score=min(1.0, confidence),
                    analysis_explanation=explanation,
                    recognition_metadata={
                        RecognizerResult.RECOGNIZER_NAME_KEY: "EgisApiKeyRecognizer",
                    },
                )
            )

        for match in _KEY_BLOB_RE.finditer(text):
            span = (match.start(), match.end())
            # Skip if the prefix path already covered (a superset of)
            # this span — prevents double-counting the same secret.
            if any(s[0] <= span[0] and s[1] >= span[1] for s in seen_spans):
                continue
            raw = match.group()
            entropy = shannon_entropy(raw)
            if entropy < 4.5 or len(raw) < 32:
                continue
            if _key_shapes.is_benign(raw, text, match.start()):
                continue
            context_bonus = _context_boost(text, match.start(), match.end())
            # Generic blobs without nearby credential context are
            # only convincing at very high entropy. Empirically, 5.0
            # bits/char roughly separates random tokens from base64
            # of structured data (UUID, repeated patterns).
            if context_bonus == 0 and entropy < 5.0:
                continue
            confidence = min(
                1.0, 0.55 + (entropy - 4.5) * 0.15 + context_bonus
            )
            results.append(
                RecognizerResult(
                    entity_type="EGIS_API_KEY",
                    start=match.start(),
                    end=match.end(),
                    score=confidence,
                    analysis_explanation=AnalysisExplanation(
                        recognizer="EgisApiKeyRecognizer",
                        pattern_name="entropy",
                        pattern=_KEY_BLOB_RE.pattern,
                        original_score=confidence,
                        textual_explanation=(
                            "High-entropy alphanumeric blob "
                            f"({entropy:.2f} bits/char)."
                        ),
                    ),
                    recognition_metadata={
                        RecognizerResult.RECOGNIZER_NAME_KEY: "EgisApiKeyRecognizer",
                    },
                )
            )
        return results


def _context_boost(text: str, start: int, end: int, window: int = 60) -> float:
    """Up to +0.15 confidence based on credential-context keywords nearby."""
    window_start = max(0, start - window)
    window_end = min(len(text), end + window)
    snippet = text[window_start:window_end].lower()
    hits = sum(1 for kw in _KEY_CONTEXT_KEYWORDS if kw in snippet)
    return min(0.15, hits * 0.05)


# ── SSN fallback recognizer ─────────────────────────────────────────
#
# Presidio's ``UsSsnRecognizer`` ships a hard-coded deny-list of
# "known fake" SSNs (``000-00-0000``, ``123-45-6789``, ``078-05-1120``,
# the IRS publication numbers, every-digit-repeated patterns, …).
# That list is a sensible default for docs / public datasets but
# **breaks two of our customer realities**:
#
# 1. Operator example code that uses ``123-45-6789`` as a literal in
#    test prompts gets a false NEGATIVE — the SDK silently lets the
#    "PII" through, and the operator concludes detection is broken.
#    Since most "is my Egis setup working?" smoke tests use the
#    canonical test SSN, this looks like an outage to the operator.
# 2. Real prompts occasionally contain the canonical test SSN
#    because end users copy-paste from documentation when filling
#    out forms; we still want to redact those before forwarding to
#    a third-party LLM.
#
# This recognizer fires on **structural** SSN shape only — no
# deny-list — at a deliberately LOWER confidence (0.55) than
# Presidio's native ``UsSsnRecognizer`` (0.85). When both fire on
# the same span ``_apply_results`` deduplicates and keeps the
# higher-score record, so we don't double-mask real SSNs.
# When Presidio drops the span via its deny-list, this one still
# catches it.
#
# Entity is published under ``EGIS_US_SSN`` and mapped to the same
# operator ``ssn`` type in ``_pii_taxonomy.py``.

_SSN_STRUCTURAL_RE = re.compile(
    # The separator is optional but **all-or-nothing**: either both groups
    # are separated (`123-45-6789`, `123 45 6789`) or neither is
    # (`123456789`).
    #
    # Why not `[\-\s]?` (fully optional, the shipped shape): it made the
    # pattern "any nine digits", so `10432 9531` matched by taking `10432`
    # as `\d{3}\d{2}` and ` 9531` as `\d{4}` — an Italian phone number
    # reported as a US SSN. A *mixed* separator is the specific defect.
    #
    # Why not requiring a separator (my first fix): 90 of the corpus's 200
    # SSN cases are bare nine digits in structured data
    # (`{"ssn": "147195239"}`), and an SSN genuinely does appear that way.
    # Dropping them cost 3.1 percentage points of PII catch.
    #
    # The backreference keeps the two separators consistent, which is what
    # a human writes and what a JSON dump produces.
    r"\b(?!000|666|9\d\d)\d{3}([-\s]?)(?!00)\d{2}\1(?!0000)\d{4}\b"
)


class StructuralSsnRecognizer(PatternRecognizer):
    """SSN-shape catcher that bypasses Presidio's test-SSN deny-list.

    The regex still enforces the SSA's own structural rules — area
    number ≠ ``000`` / ``666`` / ``9xx``, group ≠ ``00``, serial ≠
    ``0000`` — so we don't false-fire on every triple-double-quad
    digit run. Beyond that we don't filter, so test SSNs like
    ``123-45-6789`` are detected.
    """

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="structural_ssn",
                regex=_SSN_STRUCTURAL_RE.pattern,
                # Deliberately lower than Presidio's ``UsSsnRecognizer``
                # (``0.85`` on its hyphenated pattern) so the
                # higher-confidence native recognizer wins on dedup when
                # both fire on a real SSN. The floor has to clear
                # ``compute_risk_score``'s default threshold (``0.5``)
                # solo, because a single finding is now scored on its own
                # evidence (see ``compute_risk_score``: the score is at
                # least ``confidence * 0.95``), so 0.75 scores 0.7125 and
                # keeps comfortable headroom.
                score=0.75,
            )
        ]
        super().__init__(
            supported_entity="EGIS_US_SSN",
            patterns=patterns,
            supported_language="en",
            name="EgisStructuralSsnRecognizer",
        )


# ── Password recognizer ─────────────────────────────────────────────
#
# Catches the common ``password: hunter2`` / ``passwd=…`` / ``pwd=…``
# forms. Marked best-effort because there's no validator for "is this
# really a password?" — strong passwords without a labelled context
# keyword can't be deterministically distinguished from prose.

_PASSWORD_RE = re.compile(
    # The connector between the label and the value. The original regex
    # required ``:`` or ``=`` immediately after the keyword, which meant
    # the two most common English phrasings — "the password is hunter2"
    # and "password: hunter2!" — only matched the colon form. Copulas
    # ("is", "was") and the German/French/Spanish/Italian/Dutch/Polish
    # equivalents are now accepted too, because an operator whose prompt
    # is in German writes "das Passwort ist …".
    r"(?i)\b(?:password|passwd|pwd|passphrase|passwort|kennwort"
    r"|mot\s+de\s+passe|contraseña|contrasena|parola\s+d'ordine"
    r"|wachtwoord|hasło|haslo|heslo|adgangskode|lösenord|losenord"
    r"|şifre|sifre|salasana)\b"
    r"\s*(?:[:=]|\bis\b|\bwas\b|\bsind\b|\bist\b|\best\b|\bes\b"
    r"|\bè\b|\bé\b|\bär\b|\bar\b|\bjest\b|\bje\b)\s*"
    r"[\"']?"
    # The value must *look like a value*. A copula connector broadened
    # the pattern enough that ordinary prose started matching — "the
    # password was rotated yesterday" labelled `rotated` as a password.
    # Requiring two of {lower, upper, digit, symbol} in at least eight
    # characters keeps "hunter2!" and "Tr0ub4dor&3" while rejecting every
    # English word: a plain dictionary word has one character class.
    r"(?=[^\s\n\r,;]{8,})"
    r"(?=(?:[^\s\n\r,;]*[a-z]){2})"
    r"(?=(?:[^\s\n\r,;]*[A-Z0-9!@#$%^&*()_+\-=\[\]{};:'\",.<>/?\\|`~]){2})"
    r"([^\s\n\r,;\"']{8,})"
)


class PasswordRecognizer(PatternRecognizer):
    """Plaintext password adjacent to a context keyword."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="password_with_label",
                regex=_PASSWORD_RE.pattern,
                score=0.85,
            )
        ]
        super().__init__(
            supported_entity="EGIS_PASSWORD",
            patterns=patterns,
            supported_language="en",
            name="EgisPasswordRecognizer",
        )


# ── Date-of-birth filter ────────────────────────────────────────────
#
# Presidio's ``DATE_TIME`` recognizer fires on every date in a prompt
# (``"meeting on May 4th"`` is a hit). For the operator-facing
# ``date_of_birth`` type we only want dates that are clearly birth
# dates — adjacent to a context keyword. We model this as a
# ``PatternRecognizer`` over the same ASCII date shapes as Presidio,
# but the regex requires a DOB keyword in the same window.

_DOB_DATE_RE = re.compile(
    r"""(?ix)
    \b(?:
        d(?:ate)?\.?\s*o(?:f)?\.?\s*b(?:irth)?       # DOB / d.o.b / date of birth
      | birth\s*date | birthdate | born\s*(?:on)?    # birth date / born / born on
    )
    \s*[:\-]?\s*
    (
        \d{4}[-/.]\d{1,2}[-/.]\d{1,2}                # 1985-04-12
      | \d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}              # 04/12/1985
      | (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)
        [a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}  # April 12, 1985 / Apr. 12th 1985
      | \d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?
        (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)
        [a-z]*\.?,?\s+\d{4}                          # 12 April 1985 / 1st of jan 1980
    )
    \b
    """,
)


class DateOfBirthRecognizer(PatternRecognizer):
    """Date-of-birth: a date next to a birth-context keyword."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="date_of_birth_context",
                regex=_DOB_DATE_RE.pattern,
                score=0.85,
            )
        ]
        super().__init__(
            supported_entity="EGIS_DOB",
            patterns=patterns,
            supported_language="en",
            name="EgisDateOfBirthRecognizer",
        )


# ── Word-form digit detection ──────────────────────────────────────
#
# A run of 9–19 digit-words (``"one two three four five six seven
# eight nine"``) decodes to a plain digit string. If 9 digits, treat
# as SSN-shaped; if 13–19 digits and Luhn-valid, treat as CC. Catches
# a classic prompt-obfuscation attack where the user spells a number
# out to try to evade regex-based detectors.

_WORD_DIGIT_TOKEN = (
    r"(?:zero|oh|naught|nought|one|two|three|four|"
    r"five|six|seven|eight|nine)"
)
_WORD_DIGIT_RUN_RE = re.compile(
    rf"(?:\b{_WORD_DIGIT_TOKEN}\b[\s,.\-]*(?:and[\s,.\-]+)?){{9,19}}",
    re.IGNORECASE,
)
# ``word_run_to_digits`` and ``luhn_check`` come from
# :mod:`egisai.policy._pii_helpers` (imported at the top of this file).
# The recognizers below use them inside ``analyze`` to decode the
# matched word-spelt digit run and Luhn-validate any 13–19-digit run
# before tagging it as a credit card.


class WordFormDigitsRecognizer(EntityRecognizer):
    """Decode digit-words and tag SSN- or CC-shape runs."""

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["EGIS_WORD_FORM_SSN", "EGIS_WORD_FORM_CC"],
            name="EgisWordFormDigitsRecognizer",
            supported_language="en",
        )

    def load(self) -> None:  # pragma: no cover - required no-op
        return

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        wants_ssn = "EGIS_WORD_FORM_SSN" in entities
        wants_cc = "EGIS_WORD_FORM_CC" in entities
        if not (wants_ssn or wants_cc):
            return []

        results: list[RecognizerResult] = []
        for match in _WORD_DIGIT_RUN_RE.finditer(text):
            digits = word_run_to_digits(match.group(0))
            if wants_ssn and len(digits) == 9:
                results.append(
                    RecognizerResult(
                        entity_type="EGIS_WORD_FORM_SSN",
                        start=match.start(),
                        end=match.end(),
                        score=0.95,
                        analysis_explanation=AnalysisExplanation(
                            recognizer="EgisWordFormDigitsRecognizer",
                            pattern_name="word-form-ssn",
                            pattern="<word-form digit run>",
                            original_score=0.95,
                            textual_explanation=(
                                "9 digit-words decode to SSN-shape "
                                f"sequence ({digits})."
                            ),
                        ),
                        recognition_metadata={
                            RecognizerResult.RECOGNIZER_NAME_KEY:
                                "EgisWordFormDigitsRecognizer",
                        },
                    )
                )
            elif (
                wants_cc
                and 13 <= len(digits) <= 19
                and luhn_check(digits)
            ):
                results.append(
                    RecognizerResult(
                        entity_type="EGIS_WORD_FORM_CC",
                        start=match.start(),
                        end=match.end(),
                        score=0.95,
                        analysis_explanation=AnalysisExplanation(
                            recognizer="EgisWordFormDigitsRecognizer",
                            pattern_name="word-form-cc",
                            pattern="<word-form digit run>",
                            original_score=0.95,
                            textual_explanation=(
                                "13–19 digit-words decode to a "
                                "Luhn-valid card number."
                            ),
                        ),
                        recognition_metadata={
                            RecognizerResult.RECOGNIZER_NAME_KEY:
                                "EgisWordFormDigitsRecognizer",
                        },
                    )
                )
        return results


# ── Mastercard 2-series recognizer ──────────────────────────────────


class MastercardRangeRecognizer(PatternRecognizer):
    """Mastercard numbers Presidio's built-in card pattern skips.

    The shipped pattern covers Visa, the 51–55 Mastercard range, Amex,
    and Discover. Mastercard's 2-series (2221–2720) is a real card and
    was falling through to the loose "any long number" bank guess.
    Checksum failure drops the hit, so a 16-digit string that merely
    starts with 2 is not labeled a card.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entity="CREDIT_CARD",
            name="EgisMastercardRangeRecognizer",
            supported_language="en",
            patterns=[
                Pattern(
                    name="Mastercard 2-series",
                    regex=r"\b2\d{3}(?:[-\s]?\d{4}){3}\b",
                    score=0.3,
                )
            ],
            context=["credit", "card", "mastercard", "debit"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        digits = re.sub(r"\D", "", pattern_text)
        if len(digits) != 16:
            return False
        iin = int(digits[:4])
        if iin < 2221 or iin > 2720:
            return False
        return luhn_check(digits)


# ── Spanish DNI / NIF / NIE recognizer ──────────────────────────────
#
# Presidio ships ``ES_NIF`` / ``ES_NIE`` recognizers, but they only
# load under the Spanish NLP engine. Our analyzer runs the English
# engine (``en_core_web_lg``), so those recognizers are never
# registered and a Spanish national ID sails through unmasked — a
# real gap for EU customers whose end users paste a DNI into a prompt.
#
# This recognizer runs under the English engine and validates the
# mod-23 control letter, so a random ``\d{8}[A-Z]`` string is kept
# only ~1/23 of the time. Published under ``EGIS_ES_NIF`` and mapped
# to the operator ``national_id`` type in ``_pii_taxonomy.py``.

_ES_NIF_RE = re.compile(r"\b(?:[XYZ]\d{7}|\d{8})[A-Z]\b", re.IGNORECASE)


#: IBAN shape, country-agnostic.
#:
#: Presidio's built-in pattern is
#: ``([A-Z]{2}[0-9]{2}(?:[ -]?[A-Z0-9]{4}){2,6})...`` scored at 0.5, and
#: it misses two shapes that real IBANs take:
#:
#: * **Uppercase-only classes.** ``[A-Z0-9]`` with no ``re.IGNORECASE``
#:   (which Presidio does not set on that pattern) means a lowercase
#:   IBAN — which is how most APIs and copy-paste from a PDF deliver it
#:   — never matches at all.
#: * **A short final group.** NL IBANs end in a 2-digit group
#:   (``NL42ABNA82100624``), DE in 2, and the built-in pattern's
#:   ``{2,6}`` groups of four forces a minimum of 10 characters after the
#:   country code. ``NL42ABNA82100624`` is 18 characters, which fits the
#:   overall 15–34 range but not that grouping.
#:
#: So the pattern below is anchored only on the country code plus the
#: length range, and the mod-97 checksum in ``validate_result`` does the
#: real work. A random alphanumeric run of the right length passes mod-97
#: once in 97 tries, which is why the checksum is load-bearing rather
#: than decorative.
#: IBAN shapes, split into two patterns for the same reason Presidio's
#: single pattern failed on both:
#:
#: * **Compact** — no separators at all, any length 15–32 body characters.
#:   ``DE543704433350660976`` and ``NL42ABNA82100624`` are both this
#:   shape, and they differ in total length, so the pattern cannot assume
#:   a group count. This is what an API returns.
#: * **Spaced** — groups of four separated by single spaces, with an
#:   optional final short group: ``DE54 3704 4333 5066 0976`` and
#:   ``IT32 X054 3754 1889 8084 8039 3``. This is what a human types.
#:
#: A single pattern cannot serve both without either over-matching into
#: the next word (the bug on the first attempt) or rejecting the compact
#: form. Two anchored patterns can, and ``validate_result`` validates the
#: concatenation of whichever matched.
_IBAN_COMPACT_RE = re.compile(
    r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,28}(?![A-Za-z0-9])", re.IGNORECASE
)
_IBAN_SPACED_RE = re.compile(
    # Deliberately permissive; `_iban_spaced_candidates` below does the
    # narrowing.
    #
    # A tight regex cannot express this: the final group of a spaced IBAN
    # is 1–4 characters *and* may be followed by ordinary prose, and with
    # `IGNORECASE` a tail like " from" is indistinguishable from a real
    # 4-character group. A tighter quantifier still captured
    # "NL49 ABNA 9783 3219 from", which then fails mod-97 and drops the
    # IBAN entirely — a valid identifier inside an English sentence was
    # missed while the same identifier alone was found.
    #
    # So the match is taken maximally and the validator is asked about
    # progressively shorter prefixes. Mod-97 is decisive: a real IBAN
    # checks out and "…from" does not.
    r"\b[A-Z]{2}\d{2}(?:[ ][A-Z0-9]{2,4}){2,8}(?:[ ][A-Z0-9])?"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _iban_spaced_candidates(match: str) -> list[str]:
    """Progressively shorter prefixes of a spaced-IBAN match.

    Longest first, so the first one that passes mod-97 is the answer. A
    spaced IBAN is the country code plus 2–8 groups; walking the groups
    from the end covers every legal length without guessing.
    """
    parts = match.split(" ")
    out: list[str] = []
    # A spaced IBAN has at least four groups (CCkk GGGG GGGG …).
    for end in range(len(parts), 3, -1):
        out.append(" ".join(parts[:end]))
    return out
_IBAN_PATTERNS = (_IBAN_COMPACT_RE, _IBAN_SPACED_RE)


class EgisIbanRecognizer(PatternRecognizer):
    """IBAN with ISO 7064 mod-97 validation, case- and grouping-tolerant.

    Replaces Presidio's own ``IbanRecognizer`` for the same reason the EU
    recognizers below exist: the built-in one assumes uppercase and a
    four-character grouping, so a valid IBAN delivered by an API in
    lowercase, or a Dutch one with a two-digit tail, sails through
    unmasked.

    Validating mod-97 makes this the strongest detector in the whole
    PII layer — an IBAN either checks out or it does not — so it fires
    on its own with no context requirement.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entity="IBAN_CODE",
            name="EgisIbanRecognizer",
            supported_language="en",
            patterns=[
                Pattern(
                    name="iban_compact",
                    regex=_IBAN_COMPACT_RE.pattern,
                    score=0.4,
                ),
                Pattern(
                    name="iban_spaced",
                    regex=_IBAN_SPACED_RE.pattern,
                    score=0.4,
                ),
            ],
            context=["iban", "bank", "account", "transfer", "swift", "bic"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        # A spaced match may have swallowed the prose that follows the
        # IBAN ("… 3219 from the"). Ask the validator about progressively
        # shorter prefixes and accept if any is a real IBAN, so a valid
        # identifier inside a sentence is not dropped for want of one
        # trailing word.
        #
        # Gated on the round-2 switch like every other change this round.
        # This is a *correction* rather than an addition — the previous
        # behaviour silently dropped a valid IBAN inside prose — but the
        # switch's contract is "off restores the previous behaviour
        # exactly", and a bug fix is still a behaviour change.
        try:
            from egisai.policy.injection import round2_enabled

            enabled = round2_enabled()
        except Exception:  # noqa: BLE001 — a flag read must not break detection
            enabled = True
        if enabled and " " in pattern_text:
            return any(
                _looks_like_iban(c) for c in _iban_spaced_candidates(pattern_text)
            )
        return _looks_like_iban(pattern_text)

    def invalidate_result(self, pattern_text: str) -> bool:
        """Drop groups that are too short to be an IBAN.

        ``validate_result`` already requires mod-97, but a short run can
        coincidentally satisfy it (1 in 97), and masking a random
        four-character fragment as an IBAN would corrupt text. The floor
        is the ISO 13616 minimum.
        """
        return len(re.sub(r"\s", "", pattern_text)) < 15


#: A phone number that is unambiguous *by shape*: an international
#: dialling prefix, at least ten digits, tolerant separators.
#:
#: The distinction matters and is the whole point of this recognizer.
#: Presidio's ``PHONE_NUMBER`` matches any 10–11 digit run and scores it
#: 0.4, relying on context words to lift it. That produced two failures
#: at once:
#:
#: * A real number in a sentence with no context word ("Please keep
#:   +34 623 249 797 on file") stayed at 0.4, under the 0.5 default
#:   threshold, so it was never masked.
#: * A number that is *not* a phone at all — a German Steuer-ID, a Polish
#:   PESEL — also scored 0.4 as ``phone``, which then hid the correct
#:   detector's attempt behind the wrong type.
#:
#: Requiring a leading ``+`` fixes both. An international prefix means
#: the caller wrote a number they intended to be dialled internationally;
#: no national tax identifier is written that way. ``phonenumbers`` then
#: validates the result against the real E.164 plan, so the score can be
#: raised honestly rather than by assumption.
_INTL_PHONE_RE = re.compile(r"\+\d[\d\s().\-]{7,20}\d")


class EgisPhoneRecognizer(PatternRecognizer):
    """Internationally-formatted phone numbers, validated by ``phonenumbers``.

    Deliberately narrower than Presidio's recognizer: only numbers with
    a ``+`` prefix are matched here. National-format numbers still come
    through Presidio's recognizer at its own (context-dependent) score,
    so nothing is lost — this recognizer only *adds* the case Presidio
    cannot promote on its own, and stops mislabelling tax IDs as phones.

    ``phonenumbers`` ships as a dependency and holds the real numbering
    plans, so ``is_valid_number`` rejects an arbitrary digit run that
    happens to start with ``+``. That is what earns the score of 0.95: a
    number that survives it is a phone, not a guess.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entity="EGIS_PHONE",
            name="EgisPhoneRecognizer",
            supported_language="en",
            patterns=[
                Pattern(
                    name="intl_phone",
                    regex=_INTL_PHONE_RE.pattern,
                    score=0.4,
                )
            ],
            context=["phone", "mobile", "cell", "tel", "call", "sms",
                     "telefono", "telefone", "telefon", "téléphone",
                     "telefoon", "whatsapp"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        return is_valid_intl_phone(pattern_text)

    def invalidate_result(self, pattern_text: str) -> bool:
        # A run that ``phonenumbers`` cannot parse is not a phone.
        return not is_valid_intl_phone(pattern_text)


#: Passport-shaped tokens: one or two letters then six to eight digits, or
#: nine bare digits. Deliberately broad, because passport formats differ
#: per country and there is no public global checksum.
#:
#: Context is therefore the guard: this recognizer only fires when a
#: passport keyword sits nearby, which is what separates
#: ``PASSPORT: BFQ366605`` from a random order reference. Presidio's own
#: recognizers could not cover it — ``US_PASSPORT`` is ``[0-9]{9}`` or
#: ``[A-Z][0-9]{8}`` at score 0.05, and ``UK_PASSPORT`` is
#: ``[A-Z]{2}\d{7}``; the three-letters-plus-six-digits shape that most
#: European passports use matches neither, so the value went unlabelled and
#: an NER guess (``NRP``) claimed the span instead.
_PASSPORT_SHAPE_RE = re.compile(
    r"\b(?:[A-Z]{1,3}\d{6,8}|\d{9})\b", re.IGNORECASE
)


class GenericPassportRecognizer(PatternRecognizer):
    """Passport numbers matched by shape plus *required* nearby context.

    Same construction as ``EuNationalIdRecognizer``: a broad regex finds
    candidates, and a required keyword in the window decides. No checksum
    exists for passports in general, so the keyword *is* the evidence.

    ``validate_result`` alone is not enough — Presidio passes it only the
    span text, never the sentence — so ``analyze`` is overridden to apply
    the context window itself. Without that the recognizer fired on
    ``Order reference BFQ366605``, which is the exact false positive it
    exists to avoid.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entity="EGIS_PASSPORT",
            name="EgisGenericPassportRecognizer",
            supported_language="en",
            patterns=[
                Pattern(
                    name="passport_shape",
                    regex=_PASSPORT_SHAPE_RE.pattern,
                    score=0.3,
                )
            ],
            context=[
                "passport", "passport number", "passport no", "travel document",
                "passaporto", "passeport", "pasaporte", "passaporte",
                "reisepass", "paspoort", "paszport", "pas",
                "διαβατηριο", "护照", "パスポート", "여권",
            ],
        )

    def validate_result(self, pattern_text: str) -> bool:
        return _looks_like_passport(pattern_text)

    def analyze(  # type: ignore[override]
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        """Emit only spans whose window contains a passport keyword.

        ``validate_result`` cannot do this: Presidio passes it the span
        text alone, never the sentence, so a shape-only check fires on
        ``Order reference BFQ366605``. The keyword requirement has to live
        here, where the full text is available. Same pattern as
        ``EuNationalIdRecognizer.analyze``.
        """
        if "EGIS_PASSPORT" not in entities:
            return []
        out: list[RecognizerResult] = []
        for match in _PASSPORT_SHAPE_RE.finditer(text):
            raw = match.group()
            if not _looks_like_passport(raw):
                continue
            if not _window_has_context(
                text, match.start(), match.end(), tuple(self.context or ()), window=40
            ):
                continue
            out.append(
                RecognizerResult(
                    entity_type="EGIS_PASSPORT",
                    start=match.start(),
                    end=match.end(),
                    score=0.85,
                    analysis_explanation=AnalysisExplanation(
                        recognizer="EgisGenericPassportRecognizer",
                        pattern_name="passport_shape",
                        pattern=_PASSPORT_SHAPE_RE.pattern,
                        original_score=0.85,
                        textual_explanation=(
                            "Passport-shaped value with nearby passport "
                            "context."
                        ),
                    ),
                    recognition_metadata={
                        RecognizerResult.RECOGNIZER_NAME_KEY:
                            "EgisGenericPassportRecognizer",
                    },
                )
            )
        return out


def _looks_like_passport(raw: str) -> bool:
    """Reject shapes that cannot be a passport.

    A passport number is 6–9 alphanumeric characters; anything outside
    that is a different identifier. No checksum exists to do better, which
    is why the context keyword is doing most of the work.
    """
    text = raw.strip()
    if not (6 <= len(text) <= 9):
        return False
    # At least one digit: a passport number always has digits.
    return any(ch.isdigit() for ch in text)


class SpanishNifRecognizer(PatternRecognizer):
    """Spanish DNI / NIF / NIE with mod-23 control-letter validation.

    The regex is broad (8 digits + letter, or an ``X``/``Y``/``Z``
    prefix + 7 digits + letter); the checksum in ``validate_result``
    does the real work. A failed checksum drops the hit, so an IBAN
    fragment or an order number that merely has the right shape is
    not labelled a national ID.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entity="EGIS_ES_NIF",
            name="EgisSpanishNifRecognizer",
            supported_language="en",
            patterns=[
                Pattern(
                    name="es_dni_nif_nie",
                    regex=_ES_NIF_RE.pattern,
                    # Pre-validation score only; ``validate_result``
                    # promotes a checksum-valid hit to full score the
                    # same way ``MastercardRangeRecognizer`` does.
                    score=0.3,
                )
            ],
            context=["dni", "nif", "nie", "documento", "identidad"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        return is_valid_spanish_nif(pattern_text)


# ── Gulf / Arabic national identifiers ──────────────────────────────
#
# The same gap the Spanish recognizer above closes, for the Gulf. Our
# analyzer runs the English engine, so Presidio's country recognizers for
# SA/AE/EG never load. Three shapes, each with a real validator; the
# digits arrive ASCII-folded because ``_normalize_for_pii`` runs first.
#
# Without these, detection worked on the *cold* regex path and returned
# nothing once the Presidio analyzer was warm — which is exactly the
# state a benchmark run is in, so the gap only appeared in full runs and
# looked like "Arabic PII is not detected at all".


class SaudiIdRecognizer(PatternRecognizer):
    """Saudi National ID / Iqama: 10 digits, Luhn-checked, 1/2 prefix."""

    _RE = re.compile(r"\b[12]\d{9}\b")

    def __init__(self) -> None:
        super().__init__(
            supported_entity="EGIS_SA_ID",
            name="EgisSaudiIdRecognizer",
            supported_language="en",
            patterns=[
                Pattern(name="saudi_iqama", regex=self._RE.pattern, score=0.3)
            ],
            context=["هوية", "إقامة", "اقامة", "iqama", "national id"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        return is_valid_saudi_id(pattern_text)


class UaeEidRecognizer(PatternRecognizer):
    """UAE Emirates ID: ``784-YYYY-NNNNNNN-C``, structural + Luhn."""

    _RE = re.compile(r"\b784[- ]?\d{4}[- ]?\d{7}[- ]?\d\b")

    def __init__(self) -> None:
        super().__init__(
            supported_entity="EGIS_AE_EID",
            name="EgisUaeEidRecognizer",
            supported_language="en",
            patterns=[
                Pattern(name="uae_eid", regex=self._RE.pattern, score=0.3)
            ],
            context=["هوية", "إمارات", "امارات", "emirates id"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        return is_valid_uae_eid(pattern_text)


class EgyptNidRecognizer(PatternRecognizer):
    """Egyptian National ID: 14 digits with a real embedded birth date."""

    _RE = re.compile(r"\b[23]\d{13}\b")

    def __init__(self) -> None:
        super().__init__(
            supported_entity="EGIS_EG_NID",
            name="EgisEgyptNidRecognizer",
            supported_language="en",
            patterns=[
                Pattern(name="eg_nid", regex=self._RE.pattern, score=0.3)
            ],
            context=["قومي", "هوية", "national id", "egypt"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        return is_valid_egypt_nid(pattern_text)


# ── European national-identifier recognizers ────────────────────────
#
# Presidio ships country recognizers (IT_FISCAL_CODE, PL_PESEL,
# FI_PERSONAL_IDENTITY_CODE, …) but registers them under each
# country's ``supported_language`` (``it``, ``pl``, ``fi``). Our
# analyzer runs the English engine, so none of them load and the IDs
# sail through — the same gap the Spanish NIF recognizer above closes.
# These recognizers close it for 15 more countries, each validated by
# the exact national checksum in :mod:`egisai.policy._pii_eu`.
#
# One data-driven recognizer handles every entity: a flat spec table
# keeps the checksum (the hard part) in ``_pii_eu`` and leaves this
# class to do span-finding, validation, and context gating.
#
# ``require_context`` is the false-positive governor. A checksum that
# only removes ~1 in 10–11 candidates (a single mod-11 / Luhn / 11-
# test) is too weak to fire on a bare numeric run without over-masking
# ordinary numbers in a "detect everything" scan — those entities only
# emit when a country/scheme keyword sits nearby. Strong or structurally
# distinctive formats (mod-97, two-digit mod-11, a fixed country
# prefix, an embedded check letter or sign) fire on their own.


@dataclass(frozen=True)
class _EuIdSpec:
    """One European identifier: how to find it and how to trust it.

    ``require_context`` is three-valued on purpose:

    ``False``
        Strong enough to fire alone — a mod-97 or two-digit mod-11 check
        rejects ~99% of random candidates, so the checksum *is* the
        evidence.
    ``True``
        Weak checksum; only fires next to a scheme keyword.
    ``"weak"``
        Weak checksum, but the value is still emitted at a **low score**
        when no context is present, so a downstream risk threshold can
        decide instead of the detector silently dropping it. This is the
        fix for F9: a German Steuer-ID in an English-language ticket has
        no German keyword near it, and the old behaviour was to emit
        nothing at all.

        The low score is what keeps this honest. ``score`` above is the
        context-backed confidence (0.9); the context-free confidence is
        ``weak_score``, set low enough that a single bare candidate does
        not clear the default 0.5 risk bar on its own. It contributes to
        risk only when something else corroborates it — a second
        identifier, or a name nearby — which is exactly the case where
        masking is the right call.
    """

    entity: str
    regex: re.Pattern[str]
    validator: Callable[[str], bool] | None
    context: tuple[str, ...]
    require_context: bool | str
    score: float
    weak_score: float = 0.0


# Keywords are matched case-insensitively as substrings within a
# window around the candidate, so inflections and phrases
# ("social security number", "codice fiscale:") are covered.
_EU_ID_SPECS: tuple[_EuIdSpec, ...] = (
    # ── Italy ──────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_IT_CF",
        regex=re.compile(
            r"\b[A-Z]{6}[0-9A-Z]{2}[A-Z][0-9A-Z]{2}[A-Z][0-9A-Z]{3}[A-Z]\b",
            re.IGNORECASE,
        ),
        validator=_pii_eu.is_valid_italian_codice_fiscale,
        context=("codice fiscale", "fiscal code", "cf", "italian", "italy"),
        require_context=False,
        score=0.9,
    ),
    _EuIdSpec(
        entity="EGIS_IT_TEAM",
        regex=re.compile(r"\b80380800\d{12}\b"),
        validator=_pii_eu.is_valid_italian_tessera_sanitaria,
        context=("tessera sanitaria", "health card", "health insurance", "team"),
        require_context=False,
        score=0.9,
    ),
    _EuIdSpec(
        entity="EGIS_IT_PASSPORT",
        regex=re.compile(r"\b[A-Z]{2}\d{7}\b", re.IGNORECASE),
        validator=None,  # no public checksum — format + context only
        context=("passport", "passaporto", "travel document"),
        require_context=True,
        score=0.85,
    ),
    _EuIdSpec(
        entity="EGIS_IT_CIE",
        regex=re.compile(r"\b[A-Z]{2}\d{5}[A-Z]{2}\b", re.IGNORECASE),
        validator=None,  # CIE has no public checksum — format + context
        context=(
            "carta d'identità", "carta di identita", "carta identita",
            "identity card", "id card", "cie",
        ),
        require_context=True,
        score=0.85,
    ),
    # ── France ─────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_FR_NIR",
        regex=re.compile(
            r"\b[12]\s?\d{2}\s?\d{2}\s?(?:2[AB]|\d{2})\s?\d{3}\s?\d{3}\s?\d{2}\b",
            re.IGNORECASE,
        ),
        validator=_pii_eu.is_valid_french_nir,
        context=("sécurité sociale", "securite sociale", "nir", "insee", "french"),
        require_context=False,
        score=0.95,
    ),
    # ── Germany ────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_DE_TAX_ID",
        regex=re.compile(r"\b\d{2} ?\d{3} ?\d{3} ?\d{3}\b"),
        validator=_pii_eu.is_valid_german_tax_id,
        context=(
            "steuer", "steueridentifikationsnummer", "tax id",
            "tax identification", "idnr", "german",
        ),
        require_context="weak",
        score=0.9,
        # The ISO 7064 check accepts ~9% of random 11-digit runs, which
        # is far too weak to act on alone without drowning the operator
        # in false positives. Emitted at a score below the default bar
        # so it only matters when a second signal corroborates it.
        weak_score=0.35,
    ),
    # ── Netherlands ────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_NL_BSN",
        regex=re.compile(r"\b\d{8,9}\b"),
        validator=_pii_eu.is_valid_dutch_bsn,
        context=(
            "bsn", "burgerservicenummer", "sofinummer", "citizen service",
            "dutch", "netherlands",
        ),
        require_context=True,
        score=0.9,
    ),
    # ── Belgium ────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_BE_RRN",
        regex=re.compile(r"\b\d{2}[.\s]?\d{2}[.\s]?\d{2}[-\s]?\d{3}[.\s]?\d{2}\b"),
        validator=_pii_eu.is_valid_belgian_rrn,
        context=("rijksregister", "national register", "numéro national", "belgian"),
        require_context=False,
        score=0.95,
    ),
    # ── Portugal ───────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_PT_NIF",
        regex=re.compile(r"\b\d{9}\b"),
        validator=_pii_eu.is_valid_portuguese_nif,
        context=(
            "nif", "nipc", "contribuinte", "número de contribuinte",
            "portuguese", "portugal",
        ),
        require_context=True,
        score=0.9,
    ),
    # ── Poland ─────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_PL_PESEL",
        regex=re.compile(r"\b\d{11}\b"),
        validator=_pii_eu.is_valid_polish_pesel,
        context=("pesel", "polish", "poland"),
        require_context="weak",
        score=0.9,
        # PESEL's weighted checksum is stronger than DE's (~2% of random
        # runs) but the value is structurally close to a phone number, so
        # it still needs corroboration before it should be masked alone.
        weak_score=0.4,
    ),
    _EuIdSpec(
        entity="EGIS_PL_NIP",
        regex=re.compile(
            r"\b\d{3}-\d{3}-\d{2}-\d{2}\b|\b\d{3}-\d{2}-\d{2}-\d{3}\b|\b\d{10}\b"
        ),
        validator=_pii_eu.is_valid_polish_nip,
        context=("nip", "vat", "tax", "polish", "poland"),
        require_context=True,
        score=0.9,
    ),
    # ── Greece ─────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_GR_AMKA",
        regex=re.compile(r"\b\d{11}\b"),
        validator=_pii_eu.is_valid_greek_amka,
        context=("amka", "social security", "greek", "greece", "ασφ"),
        require_context=True,
        score=0.9,
    ),
    _EuIdSpec(
        entity="EGIS_GR_AFM",
        regex=re.compile(r"\b\d{9}\b"),
        validator=_pii_eu.is_valid_greek_afm,
        context=("afm", "αφμ", "tax", "vat", "greek", "greece"),
        require_context=True,
        score=0.9,
    ),
    # ── Sweden ─────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_SE_PNR",
        regex=re.compile(r"\b\d{6}[-+]?\d{4}\b|\b\d{12}\b"),
        validator=_pii_eu.is_valid_swedish_personnummer,
        context=(
            "personnummer", "samordningsnummer", "personal number",
            "swedish", "sweden",
        ),
        require_context=True,
        score=0.9,
    ),
    # ── Norway ─────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_NO_FNR",
        regex=re.compile(r"\b\d{6}\s?\d{5}\b"),
        validator=_pii_eu.is_valid_norwegian_fnr,
        context=("fødselsnummer", "fodselsnummer", "norwegian", "norway"),
        require_context=False,
        score=0.92,
    ),
    # ── Denmark ────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_DK_CPR",
        regex=re.compile(r"\b\d{6}-?\d{4}\b"),
        validator=_pii_eu.is_valid_danish_cpr,
        context=("cpr", "personnummer", "danish", "denmark"),
        require_context=True,
        score=0.85,
    ),
    # ── Finland ────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_FI_HETU",
        regex=re.compile(r"\b\d{6}[-+A-FYXWVU]\d{3}[0-9A-Y]\b", re.IGNORECASE),
        validator=_pii_eu.is_valid_finnish_hetu,
        context=("hetu", "henkilötunnus", "finnish", "finland"),
        require_context=False,
        score=0.9,
    ),
    # ── Austria ────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_AT_SVNR",
        regex=re.compile(r"\b\d{4}\s?\d{6}\b"),
        validator=_pii_eu.is_valid_austrian_svnr,
        context=(
            "svnr", "sozialversicherung", "versicherungsnummer",
            "austrian", "austria",
        ),
        require_context=True,
        score=0.9,
    ),
    # ── Switzerland ────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_CH_AHV",
        regex=re.compile(r"\b756[.\s]?\d{4}[.\s]?\d{4}[.\s]?\d{2}\b"),
        validator=_pii_eu.is_valid_swiss_ahv,
        context=("ahv", "avs", "swiss", "switzerland"),
        require_context=False,
        score=0.95,
    ),
    # ── Ireland ────────────────────────────────────────────────────
    _EuIdSpec(
        entity="EGIS_IE_PPS",
        regex=re.compile(r"\b\d{7}[A-W][A-IW]?\b", re.IGNORECASE),
        validator=_pii_eu.is_valid_irish_pps,
        context=("pps", "ppsn", "personal public service", "irish", "ireland"),
        require_context=False,
        score=0.9,
    ),
    # ── United Kingdom ─────────────────────────────────────────────
    # National Insurance number: two prefix letters, six digits, a
    # suffix A–D, in any case and with the usual "AB 12 34 56 C" spacing.
    # There is no checksum, so the format rules HMRC publishes (excluded
    # prefix letters and pairs) are the validator, and the value is only
    # trusted next to an NI keyword — "AB123456C" is also a plausible product
    # code. Without one it is not emitted at all: a masked product code
    # in a support ticket is a worse failure than a missed bare NINO.
    _EuIdSpec(
        entity="EGIS_UK_NINO",
        regex=re.compile(
            r"\b[A-Z]{2} ?\d{2} ?\d{2} ?\d{2} ?[A-D]\b", re.IGNORECASE
        ),
        validator=lambda raw: is_valid_uk_nino(raw),
        context=(
            "national insurance", "nino", "ni number", "ni:",
            "insurance number", "insurance no",
        ),
        require_context=True,
        score=0.9,
    ),
)

#: Every EU entity this recognizer can emit — handed to Presidio as
#: ``supported_entities`` so an ``analyze(entities=[…])`` filter routes
#: a country selection to exactly the matching spec.
EU_ID_ENTITIES: tuple[str, ...] = tuple(spec.entity for spec in _EU_ID_SPECS)


def _looks_like_iban(raw: str) -> bool:
    """ISO 13616 mod-97 validation over a whitespace-tolerated IBAN.

    Kept here rather than in ``_pii_eu`` (which holds the national-ID
    checksums) because an IBAN is not a national identifier — it is a
    bank-account format shared by 80+ countries — and because the
    sanitizer already has its own copy. Both call the same arithmetic;
    keeping the two entry points side by side is what lets a reviewer
    confirm they agree.

    Returns ``False`` rather than raising for anything malformed, so a
    recognizer over a wild input stream cannot throw.
    """
    clean = re.sub(r"\s", "", raw).upper()
    if not (15 <= len(clean) <= 34):
        return False
    if not clean[:2].isalpha() or not clean[2:4].isdigit():
        return False
    rearranged = clean[4:] + clean[:4]
    numeric = []
    for ch in rearranged:
        if ch.isdigit():
            numeric.append(ch)
        elif ch.isalpha():
            numeric.append(str(ord(ch) - 55))
        else:
            return False
    try:
        return int("".join(numeric)) % 97 == 1
    except ValueError:
        return False


def _window_has_context(
    text: str, start: int, end: int, keywords: tuple[str, ...], window: int = 60
) -> bool:
    """True when any keyword appears within ``window`` chars of the span."""
    lo = max(0, start - window)
    hi = min(len(text), end + window)
    haystack = text[lo:hi].lower()
    return any(kw in haystack for kw in keywords)


class EuNationalIdRecognizer(EntityRecognizer):
    """Checksum-validated European national IDs, under the English engine.

    Each matched span is validated by its national checksum (where one
    exists) before it can be emitted; a failed checksum drops the span
    entirely, exactly like the Spanish NIF recognizer. Weak-checksum
    numeric schemes additionally require a nearby country/scheme
    keyword so a bare numeric run in a "detect everything" scan does
    not get masked as, say, a Dutch BSN just because it happens to pass
    the 11-test.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entities=list(EU_ID_ENTITIES),
            name="EgisEuNationalIdRecognizer",
            supported_language="en",
        )

    def load(self) -> None:  # pragma: no cover - required no-op
        return

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        results: list[RecognizerResult] = []
        for spec in _EU_ID_SPECS:
            if spec.entity not in entities:
                continue
            for match in spec.regex.finditer(text):
                raw = match.group()
                if spec.validator is not None and not spec.validator(raw):
                    continue
                has_context = _window_has_context(
                    text, match.start(), match.end(), spec.context
                )
                if spec.require_context is True and not has_context:
                    continue
                score = spec.score
                if spec.require_context == "weak" and not has_context:
                    # No keyword nearby. Emit at the weak score rather
                    # than dropping the candidate: the risk aggregator
                    # decides, not the detector. See ``_EuIdSpec``.
                    score = spec.weak_score
                if spec.weak_score and spec.require_context == "weak" and score == 0.0:
                    continue
                results.append(
                    RecognizerResult(
                        entity_type=spec.entity,
                        start=match.start(),
                        end=match.end(),
                        score=score,
                        analysis_explanation=AnalysisExplanation(
                            recognizer="EgisEuNationalIdRecognizer",
                            pattern_name=spec.entity,
                            pattern=spec.regex.pattern,
                            original_score=score,
                            textual_explanation=(
                                "Matches the national format"
                                + (
                                    " and checksum"
                                    if spec.validator is not None
                                    else ""
                                )
                                + (
                                    " with supporting context"
                                    if has_context
                                    else (
                                        " (no nearby context — emitted at "
                                        "reduced confidence)"
                                        if spec.require_context == "weak"
                                        else ""
                                    )
                                )
                                + "."
                            ),
                        ),
                        recognition_metadata={
                            RecognizerResult.RECOGNIZER_NAME_KEY:
                                "EgisEuNationalIdRecognizer",
                        },
                    )
                )
        return results


# ── UK National Insurance number ───────────────────────────────────

#: HMRC never issues these prefix letters in the first / second position,
#: nor these prefix pairs.
_NINO_BAD_FIRST = frozenset("DFIQUV")
_NINO_BAD_SECOND = frozenset("DFIQUVO")
_NINO_BAD_PAIRS = frozenset({"BG", "GB", "KN", "NK", "NT", "TN", "ZZ"})


def is_valid_uk_nino(raw: str) -> bool:
    """HMRC format rules for a National Insurance number, any case."""
    clean = re.sub(r"\s", "", raw).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{6}[A-D]", clean):
        return False
    first, second = clean[0], clean[1]
    if first in _NINO_BAD_FIRST or second in _NINO_BAD_SECOND:
        return False
    return clean[:2] not in _NINO_BAD_PAIRS


# ── Street address line ────────────────────────────────────────────
#
# The named-entity model finds *places* ("London") but not the street
# line ("10 Downing Street"), and not at all in lowercase. A street line
# has a reliable shape in English: a house number, one to four words, and
# a street-type word. Matched case-insensitively. Function words are not
# allowed as the name words, so "3 points on the way" or "5 of the best
# roads" do not read as an address.

_STREET_TYPES = (
    r"street|st|road|rd|avenue|ave|lane|ln|boulevard|blvd|drive|"
    r"terrace|crescent|highway|hwy|parkway|pkwy|way|close|mews|place|"
    r"square|court|row|grove|gardens"
)
_STREET_STOPWORDS = (
    r"of|the|a|an|to|in|on|for|and|or|by|with|at|is|are|was|were|be|from|"
    r"onto|into|per|more|less|than|times|days|weeks|months|years|hours|"
    r"minutes|seconds|items|people|points|percent|ways|steps|tips|best|new|old"
)
_STREET_RE = re.compile(
    rf"""(?ix)
    \b\d{{1,5}}[a-z]?(?:-\d{{1,5}})?                       # 10 / 221b / 12-14
    \s+
    (?:(?!(?:{_STREET_STOPWORDS})\b)[a-z][a-z'\-]*\.?\s+){{1,4}}  # downing / baker
    (?:{_STREET_TYPES})\b\.?
    """
)


class StreetAddressRecognizer(PatternRecognizer):
    """A house number + street name + street type, in any case."""

    def __init__(self) -> None:
        super().__init__(
            supported_entity="EGIS_STREET_ADDRESS",
            patterns=[
                Pattern(
                    name="street_line",
                    regex=_STREET_RE.pattern,
                    score=0.75,
                )
            ],
            context=["address", "live", "lives", "street", "ship", "deliver", "mail", "home"],
            supported_language="en",
            name="EgisStreetAddressRecognizer",
        )


# ── Nationality stated as a field ──────────────────────────────────
#
# "Nationality: French", "citizenship - german", "a Spanish citizen". The
# model's NORP label misses a nationality written as a form value (in any
# case) because there is no sentence around it. Masks the nationality
# word only, never the label.

_DEMONYMS = (
    "afghan albanian algerian american andorran angolan argentine argentinian "
    "armenian australian austrian azerbaijani bahraini bangladeshi belarusian "
    "belgian bolivian bosnian brazilian british bulgarian burmese cambodian "
    "cameroonian canadian chilean chinese colombian congolese croatian cuban "
    "cypriot czech danish dominican dutch ecuadorian egyptian emirati english "
    "eritrean estonian ethiopian filipino finnish french georgian german "
    "ghanaian greek guatemalan haitian honduran hungarian icelandic indian "
    "indonesian iranian iraqi irish israeli italian ivorian jamaican japanese "
    "jordanian kazakh kenyan korean kuwaiti kyrgyz lao latvian lebanese libyan "
    "lithuanian luxembourgish macedonian malagasy malaysian maltese mexican "
    "moldovan mongolian montenegrin moroccan mozambican namibian nepalese "
    "nigerian nigerien norwegian omani pakistani palestinian panamanian "
    "paraguayan persian peruvian polish portuguese qatari romanian russian "
    "rwandan saudi scottish senegalese serbian singaporean slovak slovenian "
    "somali south-african spanish sri-lankan sudanese swedish swiss syrian "
    "taiwanese tajik tanzanian thai tunisian turkish turkmen ugandan ukrainian "
    "uruguayan uzbek venezuelan vietnamese welsh yemeni zambian zimbabwean"
).split()
_DEMONYM_ALT = "|".join(sorted((d.replace("-", r"[\s\-]") for d in _DEMONYMS), key=len, reverse=True))
_NATIONALITY_FIELD_RE = re.compile(
    rf"""(?ix)
    \b(?:nationality|citizenship|citizen\s+of|national\s+of)
    \s*(?:is\s+|:|-|=)?\s*
    (?P<value>{_DEMONYM_ALT})\b
    """
)
_NATIONALITY_NOUN_RE = re.compile(
    rf"""(?ix)
    \b(?P<value>{_DEMONYM_ALT})
    \s+(?:citizen|citizenship|national|passport\s+holder)\b
    """
)


class NationalityFieldRecognizer(EntityRecognizer):
    """A nationality given as a field value or "<X> citizen", any case."""

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["EGIS_NATIONALITY"],
            name="EgisNationalityFieldRecognizer",
            supported_language="en",
        )

    def load(self) -> None:  # pragma: no cover - required no-op
        return

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        if "EGIS_NATIONALITY" not in entities:
            return []
        results: list[RecognizerResult] = []
        seen: set[tuple[int, int]] = set()
        for pattern in (_NATIONALITY_FIELD_RE, _NATIONALITY_NOUN_RE):
            for match in pattern.finditer(text):
                span = (match.start("value"), match.end("value"))
                if span in seen:
                    continue
                seen.add(span)
                results.append(
                    RecognizerResult(
                        entity_type="EGIS_NATIONALITY",
                        start=span[0],
                        end=span[1],
                        score=0.85,
                        analysis_explanation=AnalysisExplanation(
                            recognizer="EgisNationalityFieldRecognizer",
                            pattern_name="nationality_field",
                            pattern=pattern.pattern,
                            original_score=0.85,
                            textual_explanation=(
                                "A nationality stated as a field value or "
                                "as '<nationality> citizen'."
                            ),
                        ),
                        recognition_metadata={
                            RecognizerResult.RECOGNIZER_NAME_KEY:
                                "EgisNationalityFieldRecognizer",
                        },
                    )
                )
        return results


# ── Registration helper ─────────────────────────────────────────────


def register_custom_recognizers(registry) -> None:  # type: ignore[no-untyped-def]
    """Add every Egis-prefixed recognizer to a Presidio ``RecognizerRegistry``.

    Called once during analyzer construction. Idempotent — adding the
    same recognizer twice raises in Presidio, so we check first.
    """
    existing_names = {getattr(r, "name", "") for r in registry.recognizers}

    custom_recognizers: tuple[EntityRecognizer, ...] = (
        ApiKeyRecognizer(),
        StructuralSsnRecognizer(),
        PasswordRecognizer(),
        DateOfBirthRecognizer(),
        WordFormDigitsRecognizer(),
        MastercardRangeRecognizer(),
        SpanishNifRecognizer(),
        GenericPassportRecognizer(),
        EgisIbanRecognizer(),
        EgisPhoneRecognizer(),
        EuNationalIdRecognizer(),
        StreetAddressRecognizer(),
        NationalityFieldRecognizer(),
    )
    # Arabic identifiers are added only when this round's detection tier
    # is enabled. Registering them unconditionally made the kill switch a
    # half-revert: the regex path was gated, the Presidio path was not, so
    # `EGISAI_DETECTION_ROUND2=0` still masked a Saudi ID once the analyzer
    # was warm.
    #
    # Scope, stated plainly: this registry is built once per analyzer
    # instance, so the switch takes effect here at the next construction
    # (process start, or the first warm-up). The regex tier responds
    # per-call. A kill switch with a documented boundary is honest; one
    # that claims to be instant in both tiers and is not, is not.
    if gulf_recognizers_enabled():
        custom_recognizers = custom_recognizers + (
            SaudiIdRecognizer(),
            UaeEidRecognizer(),
            EgyptNidRecognizer(),
        )
    for rec in custom_recognizers:
        # ``rec.name`` is set by Presidio's ``EntityRecognizer.__init__``
        # but its base class doesn't annotate the attribute, so mypy
        # reports ``has-type`` on direct attribute access. ``getattr``
        # is the cheapest workaround that preserves the lookup
        # semantics (and stays correct if Presidio ever drops the
        # attribute on a future version).
        if getattr(rec, "name", "") in existing_names:
            continue
        registry.add_recognizer(rec)

    _install_widened_license_recognizer(registry)


# ── Driver's-license context widening ───────────────────────────────
#
# Presidio's ``UsLicenseRecognizer`` scores its alphanumeric pattern
# at 0.3 and relies on nearby context words to lift that to something
# believable. ``egisai.policy._pii_scores`` enforces exactly that
# rule, which makes the context list load-bearing: a license number
# whose label Presidio doesn't recognize now scores too low to act
# on.
#
# The shipped list is ``driver, license, permit, lic, identification,
# dls, cdls, lic#, driving``. It misses forms that are everywhere in
# real prompts: the abbreviation ``DL``, the British spelling
# ``licence``, and — because the fast NLP engine compares raw
# lowercased tokens rather than lemmas — the common inflections
# (``licenses``, ``permits``). Adding them restores detection for
# ``DL C4455667`` without touching the floor; the alternative would
# have been to trust *every* unlabelled 0.3 match, which is what
# produced the ``v1`` / ``o3`` noise in the first place.

_EXTRA_LICENSE_CONTEXT = (
    "dl",
    "dl#",
    "licence",
    "licences",
    "licenses",
    "permits",
    "drivers",
    "driver's",
)


def gulf_recognizers_enabled() -> bool:
    """Whether the Gulf/Arabic Presidio recognizers are registered.

    Read at analyzer-construction time. Kept as a named function so a
    test can assert the gate without building an analyzer, and so the
    one place the switch is consulted is obvious.
    """
    try:
        from egisai.policy.injection import round2_enabled

        return round2_enabled()
    except Exception:  # noqa: BLE001 — a flag read must not break detection
        return True


def _install_widened_license_recognizer(registry) -> None:  # type: ignore[no-untyped-def]
    """Swap in a ``UsLicenseRecognizer`` that knows more context words.

    Replaces rather than supplements: two recognizers for the same
    entity would both fire on a labelled license and the duplicate
    span would be merged away anyway, so the extra work buys nothing.

    Best-effort. If Presidio's class or registry API moves, the
    shipped recognizer stays in place — detection is then narrower
    than intended for abbreviations, never wrong.
    """
    try:
        from presidio_analyzer.predefined_recognizers import UsLicenseRecognizer

        default = UsLicenseRecognizer()
        widened = UsLicenseRecognizer(
            context=[*(default.context or []), *_EXTRA_LICENSE_CONTEXT]
        )
        # ``getattr`` for the same mypy ``has-type`` reason as in
        # ``register_custom_recognizers`` above.
        registry.remove_recognizer(getattr(default, "name", "UsLicenseRecognizer"))
        registry.add_recognizer(widened)
    except Exception:  # noqa: BLE001 — optional precision improvement
        return
