"""PII detection must not depend on how the user capitalised it.

Reported: ``My name is Jack`` was masked, ``My name is jack`` was not. The
named-entity model leans on capital letters, and a filter dropped any
lowercase name inside otherwise-cased text. The same gap existed for
places (``10 downing street, london``), upper-case secret keys
(``SK-…``), day-first birth dates (``1 jan 1980``), nationality fields
and UK National Insurance numbers.

Two layers of tests:

* unit tests of the truecaser and the new shape detectors — fast, no
  model needed, run everywhere;
* a case matrix through the real analyzer: every PII type in lower,
  UPPER, Title and mixed case must give the same answer, and the
  ordinary-word false positives the old rules guarded against must stay
  unmasked. Skipped on a machine without the spaCy model.
"""

from __future__ import annotations

import time

import pytest

from egisai.policy import _pii_analysis_cache, _pii_loader, _pii_recognizers, pii
from egisai.policy._pii_truecase import (
    is_known_place,
    truecase_for_ner,
    was_truecased,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ── The truecaser ────────────────────────────────────────────────────


class TestTruecase:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("My name is jack and I need help.", "My name is Jack and I need help."),
            ("my name is jack", "my name is Jack"),
            ("Please email jack smith today.", "Please email Jack Smith today."),
            ("Send it to sarah connor.", "Send it to Sarah Connor."),
            ("Mr. jack arrived", "Mr. Jack arrived"),
            ("name: grace", "name: Grace"),
            ("My name is will", "My name is Will"),
            ("hi grace, thanks", "hi Grace, thanks"),
            ("Send it to mohammed ali.", "Send it to Mohammed Ali."),
            ("I will go to london.", "I will go to London."),
            ("He lives in nice, france.", "He lives in Nice, France."),
        ],
    )
    def test_known_names_and_places_are_capitalised(
        self, text: str, expected: str
    ) -> None:
        assert truecase_for_ner(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            # Ambiguous names that are everyday words, without a cue.
            "I'll fix the car jack.",
            "Thanks, will do.",
            "The customer may cancel.",
            "email bill to finance",
            "We hope it works",
            "That is nice.",
            "the team said",
            "We met the kilin team.",
            # Code talk: a field or variable named after a common word.
            "add a column called max",
            "a variable named will",
            # Names glued to an address, a URL or a path are left alone so
            # their own detector keeps the whole span.
            "contact jack.smith@acme.com now",
            "see https://example.com/sarah/page",
            "/home/sarah/notes.txt",
            "user_jack",
            "@jack",
        ],
    )
    def test_ordinary_words_and_glued_tokens_are_untouched(self, text: str) -> None:
        assert truecase_for_ner(text) == text

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "ALL CAPS ONLY",
            "my name is jack, sarah connor lives in london — façade ünïcödé 🙂",
            "x" * 10_000,
            "jack " * 2_000,
        ],
    )
    def test_same_length_so_offsets_hold(self, text: str) -> None:
        out = truecase_for_ner(text)
        assert len(out) == len(text)
        # Only the case of letters may change.
        assert out.lower() == text.lower()

    def test_cue_does_not_cross_a_sentence(self) -> None:
        assert truecase_for_ner("My name is Ann. jack the car up.") == (
            "My name is Ann. jack the car up."
        )

    def test_was_truecased(self) -> None:
        text = "My name is jack and the car jack broke."
        first = text.index("jack")
        second = text.index("jack", first + 1)
        assert was_truecased(text, first, first + 4) is True
        assert was_truecased(text, second, second + 4) is False
        assert was_truecased(text, 0, 2) is False  # already capitalised
        assert was_truecased(text, 5, 5) is False  # empty span

    def test_known_place(self) -> None:
        assert is_known_place("LONDON")
        assert is_known_place("uk")
        assert not is_known_place("NINO")


class TestTruecaseReachesTheModel:
    """The analyzer chokepoint hands the model the truecased copy."""

    class _Recorder:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def analyze(self, *, text, language, entities=None, **_kw):  # type: ignore[no-untyped-def]
            self.seen.append(text)
            return []

    def test_ner_pass_sees_truecased_text(self) -> None:
        rec = self._Recorder()
        _pii_analysis_cache._analyze(
            rec, text="my name is jack", entities=None, need_ner=True
        )
        assert rec.seen == ["my name is Jack"]

    def test_regex_only_pass_sees_original_text(self) -> None:
        rec = self._Recorder()
        _pii_analysis_cache._analyze(
            rec, text="my name is jack", entities=["EMAIL_ADDRESS"], need_ner=False
        )
        assert rec.seen == ["my name is jack"]

    def test_kill_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EGISAI_PII_TRUECASE", "0")
        rec = self._Recorder()
        _pii_analysis_cache._analyze(
            rec, text="my name is jack", entities=None, need_ner=True
        )
        assert rec.seen == ["my name is jack"]

    def test_cache_key_depends_on_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        on = _pii_analysis_cache._key("my name is jack", None)
        monkeypatch.setenv("EGISAI_PII_TRUECASE", "0")
        off = _pii_analysis_cache._key("my name is jack", None)
        assert on != off


# ── Shape detectors, any case ───────────────────────────────────────


class TestUkNino:
    @pytest.mark.parametrize(
        "value", ["AB123456C", "ab123456c", "Ab 12 34 56 c", "JG103759A"]
    )
    def test_valid(self, value: str) -> None:
        assert _pii_recognizers.is_valid_uk_nino(value)

    @pytest.mark.parametrize(
        "value",
        [
            "GB123456A",  # never-issued prefix pair
            "QQ123456C",  # Q is never a prefix letter
            "AO123456C",  # O is never a second letter
            "AB123456E",  # suffix is A–D
            "AB12345C",   # too short
            "",
        ],
    )
    def test_invalid(self, value: str) -> None:
        assert not _pii_recognizers.is_valid_uk_nino(value)


class TestStreetLine:
    @pytest.mark.parametrize(
        ("text", "line"),
        [
            ("He lives at 10 downing street, london.", "10 downing street"),
            ("He lives at 10 Downing Street, London.", "10 Downing Street"),
            ("SHIP TO 221B BAKER STREET", "221B BAKER STREET"),
            ("unit 12-14 high st. please", "12-14 high st."),
            ("1600 Pennsylvania Avenue", "1600 Pennsylvania Avenue"),
        ],
    )
    def test_matches_any_case(self, text: str, line: str) -> None:
        m = _pii_recognizers._STREET_RE.search(text)
        assert m is not None and m.group(0) == line

    @pytest.mark.parametrize(
        "text",
        [
            "I have 3 points on the way.",
            "we walked 5 more blocks",
            "Top 10 tips square with the guide",
            "Version 2 of the road map",
            "5 of the best roads",
        ],
    )
    def test_ordinary_numbers_are_not_addresses(self, text: str) -> None:
        assert _pii_recognizers._STREET_RE.search(text) is None


class TestNationalityField:
    def _values(self, text: str) -> list[str]:
        rec = _pii_recognizers.NationalityFieldRecognizer()
        return [
            text[r.start:r.end] for r in rec.analyze(text, ["EGIS_NATIONALITY"])
        ]

    @pytest.mark.parametrize(
        ("text", "value"),
        [
            ("nationality: french", "french"),
            ("Nationality: French", "French"),
            ("NATIONALITY: FRENCH", "FRENCH"),
            ("citizenship - german", "german"),
            ("a Spanish citizen applied", "Spanish"),
            ("he is a south african national", "south african"),
        ],
    )
    def test_value_is_masked_not_the_label(self, text: str, value: str) -> None:
        assert self._values(text) == [value]

    @pytest.mark.parametrize(
        "text", ["I love french food.", "Nationality is required.", "a citizen of"]
    )
    def test_no_field_no_match(self, text: str) -> None:
        assert self._values(text) == []

    def test_respects_entity_filter(self) -> None:
        rec = _pii_recognizers.NationalityFieldRecognizer()
        assert rec.analyze("nationality: french", ["PERSON"]) == []


class TestDobFormats:
    @pytest.mark.parametrize(
        "text",
        [
            "DOB 01/02/1980",
            "date of birth: 1 jan 1980",
            "Date of Birth: 1 Jan 1980",
            "DATE OF BIRTH: 1 JAN 1980",
            "born on 12th of April 1985",
            "dob: apr. 12th, 1985",
            "Birthdate April 12, 1985",
        ],
    )
    def test_matches(self, text: str) -> None:
        assert _pii_recognizers._DOB_DATE_RE.search(text) is not None

    def test_needs_birth_context(self) -> None:
        assert _pii_recognizers._DOB_DATE_RE.search("meeting on 1 jan 2020") is None


class TestKeysAnyCase:
    @pytest.mark.parametrize(
        "text",
        [
            "api key sk-" + "abcdefghijklmnopqrstuvwx1234",
            "api key SK-ABCDEFGHIJKLMNOPQRSTUVWX1234",
            "api key Sk-AbCdEfGhIjKlMnOpQrStUvWx1234",
            "PK_LIVE_ABCDEFGHIJKLMNOPQRSTUV123456",
        ],
    )
    def test_cold_fallback_masks(self, text: str) -> None:
        out = pii._sanitize_with_fallback(text, None, "#")[0]
        assert out != text

    def test_lowercase_prose_is_not_a_key(self) -> None:
        text = "Ask the skeleton crew about it."
        assert pii._sanitize_with_fallback(text, None, "#")[0] == text


# ── End to end through the real model ───────────────────────────────


@pytest.fixture(scope="module")
def warm() -> bool:
    """Warm the analyzer, or skip if the spaCy model is not installed."""
    if _pii_loader.try_get_analyzer() is not None:
        return True
    _pii_loader.prime_analyzer_async(quiet=True)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if _pii_loader.try_get_analyzer() is not None:
            return True
        time.sleep(0.1)
    return False


def _variants(text: str) -> list[str]:
    """lower / UPPER / Title / original-mixed of a sentence."""
    return sorted({text.lower(), text.upper(), text.title(), text})


#: (sentence, the PII type that must be found in every case variant).
_CASE_MATRIX: list[tuple[str, str]] = [
    ("Please email Jack Smith about the invoice.", "person_name"),
    ("My name is Sarah and I need help.", "person_name"),
    ("Contact: john.doe@acme.com", "email"),
    ("IBAN GB82WEST12345698765432", "iban"),
    ("Passport number X1234567", "passport"),
    ("SSN 123-45-6789", "ssn"),
    ("Card 4111 1111 1111 1111", "credit_card"),
    ("He lives at 10 Downing Street.", "address"),
    ("api key sk-" + "AbCdEfGhIjKlMnOpQrStUvWx1234", "api_key"),
    ("Date of birth: 1 Jan 1980", "date_of_birth"),
    ("Nationality: French", "nationality_or_religion"),
    ("Spanish NIF X1234567L", "national_id"),
    ("UK national insurance number AB123456C", "national_id"),
]


class TestCaseMatrix:
    @pytest.mark.parametrize(
        ("text", "type_id"),
        [(v, t) for s, t in _CASE_MATRIX for v in _variants(s)],
    )
    def test_detected_in_every_case(self, warm: bool, text: str, type_id: str) -> None:
        if not warm:
            pytest.skip("NER model unavailable")
        _, recs = pii.sanitize(text)
        assert type_id in {r.type for r in recs}, (text, recs)

    @pytest.mark.parametrize(
        "text",
        [
            "My name is jack and I need help.",
            "Please email jack smith about the invoice.",
            "Send the report to sarah connor today.",
            "The patient sarah has a fever.",
        ],
    )
    def test_lowercase_name_in_cased_text(self, warm: bool, text: str) -> None:
        if not warm:
            pytest.skip("NER model unavailable")
        out, recs = pii.sanitize(text)
        assert "person_name" in {r.type for r in recs}, (text, out)

    @pytest.mark.parametrize(
        "text",
        [
            "I'll fix the car jack tomorrow.",
            "Thanks, will do.",
            "The customer may cancel.",
            "We met the kilin team.",
            "I have 3 points on the way.",
            "That is a nice idea.",
            "Ask the team about it.",
            "Product code AB123456C is out of stock.",
        ],
    )
    def test_ordinary_text_stays_unmasked(self, warm: bool, text: str) -> None:
        if not warm:
            pytest.skip("NER model unavailable")
        out, _ = pii.sanitize(text)
        assert out == text

    def test_field_label_acronym_is_not_a_place(self, warm: bool) -> None:
        if not warm:
            pytest.skip("NER model unavailable")
        out, recs = pii.sanitize("UK NINO AB123456C")
        assert "NINO" in out
        assert "address" not in {r.type for r in recs}

    def test_email_span_is_intact_with_a_name_inside(self, warm: bool) -> None:
        if not warm:
            pytest.skip("NER model unavailable")
        out, _ = pii.sanitize("write to jack.smith@acme.com today")
        assert "jack" not in out and "acme" not in out
