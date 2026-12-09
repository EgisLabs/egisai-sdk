"""A PERSON span masks only the name, never a neighbouring word.

Regression for the gateway bug where "Hi, I am John Smith, …" came back
as "Hi, I [name-redacted], …" — the ordinary word "am" was eaten because
the NER span reached past the name. The deterministic masking
(:func:`_apply_results`) now tightens any PERSON span to the name itself
before masking, so whatever an NER engine (spaCy, the ONNX transformer,
or a future/model-version-drifted worker) hands back, only the entity is
masked.

These tests do NOT need the spaCy model: they feed synthetic analyzer
results straight into the masking pipeline, so they pin the boundary
behaviour deterministically on every machine.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from egisai.policy.pii import (
    _apply_results,
    _normalize_for_pii,
    _tighten_person_span,
)


def _result(entity: str, start: int, end: int, score: float = 0.85):
    """A minimal stand-in for a Presidio ``RecognizerResult``."""
    return SimpleNamespace(
        entity_type=entity,
        start=start,
        end=end,
        score=score,
        analysis_explanation=None,
    )


# ── _tighten_person_span: only ever shrinks, drops glued-on edge words ──


@pytest.mark.parametrize(
    "text, start, end, expected",
    [
        # The reported bug: "am" glued to the front of the name.
        ("Hi, I am John Smith", 6, 19, "John Smith"),
        # Copula / "my name is" lead-ins.
        ("my name is John Smith", 8, 21, "John Smith"),
        ("the John Smith", 0, 14, "John Smith"),
        # Already tight — unchanged.
        ("John Smith", 0, 10, "John Smith"),
        ("John Smith here", 0, 10, "John Smith"),
        # Name particles are NOT function words — never trimmed.
        ("van der Berg is here", 0, 12, "van der Berg"),
        ("Ludwig van Beethoven", 0, 20, "Ludwig van Beethoven"),
        # Surrounding whitespace is stripped.
        ("Contact John Smith  now", 8, 20, "John Smith"),
        ("  John Smith", 0, 12, "John Smith"),
        # Trailing function word glued on.
        ("John Smith is", 0, 13, "John Smith"),
    ],
)
def test_tighten_person_span(text, start, end, expected) -> None:
    ns, ne = _tighten_person_span(text, start, end)
    assert text[ns:ne] == expected


def test_tighten_never_grows_the_span() -> None:
    text = "please contact John Smith today"
    ns, ne = _tighten_person_span(text, 15, 25)  # "John Smith"
    assert ns >= 15 and ne <= 25


# ── _apply_results: an over-captured span masks only the name ───────────


@pytest.mark.parametrize(
    "text, person_span, expect_masked_absent, expect_present",
    [
        ("Hi, I am John Smith, call me", (6, 19), "John Smith", "am"),
        ("Well, this is Jane Doe speaking", (8, 22), "Jane Doe", "is"),
        ("the Bob Lee account", (0, 11), "Bob Lee", "account"),
    ],
)
def test_over_captured_person_span_masks_only_the_name(
    text, person_span, expect_masked_absent, expect_present
) -> None:
    norm = _normalize_for_pii(text)
    results = [_result("PERSON", *person_span)]
    masked, _recs = _apply_results(
        norm,
        results,
        type_filter=["person_name"],
        mask_char="#",
        label_mode=False,
    )
    assert expect_masked_absent not in masked  # the name is gone
    assert expect_present in masked  # the neighbouring word survives
    assert "[name-redacted]" in masked


def test_tight_person_span_is_byte_identical_whether_or_not_overcaptured() -> None:
    """A tight span and the same span widened by a function word produce
    the same masked text — proving the tighten step reconciles them."""
    text = "Hi, I am John Smith here"
    norm = _normalize_for_pii(text)
    tight = _apply_results(
        norm, [_result("PERSON", 9, 19)],
        type_filter=["person_name"], mask_char="#", label_mode=False,
    )[0]
    widened = _apply_results(
        norm, [_result("PERSON", 6, 19)],  # includes "am "
        type_filter=["person_name"], mask_char="#", label_mode=False,
    )[0]
    assert tight == widened == "Hi, I am [name-redacted] here"
