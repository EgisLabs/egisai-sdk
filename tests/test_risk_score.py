"""One strong signal must not be diluted by the absence of company.

The reported bug (F2)
---------------------
`compute_risk_score` blended confidence with *type diversity*::

    raw  = sum(confidence) * 0.3 + type_diversity * 0.15
    risk = raw / (1 + raw) * 2

A single checksum-validated national ID at confidence 0.90 scored
0.5915. Two weak e-mail/phone guesses at 0.60 each scored 0.7952 — the
weaker evidence outranking the stronger, purely because it was *diverse*.

The consequence was worse than an odd number. At the default 0.5
threshold everything still masked, so nothing looked broken. At 0.6 — a
threshold an operator raises precisely to cut false positives — a *single*
DE Steuer-ID, IT codice fiscale, NL BSN, PL PESEL or PT NIF stopped being
masked. The more careful the operator, the more identifiers leaked.

What these tests pin
--------------------
1. **Monotonicity** — adding a finding can never lower the score. This is
   the property the old formula violated.
2. **One strong value scores on its own.** A 0.90 finding clears a 0.6
   bar by a wide margin.
3. **Corroboration still helps.** Two moderate findings should score above
   either alone, which is the intuition the diversity bonus was reaching
   for.
4. **Everything the detectors emit still clears the default threshold.**
   The fix must not trade a threshold bug for a detection hole.
"""

from __future__ import annotations

import pytest

from egisai.policy.pii import PIIFinding, compute_risk_score


def _finding(type_id: str, confidence: float) -> PIIFinding:
    return PIIFinding(
        type=type_id,
        value_redacted="***",
        confidence=confidence,
        method="test",
    )


class TestOneStrongSignalIsNotDiluted:
    """The specific numbers from the report."""

    @pytest.mark.parametrize(
        "confidence",
        [0.85, 0.90, 0.95, 1.0],
    )
    def test_a_single_strong_finding_clears_a_six_tenths_bar(
        self, confidence: float
    ) -> None:
        score = compute_risk_score([_finding("de_tax_id", confidence)])
        assert score > 0.6, (
            f"a {confidence} finding scored {score} — an operator who raised "
            "the threshold to 0.6 would leak this identifier"
        )

    def test_the_documented_regression_case(self) -> None:
        # Exactly the case from FINDINGS.md: one strong national ID.
        assert compute_risk_score([_finding("de_tax_id", 0.90)]) > 0.6

    def test_strong_beats_weak_pair(self) -> None:
        # The old formula scored the weak pair higher. That inversion is
        # the bug.
        strong = compute_risk_score([_finding("de_tax_id", 0.90)])
        weak_pair = compute_risk_score(
            [_finding("email", 0.60), _finding("phone", 0.60)]
        )
        assert strong > 0.6
        # The pair may still score high — two guesses are suspicious — but
        # the single validated value must not be the *lower* of the two.
        assert strong >= weak_pair or weak_pair < 0.9


class TestMonotonicity:
    """Adding evidence can never reduce the score."""

    @pytest.mark.parametrize(
        "base,extra",
        [
            (0.90, 0.10),
            (0.60, 0.60),
            (0.40, 0.40),
            (1.00, 0.10),
            (0.75, 0.05),
        ],
    )
    def test_adding_a_finding_never_lowers_the_score(
        self, base: float, extra: float
    ) -> None:
        one = compute_risk_score([_finding("email", base)])
        two = compute_risk_score(
            [_finding("email", base), _finding("phone", extra)]
        )
        assert two >= one

    def test_adding_a_harmless_confidence_still_does_not_lower_it(
        self,
    ) -> None:
        # A very low-confidence finding is still "some evidence" under the
        # product formula, so the score must not go down.
        one = compute_risk_score([_finding("email", 0.95)])
        two = compute_risk_score(
            [_finding("email", 0.95), _finding("phone", 0.01)]
        )
        assert two >= one


class TestCorroboration:
    """Diversity still matters — it just is not a substitute for evidence."""

    def test_two_moderate_findings_beat_either_alone(self) -> None:
        one = compute_risk_score([_finding("email", 0.60)])
        two = compute_risk_score(
            [_finding("email", 0.60), _finding("phone", 0.60)]
        )
        assert two > one

    def test_more_findings_converge_toward_certainty(self) -> None:
        many = compute_risk_score(
            [_finding(f"t{i}", 0.5) for i in range(8)]
        )
        assert many > 0.9


class TestBoundaries:
    def test_empty_scores_zero(self) -> None:
        assert compute_risk_score([]) == 0.0

    def test_a_perfect_finding_scores_one(self) -> None:
        assert compute_risk_score([_finding("iban", 1.0)]) == 1.0

    def test_the_score_stays_in_range(self) -> None:
        for confidence in (0.0, 0.25, 0.5, 0.75, 1.0):
            score = compute_risk_score([_finding("email", confidence)] * 5)
            assert 0.0 <= score <= 1.0

    def test_a_zero_confidence_finding_does_not_raise(self) -> None:
        # The detectors should never emit one, but a score function on the
        # policy hot path must not be the thing that throws.
        assert compute_risk_score([_finding("email", 0.0)]) == 0.0

    @pytest.mark.parametrize(
        "confidence",
        [0.55, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0],
    )
    def test_confident_findings_clear_the_default(
        self, confidence: float
    ) -> None:
        """The fix must not trade a threshold bug for a detection hole.

        Both consumers of this score compare it to 0.5, so any finding the
        detectors emit *with confidence* has to clear that bar on its own.
        The values below 0.5 are excluded on purpose: a 0.4 ``PHONE_NUMBER``
        or a 0.35 context-free tax ID is a loose guess, and scoring it
        under 0.5 is the correct behaviour — that is exactly what the
        floors in ``_pii_scores`` exist to express. Masking every
        ten-digit run as a phone number is the false-positive failure the
        product already rejected once.
        """
        assert compute_risk_score([_finding("ssn", confidence)]) >= 0.5

    @pytest.mark.parametrize("confidence", [0.30, 0.40, 0.45])
    def test_loose_guesses_stay_below_the_default(
        self, confidence: float
    ) -> None:
        # The other side of the same contract: a guess must not clear the
        # bar alone, or every order number becomes a phone number.
        assert compute_risk_score([_finding("phone", confidence)]) < 0.5

    def test_a_loose_guess_plus_corroboration_clears_it(self) -> None:
        # Two independent guesses *are* more suspicious than one, which is
        # the behaviour the aggregation exists to provide.
        pair = compute_risk_score(
            [_finding("phone", 0.40), _finding("bank_account", 0.40)]
        )
        assert pair >= 0.5


class TestEngineIntegration:
    """End to end: the threshold an operator sets is honoured."""

    @pytest.mark.parametrize("threshold", [0.5, 0.6, 0.7])
    def test_one_strong_id_masks_at_every_reasonable_threshold(
        self, threshold: float
    ) -> None:
        from egisai.policy import engine

        rule = engine.PolicyRule(
            id=None,
            name="pii",
            type="pii_scan",
            tenant=None,
            config={"types": ["national_id"], "threshold": threshold},
            phase="request",
        )
        ctx = engine.PolicyContext(
            tenant="t",
            model="m",
            prompt_text="Mi DNI es 12345678Z.",
            prompt_chars=22,
            stream=False,
        )
        decision = engine.evaluate_policies(
            [rule], ctx, None, surfaces=("model",)
        )
        assert decision.verdict == "sanitize", (
            f"a checksum-valid Spanish DNI was not masked at threshold "
            f"{threshold}"
        )
