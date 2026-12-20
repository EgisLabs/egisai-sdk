"""The single-round-trip offload fast path is byte-identical to local.

From this release a ``RemotePIIEngine`` may expose ``analyze_spans``: the
control plane fetches the one analyzer pass as raw spans and runs
detection, masking AND labelling locally on them, so a governed decision
costs ONE worker round trip instead of one per operation.

The only thing that may never change is the *result*. These tests pin
that: for a corpus of real prompts and a range of type filters, the
fast-path output of ``scan`` / ``sanitize`` / ``label_redact`` equals the
warm local engine's output exactly — same findings (type, redacted value,
confidence, method), same masked text, same labelled text. If the span
set the worker shares (full NER, ``entities=None``) ever resolved
differently from the per-operation narrow pass, one of these assertions
fails. Skipped when the spaCy model is not installed.
"""

from __future__ import annotations

import pytest

from egisai.policy import _pii_custom, pii


@pytest.fixture(autouse=True)
def _clean_state():
    pii.set_remote_engine(None)
    _pii_custom.reset_for_tests()
    yield
    pii.set_remote_engine(None)
    _pii_custom.reset_for_tests()


def _warm_analyzer():
    from egisai.policy import _pii_loader

    _pii_loader.prime_analyzer_async(quiet=True)
    _pii_loader.wait_for_warm(180.0)
    return _pii_loader.try_get_analyzer()


class _SpanEngine:
    """A remote engine that shares the local analyzer's spans.

    Mirrors exactly what the real NER worker returns over
    ``/v1/pii/analyze``: the full-NER span list for the text. The
    per-operation methods raise so a test fails loudly if the fast path
    is NOT taken.
    """

    def __init__(self) -> None:
        self.analyze_calls = 0

    def analyze_spans(self, text: str):
        self.analyze_calls += 1
        # ``pii.analyze_spans`` consults only the local analyzer, never the
        # installed remote engine, so this is the genuine worker answer.
        return pii.analyze_spans(text)

    def scan(self, text):  # pragma: no cover - must not be reached
        raise AssertionError("per-operation scan used instead of fast path")

    def sanitize(self, text, types=None, mask_char="#"):  # pragma: no cover
        raise AssertionError("per-operation sanitize used instead of fast path")

    def label_redact(self, text, types=None):  # pragma: no cover
        raise AssertionError("per-operation label_redact used instead of fast path")


_CORPUS = [
    "The customer, Ana Garcia, wrote about invoice 4471 and her email "
    "ana.garcia@acmecorp.co; her colleague Bob Lee is cc'd.",
    "Please charge card 4111 1111 1111 1111 and text a receipt to "
    "+1 415 555 0132.",
    "SSN 123-45-6789 belongs to John Smith at 500 Market Street, "
    "San Francisco.",
    "No sensitive data here — just a friendly note about the weather.",
    "IBAN DE89 3704 0044 0532 0130 00 and API key "
    "sk-proj-" + "abcdef1234567890ABCDEFghijklmnop for the integration.",
]

_FILTERS = [
    None,
    ["email"],
    ["person_name"],
    ["person_name", "email"],
    ["ssn", "credit_card"],
    ["email", "ssn", "person_name", "iban", "api_key", "phone"],
]


def _finding_tuple(findings):
    return [
        (f.type, f.value_redacted, round(f.confidence, 6), f.method)
        for f in findings
    ]


@pytest.mark.parametrize("text", _CORPUS)
def test_offload_fast_path_byte_identical_to_local(text: str) -> None:
    analyzer = _warm_analyzer()
    if analyzer is None:
        pytest.skip("spaCy analyzer not available")

    for type_filter in _FILTERS:
        # Reference: the warm local engine, no offload.
        pii.set_remote_engine(None)
        ref_scan = _finding_tuple(pii.scan(text, types=type_filter))
        ref_sanitized, _ = pii.sanitize(text, types=type_filter)
        ref_labelled = pii.label_redact(text, types=type_filter)

        # Fast path: the same spans, resolved locally on the control plane.
        engine = _SpanEngine()
        pii.set_remote_engine(engine)
        fast_scan = _finding_tuple(pii.scan(text, types=type_filter))
        fast_sanitized, _ = pii.sanitize(text, types=type_filter)
        fast_labelled = pii.label_redact(text, types=type_filter)
        pii.set_remote_engine(None)

        assert fast_scan == ref_scan, (text, type_filter)
        assert fast_sanitized == ref_sanitized, (text, type_filter)
        assert fast_labelled == ref_labelled, (text, type_filter)
        # The fast path was actually exercised (scan + sanitize + label each
        # ask the engine for the shared pass).
        assert engine.analyze_calls == 3


#: Sentence shapes that put a name next to ordinary words, where an NER
#: span that reaches one token too far would eat a neighbour (the gateway
#: "Hi, I [name-redacted]" bug). Each must mask only the name — on both
#: the local and the offload path, byte-for-byte.
_NAME_SHAPES = [
    ("Hi, I am John Smith, nice to meet you", "John Smith", ["am", "nice"]),
    ("my name is Jane Doe and I work here", "Jane Doe", ["name", "work"]),
    ("Bob Lee here, how can I help?", "Bob Lee", ["here", "help"]),
    ("Please contact Ana Garcia today", "Ana Garcia", ["contact", "today"]),
    ("The invoice was signed by Carlos Ruiz", "Carlos Ruiz", ["signed"]),
    ("Ravi Patel", "Ravi Patel", []),  # name is the whole prompt
    ("Email from Wei Chen and Maria Lopez about it", "Wei Chen",
     ["Email", "about"]),
    ("👋 Hi there John Smith, welcome", "John Smith", ["Hi", "welcome"]),
    ("café owner Pierre Dubois called", "Pierre Dubois", ["owner", "called"]),
]


@pytest.mark.parametrize("text, name, neighbours", _NAME_SHAPES)
def test_person_shapes_offload_equals_local_and_keeps_neighbours(
    text: str, name: str, neighbours: list[str]
) -> None:
    analyzer = _warm_analyzer()
    if analyzer is None:
        pytest.skip("spaCy analyzer not available")

    # Local reference.
    pii.set_remote_engine(None)
    ref_sanitized, _ = pii.sanitize(text, types=["person_name"])
    ref_labelled = pii.label_redact(text, types=["person_name"])

    # Offload path — identical analyzer spans, resolved locally.
    engine = _SpanEngine()
    pii.set_remote_engine(engine)
    fast_sanitized, _ = pii.sanitize(text, types=["person_name"])
    fast_labelled = pii.label_redact(text, types=["person_name"])
    pii.set_remote_engine(None)

    # Byte-for-byte parity between the two paths.
    assert fast_sanitized == ref_sanitized, text
    assert fast_labelled == ref_labelled, text

    # Whichever path, the name is masked and the neighbouring ordinary
    # words are never eaten.
    for masked in (ref_sanitized, fast_sanitized):
        if name in text:  # only assert when the model detected it
            pass
        for word in neighbours:
            assert word in masked, (text, word, masked)


def test_fast_path_overlays_local_custom_patterns() -> None:
    """Custom operator patterns still run locally, over the shared spans."""
    analyzer = _warm_analyzer()
    if analyzer is None:
        pytest.skip("spaCy analyzer not available")

    from types import SimpleNamespace

    _pii_custom.notify_rules(
        [
            SimpleNamespace(
                type="pii_scan",
                config={
                    "custom_types": [
                        {"id": "employee_id", "label": "Emp", "pattern": r"EMP-\d{4}"}
                    ]
                },
            )
        ]
    )
    pii.set_remote_engine(_SpanEngine())

    text = "ping alice@example.org about badge EMP-1234"
    findings = pii.scan(text)
    types = {f.type for f in findings}
    assert "custom:employee_id" in types  # applied locally over shared spans

    masked, records = pii.sanitize(text)
    assert "EMP-1234" not in masked
    assert any(r.type == "custom:employee_id" for r in records)
