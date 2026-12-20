"""The ``tokenizers`` API the ONNX engines call must exist.

tokenizers 1.0.0 removed ``Tokenizer.encode`` and the other methods
below. Both callers catch load and inference errors (the Ettin NER
engine falls back to spaCy, the MiniLM gate to the LLM judge), so an
incompatible release would degrade silently instead of failing. This
test makes it fail loudly; ``egisai/pyproject.toml`` caps the version.
"""

from __future__ import annotations

import pytest

tokenizers = pytest.importorskip("tokenizers")

#: Every ``Tokenizer`` method called in ``_onnx_ner`` / ``_onnx_embed``
#: and the backend's guard and injection classifiers.
_CALLED = (
    "from_file",
    "no_truncation",
    "no_padding",
    "token_to_id",
    "encode",
    "encode_batch",
)


@pytest.mark.parametrize("name", _CALLED)
def test_tokenizer_method_exists(name: str) -> None:
    assert hasattr(tokenizers.Tokenizer, name), (
        f"tokenizers {tokenizers.__version__} has no Tokenizer.{name}; "
        "migrate the callers before lifting the <1.0 cap"
    )


def test_encoding_fields_we_read() -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.no_truncation()
    tok.no_padding()
    encoding = tok.encode("hello there", add_special_tokens=False)
    assert list(encoding.ids) == [1, 0]
    assert [tuple(o) for o in encoding.offsets] == [(0, 5), (6, 11)]
    assert list(encoding.attention_mask) == [1, 1]
    batch = tok.encode_batch(["hello"])
    assert list(batch[0].ids) == [1]
