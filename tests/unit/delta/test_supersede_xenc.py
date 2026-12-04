from __future__ import annotations

import logging

import pytest

np = pytest.importorskip("numpy")

from cognikernel.delta import supersede_xenc


class _Encoding:
    def __init__(self, first: str, second: str) -> None:
        self.ids = list(range(1, len(first) + len(second) + 1))
        self.type_ids = [0] * (len(first) + 1) + [1] * (len(second) - 1)


class _Tokenizer:
    def encode_batch(self, pairs: list[tuple[str, str]]) -> list[_Encoding]:
        return [_Encoding(*pair) for pair in pairs]


class _Session:
    def __init__(self) -> None:
        self.batch_shapes: list[tuple[int, int]] = []

    def run(self, _outputs, inputs):
        ids = inputs["input_ids"]
        self.batch_shapes.append(ids.shape)
        positive = ids.sum(axis=1).astype("float32")
        return [np.column_stack([np.zeros_like(positive), positive])]


def test_prob_supersedes_batches_only_unpadded_equal_length_pairs(monkeypatch) -> None:
    session = _Session()
    monkeypatch.setattr(supersede_xenc, "_loaded", True)
    monkeypatch.setattr(supersede_xenc, "_sess", session)
    monkeypatch.setattr(supersede_xenc, "_tok", _Tokenizer())
    monkeypatch.setattr(supersede_xenc, "_load", lambda: True)

    pairs = [("a", "bb"), ("ab", "c"), ("a", "b"), ("", "ignored")]
    scores = supersede_xenc.prob_supersedes_batch(pairs)

    assert session.batch_shapes == [(2, 3), (1, 2)]
    assert all(score is not None for score in scores[:3])
    assert scores[3] is None
    assert supersede_xenc.prob_supersedes(*pairs[0]) == scores[0]


@pytest.mark.parametrize("pairs,shape", [
    ([("0", "1"), ("0", "0"), ("00", "1")], (2, 2)),  # row order
    ([("0", "0"), ("0", "2"), ("00", "1")], (2, 2)),  # token IDs
    ([("0", "0"), ("0", "1"), ("0", "01")], (1, 3)),  # token type IDs
    ([("00", ""), ("0", "1"), ("00", "1")], (1, 2)),   # batch size
])
def test_reuses_only_identical_ordered_batches(monkeypatch, pairs, shape) -> None:
    class DigitTokenizer:
        def encode_batch(self, pairs):
            encodings = []
            for first, second in pairs:
                encoding = _Encoding(first, second)
                encoding.ids = [int(digit) for digit in first + second]
                encodings.append(encoding)
            return encodings

    session = _Session()
    monkeypatch.setattr(supersede_xenc, "_load", lambda: True)
    monkeypatch.setattr(supersede_xenc, "_sess", session)
    monkeypatch.setattr(supersede_xenc, "_tok", DigitTokenizer())
    cached = {}
    supersede_xenc.prob_supersedes_batch([("0", "0"), ("0", "1"), ("00", "1")], batch_scores=cached)
    session.batch_shapes.clear()

    reused = supersede_xenc.prob_supersedes_batch(pairs, batch_scores=cached)
    assert session.batch_shapes == [shape]
    assert reused == supersede_xenc.prob_supersedes_batch(pairs)


def test_failed_cross_encoder_batch_logs_and_preserves_other_batches(
    monkeypatch, caplog
) -> None:
    class PartiallyFailingSession(_Session):
        failing = True

        def run(self, outputs, inputs):
            if self.failing and inputs["input_ids"].shape[1] == 3:
                raise RuntimeError("simulated ONNX failure")
            return super().run(outputs, inputs)

    session = PartiallyFailingSession()
    monkeypatch.setattr(supersede_xenc, "_loaded", True)
    monkeypatch.setattr(supersede_xenc, "_sess", session)
    monkeypatch.setattr(supersede_xenc, "_tok", _Tokenizer())
    monkeypatch.setattr(supersede_xenc, "_load", lambda: True)
    monkeypatch.setattr(supersede_xenc, "_inference_error", None)

    pairs = [("a", "bb"), ("ab", "c"), ("a", "b")]
    cached = {}
    with caplog.at_level(logging.WARNING, logger="cognikernel.delta.supersede_xenc"):
        scores = supersede_xenc.prob_supersedes_batch(pairs, batch_scores=cached)

    assert scores[:2] == [None, None]
    assert scores[2] is not None
    assert supersede_xenc.last_inference_error() == (
        "batch_size=2: simulated ONNX failure"
    )
    assert any(
        "batch_size=2: simulated ONNX failure" in record.getMessage()
        and record.exc_info is not None
        for record in caplog.records
    )
    assert len(cached) == 1
    session.failing = False
    session.batch_shapes.clear()
    assert all(score is not None for score in supersede_xenc.prob_supersedes_batch(pairs, batch_scores=cached))
    assert session.batch_shapes == [(2, 3)]
