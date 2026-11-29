"""Tests for align dictionaries whose vocab ids exceed the CTC head width (#1207)."""

from unittest import mock

import numpy as np
import torch

import whisperx.alignment as A

# Mirrors jonatasgrosman/wav2vec2-large-xlsr-53-finnish: "z" has id 34 but the
# CTC head only has 34 outputs, so the highest vocab id has no emission column.
FAKE_VOCAB = {"<pad>": 0, "|": 1, "a": 2, "z": 3}
HEAD_WIDTH = 3
NUM_FRAMES = 50


def _load_mismatched_model():
    fake_processor = mock.MagicMock()
    fake_processor.tokenizer.get_vocab.return_value = FAKE_VOCAB
    fake_model = mock.MagicMock()
    loaded_model = fake_model.to.return_value
    loaded_model.lm_head.out_features = HEAD_WIDTH
    loaded_model.return_value.logits = torch.randn(1, NUM_FRAMES, HEAD_WIDTH)

    with mock.patch.object(A, "Wav2Vec2Processor") as proc_cls, mock.patch.object(
        A, "Wav2Vec2ForCTC"
    ) as model_cls:
        proc_cls.from_pretrained.return_value = fake_processor
        model_cls.from_pretrained.return_value = fake_model
        return A.load_align_model(
            language_code="fi", device="cpu", model_name="fake/mismatched-head"
        )


def test_dictionary_drops_ids_beyond_head_width():
    _, metadata = _load_mismatched_model()

    assert metadata["dictionary"] == {"<pad>": 0, "|": 1, "a": 2}


def test_align_char_beyond_head_width_without_punctuation():
    """Without punctuation no wildcard column is added, so a dictionary id equal
    to the head width used to index emission out of bounds."""
    model, metadata = _load_mismatched_model()
    audio = np.zeros(A.SAMPLE_RATE, dtype=np.float32)
    transcript = [{"start": 0.0, "end": 1.0, "text": "aza za"}]

    with mock.patch.object(A, "_HAS_NUMBA", False):
        result = A.align(transcript, model, metadata, audio, "cpu")

    words = result["segments"][0]["words"]
    assert [w["word"] for w in words] == ["aza", "za"]
    assert all("start" in w and "end" in w for w in words), words
