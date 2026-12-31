"""Tests for torchaudio-optional alignment model loading."""

from unittest import mock

import pytest
import torch
from transformers import Wav2Vec2FeatureExtractor

import whisperx.alignment as A


def test_default_torch_models_have_hf_fallback():
    """Every default torchaudio.pipelines align model should have an HF
    equivalent, so platforms without torchaudio wheels (e.g. Ascend /
    Linux aarch64) can still run forced alignment via Hugging Face."""
    assert set(A.DEFAULT_ALIGN_MODELS_TORCH.values()) == set(
        A.TORCHAUDIO_PIPELINE_TO_HF.keys()
    )


def test_hf_fallback_names_are_valid_checkpoints():
    """HF fallback names should be official facebook wav2vec2 checkpoints."""
    for name in A.TORCHAUDIO_PIPELINE_TO_HF.values():
        assert name.startswith("facebook/"), name


def test_load_align_model_falls_back_to_hf_when_torchaudio_missing():
    """With torchaudio absent, a torchaudio.pipelines default model name must
    be transparently remapped to its HF checkpoint and loaded via
    Wav2Vec2 (the HuggingFace path), not crash."""
    fake_vocab = {"<pad>": 0, "a": 1, "b": 2}
    fake_processor = mock.MagicMock()
    fake_processor.tokenizer.get_vocab.return_value = fake_vocab
    fake_model = mock.MagicMock()

    with mock.patch.object(A, "torchaudio", None), mock.patch.object(
        A, "Wav2Vec2Processor"
    ) as proc_cls, mock.patch.object(A, "Wav2Vec2ForCTC") as model_cls:
        proc_cls.from_pretrained.return_value = fake_processor
        model_cls.from_pretrained.return_value = fake_model

        model, metadata = A.load_align_model(
            language_code="en", device="cpu"
        )

    assert model is fake_model.to.return_value  # returned after .to(device)
    assert metadata["type"] == "huggingface"
    assert metadata["dictionary"] == {c.lower(): i for c, i in fake_vocab.items()}
    # the torchaudio bundle name was remapped to the HF checkpoint
    remapped_name = proc_cls.from_pretrained.call_args.args[0]
    assert remapped_name == A.TORCHAUDIO_PIPELINE_TO_HF["WAV2VEC2_ASR_BASE_960H"]
    assert model_cls.from_pretrained.call_args.args[0] == remapped_name


@pytest.mark.parametrize("override", [None, "custom/swahili"])
def test_swahili_alignment_normalizes_only_the_default_checkpoint(override):
    extractor = Wav2Vec2FeatureExtractor()
    with mock.patch.object(A, "Wav2Vec2Processor") as proc, mock.patch.object(
        A, "Wav2Vec2ForCTC"
    ) as ctc:
        processor = proc.from_pretrained.return_value
        processor.feature_extractor = extractor
        processor.tokenizer.get_vocab.return_value = {"<pad>": 0, "a": 1}
        model, metadata = A.load_align_model("sw", "cpu", model_name=override)
        checkpoint = override or "eddiegulay/wav2vec2-large-xlsr-mvc-swahili"
        assert proc.from_pretrained.call_args.args[0] == checkpoint
        assert ctc.from_pretrained.call_args.args[0] == checkpoint

    model.return_value.logits = torch.tensor([[[5., 0.], [0., 5.], [5., 0.]]])
    audio = torch.linspace(-0.002, 0.004, 16000)
    original = audio.clone()
    A.align([{"start": 0.5, "end": 1.0, "text": "a"}], model, metadata, audio, "cpu")
    expected = original[8000:].unsqueeze(0)
    if override is None:
        expected = extractor(expected[0].numpy(), sampling_rate=16000, return_tensors="pt").input_values
    torch.testing.assert_close(model.call_args.args[0], expected)
    torch.testing.assert_close(audio, original)
