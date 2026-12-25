"""Exercise the real batch iterator without downloading model weights."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from whisperx import asr


class FakeVad(asr.Vad):
    @staticmethod
    def preprocess_audio(audio):
        return audio

    def __call__(self, audio):
        return [{"start": i, "end": i + 1} for i in range(6)]

    @staticmethod
    def merge_chunks(segments, *args, **kwargs):
        return segments


def generate(features, tokenizer, options, previous_batch_context_tokens):
    # Expose the decoder's actual language and history in each segment.
    if previous_batch_context_tokens is None:
        previous_batch_context_tokens = [[] for _ in features]
    return {
        "text": [f"{tokenizer.language_code}:{ctx}" for ctx in previous_batch_context_tokens],
        "tokens": [[int(row.item())] for row in features],
        "avg_logprob": [0.0] * len(features),
    }


@pytest.fixture
def pipeline(monkeypatch):
    token_ids = {"<|transcribe|>": 1, "<|translate|>": 2, "<|en|>": 3, "<|de|>": 4}
    model = SimpleNamespace(
        model=SimpleNamespace(is_multilingual=True),
        hf_tokenizer=SimpleNamespace(token_to_id=token_ids.get),
        generate_segment_batched=generate,
    )
    pipe = asr.load_model("tiny", "cpu", model=model, vad_model=FakeVad(0.5))

    # Represent each one-second segment by its first sample.
    def preprocess(item):
        return {"inputs": torch.tensor(item["inputs"][0])}

    monkeypatch.setattr(pipe, "preprocess", preprocess)
    return pipe


@pytest.mark.parametrize("auto_detect", [False, True])
def test_overlapping_transcriptions_keep_language_and_context(pipeline, monkeypatch, auto_detect):
    audio = np.repeat(np.arange(6, dtype=np.float32), asr.SAMPLE_RATE)
    monkeypatch.setattr(pipeline, "detect_language", lambda audio: "de")
    other = None

    # Finish a different request between batches, without relying on sleeps.
    with ThreadPoolExecutor(max_workers=1) as pool:

        def on_progress(percent):
            nonlocal other
            if other is None:
                future = pool.submit(
                    pipeline.transcribe, audio,
                    language=None if auto_detect else "de", task="transcribe",
                )
                other = future.result(timeout=10)

        first = pipeline.transcribe(
            audio, language="en", batch_size=2, interleaved_context=True,
            progress_callback=on_progress,
        )

    assert [s["text"] for s in other["segments"]] == ["de:[]"] * 6
    assert [s["text"] for s in first["segments"]] == [
        "en:[]", "en:[0]", "en:[0, 1]", "en:[0, 1, 2]", "en:[3]", "en:[3, 4]",
    ]


def test_language_override_keeps_preset_task_and_defaults(pipeline, monkeypatch):
    preset = asr.Tokenizer(pipeline.model.hf_tokenizer, True, task="translate", language="de")
    pipeline.tokenizer = preset
    pipeline.preset_language = "de"
    audio = np.zeros(6 * asr.SAMPLE_RATE)

    def check_task(features, tokenizer, options, **kwargs):
        assert tokenizer.task == preset.translate
        return generate(features, tokenizer, options, **kwargs)

    monkeypatch.setattr(pipeline.model, "generate_segment_batched", check_task)
    assert pipeline.transcribe(audio, language="en")["segments"][0]["text"] == "en:[]"
    assert pipeline.transcribe(audio)["segments"][0]["text"] == "de:[]"
    assert pipeline.tokenizer is preset


def test_failed_transcription_keeps_defaults(pipeline, monkeypatch):
    pipeline.suppress_numerals = True
    defaults = pipeline.options
    monkeypatch.setattr(asr, "find_numeral_symbol_tokens", lambda tokenizer: [42])

    def fail(features, tokenizer, options, **kwargs):
        assert 42 in options.suppress_tokens
        raise RuntimeError("decoding failed")

    monkeypatch.setattr(pipeline.model, "generate_segment_batched", fail)
    with pytest.raises(RuntimeError, match="decoding failed"):
        pipeline.transcribe(np.zeros(6 * asr.SAMPLE_RATE), language="en")

    assert pipeline.tokenizer is None
    assert pipeline.options is defaults
