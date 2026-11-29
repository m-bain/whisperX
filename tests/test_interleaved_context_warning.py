"""transcribe() should only warn about rolling context when interleaved_context is on."""

import warnings
from unittest import mock

import numpy as np

from whisperx.asr import FasterWhisperPipeline
from whisperx.audio import SAMPLE_RATE
from whisperx.vads import Vad

CHUNK_SECONDS = 2
NUM_CHUNKS = 3


class StubVad(Vad):
    def __init__(self):
        pass

    def __call__(self, inputs):
        return [{"start": i * CHUNK_SECONDS, "end": (i + 1) * CHUNK_SECONDS} for i in range(NUM_CHUNKS)]

    @staticmethod
    def merge_chunks(segments, chunk_size, onset, offset):
        return segments


def make_pipeline():
    pipeline = object.__new__(FasterWhisperPipeline)
    pipeline.vad_model = StubVad()
    pipeline._vad_params = {"vad_onset": 0.5, "vad_offset": 0.363}
    pipeline._batch_size = None
    pipeline.tokenizer = mock.MagicMock(language_code="en", task="transcribe")
    pipeline.preset_language = "en"
    pipeline.suppress_numerals = False
    pipeline.previous_batch_context_tokens = []

    def fake_call(inputs, batch_size, num_workers):
        return [{"text": "hello", "avg_logprob": -0.1} for _ in inputs]

    pipeline.__call__ = fake_call
    return pipeline


def rolling_context_warnings(interleaved_context):
    pipeline = make_pipeline()
    audio = np.zeros(NUM_CHUNKS * CHUNK_SECONDS * SAMPLE_RATE, dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = pipeline.transcribe(audio, batch_size=8, interleaved_context=interleaved_context)
    assert len(result["segments"]) == NUM_CHUNKS
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return [m for m in messages if "VAD chunks" in m]


def test_no_rolling_context_warning_when_interleaved_context_disabled():
    assert rolling_context_warnings(interleaved_context=False) == []


def test_rolling_context_warning_when_interleaved_context_enabled():
    found = rolling_context_warnings(interleaved_context=True)
    assert len(found) == 1, found
    assert "batch_size (8) is >= total VAD chunks (3)" in found[0]
