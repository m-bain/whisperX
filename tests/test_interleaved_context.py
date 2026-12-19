from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from whisperx.asr import FasterWhisperPipeline, Pyannote, SAMPLE_RATE


def test_interleaved_rerun_keeps_logprob_with_replacement_text():
    pipeline = FasterWhisperPipeline(
        model=Mock(),
        vad=Mock(),
        vad_params={"vad_onset": 0.5, "vad_offset": 0.3},
        options=Mock(),
        tokenizer=SimpleNamespace(language_code="en", task="transcribe"),
        language="en",
    )
    chunks = [{"start": index, "end": index + 1} for index in range(6)]
    first_pass = [
        {"text": f"chunk {index}", "avg_logprob": -1.0}
        for index in (0, 3, 1, 4, 2, 5)
    ]
    rerun = [
        {"text": "start", "avg_logprob": -0.2},
        {"text": ["with context"], "avg_logprob": [-0.3]},
    ]
    audio = np.zeros(6 * SAMPLE_RATE, dtype=np.float32)
    with (
        patch.object(Pyannote, "merge_chunks", return_value=chunks),
        patch.object(FasterWhisperPipeline, "__call__", side_effect=[first_pass, rerun]),
    ):
        result = pipeline.transcribe(audio, batch_size=2, interleaved_context=True)

    assert [(segment["text"], segment["avg_logprob"]) for segment in result["segments"]] == [
        ("start", -0.2),
        ("chunk 1", -1.0),
        ("chunk 2", -1.0),
        ("with context", -0.3),
        ("chunk 4", -1.0),
        ("chunk 5", -1.0),
    ]
