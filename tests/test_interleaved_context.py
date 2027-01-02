"""Rolling context for batched transcription."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from whisperx.asr import FasterWhisperPipeline


@pytest.mark.parametrize(
    "prompt_length, expected",
    [
        (222, [[2, 3], [5, 6]]),
        (224, [[], []]),
        (225, [[], []]),
    ],
)
def test_interleaved_context_respects_prompt_budget(prompt_length, expected):
    model = Mock()
    model.generate_segment_batched.return_value = {"tokens": [[1, 2, 3], [4, 5, 6]]}
    tokenizer = Mock()
    tokenizer.encode.return_value = list(range(prompt_length))
    pipeline = FasterWhisperPipeline(
        model=model,
        vad=None,
        vad_params={},
        options=SimpleNamespace(initial_prompt="test"),
        tokenizer=tokenizer,
    )
    pipeline._use_interleaved_context = True
    pipeline.previous_batch_context_tokens = [[], []]
    pipeline.last_segment_tokens_per_stream = [[], []]
    pipeline.stream_segment_indices = [0, 0]

    for _ in range(2):
        pipeline._forward({"inputs": np.zeros((2, 1))})
        assert pipeline.previous_batch_context_tokens == expected

    assert pipeline.last_segment_tokens_per_stream == [[1, 2, 3], [4, 5, 6]]
    assert pipeline.stream_segment_indices == [2, 2]
