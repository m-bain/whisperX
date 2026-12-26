"""Check transcript boundaries without loading an acoustic model."""

import pytest
import torch

from whisperx import alignment


@pytest.mark.parametrize("use_numba", [False, True] if alignment._HAS_NUMBA else [False])
@pytest.mark.parametrize("blank_id", [0, 2])
def test_alignment_can_start_after_a_long_lead_in(monkeypatch, use_numba, blank_id):
    monkeypatch.setattr(alignment, "_HAS_NUMBA", use_numba)
    a, b = [i for i in range(3) if i != blank_id]
    # A weak early match precedes a much stronger one. A long lead-in of
    # mostly blank frames should not decide which occurrence wins.
    probs = torch.full((100, 3), 0.05)
    probs[:, blank_id] = 0.90
    for t, token, confidence in [(1, a, 0.4), (2, b, 0.4), (80, a, 0.9), (82, b, 0.9)]:
        probs[t, token] = confidence
        probs[t, blank_id] = 0.95 - confidence
    emission = probs.log()
    tokens = [a, b]
    trellis = alignment.get_trellis(emission, tokens, blank_id)
    path = alignment.backtrack(trellis, emission, tokens, blank_id)

    # Keep the interior blank but omit leading and trailing frames.
    assert [(p.token_index, p.time_index) for p in path] == [(0, 80), (0, 81), (1, 82)]
    assert path[-1].score == pytest.approx(0.9)


@pytest.mark.parametrize("use_numba", [False, True] if alignment._HAS_NUMBA else [False])
def test_alignment_can_end_before_untranscribed_speech(monkeypatch, use_numba):
    monkeypatch.setattr(alignment, "_HAS_NUMBA", use_numba)
    # The last frame contains speech outside the transcript, not a blank.
    emission = torch.tensor([[0.90, 0.05, 0.05], [0.0, 1.0, 0.0]]).log()
    trellis = alignment.get_trellis(emission, [0], blank_id=2)
    path = alignment.backtrack(trellis, emission, [0], blank_id=2)
    assert [(p.token_index, p.time_index) for p in path] == [(0, 0)]
