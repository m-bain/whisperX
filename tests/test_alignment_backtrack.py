"""Check the end of the forced alignment without a model or audio files."""

import pytest
import torch

from whisperx import alignment


@pytest.mark.parametrize("use_numba", [False, True] if alignment._HAS_NUMBA else [False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_backtrack_scores_trailing_blanks(monkeypatch, use_numba, dtype):
    monkeypatch.setattr(alignment, "_HAS_NUMBA", use_numba)
    # Columns: a, b, blank. Stopping at frame 1 scores 0.8 * 0.4, but then
    # frame 4 must be blank (0.005) instead of the much stronger b (0.99).
    emission = torch.tensor([
        [0.80, 0.10, 0.10],
        [0.10, 0.40, 0.50],
        [0.20, 0.20, 0.60],
        [0.20, 0.20, 0.60],
        [0.005, 0.99, 0.005],
        [0.05, 0.05, 0.90],
    ], dtype=dtype).log()
    tokens = [0, 1]
    trellis = alignment.get_trellis(emission, tokens, blank_id=2)
    path = alignment.backtrack(trellis, emission, tokens, blank_id=2)

    # Interior blanks stay in the path. The trailing blank must not extend b.
    assert [(p.token_index, p.time_index) for p in path] == [
        (0, 0), (0, 1), (0, 2), (0, 3), (1, 4)
    ]
    assert path[-1].score == pytest.approx(0.99)


@pytest.mark.parametrize("use_numba", [False, True] if alignment._HAS_NUMBA else [False])
def test_backtrack_requires_a_complete_path(monkeypatch, use_numba):
    monkeypatch.setattr(alignment, "_HAS_NUMBA", use_numba)
    # The last frame allows neither the requested label nor a blank.
    emission = torch.tensor([[0.90, 0.05, 0.05], [0.0, 1.0, 0.0]]).log()
    trellis = alignment.get_trellis(emission, [0], blank_id=2)
    assert alignment.backtrack(trellis, emission, [0], blank_id=2) is None
