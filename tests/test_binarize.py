"""Tests for WhisperX Pyannote VAD Binarize min-cut and hysteresis logic."""

import numpy as np
from pyannote.core import SlidingWindow, SlidingWindowFeature

from whisperx.vads.pyannote import Binarize


def _make_scores(values: list[float], step: float = 1.0, duration: float = 1.0) -> SlidingWindowFeature:
    sw = SlidingWindow(duration=duration, step=step, start=0.0)
    data = np.array(values, dtype=np.float32).reshape(-1, 1)
    return SlidingWindowFeature(data, sw)


def test_initial_silence_does_not_leak_into_min_cut_segment():
    """An inactive first frame must not pull a later active segment's min-cut back into silence."""
    # Frame middles: 0.5 (inactive), 1.5 (active), 2.5 (active)
    scores = _make_scores([0.1, 0.9, 0.8])
    annotation = Binarize(onset=0.5, offset=0.3, max_duration=0.5)(scores)

    segments = [seg for seg, _ in annotation.itertracks()]
    assert len(segments) >= 1
    assert min(seg.start for seg in segments) >= 1.5
    assert all(seg.start <= seg.end for seg in segments)


def test_prior_deactivation_frame_does_not_leak_into_next_segment():
    """The deactivation frame of segment 1 must not pollute segment 2's min-cut buffer."""
    # Frame middles: 0.5 (active), 1.5..4.5 (inactive), 5.5..7.5 (active)
    scores = _make_scores([0.9, 0.1, 0.1, 0.1, 0.1, 0.9, 0.8, 0.8])
    annotation = Binarize(onset=0.5, offset=0.3, max_duration=0.5)(scores)

    segments = [seg for seg, _ in annotation.itertracks()]
    # Silence interval (1.5, 5.5) must not contain any active segments
    for seg in segments:
        assert seg.end <= 1.5 or seg.start >= 5.5, f"Unexpected segment overlapping silence: {seg}"


def test_min_cut_splits_at_lowest_score_in_second_half():
    """When a long active segment exceeds max_duration, split at the minimum score in its second half."""
    # Frame middles: 0.5 (inactive), 1.5 (0.9), 2.5 (0.8), 3.5 (0.45 <- min in 2nd half), 4.5 (0.9), 5.5 (0.9)
    scores = _make_scores([0.05, 0.9, 0.8, 0.45, 0.9, 0.9])
    annotation = Binarize(onset=0.5, offset=0.3, max_duration=2.5)(scores)

    segments = [(seg.start, seg.end) for seg, _ in annotation.itertracks()]
    assert segments == [(1.5, 3.5), (3.5, 5.5)]


def test_min_cut_and_deactivation_on_same_frame():
    """When a segment exceeds max_duration on the exact frame it drops below offset, split and deactivate."""
    # Frame middles: 0.5 (0.9), 1.5 (0.8), 2.5 (0.45), 3.5 (0.1 < offset, duration=3.0 > 2.5), 4.5 (0.1)
    scores = _make_scores([0.9, 0.8, 0.45, 0.1, 0.1])
    annotation = Binarize(onset=0.5, offset=0.3, max_duration=2.5)(scores)

    segments = [(seg.start, seg.end) for seg, _ in annotation.itertracks()]
    assert segments == [(0.5, 2.5), (2.5, 3.5)]


def test_zero_offset_is_preserved():
    """Explicit offset=0.0 must not be overwritten with onset."""
    binarize = Binarize(onset=0.5, offset=0.0)
    assert binarize.offset == 0.0

    # Score 0.1 is below onset (0.5) but above offset (0.0), so active state stays active.
    scores = _make_scores([0.9, 0.1, 0.1])
    annotation = binarize(scores)
    segments = [(seg.start, seg.end) for seg, _ in annotation.itertracks()]
    assert segments == [(0.5, 2.5)]


def test_empty_scores_returns_empty_annotation():
    """Zero-frame score arrays should return an empty Annotation without IndexError."""
    sw = SlidingWindow(duration=1.0, step=1.0, start=0.0)
    empty = SlidingWindowFeature(np.empty((0, 1), dtype=np.float32), sw)

    annotation = Binarize()(empty)
    assert len(annotation) == 0
