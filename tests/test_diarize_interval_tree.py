import sys
import types

try:
    from pyannote.audio import Pipeline  # noqa: F401
except ImportError:
    pyannote = types.ModuleType("pyannote")
    pyannote.__path__ = []
    audio = types.ModuleType("pyannote.audio")
    audio.Pipeline = object
    sys.modules["pyannote"] = pyannote
    sys.modules["pyannote.audio"] = audio

from whisperx.diarize import IntervalTree


def test_find_nearest_uses_distance_to_segments_not_midpoints():
    tree = IntervalTree([(0.0, 1.0, "SHORT"), (4.0, 100.0, "LONG")])

    assert tree.find_nearest(3.0) == "LONG"
    assert tree.find_nearest(0.5) == "SHORT"
