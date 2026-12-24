import pandas as pd
import pytest

from whisperx import assign_word_speakers


@pytest.mark.parametrize(
    "turns, start, end, expected",
    [
        ([(0, 10, "A"), (13, 14, "B")], 10.1, 10.3, "A"),
        ([(0, 1, "A"), (4, 14, "B")], 3.7, 3.9, "B"),
    ],
)
def test_fill_nearest_uses_distance_to_speaker_turn(turns, start, end, expected):
    turns = pd.DataFrame(turns, columns=["start", "end", "speaker"])
    word = {"word": "hello", "start": start, "end": end}
    segment = {"text": "hello", "start": start, "end": end, "words": [word]}

    result = assign_word_speakers(turns, {"segments": [segment]}, fill_nearest=True)

    assert result["segments"][0]["speaker"] == expected
    assert result["segments"][0]["words"][0]["speaker"] == expected


def test_fill_nearest_keeps_a_point_timestamp_inside_its_speaker_turn():
    turns = pd.DataFrame([(0, 10, "A"), (11, 12, "B")], columns=["start", "end", "speaker"])
    segment = {"text": "hello", "start": 0, "end": 10, "words": [{"word": "hello", "start": 9.9}]}

    result = assign_word_speakers(turns, {"segments": [segment]}, fill_nearest=True)

    assert result["segments"][0]["words"][0]["speaker"] == "A"
