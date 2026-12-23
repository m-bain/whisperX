import pytest

from whisperx.SubtitlesProcessor import SubtitlesProcessor


@pytest.mark.parametrize("next_start, expected_end", [(1.5, 4.0), (4.5, 4.5), (5.0, 4.0)])
def test_last_subtitle_only_extends_across_short_gaps(next_start, expected_end):
    segment = {"start": 0.0, "end": 4.0, "text": "One two"}
    processor = SubtitlesProcessor([], "en")
    subtitles = processor.generate_subtitles_from_split_points(segment, [0], next_start)

    assert subtitles[-1]["start"] == 2.0
    assert subtitles[-1]["end"] == expected_end


def test_overlapping_words_do_not_shorten_subtitles():
    segment = {
        "start": 0.0,
        "end": 4.0,
        "text": "One two",
        "words": [
            {"word": "One", "start": 0.0, "end": 2.5},
            {"word": "two", "start": 2.0, "end": 4.0},
        ],
    }
    processor = SubtitlesProcessor([], "en")
    subtitles = processor.generate_subtitles_from_split_points(segment, [0], 1.5)

    assert [(s["start"], s["end"]) for s in subtitles] == [(0.0, 2.5), (2.0, 4.0)]
