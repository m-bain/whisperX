import pytest

from whisperx.utils import WriteSRT, WriteVTT


@pytest.mark.parametrize("writer_class", [WriteSRT, WriteVTT])
@pytest.mark.parametrize(
    "first_end, second_start, second_end, gap_start",
    [
        (0.6, 0.5, 1.0, 1.0),  # partial overlap
        (1.1, 0.5, 1.0, 1.1),  # second word falls entirely inside the first
        (0.5, 0.5001, 1.0, 1.0),  # both timestamps round to the same millisecond
    ],
)
def test_highlights_only_fill_real_gaps(writer_class, first_end, second_start, second_end, gap_start):
    writer = writer_class(".")
    words = [
        {"start": 0.0, "end": first_end, "word": "one"},
        {"start": second_start, "end": second_end, "word": "two"},
        {"start": 1.2, "end": 1.5, "word": "three"},
    ]
    result = {"language": "en", "segments": [{"start": 0.0, "end": 1.5, "words": words}]}
    options = {"max_line_width": None, "max_line_count": None, "highlight_words": True}

    cues = list(writer.iterate_result(result, options))

    timestamp = writer.format_timestamp
    assert cues == [
        (timestamp(0.0), timestamp(first_end), "<u>one</u> two three"),
        (timestamp(second_start), timestamp(second_end), "one <u>two</u> three"),
        (timestamp(gap_start), timestamp(1.2), "one two three"),
        (timestamp(1.2), timestamp(1.5), "one two <u>three</u>"),
    ]
