"""SRT/VTT writers must keep segments that align() returned without words."""

import io

import pytest

from whisperx.utils import WriteSRT, WriteVTT

RESULT = {
    "language": "en",
    "segments": [
        {
            "start": 0.0,
            "end": 1.0,
            "text": " Hello there.",
            "words": [
                {"word": "Hello", "start": 0.0, "end": 0.4, "score": 0.9},
                {"word": "there.", "start": 0.5, "end": 1.0, "score": 0.9},
            ],
        },
        # align() leaves "words" empty when it cannot align a segment
        {"start": 2.0, "end": 3.0, "text": " Not aligned.", "words": []},
        {
            "start": 4.0,
            "end": 5.0,
            "text": " Good bye.",
            "words": [
                {"word": "Good", "start": 4.0, "end": 4.4, "score": 0.9},
                {"word": "bye.", "start": 4.5, "end": 5.0, "score": 0.9},
            ],
        },
    ],
}

OPTIONS = [
    {"max_line_width": None, "max_line_count": None, "highlight_words": False},
    {"max_line_width": 42, "max_line_count": 2, "highlight_words": False},
    {"max_line_width": None, "max_line_count": None, "highlight_words": True},
]


def render(writer_class, options):
    buffer = io.StringIO()
    writer_class(".").write_result(RESULT, buffer, options)
    return buffer.getvalue()


@pytest.mark.parametrize("writer_class", [WriteSRT, WriteVTT])
@pytest.mark.parametrize("options", OPTIONS)
def test_unaligned_segment_text_is_kept(writer_class, options):
    output = render(writer_class, options)
    print(output)
    for text in ("Hello", "Not aligned.", "bye."):
        assert text in output


def test_unaligned_segment_uses_segment_times():
    output = render(WriteSRT, OPTIONS[0])
    print(output)
    assert "2\n00:00:02,000 --> 00:00:03,000\nNot aligned.\n" in output
    assert "3\n00:00:04,000 --> 00:00:05,000\nGood bye.\n" in output


def test_segment_with_no_words_and_no_text_adds_no_cue():
    result = {
        "language": "en",
        "segments": [dict(RESULT["segments"][0]), {"start": 2.0, "end": 3.0, "text": " ", "words": []}],
    }
    buffer = io.StringIO()
    WriteSRT(".").write_result(result, buffer, OPTIONS[0])
    print(buffer.getvalue())
    assert buffer.getvalue().count("-->") == 1
