import pytest

from whisperx.utils import get_writer


@pytest.mark.parametrize("format_name", ["srt", "vtt"])
@pytest.mark.parametrize(
    "language, tokens, expected",
    [
        (None, ("Hello", "world"), "Hello world"),
        ("en", ("Hello", "world"), "Hello world"),
        ("ja", ("東", "京"), "東京"),
        ("zh", ("你", "好"), "你好"),
    ],
)
def test_aligned_subtitle_spacing(tmp_path, format_name, language, tokens, expected):
    words = [
        {"word": tokens[0], "start": 0.0, "end": 0.5},
        {"word": tokens[1], "start": 0.5, "end": 1.0},
    ]
    # Older align() results have word timings but no top-level language key.
    result = {
        "segments": [{"start": 0.0, "end": 1.0, "text": expected, "words": words}],
        "word_segments": words,
    }
    if language is not None:
        result["language"] = language

    writer = get_writer(format_name, str(tmp_path))
    options = {"max_line_width": None, "max_line_count": None, "highlight_words": False}
    writer(result, "clip.wav", options)

    output = (tmp_path / f"clip.{format_name}").read_text(encoding="utf-8")
    assert expected in output.splitlines()
