import pytest

from whisperx.utils import WriteSRT, WriteVTT


def _cue_texts(writer, words, *, width, lines=1, language="en", highlight=False):
    timings = [{"word": text, "start": start, "end": end} for text, start, end in words]
    segment = {"start": words[0][1], "end": words[-1][2], "words": timings}
    options = {"max_line_width": width, "max_line_count": lines, "highlight_words": highlight}
    result = {"language": language, "segments": [segment]}
    return [text for _, _, text in writer("").iterate_result(result, options)]


@pytest.mark.parametrize("writer", [WriteSRT, WriteVTT])
def test_count_spaces_only_between_words_on_the_same_line(writer):
    words = [("one", 0, 1), ("two", 1, 2), ("to", 2, 3)]
    assert _cue_texts(writer, words, width=7) == ["one two", "to"]
    assert _cue_texts(writer, words, width=6) == ["one", "two to"]
    assert _cue_texts(writer, words, width=6, lines=2) == ["one\ntwo to"]
    assert _cue_texts(writer, words, width=6, lines=2, highlight=True) == [
        "<u>one</u>\ntwo to",
        "one\n<u>two</u> to",
        "one\ntwo <u>to</u>",
    ]


@pytest.mark.parametrize("language", ["zh", "ja"])
def test_unspaced_words_fit_without_separator_padding(language):
    words = [("一", 0, 1), ("二", 1, 2), ("三", 2, 3)]
    assert _cue_texts(WriteSRT, words, width=2, language=language) == ["一二", "三"]


def test_pause_starts_at_the_end_of_speech():
    words = [("long", 0, 5), ("word", 5, 6), ("three", 9, 10), ("later", 14, 15)]
    assert _cue_texts(WriteVTT, words, width=40) == ["long word three", "later"]
