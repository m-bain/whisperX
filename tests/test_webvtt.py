from io import StringIO

import pytest

from whisperx.utils import WriteVTT


@pytest.mark.parametrize("aligned", [False, True])
def test_literal_cue_text(aligned):
    text = "Press <Enter> --> A & B"
    segment = {"start": 0, "end": 6, "text": text, "speaker": "R&D"}
    if aligned:
        segment["words"] = [
            {"word": word, "start": i, "end": i + 1}
            for i, word in enumerate(text.split())
        ]
    options = {"max_line_width": None, "max_line_count": None, "highlight_words": False}
    output = StringIO()
    WriteVTT(".").write_result({"segments": [segment], "language": "en"}, output, options)

    assert output.getvalue() == (
        "WEBVTT\n\n00:00.000 --> 00:06.000\n"
        "[R&amp;D]: Press &lt;Enter&gt; --&gt; A &amp; B\n\n"
    )


def test_word_highlighting_keeps_markup_and_line_width():
    words = [
        {"word": "Press", "start": 0, "end": 0.4},
        {"word": "<F1>", "start": 0.6, "end": 1},
    ]
    segment = {"start": 0, "end": 1, "text": "Press <F1>", "words": words}
    options = {"max_line_width": 10, "max_line_count": 1, "highlight_words": True}
    output = StringIO()
    WriteVTT(".").write_result({"segments": [segment], "language": "en"}, output, options)

    assert output.getvalue() == (
        "WEBVTT\n\n"
        "00:00.000 --> 00:00.400\n<u>Press</u> &lt;F1&gt;\n\n"
        "00:00.400 --> 00:00.600\nPress &lt;F1&gt;\n\n"
        "00:00.600 --> 00:01.000\nPress <u>&lt;F1&gt;</u>\n\n"
    )
    assert words[1]["word"] == "<F1>"
