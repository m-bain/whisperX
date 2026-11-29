from whisperx.SubtitlesProcessor import SubtitlesProcessor


def test_comma_split_uses_word_separator_width():
    words = [{"word": "abcd", "start": i, "end": i + 0.5} for i in range(10)]
    words[7]["word"] = "abcd,"
    segment = {
        "start": 0,
        "end": 10,
        "text": " ".join(word["word"] for word in words),
        "words": words,
    }

    processor = SubtitlesProcessor(
        [segment], "en", max_line_length=100, min_char_length_splitter=5
    )

    assert processor.determine_advanced_split_points(segment) == [7]
