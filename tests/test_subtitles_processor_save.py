from whisperx.SubtitlesProcessor import SubtitlesProcessor

SEGMENTS = [
    {
        "start": 0.0,
        "end": 1.0,
        "text": "Hello world",
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.5, "end": 1.0},
        ],
    },
    {
        "start": 2.0,
        "end": 3.5,
        "text": "Good bye",
        "words": [
            {"word": "Good", "start": 2.0, "end": 2.5},
            {"word": "bye", "start": 2.5, "end": 3.5},
        ],
    },
]


def test_save_without_advanced_splitting_writes_subtitles(tmp_path):
    output = tmp_path / "subtitles.srt"
    processor = SubtitlesProcessor(SEGMENTS, "en")

    count = processor.save(str(output), advanced_splitting=False)

    assert count == 2
    assert output.read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,000 --> 00:00:01,000\n"
        "Hello world\n"
        "\n"
        "2\n"
        "00:00:02,000 --> 00:00:03,500\n"
        "Good bye\n"
        "\n"
    )


def test_save_without_advanced_splitting_writes_vtt(tmp_path):
    output = tmp_path / "subtitles.vtt"
    processor = SubtitlesProcessor(SEGMENTS, "en", is_vtt=True)

    count = processor.save(str(output), advanced_splitting=False)

    assert count == 2
    content = output.read_text(encoding="utf-8")
    assert content.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.000\nHello world" in content
    assert "00:00:02.000 --> 00:00:03.500\nGood bye" in content
