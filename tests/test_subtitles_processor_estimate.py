import copy

from whisperx.SubtitlesProcessor import SubtitlesProcessor


def test_estimated_first_word_start_is_not_negative(tmp_path):
    segments = [
        {
            "start": 0.0,
            "end": 1.0,
            "text": "Hello world",
            "words": [
                {"word": "Hello"},
                {"word": "world", "start": 0.1, "end": 1.0},
            ],
        }
    ]
    processor = SubtitlesProcessor(copy.deepcopy(segments), "en")

    processor.process_segments(advanced_splitting=False)
    word = processor.segments[0]["words"][0]
    assert word["start"] == 0
    assert word["end"] == 0.1

    # Saving must not trip the non-negative timestamp assertion.
    output = tmp_path / "subtitles.srt"
    processor = SubtitlesProcessor(copy.deepcopy(segments), "en")
    assert processor.save(str(output), advanced_splitting=True) == 1
    assert "00:00:00,000 --> 00:00:01,000" in output.read_text(encoding="utf-8")


def test_estimated_word_before_early_next_segment_is_not_negative():
    segments = [
        {
            "start": 0.0,
            "end": 0.2,
            "text": "Hello",
            "words": [{"word": "Hello"}],
        },
        {
            "start": 0.2,
            "end": 1.0,
            "text": "world",
            "words": [{"word": "world", "start": 0.2, "end": 1.0}],
        },
    ]
    processor = SubtitlesProcessor(copy.deepcopy(segments), "en")

    processor.process_segments(advanced_splitting=False)

    word = processor.segments[0]["words"][0]
    assert word["start"] >= 0
    assert word["end"] >= word["start"]
