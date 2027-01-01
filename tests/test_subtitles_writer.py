import unittest

from whisperx.utils import WriteSRT


def _result(language, words):
    return {
        "language": language,
        "segments": [
            {
                "start": 0.0,
                "end": words[-1]["end"],
                "text": "".join(word["word"] for word in words),
                "words": words,
            }
        ],
    }


class TestHighlightedSubtitles(unittest.TestCase):
    def test_highlighted_chinese_words_are_not_separated_by_spaces(self):
        words = [
            {"word": char, "start": i * 0.2, "end": i * 0.2 + 0.18}
            for i, char in enumerate("为什么伤害")
        ]
        options = {
            "highlight_words": True,
            "max_line_count": 1,
            "max_line_width": 10,
        }
        cues = list(WriteSRT("/tmp").iterate_result(_result("zh", words), options))
        highlighted = [text for _, _, text in cues if "<u>" in text]
        self.assertEqual(highlighted[0], "<u>为</u>什么伤害")
        self.assertTrue(all(" " not in text for text in highlighted))

    def test_highlighted_english_words_keep_spaces(self):
        words = [
            {"word": "hello", "start": 0.0, "end": 0.4},
            {"word": "world", "start": 0.5, "end": 0.9},
        ]
        options = {
            "highlight_words": True,
            "max_line_count": 1,
            "max_line_width": 20,
        }
        cues = list(WriteSRT("/tmp").iterate_result(_result("en", words), options))
        highlighted = [text for _, _, text in cues if "<u>" in text]
        self.assertEqual(highlighted[0], "<u>hello</u> world")


if __name__ == "__main__":
    unittest.main()
