import unittest

from whisperx.SubtitlesProcessor import SubtitlesProcessor


class TestSubtitlesProcessor(unittest.TestCase):
    def test_determine_advanced_split_points_matches_str_and_dict_words(self):
        proc = SubtitlesProcessor(
            [], lang="en", max_line_length=100, min_char_length_splitter=30
        )
        sentence = "Alpha beta gamma delta epsilon zeta, eta theta iota kappa lambda mu"
        dict_words = [
            {"word": w, "start": i * 0.5, "end": (i + 1) * 0.5}
            for i, w in enumerate(sentence.split())
        ]

        str_splits = proc.determine_advanced_split_points({"text": sentence})
        dict_splits = proc.determine_advanced_split_points(
            {"text": sentence, "words": dict_words}
        )
        self.assertEqual(str_splits, [5])
        self.assertEqual(dict_splits, str_splits)

    def test_determine_advanced_split_points_max_line_length_matches_str_and_dict(self):
        proc = SubtitlesProcessor(
            [], lang="en", max_line_length=45, min_char_length_splitter=30
        )
        sentence = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
        dict_words = [
            {"word": w, "start": i * 0.5, "end": (i + 1) * 0.5}
            for i, w in enumerate(sentence.split())
        ]

        str_splits = proc.determine_advanced_split_points({"text": sentence})
        dict_splits = proc.determine_advanced_split_points(
            {"text": sentence, "words": dict_words}
        )
        self.assertEqual(dict_splits, str_splits)


if __name__ == "__main__":
    unittest.main()
