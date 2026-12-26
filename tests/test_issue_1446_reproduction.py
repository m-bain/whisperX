"""Synthetic reproduction of repeated-word ambiguity with overlapping windows.

This tests one possible trigger for #1446, not the reporter's unprovided audio.
No speech models, audio files, or tokenizer downloads are required.
"""

import unittest
from unittest.mock import patch

import nltk
import torch

from whisperx.alignment import align


SAMPLE_RATE = 16000
DICTIONARY = {"<pad>": 0, "h": 1, "e": 2, "y": 3, "|": 4}


def _align_hey_pair(windows, second="hey", texts=("hey", "hey")):
    # Each frame is 20 ms. Two clear "hey" occurrences begin at .50 and 1.10 s.
    # The first is more confident, as can happen with different speakers.
    logits = torch.full((80, len(DICTIONARY)), -8.0)
    logits[:, 0] = 8.0
    for start_frame, confidence, word in ((25, 12.0, "hey"), (55, 6.0, second)):
        for offset, character in enumerate(word):
            frame = start_frame + offset
            logits[frame, 0] = -8.0
            logits[frame, DICTIONARY[character]] = confidence

    def model(waveform, lengths=None):
        # A sample-index ramp identifies the crop passed by align(). It is only
        # a test carrier; logits above stand in for acoustic model predictions.
        start = round(waveform[0, 0].item() / 320)
        frames = waveform.shape[-1] // 320
        return logits[start:start + frames].unsqueeze(0), None

    transcript = [
        {"text": text, "start": start, "end": end}
        for (start, end), text in zip(windows, texts)
    ]
    with patch(
        "whisperx.alignment.nltk_load",
        return_value=nltk.tokenize.PunktSentenceTokenizer(),
    ):
        return align(
            transcript,
            model,
            {"language": "en", "dictionary": DICTIONARY, "type": "torchaudio"},
            torch.arange(int(1.6 * SAMPLE_RATE), dtype=torch.float32),
            "cpu",
        )["word_segments"]


class TestRepeatedWordAlignment(unittest.TestCase):
    def test_tight_windows_select_distinct_occurrences(self):
        words = _align_hey_pair(((0.0, 0.9), (0.9, 1.6)))
        self.assertEqual(len(words), 2)
        for word, expected in zip(words, (0.50, 1.10)):
            self.assertAlmostEqual(word["start"], expected, delta=0.02)

    def test_overlapping_windows_should_select_distinct_occurrences(self):
        words = _align_hey_pair(((0.0, 1.2), (0.4, 1.6)))
        self.assertEqual(len(words), 2)
        for word, expected in zip(words, (0.50, 1.10)):
            self.assertAlmostEqual(word["start"], expected, delta=0.02)

    def test_no_second_occurrence_in_silence(self):
        words = _align_hey_pair(((0.0, 1.2), (0.4, 1.6)), second="")
        self.assertEqual([word["start"] for word in words], [0.5, 0.5])

    def test_different_boundary_words_keep_independent_alignment(self):
        words = _align_hey_pair(((0.0, 1.2), (0.4, 1.6)), texts=("hey", "he"))
        self.assertEqual([word["start"] for word in words], [0.5, 0.5])
