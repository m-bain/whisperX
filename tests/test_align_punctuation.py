"""Punctuation is not spoken, so align() must not give it a frame: no token and no wildcard."""

import unicodedata

import torch
from unittest.mock import MagicMock

from whisperx.alignment import SPOKEN_PUNCTUATION, _silent_punctuation, align

# torchaudio's English labels name the CTC blank "-", so "-" maps to the blank here too.
DICTIONARY = {
    "-": 0, "|": 1, "'": 2, "d": 3, "e": 4, "h": 5, "n": 6, "o": 7, "s": 8, "t": 9,
    "w": 10, "l": 11, "k": 12, "y": 13,
}
METADATA = {"language": "en", "dictionary": DICTIONARY, "type": "torchaudio"}
DURATION, NUM_FRAMES = 5.0, 100  # 0.05 s per frame


def _emission(peaks, dictionary=DICTIONARY, extra=()):
    """Logits in which blank is likely on every frame except the (frame, char) peaks.
    `extra` adds weaker (frame, char, logit) entries."""
    emission = torch.full((NUM_FRAMES, len(dictionary)), -5.0)
    emission[:, 0] = 2.0
    for frame, char in peaks:
        emission[frame, dictionary[char]] = 5.0
        emission[frame, 0] = -3.0
    for frame, char, logit in extra:
        emission[frame, dictionary[char]] = logit
    return emission


def _align(text, emission, metadata=METADATA, start=0.0, end=DURATION, chars=False):
    model = MagicMock()
    model.return_value = (emission.unsqueeze(0), None)
    return align(
        transcript=[{"text": text, "start": start, "end": end}],
        model=model,
        align_model_metadata=metadata,
        audio=torch.zeros(int(DURATION * 16000)),
        device="cpu",
        return_char_alignments=chars,
    )


def _chars(result):
    return [c for s in result["segments"] for c in s.get("chars") or []]


# "so", a pause, then "then" from frame 60 (3.0 s).
SO_THEN = [(5, "s"), (7, "o"), (9, "|"), (60, "t"), (62, "h"), (64, "e"), (66, "n")]


# ---------------------------------------------------------------- the rule

def test_punctuation_is_silent():
    for text in ['"', "“", "”", "«", "»", "(", ")", "[", "]", "{", "}", ",", ";", ":", ".", "!", "?",
                 "…", "¿", "¡", "、", "。", "，", "！", "？", "：", "-", "–", "—", "‐", "*", "\\", "·", "'", "’"]:
        assert _silent_punctuation(text, 0), text
    # every character of Whisper's default prepend_punctuations and append_punctuations
    for c in "\"'“¿([{-" + "\"'.。,，!！?？:：”)]}、":
        assert _silent_punctuation(" " + c + " ", 1), c


def test_spoken_marks_and_symbols_are_not_silent():
    assert SPOKEN_PUNCTUATION == frozenset("%‰‱٪؉؊&@#/§")
    for c in "%‰‱٪؉؊&@#/§" + "％＆＠＃／﹪﹠﹫﹟":
        assert unicodedata.category(c).startswith("P"), c
        assert not _silent_punctuation(c, 0), c
    for c in "$€+=°×a7":  # symbols, letters and digits are not punctuation
        assert not _silent_punctuation(c, 0), c


def test_apostrophe_between_letters_or_digits_is_a_letter():
    assert not _silent_punctuation("don't", 3)
    assert not _silent_punctuation("don’t", 3)
    assert not _silent_punctuation("o'clock", 1)
    assert _silent_punctuation("'Then", 0)
    assert _silent_punctuation("cats'", 4)
    assert _silent_punctuation("so ' then", 3)


# ---------------------------------------------------------------- punctuation does not move word times

def test_leading_apostrophe_does_not_pull_start_into_pause():
    # a faint apostrophe-like sound in the pause is the best place for an aligned "'"
    emission = _emission(SO_THEN, extra=[(20, "'", 1.0)])
    words = _align(" so 'then", emission)["word_segments"]
    assert [w["word"] for w in words] == ["so", "'then"]
    assert abs(words[1]["start"] - 3.0) < 0.06, words[1]


def test_leading_double_quote_does_not_pull_start_into_pause():
    # a word-boundary emission in the pause is the best frame for a wildcard
    emission = _emission(SO_THEN, extra=[(30, "|", 1.0)])
    words = _align(' so "then', emission)["word_segments"]
    assert [w["word"] for w in words] == ["so", '"then']
    assert abs(words[1]["start"] - 3.0) < 0.06, words[1]


def test_trailing_period_does_not_extend_end_into_pause():
    # an aligned "." takes the word-boundary emission right after "so" and pushes the
    # boundary to a weaker one in the pause; a character's span runs up to the next token
    emission = _emission(SO_THEN, extra=[(40, "|", 1.0)])
    words = _align(" so. then", emission)["word_segments"]
    assert [w["word"] for w in words] == ["so.", "then"]
    assert words[0]["end"] < 0.5, words[0]


def test_punctuation_does_not_change_word_times():
    emission = _emission(SO_THEN, extra=[(20, "'", 1.0), (30, "|", 1.0)])
    plain = _align(" so then", emission)["word_segments"]
    quoted = _align(' so, "\'then!\'"', emission)["word_segments"]
    assert [(w["start"], w["end"]) for w in plain] == [(w["start"], w["end"]) for w in quoted]


def test_hyphen_is_not_aligned_as_blank():
    peaks = [(10, "w"), (12, "e"), (14, "l"), (16, "l"), (40, "k"), (42, "n"), (44, "o"), (46, "w"), (48, "n")]
    emission = _emission(peaks)
    hyphen = _align("well-known", emission, chars=True)
    joined = _align("wellknown", emission)
    assert [c for c in _chars(hyphen) if c["char"] == "-"] == [{"char": "-"}]
    w, j = hyphen["word_segments"][0], joined["word_segments"][0]
    assert w["word"] == "well-known" and (w["start"], w["end"]) == (j["start"], j["end"])


def test_japanese_full_stop_is_not_aligned():
    dictionary = {"<pad>": 0, "こ": 1, "ん": 2, "に": 3, "ち": 4, "は": 5}
    metadata = {"language": "ja", "dictionary": dictionary, "type": "huggingface"}
    peaks = [(10, "こ"), (14, "ん"), (18, "に"), (22, "ち"), (26, "は")]
    emission = _emission(peaks, dictionary, extra=[(70, "は", 1.0)])
    model = MagicMock()
    model.return_value = MagicMock(logits=emission.unsqueeze(0))
    result = align([{"text": "こんにちは。", "start": 0.0, "end": DURATION}], model, metadata,
                   torch.zeros(int(DURATION * 16000)), "cpu", return_char_alignments=True)
    stop = [c for c in _chars(result) if c["char"] == "。"]
    assert stop == [{"char": "。"}], stop
    assert max(w.get("end", 0) for w in result["word_segments"]) < 1.5


# ---------------------------------------------------------------- words and segments of punctuation only

def test_punctuation_only_word_gets_times_by_interpolation():
    result = _align("so — then", _emission(SO_THEN), chars=True)
    words = result["word_segments"]
    assert [w["word"] for w in words] == ["so", "—", "then"]
    assert all("start" in w and "end" in w for w in words), words
    assert [c for c in _chars(result) if c["char"] == "—"] == [{"char": "—"}]


def test_apostrophe_only_word_gets_times_by_interpolation():
    words = _align("so ' then", _emission(SO_THEN))["word_segments"]
    assert [w["word"] for w in words] == ["so", "'", "then"]
    assert all("start" in w and "end" in w for w in words), words


def test_punctuation_only_segment_returns_original_times():
    result = _align(" ...", _emission([(30, "|")]), start=1.0, end=2.0)
    assert result["segments"] == [{"start": 1.0, "end": 2.0, "text": " ...", "words": [], "chars": None}]
    assert result["word_segments"] == []


def test_sentence_of_only_punctuation_comes_back_without_word_times():
    # interpolation works inside a sentence; a sentence without any aligned word has
    # nothing to interpolate from, so its words stay without times (as digit-only
    # words did before the wildcard), while its start and end are interpolated
    result = _align(" So! — ? Then.", _emission(SO_THEN))
    words = result["word_segments"]
    assert [w["word"] for w in words] == ["So!", "—", "?", "Then."]
    assert all("start" in w and "end" in w for w in words if any(c.isalnum() for c in w["word"])), words
    assert all("start" not in w for w in words if not any(c.isalnum() for c in w["word"])), words
    assert all(s["start"] == s["start"] and s["end"] == s["end"] for s in result["segments"])  # no NaN


# ---------------------------------------------------------------- characters that are still aligned

def test_inner_apostrophe_is_aligned():
    peaks = [(10, "d"), (12, "o"), (14, "n"), (16, "'"), (18, "t")]
    for text in ("don't", "don’t"):
        chars = _chars(_align(text, _emission(peaks), chars=True))
        apostrophe = [c for c in chars if c["char"] in "'’"]
        assert len(apostrophe) == 1 and abs(apostrophe[0]["start"] - 0.8) < 0.06, (text, chars)


def test_spoken_mark_keeps_the_wildcard():
    peaks = [(10, "s"), (12, "o"), (30, "|")]
    chars = _chars(_align("so%", _emission(peaks, extra=[(16, "y", 4.0)]), chars=True))
    percent = [c for c in chars if c["char"] == "%"]
    assert len(percent) == 1 and "start" in percent[0], chars
