"""Tests for Persian/Arabic-script forced alignment helpers and end-to-end align()."""

from unittest.mock import MagicMock, patch

import torch

from whisperx.alignment import (
    _normalize_align_char,
    _split_arabic_script_sentence_spans,
    align,
)


def _make_emission_from_token_ids(num_frames, vocab_size, token_ids, blank_id=0):
    """Build synthetic CTC logits peaking sequentially on explicit token IDs."""
    emission = torch.full((num_frames, vocab_size), -5.0)
    emission[:, blank_id] = -1.0
    if token_ids:
        step = max(1, num_frames // (len(token_ids) + 1))
        for idx, tok_id in enumerate(token_ids):
            center = (idx + 1) * step
            start = max(0, center - step // 2)
            end = min(num_frames, center + step // 2 + 1)
            emission[start:end, tok_id] = 3.0
            emission[start:end, blank_id] = -3.0
    return emission


def test_normalize_align_char_maps_arabic_variants_and_skips_silent_chars():
    fa_vocab = {"م": 1, "ی": 2, "ر": 3, "و": 4, "ک": 5, "ه": 6, "ا": 7, "|": 8}

    # Arabic yeh/alef-maksura/yeh-hamza/kaf/heh/alef variants map to Persian vocab chars
    assert _normalize_align_char("ي", "fa", fa_vocab) == "ی"
    assert _normalize_align_char("ى", "fa", fa_vocab) == "ی"
    assert _normalize_align_char("ئ", "fa", fa_vocab) == "ی"
    assert _normalize_align_char("ك", "fa", fa_vocab) == "ک"
    assert _normalize_align_char("ة", "fa", fa_vocab) == "ه"
    assert _normalize_align_char("ۀ", "fa", fa_vocab) == "ه"
    assert _normalize_align_char("أ", "fa", fa_vocab) == "ا"
    assert _normalize_align_char("إ", "fa", fa_vocab) == "ا"
    assert _normalize_align_char("ؤ", "fa", fa_vocab) == "و"

    # Source char already present in vocab is preserved unchanged
    assert _normalize_align_char("ي", "fa", {**fa_vocab, "ي": 9}) == "ي"

    # Target char absent from vocab leaves original char untouched for wildcard handling
    assert _normalize_align_char("ك", "fa", {"م": 1}) == "ك"

    # Silent formatting/kashida chars absent from vocab are skipped for fa/ar/ur
    for ch in ("\u200c", "\u200d", "\u200e", "\u200f", "\u0640"):
        assert _normalize_align_char(ch, "fa", fa_vocab) is None
        assert _normalize_align_char(ch, "ur", fa_vocab) is None
        assert _normalize_align_char(ch, "ar", fa_vocab) is None

    # ZWNJ present in vocab is preserved verbatim
    assert _normalize_align_char("\u200c", "fa", {**fa_vocab, "\u200c": 9}) == "\u200c"

    # Non-Persian languages do not apply Persian letter fallback; en keeps ZWNJ untouched
    assert _normalize_align_char("ي", "ar", fa_vocab) == "ي"
    assert _normalize_align_char("\u200c", "en", fa_vocab) == "\u200c"


def test_split_arabic_script_sentence_spans_handles_persian_and_urdu_punctuation():
    text = "سلام، حالت چطوره؟ من خوبم. فردا می\u200cآیی؟ بله!"
    # Simulate English Punkt splitting on "." and "!" only, leaving "؟" unsplit.
    punkt_spans = [(0, 26), (27, len(text))]

    fa_spans = _split_arabic_script_sentence_spans(text, punkt_spans, "fa")
    assert [text[s:e] for s, e in fa_spans] == [
        "سلام، حالت چطوره؟",
        "من خوبم.",
        "فردا می\u200cآیی؟",
        "بله!",
    ]

    # Consecutive question marks, no-space punctuation, and trailing spaces
    edge = "چرا؟؟ بله؟خیر   "
    edge_spans = _split_arabic_script_sentence_spans(edge, [(0, len(edge))], "fa")
    assert [edge[s:e] for s, e in edge_spans] == ["چرا؟؟", "بله؟خیر   "]

    ur_text = "سلام دنیا۔ آپ کیسے ہیں؟ ٹھیک ہوں۔"
    ur_spans = _split_arabic_script_sentence_spans(
        ur_text, [(0, len(ur_text))], "ur"
    )
    assert [ur_text[s:e] for s, e in ur_spans] == [
        "سلام دنیا۔",
        "آپ کیسے ہیں؟",
        "ٹھیک ہوں۔",
    ]

    ar_text = "كيف حالك؟ بخير شكرا."
    ar_spans = _split_arabic_script_sentence_spans(
        ar_text, [(0, len(ar_text))], "ar"
    )
    assert [ar_text[s:e] for s, e in ar_spans] == ["كيف حالك؟", "بخير شكرا."]

    # Non-Arabic-script languages keep original spans unchanged
    assert _split_arabic_script_sentence_spans(text, punkt_spans, "en") == punkt_spans


def test_align_end_to_end_persian_zwnj_variants_and_question_mark_split():
    """End-to-end align() handles Persian ZWNJ, Arabic ي/ك variants, and ؟ splits."""
    text = "به ايران می\u200cروم؟ بله كتاب دارم."
    fa_dict = {
        "<pad>": 0,
        "|": 1,
        "ب": 2,
        "ه": 3,
        "ا": 4,
        "ی": 5,
        "ر": 6,
        "ن": 7,
        "م": 8,
        "و": 9,
        "ل": 10,
        "ک": 11,
        "ت": 12,
        "د": 13,
    }
    # Explicit hardcoded expected normalized token sequence (no self-reference to helper):
    # "به|ایران|میروم|بله|کتاب|دارم" (Arabic ي->ی, ك->ک; ZWNJ skipped; punctuation wildcards)
    expected_norm_chars = list("به|ایران|میروم|بله|کتاب|دارم")
    token_ids = [fa_dict[c] for c in expected_norm_chars]
    emission = _make_emission_from_token_ids(
        180, max(fa_dict.values()) + 1, token_ids, blank_id=0
    )
    mock_model = MagicMock()
    mock_model.return_value = (emission.unsqueeze(0), None)

    mock_splitter = MagicMock()
    # English Punkt leaves the Persian question mark unsplit as a single span.
    mock_splitter.span_tokenize.return_value = [(0, len(text))]

    audio = torch.zeros(16000 * 4)
    transcript = [{"text": text, "start": 0.0, "end": 4.0}]
    metadata = {"language": "fa", "dictionary": fa_dict, "type": "torchaudio"}

    with patch("whisperx.alignment.nltk_load", return_value=mock_splitter):
        result = align(
            transcript=transcript,
            model=mock_model,
            align_model_metadata=metadata,
            audio=audio,
            device="cpu",
            return_char_alignments=True,
        )

    assert len(result["segments"]) == 2
    assert result["segments"][0]["text"] == "به ايران می\u200cروم؟"
    assert result["segments"][1]["text"] == "بله كتاب دارم."

    # Verify ZWNJ was skipped (did not receive a spurious wildcard alignment timestamp)
    seg0_chars = result["segments"][0]["chars"]
    zwnj_entries = [c for c in seg0_chars if c["char"] == "\u200c"]
    assert len(zwnj_entries) == 1
    assert zwnj_entries[0].get("start") is None
    assert zwnj_entries[0].get("end") is None

    # Verify normalized Arabic ي and ك received genuine non-wildcard timestamps
    yeh_entries = [c for c in seg0_chars if c["char"] == "ي"]
    assert len(yeh_entries) == 1 and yeh_entries[0].get("start") is not None
    kaf_entries = [c for c in result["segments"][1]["chars"] if c["char"] == "ك"]
    assert len(kaf_entries) == 1 and kaf_entries[0].get("start") is not None

    words = {w["word"]: w for w in result["word_segments"]}
    for expected_word in ("به", "ايران", "می\u200cروم؟", "بله", "كتاب", "دارم."):
        assert expected_word in words
        assert "start" in words[expected_word]
        assert "end" in words[expected_word]
        assert words[expected_word]["start"] <= words[expected_word]["end"]
