"""Regression and numerical verification tests for canonical 2L+1 CTC alignment."""

from unittest.mock import patch
import nltk
import numpy as np
import pytest
import torch

from whisperx.alignment import (
    _HAS_NUMBA,
    _canonical_ctc_viterbi_numpy,
    align,
    backtrack,
    canonical_ctc_align,
    get_trellis,
    merge_repeats,
    merge_words,
    torchaudio as _wx_torchaudio,
)

if _HAS_NUMBA:
    from whisperx.alignment import _canonical_ctc_viterbi_core

_HAS_TORCHAUDIO_FA = (
    _wx_torchaudio is not None
    and hasattr(_wx_torchaudio, "functional")
    and hasattr(_wx_torchaudio.functional, "forced_align")
)


def _logsumexp(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    return m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))


def _bruteforce_best_ctc_path(em_np, tokens, blank_id, self_loop_ok):
    T = em_np.shape[0]
    L = len(tokens)
    S = 2 * L + 1
    state_tok = [blank_id if s % 2 == 0 else tokens[(s - 1) // 2] for s in range(S)]
    best = (-1e30, None)

    def valid(sp, sc):
        if sc == sp:
            return bool(self_loop_ok[sc])
        if sc == sp + 1:
            return True
        if sc == sp + 2 and sc % 2 == 1:
            k = (sc - 1) // 2
            return tokens[k] != tokens[k - 1]
        return False

    def dfs(t, s, score, path):
        nonlocal best
        if t == T - 1:
            if s in (S - 2, S - 1) and score > best[0]:
                best = (score, tuple(path))
            return
        for sn in (s, s + 1, s + 2):
            if sn < S and valid(s, sn):
                dfs(t + 1, sn, score + float(em_np[t + 1, state_tok[sn]]), path + [sn])

    dfs(0, 0, float(em_np[0, state_tok[0]]), [0])
    dfs(0, 1, float(em_np[0, state_tok[1]]), [1])
    return best


def test_canonical_ctc_matches_bruteforce_including_repeats_and_blank_id():
    rng = np.random.default_rng(123)
    for tokens, blank_id, disallow_idx in (
        ([1, 2, 3], 0, None),
        ([1, 1, 2], 0, None),
        ([0, 2, 2], 3, None),       # non-zero blank_id + repeated label
        ([1, 2, 1], 0, [1]),        # 1-frame restricted wildcard at index 1
    ):
        T, V = 6, 4
        logits = rng.normal(size=(T, V)).astype(np.float32)
        em = logits - _logsumexp(logits, axis=-1).astype(np.float32)
        L = len(tokens)
        S = 2 * L + 1
        state_tok = np.array([blank_id if s % 2 == 0 else tokens[(s - 1) // 2] for s in range(S)], dtype=np.int64)
        self_ok = np.ones(S, dtype=np.bool_)
        allow_list = [True] * L
        if disallow_idx:
            for k in disallow_idx:
                self_ok[2 * k + 1] = False
                allow_list[k] = False
        can_skip = np.zeros(S, dtype=np.bool_)
        for k in range(1, L):
            if tokens[k] != tokens[k - 1]:
                can_skip[2 * k + 1] = True

        bf_score, bf_path = _bruteforce_best_ctc_path(em, tokens, blank_id, self_ok)
        got_path = _canonical_ctc_viterbi_numpy(em, state_tok, self_ok, can_skip, blank_id)
        assert got_path is not None
        got_score = sum(float(em[t, state_tok[got_path[t]]]) for t in range(T))
        assert abs(got_score - bf_score) < 1e-4

        segs = canonical_ctc_align(torch.from_numpy(em), tokens, "a" * L, blank_id=blank_id, allow_self_loop=allow_list)
        assert segs is not None and len(segs) == L
        if disallow_idx:
            for k in disallow_idx:
                assert segs[k].end - segs[k].start == 1


def test_canonical_ctc_edge_lengths_and_infeasible():
    em = torch.log_softmax(torch.zeros((1, 4), dtype=torch.float32), dim=-1)
    segs = canonical_ctc_align(em, [1], "a", blank_id=0)
    assert segs is not None and segs[0].start == 0 and segs[0].end == 1

    assert canonical_ctc_align(em, [1, 2], "ab", blank_id=0) is None
    assert canonical_ctc_align(em, [], "", blank_id=0) is None

    # Repeated identical token [1, 1] needs >= 3 frames (tok, blank, tok)
    em2 = torch.log_softmax(torch.zeros((2, 4), dtype=torch.float32), dim=-1)
    assert canonical_ctc_align(em2, [1, 1], "aa", blank_id=0) is None
    em3 = torch.log_softmax(torch.zeros((3, 4), dtype=torch.float32), dim=-1)
    segs3 = canonical_ctc_align(em3, [1, 1], "aa", blank_id=0)
    assert segs3 is not None and segs3[0].end <= segs3[1].start - 1


def test_trailing_punctuation_does_not_bridge_omitted_speech_or_silence():
    dictionary = {"<pad>": 0, "m": 1, "u": 2, "c": 3, "h": 4, "b": 5, "y": 6, "e": 7, "|": 8}

    def _run(peaks):
        logits = torch.full((70, len(dictionary)), -8.0)
        logits[:, 0] = 8.0
        for f, ch in peaks:
            logits[f, 0] = -8.0
            logits[f, dictionary[ch]] = 10.0

        def model(wf, lengths=None):
            return logits.unsqueeze(0), None

        with patch("whisperx.alignment.nltk_load", return_value=nltk.tokenize.PunktSentenceTokenizer()):
            return align(
                [{"text": "much.", "start": 0.0, "end": 1.4}],
                model,
                {"language": "en", "dictionary": dictionary, "type": "torchaudio"},
                torch.zeros(int(1.4 * 16000)),
                "cpu",
                return_char_alignments=True,
            )

    for peaks in (
        [(10, "m"), (11, "u"), (12, "c"), (13, "h"), (40, "b"), (45, "y"), (55, "e"), (60, "y")],
        [(10, "m"), (11, "u"), (12, "c"), (13, "h")],
    ):
        res = _run(peaks)
        w = res["word_segments"][0]
        assert w["word"] == "much."
        assert w["start"] == pytest.approx(0.18, abs=0.025)
        assert w["end"] == pytest.approx(0.30, abs=0.025)
        # Trailing punctuation keeps char entry with no fabricated timestamp
        assert "start" not in res["segments"][0]["chars"][-1]


def test_rapid_punctuation_and_double_punctuation_and_punct_only():
    dictionary = {"<pad>": 0, "h": 1, "e": 2, "y": 3, "|": 4}
    logits = torch.full((30, len(dictionary)), -10.0)
    logits[:, 0] = 0.0
    for frame, sym in {9: "h", 10: "e", 11: "y", 12: "|", 13: "h", 16: "e", 19: "y"}.items():
        logits[frame, dictionary[sym]] = 10.0

    def run_text(text):
        with patch("whisperx.alignment.nltk_load", return_value=nltk.tokenize.PunktSentenceTokenizer()):
            return align(
                [{"text": text, "start": 0.0, "end": 0.6}],
                lambda wf, lengths=None: (logits.unsqueeze(0), None),
                {"language": "en", "dictionary": dictionary, "type": "torchaudio"},
                torch.zeros(int(0.6 * 16000)),
                "cpu",
            )["word_segments"]

    for txt, exp_w0_start, exp_w1_start in (
        ("Hey! Hey", 0.128, 0.27),
        ("Hey!? Hey", 0.14, 0.29),
    ):
        ws = run_text(txt)
        assert len(ws) == 2
        assert ws[0]["start"] == pytest.approx(exp_w0_start, abs=0.025)
        assert ws[1]["start"] == pytest.approx(exp_w1_start, abs=0.025)

    assert run_text("...") == []


def test_repeated_word_distinct_occurrences_single_segment():
    dictionary = {"<pad>": 0, "t": 1, "h": 2, "e": 3, "|": 4}
    logits = torch.full((50, len(dictionary)), -8.0)
    logits[:, 0] = 8.0
    # Two occurrences separated by silence: frames 5..7 and 25..27
    for frame, sym in ((5, "t"), (6, "h"), (7, "e"), (15, "|"), (25, "t"), (26, "h"), (27, "e")):
        logits[frame, 0] = -8.0
        logits[frame, dictionary[sym]] = 10.0 if frame < 20 else 7.0

    with patch("whisperx.alignment.nltk_load", return_value=nltk.tokenize.PunktSentenceTokenizer()):
        ws = align(
            [{"text": "the the", "start": 0.0, "end": 1.0}],
            lambda wf, lengths=None: (logits.unsqueeze(0), None),
            {"language": "en", "dictionary": dictionary, "type": "torchaudio"},
            torch.zeros(16000),
            "cpu",
        )["word_segments"]
    assert len(ws) == 2
    assert ws[0]["start"] == pytest.approx(0.10, abs=0.03)
    assert ws[1]["start"] == pytest.approx(0.50, abs=0.03)


def test_no_space_language_and_legacy_helpers_and_callbacks():
    # Verify Japanese (LANGUAGES_WITHOUT_SPACES) aligns without error
    dictionary = {"<pad>": 0, "あ": 1, "い": 2}
    logits = torch.full((20, len(dictionary)), -8.0)
    logits[:, 0] = 8.0
    logits[5, 0] = -8.0; logits[5, 1] = 10.0
    logits[12, 0] = -8.0; logits[12, 2] = 10.0
    progress = []
    with patch("whisperx.alignment.nltk_load", return_value=nltk.tokenize.PunktSentenceTokenizer()):
        res = align(
            [{"text": "あい", "start": 0.0, "end": 0.4, "avg_logprob": -0.2}],
            lambda wf, lengths=None: (logits.unsqueeze(0), None),
            {"language": "ja", "dictionary": dictionary, "type": "torchaudio"},
            torch.zeros(int(0.4 * 16000)),
            "cpu",
            return_char_alignments=True,
            progress_callback=progress.append,
        )
    assert len(res["word_segments"]) == 2
    assert res["segments"][0]["avg_logprob"] == -0.2
    assert progress == [100.0]

    # Legacy public helpers remain operational
    em = torch.log_softmax(logits, dim=-1)
    tr = get_trellis(em, [1, 2], blank_id=0)
    pa = backtrack(tr, em, [1, 2], blank_id=0)
    assert pa is not None
    assert len(merge_words(merge_repeats(pa, "あい"))) >= 1


def test_turkish_istanbul_unicode_lowercase_expansion():
    # "İ".lower() == "i\u0307" (2 code points for 1 original character).
    # Verify no length mismatch or timestamp shift for any subsequent char.
    dictionary = {"<pad>": 0, "i": 1, "s": 2, "t": 3, "a": 4, "n": 5, "b": 6, "u": 7, "l": 8, "|": 9}
    word = "İstanbul"
    logits = torch.full((40, len(dictionary)), -8.0)
    logits[:, 0] = 8.0
    for idx, ch in enumerate("istanbul"):
        f = 4 + idx * 3
        logits[f, 0] = -8.0
        logits[f, dictionary[ch]] = 10.0

    with patch("whisperx.alignment.nltk_load", return_value=nltk.tokenize.PunktSentenceTokenizer()):
        res = align(
            [{"text": f"{word}.", "start": 0.0, "end": 0.8}],
            lambda wf, lengths=None: (logits.unsqueeze(0), None),
            {"language": "tr", "dictionary": dictionary, "type": "torchaudio"},
            torch.zeros(int(0.8 * 16000)),
            "cpu",
            return_char_alignments=True,
        )
    ws = res["word_segments"]
    assert len(ws) == 1 and ws[0]["word"] == "İstanbul."
    chars = res["segments"][0]["chars"]
    assert [c["char"] for c in chars] == list("İstanbul.")
    # Every letter of İstanbul (0..7) gets its own peak timestamp in order
    for idx in range(len(word)):
        assert "start" in chars[idx], f"char {idx} ({chars[idx]['char']}) missing start"
        expected = (4 + idx * 3) * 0.02
        assert chars[idx]["start"] == pytest.approx(expected, abs=0.025)
    assert "start" not in chars[-1]  # trailing "." skipped


def test_distinct_unknown_wildcards_allow_skip_blank():
    dictionary = {"<pad>": 0, "a": 1, "b": 2, "c": 3, "|": 4}

    def _run(text, num_frames):
        logits = torch.full((num_frames, len(dictionary)), -8.0)
        for f in range(num_frames):
            logits[f, 1 + (f % 3)] = 10.0
        with patch("whisperx.alignment.nltk_load", return_value=nltk.tokenize.PunktSentenceTokenizer()):
            return align(
                [{"text": text, "start": 0.0, "end": num_frames * 0.02}],
                lambda wf, lengths=None: (logits.unsqueeze(0), None),
                {"language": "en", "dictionary": dictionary, "type": "torchaudio"},
                torch.zeros(max(400, num_frames * 320)),
                "cpu",
            )["word_segments"]

    # Distinct unknown chars sharing the wildcard column can skip intervening blank
    assert len(_run("123", 3)) == 1
    assert len(_run("$74", 3)) == 1
    assert len(_run("4,9", 3)) == 1
    assert len(_run("αβ", 2)) == 1

    # Identical unknown chars still enforce CTC's repeated-label blank constraint
    assert _run("99", 2) == []
    assert _run("αα", 2) == []
    assert len(_run("99", 3)) == 1


def test_canonical_ctc_aliased_token_ids_bfloat16_and_validation():
    # Aliased in-vocabulary characters sharing token ID 1 must still require a blank
    em2 = torch.log_softmax(torch.tensor([[0.0, 5.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]]), dim=-1)
    assert canonical_ctc_align(em2, [1, 1], ["ё", "е"], blank_id=0, char_labels=["ё", "е"], wildcard_id=3) is None

    em3 = torch.log_softmax(
        torch.tensor([[0.0, 5.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]]),
        dim=-1,
    )
    segs_alias = canonical_ctc_align(em3, [1, 1], ["ё", "е"], blank_id=0, char_labels=["ё", "е"], wildcard_id=3)
    assert segs_alias is not None and segs_alias[0].end <= segs_alias[1].start - 1

    # Distinct wildcard chars sharing wildcard_id=3 may skip the blank
    em2_wc = torch.log_softmax(torch.tensor([[0.0, 0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 5.0]]), dim=-1)
    segs_wc = canonical_ctc_align(em2_wc, [3, 3], ["α", "β"], blank_id=0, char_labels=["α", "β"], wildcard_id=3)
    assert segs_wc is not None and len(segs_wc) == 2

    # bfloat16 emission tensors convert cleanly without crashing
    segs_bf16 = canonical_ctc_align(em2_wc.to(torch.bfloat16), [3, 3], ["α", "β"], blank_id=0, char_labels=["α", "β"], wildcard_id=3)
    assert segs_bf16 is not None and len(segs_bf16) == 2

    # Mismatched optional metadata lengths raise ValueError
    with pytest.raises(ValueError, match="allow_self_loop"):
        canonical_ctc_align(em2_wc, [1, 2], "ab", blank_id=0, allow_self_loop=[True])
    with pytest.raises(ValueError, match="char_labels"):
        canonical_ctc_align(em2_wc, [1, 2], "ab", blank_id=0, char_labels=["a"])


@pytest.mark.skipif(not _HAS_NUMBA, reason="numba not installed")
def test_canonical_ctc_numba_numpy_randomized_parity():
    rng = np.random.default_rng(2026)
    for _ in range(100):
        T = int(rng.integers(5, 45))
        L = int(rng.integers(1, min(15, T // 2 + 1)))
        V = int(rng.integers(4, 16))
        blank_id = int(rng.integers(0, V))
        logits = rng.normal(size=(T, V)).astype(np.float32)
        em = logits - _logsumexp(logits, axis=-1).astype(np.float32)
        tokens = rng.integers(0, V, size=L, dtype=np.int64)
        # Ensure blank never appears as token
        tokens = np.where(tokens == blank_id, (blank_id + 1) % V, tokens)
        S = 2 * L + 1
        state_tok = np.empty(S, dtype=np.int64)
        state_tok[0::2] = blank_id
        state_tok[1::2] = tokens
        self_ok = np.ones(S, dtype=np.bool_)
        for k in range(L):
            if rng.random() < 0.2:
                self_ok[2 * k + 1] = False
        can_skip = np.zeros(S, dtype=np.bool_)
        for k in range(1, L):
            if tokens[k] != tokens[k - 1] or rng.random() < 0.15:
                can_skip[2 * k + 1] = True

        np_path = _canonical_ctc_viterbi_numpy(em, state_tok, self_ok, can_skip, blank_id)
        nb_path, nb_ok = _canonical_ctc_viterbi_core(em, state_tok, self_ok, can_skip, blank_id)
        assert (np_path is not None) == bool(nb_ok)
        if nb_ok:
            np_score = sum(float(em[t, state_tok[np_path[t]]]) for t in range(T))
            nb_score = sum(float(em[t, state_tok[nb_path[t]]]) for t in range(T))
            assert abs(np_score - nb_score) < 1e-4
            assert np.array_equal(np_path, nb_path)


@pytest.mark.skipif(not _HAS_TORCHAUDIO_FA, reason="torchaudio.functional.forced_align not installed")
def test_canonical_ctc_torchaudio_forced_align_randomized_parity():
    rng = np.random.default_rng(1446)
    for _ in range(50):
        T = int(rng.integers(8, 50))
        L = int(rng.integers(1, min(12, T // 2 + 1)))
        V = int(rng.integers(5, 16))
        blank_id = int(rng.integers(0, V))
        logits = torch.from_numpy(rng.normal(size=(T, V)).astype(np.float32))
        em = torch.log_softmax(logits, dim=-1)
        toks = rng.integers(0, V, size=L, dtype=np.int64)
        toks = np.where(toks == blank_id, (blank_id + 1) % V, toks).tolist()

        segs = canonical_ctc_align(em, toks, "x" * L, blank_id=blank_id)
        ta_path, ta_scores = _wx_torchaudio.functional.forced_align(
            em.unsqueeze(0),
            torch.tensor([toks], dtype=torch.int64),
            blank=blank_id,
        )
        assert segs is not None
        ta_total = float(ta_scores[0].sum().item())
        # Recompute Viterbi total score from canonical path
        S = 2 * L + 1
        state_tok = np.array([blank_id if s % 2 == 0 else toks[(s - 1) // 2] for s in range(S)], dtype=np.int64)
        self_ok = np.ones(S, dtype=np.bool_)
        can_skip = np.array([False] + [((s % 2 == 1) and s >= 3 and toks[(s - 1) // 2] != toks[(s - 3) // 2]) for s in range(1, S)], dtype=np.bool_)
        c_path = _canonical_ctc_viterbi_numpy(em.numpy(), state_tok, self_ok, can_skip, blank_id)
        c_total = sum(float(em[t, state_tok[c_path[t]]]) for t in range(T))
        assert abs(c_total - ta_total) < 1e-4
