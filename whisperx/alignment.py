"""
Forced Alignment with Whisper
C. Max Bain
"""
from dataclasses import dataclass
from typing import Iterable, Optional, Union, List
import unicodedata

import numpy as np
import pandas as pd
import torch
try:
    import torchaudio
except Exception:  # broken installs (missing native libs, ABI mismatch) should
    torchaudio = None  # degrade to the HuggingFace path, not crash the import
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


def _safe_njit(**kwargs):
    """Decorator that falls back to in-memory JIT (cache=False) if the filesystem is read-only."""
    def decorator(fn):
        try:
            return njit(cache=True, **kwargs)(fn)
        except RuntimeError:
            # Fallback for AWS Lambda, read-only Docker containers, and NixOS
            return njit(cache=False, **kwargs)(fn)
    return decorator

from whisperx.audio import SAMPLE_RATE, load_audio
from whisperx.utils import interpolate_nans, PUNKT_LANGUAGES
from whisperx.schema import (
    AlignedTranscriptionResult,
    SingleSegment,
    SingleAlignedSegment,
    SingleWordSegment,
    SegmentData,
    ProgressCallback,
)
import nltk
from nltk.data import load as nltk_load
from whisperx.log_utils import get_logger

logger = get_logger(__name__)

LANGUAGES_WITHOUT_SPACES = ["ja", "zh"]

DEFAULT_ALIGN_MODELS_TORCH = {
    "en": "WAV2VEC2_ASR_BASE_960H",
    "fr": "VOXPOPULI_ASR_BASE_10K_FR",
    "de": "VOXPOPULI_ASR_BASE_10K_DE",
    "es": "VOXPOPULI_ASR_BASE_10K_ES",
    "it": "VOXPOPULI_ASR_BASE_10K_IT",
}

# Hugging Face equivalents of the torchaudio.pipelines checkpoints.
# torchaudio has no Linux aarch64 wheels (Ascend/Kunpeng ARM etc. cannot install
# it), so fall back to these HF models to keep forced alignment available.
TORCHAUDIO_PIPELINE_TO_HF = {
    "WAV2VEC2_ASR_BASE_960H": "facebook/wav2vec2-base-960h",
    "VOXPOPULI_ASR_BASE_10K_FR": "facebook/wav2vec2-base-10k-voxpopuli-fr",
    "VOXPOPULI_ASR_BASE_10K_DE": "facebook/wav2vec2-base-10k-voxpopuli-de",
    "VOXPOPULI_ASR_BASE_10K_ES": "facebook/wav2vec2-base-10k-voxpopuli-es",
    "VOXPOPULI_ASR_BASE_10K_IT": "facebook/wav2vec2-base-10k-voxpopuli-it",
}

DEFAULT_ALIGN_MODELS_HF = {
    "ja": "jonatasgrosman/wav2vec2-large-xlsr-53-japanese",
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    "nl": "jonatasgrosman/wav2vec2-large-xlsr-53-dutch",
    "uk": "Yehor/wav2vec2-xls-r-300m-uk-with-small-lm",
    "pt": "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
    "ar": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    "cs": "comodoro/wav2vec2-xls-r-300m-cs-250",
    "ru": "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
    "pl": "jonatasgrosman/wav2vec2-large-xlsr-53-polish",
    "hu": "jonatasgrosman/wav2vec2-large-xlsr-53-hungarian",
    "fi": "jonatasgrosman/wav2vec2-large-xlsr-53-finnish",
    "fa": "jonatasgrosman/wav2vec2-large-xlsr-53-persian",
    "el": "jonatasgrosman/wav2vec2-large-xlsr-53-greek",
    "tr": "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish",
    "da": "saattrupdan/wav2vec2-xls-r-300m-ftspeech",
    "he": "imvladikon/wav2vec2-xls-r-300m-hebrew",
    "vi": 'nguyenvulebinh/wav2vec2-base-vi-vlsp2020',
    "ko": "kresnik/wav2vec2-large-xlsr-korean",
    "ur": "kingabzpro/wav2vec2-large-xls-r-300m-Urdu",
    "te": "anuragshas/wav2vec2-large-xlsr-53-telugu",
    "hi": "theainerd/Wav2Vec2-large-xlsr-hindi",
    "ca": "softcatala/wav2vec2-large-xlsr-catala",
    "ml": "gvs/wav2vec2-large-xlsr-malayalam",
    "no": "NbAiLab/nb-wav2vec2-1b-bokmaal-v2",
    "nn": "NbAiLab/nb-wav2vec2-1b-nynorsk",
    "sk": "comodoro/wav2vec2-xls-r-300m-sk-cv8",
    "sl": "anton-l/wav2vec2-large-xlsr-53-slovenian",
    "hr": "classla/wav2vec2-xls-r-parlaspeech-hr",
    "ro": "gigant/romanian-wav2vec2",
    "eu": "stefan-it/wav2vec2-large-xlsr-53-basque",
    "gl": "ifrz/wav2vec2-large-xlsr-galician",
    "ka": "xsway/wav2vec2-large-xlsr-georgian",
    "lv": "jimregan/wav2vec2-large-xlsr-latvian-cv",
    "tl": "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official",
    "sv": "KBLab/wav2vec2-large-voxrex-swedish",
    "id": "cahya/wav2vec2-large-xlsr-indonesian",
}


def load_align_model(language_code: str, device: str, model_name: Optional[str] = None, model_dir=None, model_cache_only: bool = False):
    if model_name is None:
        # use default model
        if language_code in DEFAULT_ALIGN_MODELS_TORCH:
            model_name = DEFAULT_ALIGN_MODELS_TORCH[language_code]
        elif language_code in DEFAULT_ALIGN_MODELS_HF:
            model_name = DEFAULT_ALIGN_MODELS_HF[language_code]
        else:
            logger.error(f"No default alignment model for language: {language_code}. "
                         f"Please find a wav2vec2.0 model finetuned on this language at https://huggingface.co/models, "
                         f"then pass the model name via --align_model [MODEL_NAME]")
            raise ValueError(f"No default align-model for language: {language_code}")

    if torchaudio is not None and model_name in torchaudio.pipelines.__all__:
        pipeline_type = "torchaudio"
        bundle = torchaudio.pipelines.__dict__[model_name]
        align_model = bundle.get_model(dl_kwargs={"model_dir": model_dir}).to(device)
        labels = bundle.get_labels()
        align_dictionary = {c.lower(): i for i, c in enumerate(labels)}
    else:
        # When torchaudio is unavailable, map torchaudio.pipelines model names
        # to their equivalent HF checkpoints.
        if torchaudio is None and model_name in TORCHAUDIO_PIPELINE_TO_HF:
            model_name = TORCHAUDIO_PIPELINE_TO_HF[model_name]
        try:
            processor = Wav2Vec2Processor.from_pretrained(model_name, cache_dir=model_dir, local_files_only=model_cache_only)
            align_model = Wav2Vec2ForCTC.from_pretrained(model_name, cache_dir=model_dir, local_files_only=model_cache_only)
        except Exception as e:
            print(e)
            print(f"Error loading model from huggingface, check https://huggingface.co/models for finetuned wav2vec2.0 models")
            raise ValueError(f'The chosen align_model "{model_name}" could not be found in huggingface (https://huggingface.co/models) or torchaudio (https://pytorch.org/audio/stable/pipelines.html#id14)')
        pipeline_type = "huggingface"
        align_model = align_model.to(device)
        labels = processor.tokenizer.get_vocab()
        align_dictionary = {char.lower(): code for char,code in processor.tokenizer.get_vocab().items()}

    align_metadata = {"language": language_code, "dictionary": align_dictionary, "type": pipeline_type}

    return align_model, align_metadata


def align(
    transcript: Iterable[SingleSegment],
    model: torch.nn.Module,
    align_model_metadata: dict,
    audio: Union[str, np.ndarray, torch.Tensor],
    device: str,
    interpolate_method: str = "nearest",
    return_char_alignments: bool = False,
    print_progress: bool = False,
    combined_progress: bool = False,
    progress_callback: ProgressCallback = None,
) -> AlignedTranscriptionResult:
    """
    Align phoneme recognition predictions to known transcription.
    """

    if not torch.is_tensor(audio):
        if isinstance(audio, str):
            audio = load_audio(audio)
        audio = torch.from_numpy(audio)
    if len(audio.shape) == 1:
        audio = audio.unsqueeze(0)

    MAX_DURATION = audio.shape[1] / SAMPLE_RATE

    model_dictionary = align_model_metadata["dictionary"]
    model_lang = align_model_metadata["language"]
    model_type = align_model_metadata["type"]

    # Use language-specific Punkt model if available otherwise we fallback to English.
    punkt_lang = PUNKT_LANGUAGES.get(model_lang, 'english')
    try:
        sentence_splitter = nltk_load(f'tokenizers/punkt_tab/{punkt_lang}.pickle')
    except LookupError as e:
        logger.info("Downloading NLTK punkt_tab data for sentence splitting...")
        if not nltk.download('punkt_tab', quiet=True):
            raise RuntimeError(
                "Failed to download NLTK 'punkt_tab' data, which is required for sentence splitting. "
                "Check your network connection, or install it manually with: python -m nltk.downloader punkt_tab"
            ) from e
        sentence_splitter = nltk_load(f'tokenizers/punkt_tab/{punkt_lang}.pickle')

    # 1. Preprocess to keep only characters in dictionary
    total_segments = len(transcript)
    # Store temporary processing values
    segment_data: dict[int, SegmentData] = {}
    for sdx, segment in enumerate(transcript):
        # strip spaces at beginning / end, but keep track of the amount.
        if print_progress:
            base_progress = ((sdx + 1) / total_segments) * 100
            percent_complete = (50 + base_progress / 2) if combined_progress else base_progress
            print(f"Progress: {percent_complete:.2f}%...")

        num_leading = len(segment["text"]) - len(segment["text"].lstrip())
        num_trailing = len(segment["text"]) - len(segment["text"].rstrip())
        text = segment["text"]
        end_pos = len(text) - num_trailing - 1

        # Identify trailing out-of-vocabulary Unicode punctuation at segment end.
        # Skipping it prevents the final character from bridging across omitted
        # trailing speech or silence to satisfy a silent punctuation token.
        trailing_punct_start = end_pos + 1
        while (
            trailing_punct_start > num_leading
            and unicodedata.category(text[trailing_punct_start - 1]).startswith("P")
            and text[trailing_punct_start - 1].lower() not in model_dictionary
        ):
            trailing_punct_start -= 1

        # split into words
        if model_lang not in LANGUAGES_WITHOUT_SPACES:
            per_word = text.split(" ")
        else:
            per_word = text

        clean_char: list[str] = []
        clean_cdx: list[int] = []
        allow_self_loop: list[bool] = []
        for cdx, char in enumerate(text):
            # ignore whitespace at beginning and end of transcript
            if cdx < num_leading or cdx > end_pos:
                continue

            char_ = char.lower()
            # wav2vec2 models use "|" character to represent spaces
            if model_lang not in LANGUAGES_WITHOUT_SPACES:
                char_ = char_.replace(" ", "|")

            if char_ in model_dictionary.keys():
                clean_char.append(char_)
                clean_cdx.append(cdx)
                allow_self_loop.append(True)
            elif char_ not in (" ", "|"):
                # Handle Unicode lowercase expansion (e.g., Turkish "İ".lower() == "i\u0307")
                # while keeping a strict 1-token-per-entry invariant linked to original cdx.
                for sub in char_:
                    if sub in model_dictionary.keys():
                        clean_char.append(sub)
                        clean_cdx.append(cdx)
                        allow_self_loop.append(True)
                    elif sub in (" ", "|"):
                        continue
                    elif unicodedata.category(sub).startswith("M"):
                        # Skip unmodeled combining marks produced by lowercase expansion.
                        continue
                    elif unicodedata.category(sub).startswith("P"):
                        if cdx >= trailing_punct_start:
                            continue
                        # Mid-segment OOV punctuation wildcard: restrict to 1 frame
                        # (no self-loop) so it cannot absorb omitted speech spans.
                        clean_char.append(sub)
                        clean_cdx.append(cdx)
                        allow_self_loop.append(False)
                    else:
                        # unknown char (digit, symbol, foreign script) — full wildcard
                        clean_char.append(sub)
                        clean_cdx.append(cdx)
                        allow_self_loop.append(True)

        clean_wdx = list(range(len(per_word)))

        sentence_spans = list(sentence_splitter.span_tokenize(text))

        segment_data[sdx] = {
            "clean_char": clean_char,
            "clean_cdx": clean_cdx,
            "clean_wdx": clean_wdx,
            "sentence_spans": sentence_spans,
            "allow_self_loop": allow_self_loop,
        }

    aligned_segments: List[SingleAlignedSegment] = []

    # 2. Get prediction matrix from alignment model & align
    for sdx, segment in enumerate(transcript):

        t1 = segment["start"]
        t2 = segment["end"]
        text = segment["text"]
        avg_logprob = segment.get("avg_logprob")

        aligned_seg: SingleAlignedSegment = {
            "start": t1,
            "end": t2,
            "text": text,
            "words": [],
            "chars": None,
        }

        if avg_logprob is not None:
            aligned_seg["avg_logprob"] = avg_logprob

        if return_char_alignments:
            aligned_seg["chars"] = []

        # check we can align
        if len(segment_data[sdx]["clean_char"]) == 0:
            logger.warning(f'Failed to align segment ("{segment["text"]}"): no characters in this segment found in model dictionary, resorting to original')
            aligned_segments.append(aligned_seg)
            continue

        if t1 >= MAX_DURATION:
            logger.warning(f'Failed to align segment ("{segment["text"]}"): original start time longer than audio duration, skipping')
            aligned_segments.append(aligned_seg)
            continue

        clean_chars = segment_data[sdx]["clean_char"]
        f1 = int(t1 * SAMPLE_RATE)
        f2 = int(t2 * SAMPLE_RATE)

        # TODO: Probably can get some speedup gain with batched inference here
        waveform_segment = audio[:, f1:f2]
        # Handle the minimum input length for wav2vec2 models
        if waveform_segment.shape[-1] < 400:
            lengths = torch.as_tensor([waveform_segment.shape[-1]]).to(device)
            waveform_segment = torch.nn.functional.pad(
                waveform_segment, (0, 400 - waveform_segment.shape[-1])
            )
        else:
            lengths = None

        with torch.inference_mode():
            if model_type == "torchaudio":
                emissions, _ = model(waveform_segment.to(device), lengths=lengths)
            elif model_type == "huggingface":
                emissions = model(waveform_segment.to(device)).logits
            else:
                raise NotImplementedError(f"Align model of type {model_type} not supported.")
            emissions = torch.log_softmax(emissions, dim=-1)

        emission = emissions[0].cpu().detach()

        blank_id = 0
        for char, code in model_dictionary.items():
            if char == '[pad]' or char == '<pad>':
                blank_id = code

        # Build tokens, mapping unknown chars to a wildcard column
        has_wildcard = any(c not in model_dictionary for c in clean_chars)
        wildcard_id: Optional[int] = None
        if has_wildcard:
            # Extend emission with a wildcard column: max non-blank score per frame
            non_blank_mask = torch.ones(emission.size(1), dtype=torch.bool)
            non_blank_mask[blank_id] = False
            wildcard_col = emission[:, non_blank_mask].max(dim=1).values
            emission = torch.cat([emission, wildcard_col.unsqueeze(1)], dim=1)
            wildcard_id = emission.size(1) - 1
            tokens = [model_dictionary.get(c, wildcard_id) for c in clean_chars]
        else:
            tokens = [model_dictionary[c] for c in clean_chars]

        allow_self_loop = segment_data[sdx]["allow_self_loop"]
        char_segments = canonical_ctc_align(
            emission,
            tokens,
            clean_chars,
            blank_id=blank_id,
            allow_self_loop=allow_self_loop,
            char_labels=clean_chars,
            wildcard_id=wildcard_id,
        )

        if char_segments is None:
            logger.warning(f'Failed to align segment ("{segment["text"]}"): backtrack failed, resorting to original')
            aligned_segments.append(aligned_seg)
            continue

        num_frames = emission.size(0)
        duration = t2 - t1
        ratio = duration * waveform_segment.size(0) / num_frames

        # assign timestamps to aligned characters (group multi-token Unicode expansions by cdx)
        cdx_to_segs: dict[int, list[Segment]] = {}
        for i, c in enumerate(segment_data[sdx]["clean_cdx"]):
            cdx_to_segs.setdefault(c, []).append(char_segments[i])
        char_segments_arr = []
        word_idx = 0
        for cdx, char in enumerate(text):
            start, end, score = None, None, None
            frame_start, frame_end = None, None
            if cdx in cdx_to_segs:
                segs_for_cdx = cdx_to_segs[cdx]
                frame_start = min(s.start for s in segs_for_cdx)
                frame_end = max(s.end for s in segs_for_cdx)
                start = round(frame_start * ratio + t1, 3)
                end = round(frame_end * ratio + t1, 3)
                score = round(sum(s.score for s in segs_for_cdx) / len(segs_for_cdx), 3)

            char_segments_arr.append(
                {
                    "char": char,
                    "start": start,
                    "end": end,
                    "score": score,
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "word-idx": word_idx,
                }
            )

            # increment word_idx, nltk word tokenization would probably be more robust here, but us space for now...
            if model_lang in LANGUAGES_WITHOUT_SPACES:
                word_idx += 1
            elif cdx == len(text) - 1 or text[cdx+1] == " ":
                word_idx += 1

        char_segments_arr = pd.DataFrame(char_segments_arr)

        # Compute utterance-local adaptive midpoint cap from internal char transitions
        # (zero hardcoded millisecond constants; prevents stretching across long pauses)
        # and collect per-word token frame bounds in a single groupby pass.
        internal_gaps = []
        word_frame_bounds: dict[int, tuple[int, int]] = {}
        for w_id, wdf in char_segments_arr.groupby("word-idx", sort=True):
            aligned_w = wdf[wdf["frame_start"].notna() & (wdf["char"] != " ")]
            if len(aligned_w) == 0:
                continue
            fs = aligned_w["frame_start"].to_numpy(dtype=np.int64)
            fe = aligned_w["frame_end"].to_numpy(dtype=np.int64)
            word_frame_bounds[int(w_id)] = (int(fs.min()), int(fe.max()))
            if len(fs) >= 2:
                gaps = fs[1:] - fe[:-1]
                internal_gaps.extend(gaps[gaps >= 0].tolist())
        gap_cap = max(1.0, float(np.percentile(internal_gaps, 90)) + 1.0) if internal_gaps else 1.0

        # Allocate inter-word blank gaps symmetrically up to gap_cap per side
        ordered_wids = sorted(word_frame_bounds.keys())
        word_adj_times: dict[int, tuple[float, float]] = {}
        for pos, w_id in enumerate(ordered_wids):
            f_s, f_e = word_frame_bounds[w_id]
            prev_fe = word_frame_bounds[ordered_wids[pos - 1]][1] if pos > 0 else 0
            nxt_fs = word_frame_bounds[ordered_wids[pos + 1]][0] if pos + 1 < len(ordered_wids) else num_frames
            d_left = min(max(0, f_s - prev_fe) / 2.0, gap_cap)
            d_right = min(max(0, nxt_fs - f_e) / 2.0, gap_cap)
            word_adj_times[w_id] = (
                round((f_s - d_left) * ratio + t1, 3),
                round((f_e + d_right) * ratio + t1, 3),
            )

        aligned_subsegments = []
        # assign sentence_idx to each character index
        char_segments_arr["sentence-idx"] = None
        for sdx2, (sstart, send) in enumerate(segment_data[sdx]["sentence_spans"]):
            curr_chars = char_segments_arr.loc[(char_segments_arr.index >= sstart) & (char_segments_arr.index <= send)]
            char_segments_arr.loc[(char_segments_arr.index >= sstart) & (char_segments_arr.index <= send), "sentence-idx"] = sdx2

            sentence_text = text[sstart:send]
            sentence_words = []

            for word_idx in curr_chars["word-idx"].unique():
                word_chars = curr_chars.loc[curr_chars["word-idx"] == word_idx]
                word_text = "".join(word_chars["char"].tolist()).strip()
                if len(word_text) == 0:
                    continue

                # dont use space character for alignment
                word_chars = word_chars[word_chars["char"] != " "]

                word_score = round(word_chars["score"].mean(), 3)
                word_segment = {"word": word_text}

                w_id_int = int(word_idx)
                if w_id_int in word_adj_times:
                    word_segment["start"], word_segment["end"] = word_adj_times[w_id_int]
                else:
                    word_start = word_chars["start"].min()
                    word_end = word_chars["end"].max()
                    if not np.isnan(word_start):
                        word_segment["start"] = word_start
                    if not np.isnan(word_end):
                        word_segment["end"] = word_end
                if not np.isnan(word_score):
                    word_segment["score"] = word_score

                sentence_words.append(word_segment)

            # Interpolate timestamps for words with no alignable characters
            if sentence_words:
                _starts = pd.Series([w.get("start", np.nan) for w in sentence_words])
                _ends = pd.Series([w.get("end", np.nan) for w in sentence_words])
                if _starts.isna().any() and _starts.notna().any():
                    _starts = interpolate_nans(_starts, method=interpolate_method)
                    _ends = interpolate_nans(_ends, method=interpolate_method)
                    for i, w in enumerate(sentence_words):
                        if "start" not in w and pd.notna(_starts.iloc[i]):
                            w["start"] = _starts.iloc[i]
                        if "end" not in w and pd.notna(_ends.iloc[i]):
                            w["end"] = _ends.iloc[i]

            aligned_sw_starts = [w["start"] for w in sentence_words if "start" in w]
            aligned_sw_ends = [w["end"] for w in sentence_words if "end" in w]
            sentence_start = min(aligned_sw_starts) if aligned_sw_starts else curr_chars["start"].min()
            end_chars = curr_chars[curr_chars["char"] != ' ']
            sentence_end = max(aligned_sw_ends) if aligned_sw_ends else end_chars["end"].max()

            subsegment = {
                "text": sentence_text,
                "start": sentence_start,
                "end": sentence_end,
                "words": sentence_words,
            }
            if avg_logprob is not None:
                subsegment["avg_logprob"] = avg_logprob
            aligned_subsegments.append(subsegment)

            if return_char_alignments:
                curr_chars = curr_chars[["char", "start", "end", "score"]]
                curr_chars.fillna(-1, inplace=True)
                curr_chars = curr_chars.to_dict("records")
                curr_chars = [{key: val for key, val in char.items() if val != -1} for char in curr_chars]
                aligned_subsegments[-1]["chars"] = curr_chars

        aligned_subsegments = pd.DataFrame(aligned_subsegments)
        aligned_subsegments["start"] = interpolate_nans(aligned_subsegments["start"], method=interpolate_method)
        aligned_subsegments["end"] = interpolate_nans(aligned_subsegments["end"], method=interpolate_method)
        # concatenate sentences with same timestamps
        agg_dict = {"text": " ".join, "words": "sum"}
        if model_lang in LANGUAGES_WITHOUT_SPACES:
            agg_dict["text"] = "".join
        if return_char_alignments:
            agg_dict["chars"] = "sum"
        if avg_logprob is not None:
            agg_dict["avg_logprob"] = "first"
        aligned_subsegments= aligned_subsegments.groupby(["start", "end"], as_index=False).agg(agg_dict)
        aligned_subsegments = aligned_subsegments.to_dict('records')
        if progress_callback is not None:
            progress_callback(((sdx + 1) / total_segments) * 100)

        aligned_segments += aligned_subsegments

    # create word_segments list
    word_segments: List[SingleWordSegment] = []
    for segment in aligned_segments:
        word_segments += segment["words"]

    return {"segments": aligned_segments, "word_segments": word_segments}

"""
source: https://pytorch.org/tutorials/intermediate/forced_alignment_with_torchaudio_tutorial.html
"""


@dataclass
class Point:
    token_index: int
    time_index: int
    score: float


if _HAS_NUMBA:
    @_safe_njit()
    def _canonical_ctc_viterbi_core(emission, state_tok, self_loop_ok, can_skip, blank_id):
        """Rolling float32 canonical 2L+1 CTC Viterbi with compact uint8 backpointers.

        Backpointer codes: 0 = stay (s), 1 = advance (s-1), 2 = skip blank (s-2).
        """
        num_frame = emission.shape[0]
        num_states = state_tok.shape[0]
        neg_inf = np.float32(-1e30)

        prev = np.full(num_states, neg_inf, dtype=np.float32)
        curr = np.empty(num_states, dtype=np.float32)
        bp = np.zeros((num_frame, num_states), dtype=np.uint8)

        prev[0] = emission[0, blank_id]
        if num_states > 1:
            prev[1] = emission[0, state_tok[1]]

        for t in range(1, num_frame):
            for s in range(num_states):
                best = neg_inf
                choice = np.uint8(0)
                if self_loop_ok[s]:
                    best = prev[s]
                    choice = np.uint8(0)
                if s >= 1:
                    adv = prev[s - 1]
                    if adv > best:
                        best = adv
                        choice = np.uint8(1)
                if s >= 2 and can_skip[s]:
                    skp = prev[s - 2]
                    if skp > best:
                        best = skp
                        choice = np.uint8(2)
                curr[s] = best + emission[t, state_tok[s]]
                bp[t, s] = choice
            # Swap rolling buffers without allocation
            tmp = prev
            prev = curr
            curr = tmp

        end_state = num_states - 1
        if prev[num_states - 2] > prev[num_states - 1]:
            end_state = num_states - 2
        if prev[end_state] <= np.float32(-5e29):
            return np.empty(0, dtype=np.int64), False

        path_s = np.empty(num_frame, dtype=np.int64)
        s = end_state
        for t in range(num_frame - 1, -1, -1):
            path_s[t] = s
            if t > 0:
                s -= int(bp[t, s])
        return path_s, True


def _canonical_ctc_viterbi_numpy(
    emission_np: np.ndarray,
    state_tok: np.ndarray,
    self_loop_ok: np.ndarray,
    can_skip: np.ndarray,
    blank_id: int,
) -> Optional[np.ndarray]:
    """Vectorized float32 rolling-buffer fallback matching the Numba core exactly."""
    num_frame = emission_np.shape[0]
    num_states = state_tok.shape[0]
    neg_inf = np.float32(-1e30)

    prev = np.full(num_states, neg_inf, dtype=np.float32)
    curr = np.empty(num_states, dtype=np.float32)
    bp = np.zeros((num_frame, num_states), dtype=np.uint8)

    prev[0] = emission_np[0, blank_id]
    if num_states > 1:
        prev[1] = emission_np[0, state_tok[1]]

    idx_skip = np.nonzero(can_skip)[0]
    idx_no_stay = np.nonzero(~self_loop_ok)[0]
    has_no_stay = idx_no_stay.size > 0
    has_skip = idx_skip.size > 0

    for t in range(1, num_frame):
        np.copyto(curr, prev)
        if has_no_stay:
            curr[idx_no_stay] = neg_inf
        bp_t = bp[t]
        # Candidate 1: advance s-1 -> s
        adv = prev[:-1]
        m1 = adv > curr[1:]
        curr[1:][m1] = adv[m1]
        bp_t[1:][m1] = 1
        # Candidate 2: skip blank s-2 -> s (odd states permitted by can_skip)
        if has_skip:
            skp = prev[idx_skip - 2]
            m2 = skp > curr[idx_skip]
            sel = idx_skip[m2]
            curr[sel] = skp[m2]
            bp_t[sel] = 2
        curr += emission_np[t, state_tok]
        prev, curr = curr, prev

    end_state = num_states - 1
    if prev[num_states - 2] > prev[num_states - 1]:
        end_state = num_states - 2
    if prev[end_state] <= np.float32(-5e29):
        return None

    path_s = np.empty(num_frame, dtype=np.int64)
    s = end_state
    for t in range(num_frame - 1, -1, -1):
        path_s[t] = s
        if t > 0:
            s -= int(bp[t, s])
    return path_s


def canonical_ctc_align(
    emission: torch.Tensor,
    tokens: list[int],
    transcript: Union[str, list[str]],
    blank_id: int = 0,
    allow_self_loop: Optional[list[bool]] = None,
    char_labels: Optional[list[str]] = None,
    wildcard_id: Optional[int] = None,
) -> Optional[list["Segment"]]:
    """Align tokens using canonical 2L+1 CTC Viterbi forced alignment (Graves 2006).

    Uses rolling float32 DP score buffers (O(L) memory) and compact uint8
    backpointers (1 byte/cell). When char_labels is provided, repeated-label
    blank constraints use original character identity for wildcard tokens
    (or all tokens when wildcard_id is None) so distinct unknown characters
    sharing the wildcard column can skip the intervening blank without
    relaxing the blank constraint on aliased in-vocabulary token IDs.
    Returns one Segment per token spanning strictly its non-blank token-state
    frames, or None if no valid alignment exists.
    """
    num_tokens = len(tokens)
    num_frame = emission.size(0)
    if num_tokens == 0 or num_frame < num_tokens:
        return None
    if allow_self_loop is not None and len(allow_self_loop) != num_tokens:
        raise ValueError(
            f"allow_self_loop length ({len(allow_self_loop)}) must match tokens length ({num_tokens})"
        )
    if char_labels is not None and len(char_labels) != num_tokens:
        raise ValueError(
            f"char_labels length ({len(char_labels)}) must match tokens length ({num_tokens})"
        )

    num_states = 2 * num_tokens + 1
    em_np = emission.detach().cpu().to(torch.float32).numpy()
    tokens_np = np.asarray(tokens, dtype=np.int64)

    state_tok = np.empty(num_states, dtype=np.int64)
    state_tok[0::2] = blank_id
    state_tok[1::2] = tokens_np

    self_loop_ok = np.ones(num_states, dtype=np.bool_)
    if allow_self_loop is not None:
        for k, ok in enumerate(allow_self_loop):
            if not ok:
                self_loop_ok[2 * k + 1] = False

    can_skip = np.zeros(num_states, dtype=np.bool_)
    for k in range(1, num_tokens):
        if tokens_np[k] != tokens_np[k - 1]:
            can_skip[2 * k + 1] = True
        elif char_labels is not None and (wildcard_id is None or tokens_np[k] == wildcard_id):
            can_skip[2 * k + 1] = char_labels[k] != char_labels[k - 1]

    if _HAS_NUMBA:
        path_s, ok = _canonical_ctc_viterbi_core(em_np, state_tok, self_loop_ok, can_skip, blank_id)
        if not ok:
            return None
    else:
        path_s = _canonical_ctc_viterbi_numpy(em_np, state_tok, self_loop_ok, can_skip, blank_id)
        if path_s is None:
            return None

    segments: list[Optional[Segment]] = [None] * num_tokens
    i = 0
    while i < num_frame:
        st = int(path_s[i])
        j = i + 1
        while j < num_frame and path_s[j] == st:
            j += 1
        if st % 2 == 1:
            k = (st - 1) // 2
            score = float(np.mean(np.exp(em_np[i:j, tokens_np[k]])))
            segments[k] = Segment(transcript[k], i, j, score)
        i = j

    if any(seg is None for seg in segments):
        return None
    return segments  # type: ignore[return-value]


# get_trellis/backtrack below are JIT-compiled with numba when available: the DP
# recurrence is a ~num_frame-iteration Python loop that dominated alignment time
# (profiling showed trellis+backtrack at ~62% of total align() time, versus ~14%
# for the actual GPU wav2vec2 forward pass). Compiling the identical recurrence
# removes the per-iteration Python-interpreter overhead; validated bit-identical
# output against the original pure-Python version across 37 real segments, ~140x faster.
if _HAS_NUMBA:
    @_safe_njit()
    def _get_trellis_core(emission, tokens, blank_id):
        num_frame = emission.shape[0]
        num_tokens = tokens.shape[0]

        # Trellis has extra dimensions for both time axis and tokens.
        # The extra dim for tokens represents <SoS> (start-of-sentence)
        # The extra dim for time axis is for simplification of the code.
        trellis = np.empty((num_frame + 1, num_tokens + 1), dtype=np.float32)
        trellis[0, 0] = 0.0
        trellis[1:, 0] = np.cumsum(emission[:, blank_id])
        trellis[0, -num_tokens:] = -np.inf
        trellis[-num_tokens:, 0] = np.inf

        for t in range(num_frame):
            for j in range(1, num_tokens + 1):
                # Score for staying at the same token
                stay = trellis[t, j] + emission[t, blank_id]
                # Score for changing to the next token
                change = trellis[t, j - 1] + emission[t, tokens[j - 1]]
                trellis[t + 1, j] = stay if stay > change else change
        return trellis

    @_safe_njit()
    def _backtrack_core(trellis, emission, tokens, blank_id):
        # Note:
        # j and t are indices for trellis, which has extra dimensions
        # for time and tokens at the beginning.
        # When referring to time frame index `T` in trellis,
        # the corresponding index in emission is `T-1`.
        # Similarly, when referring to token index `J` in trellis,
        # the corresponding index in transcript is `J-1`.
        j = trellis.shape[1] - 1
        t_start = np.argmax(trellis[:, j])

        path_tok = np.empty(t_start, dtype=np.int64)
        path_time = np.empty(t_start, dtype=np.int64)
        path_score = np.empty(t_start, dtype=np.float32)
        n = 0
        ok = False
        t = t_start
        while t > 0:
            # 1. Figure out if the current position was stay or change
            # Score for token staying the same from time frame J-1 to T.
            stayed = trellis[t - 1, j] + emission[t - 1, blank_id]
            # Score for token changing from C-1 at T-1 to J at T.
            changed = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]
            if changed > stayed:
                lbl = tokens[j - 1]
            else:
                lbl = blank_id
            # 2. Store the path with frame-wise probability.
            prob = np.exp(emission[t - 1, lbl])
            # Return token index and time index in non-trellis coordinate.
            path_tok[n] = j - 1
            path_time[n] = t - 1
            path_score[n] = prob
            n += 1
            # 3. Update the token
            if changed > stayed:
                j -= 1
                if j == 0:
                    ok = True
                    break
            t -= 1
        return path_tok[:n][::-1].copy(), path_time[:n][::-1].copy(), path_score[:n][::-1].copy(), ok


def get_trellis(emission, tokens, blank_id=0):
    if _HAS_NUMBA:
        emission_np = emission.detach().cpu().numpy().astype(np.float32)
        tokens_np = np.asarray(tokens, dtype=np.int64)
        trellis_np = _get_trellis_core(emission_np, tokens_np, blank_id)
        return torch.from_numpy(trellis_np)

    # Fallback: Native PyTorch (when Numba is not installed)
    num_frame = emission.size(0)
    num_tokens = len(tokens)
    trellis = torch.empty((num_frame + 1, num_tokens + 1))
    trellis[0, 0] = 0
    trellis[1:, 0] = torch.cumsum(emission[:, blank_id], 0)
    trellis[0, -num_tokens:] = -float("inf")
    trellis[-num_tokens:, 0] = float("inf")

    for t in range(num_frame):
        trellis[t + 1, 1:] = torch.maximum(
            # Score for staying at the same token
            trellis[t, 1:] + emission[t, blank_id],
            # Score for changing to the next token
            trellis[t, :-1] + emission[t, tokens],
        )
    return trellis


def backtrack(trellis, emission, tokens, blank_id=0):
    if _HAS_NUMBA:
        trellis_np = trellis.numpy() if torch.is_tensor(trellis) else trellis
        emission_np = (
            emission.detach().cpu().numpy().astype(np.float32)
            if torch.is_tensor(emission)
            else emission
        )
        tokens_np = np.asarray(tokens, dtype=np.int64)
        path_tok, path_time, path_score, ok = _backtrack_core(
            trellis_np, emission_np, tokens_np, blank_id
        )
        if not ok:
            return None
        return [Point(int(a), int(b), float(c)) for a, b, c in zip(path_tok, path_time, path_score)]

    # Fallback: Native PyTorch (when Numba is not installed)
    j = trellis.size(1) - 1
    t_start = torch.argmax(trellis[:, j]).item()

    path = []
    for t in range(t_start, 0, -1):
        stayed = trellis[t - 1, j] + emission[t - 1, blank_id]
        changed = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]
        prob = emission[t - 1, tokens[j - 1] if changed > stayed else blank_id].exp().item()
        path.append(Point(j - 1, t - 1, prob))
        if changed > stayed:
            j -= 1
            if j == 0:
                break
    else:
        return None

    return path[::-1]


# Merge the labels
@dataclass
class Segment:
    label: str
    start: int
    end: int
    score: float

    def __repr__(self):
        return f"{self.label}\t({self.score:4.2f}): [{self.start:5d}, {self.end:5d})"

    @property
    def length(self):
        return self.end - self.start

def merge_repeats(path, transcript):
    i1, i2 = 0, 0
    segments = []
    while i1 < len(path):
        while i2 < len(path) and path[i1].token_index == path[i2].token_index:
            i2 += 1
        score = sum(path[k].score for k in range(i1, i2)) / (i2 - i1)
        segments.append(
            Segment(
                transcript[path[i1].token_index],
                path[i1].time_index,
                path[i2 - 1].time_index + 1,
                score,
            )
        )
        i1 = i2
    return segments

def merge_words(segments, separator="|"):
    words = []
    i1, i2 = 0, 0
    while i1 < len(segments):
        if i2 >= len(segments) or segments[i2].label == separator:
            if i1 != i2:
                segs = segments[i1:i2]
                word = "".join([seg.label for seg in segs])
                score = sum(seg.score * seg.length for seg in segs) / sum(seg.length for seg in segs)
                words.append(Segment(word, segments[i1].start, segments[i2 - 1].end, score))
            i1 = i2 + 1
            i2 = i1
        else:
            i2 += 1
    return words
