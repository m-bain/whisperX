"""Alignment with Ciada (https://github.com/moglearn/ciada), for languages without a default align model."""
import importlib.util

from whisperx.audio import SAMPLE_RATE
from whisperx.log_utils import get_logger

logger = get_logger(__name__)

# where Whisper's code for a language is not the usual one
CODES = {"jw": "jv"}
# no spaces between words, so Ciada splits the text itself
UNSPACED = {"yue", "th", "lo", "my", "km"}


def ciada_installed() -> bool:
    return importlib.util.find_spec("ciada") is not None


def load_ciada(language_code: str):
    import ciada

    return ciada, {"language": language_code, "dictionary": {}, "type": "ciada"}


def align_segment(ciada, segment: dict, audio, language: str, sentence_splitter) -> list:
    """Align one segment and split it into sentences, like the wav2vec2 models do."""
    text, t1, t2 = segment["text"], segment["start"], segment["end"]
    extra = {"avg_logprob": segment["avg_logprob"]} if segment.get("avg_logprob") is not None else {}
    try:
        result = ciada.align(
            audio[int(t1 * SAMPLE_RATE) : int(t2 * SAMPLE_RATE)],
            text if language in UNSPACED else text.split(),
            CODES.get(language, language),
            sample_rate=SAMPLE_RATE,
        )
    except ValueError as e:
        logger.warning(f'Failed to align segment ("{text}"): {e}, resorting to original')
        return [{"text": text, "start": t1, "end": t2, "words": [], **extra}]

    sentences = [{"text": text[a:b], "end_char": b, "words": []} for a, b in sentence_splitter.span_tokenize(text)]
    n = position = 0
    for w in result.words:
        position = text.index(w.text, position) + len(w.text)
        while position > sentences[n]["end_char"] and n + 1 < len(sentences):
            n += 1
        word = {"word": w.text}
        if w.start is not None:
            word.update(start=round(t1 + w.start, 3), end=round(t1 + w.end, 3))
        sentences[n]["words"].append(word)

    aligned = []
    for s in sentences:
        timed = [w for w in s["words"] if "start" in w]
        start, end = (timed[0]["start"], timed[-1]["end"]) if timed else (t1, t2)
        aligned.append({"text": s["text"], "start": start, "end": end, "words": s["words"], **extra})
    return aligned
