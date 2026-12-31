"""Languages without a default align model, with a stand-in for the ciada package so that no model is needed."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from whisperx.alignment import align, load_align_model


def fake_align(audio, words, language, sample_rate):
    if not words:
        raise ValueError("no words to align")
    words = words if isinstance(words, list) else words.split("|")
    step = len(audio) / sample_rate / len(words)
    times = [(None, None) if w.startswith("um") else (k * step, (k + 1) * step) for k, w in enumerate(words)]
    return SimpleNamespace(words=[SimpleNamespace(text=w, start=a, end=b) for w, (a, b) in zip(words, times)])


@pytest.fixture(autouse=True)
def ciada(monkeypatch):
    monkeypatch.setitem(sys.modules, "ciada", SimpleNamespace(align=fake_align))
    monkeypatch.setattr("whisperx.alignment.ciada_installed", lambda: True)


def run(segments, language="sw"):
    model, metadata = load_align_model(language, "cpu")
    return align(segments, model, metadata, np.zeros(160000, dtype=np.float32), "cpu")


def test_words_and_sentences():
    r = run([{"text": " Moja mbili. Tatu um.", "start": 2.0, "end": 6.0, "avg_logprob": -0.3}])
    assert [(s["text"], s["start"], s["end"]) for s in r["segments"]] == [(" Moja mbili.", 2.0, 4.0), ("Tatu um.", 4.0, 5.0)]
    assert r["segments"][0]["avg_logprob"] == -0.3
    assert r["word_segments"][0] == {"word": "Moja", "start": 2.0, "end": 3.0}
    assert r["word_segments"][3] == {"word": "um."}


def test_empty_segment_is_kept():
    assert run([{"text": " ", "start": 1.0, "end": 2.0}])["segments"][0]["words"] == []


def test_default_model_goes_first(monkeypatch):
    monkeypatch.setattr("whisperx.alignment.Wav2Vec2Processor.from_pretrained", lambda *a, **k: 1 / 0)
    with pytest.raises(ValueError, match="could not be found"):
        load_align_model("ja", "cpu")


def test_without_ciada_the_error_is_as_before(monkeypatch):
    monkeypatch.setattr("whisperx.alignment.ciada_installed", lambda: False)
    with pytest.raises(ValueError, match="No default align-model for language: sw"):
        load_align_model("sw", "cpu")
