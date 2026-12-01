import json
import sys
from types import SimpleNamespace

import pytest

import whisperx.transcribe as transcription
from whisperx.__main__ import cli


@pytest.mark.parametrize(
    ("no_align", "custom_aligner", "all_silent", "task"),
    [
        (False, None, False, "transcribe"),
        (False, "cached-aligner", False, "transcribe"),
        (True, None, False, "transcribe"),
        (False, None, True, "transcribe"),
        (False, None, False, "translate"),
    ],
)
def test_cli_uses_detected_transcription_languages(
    tmp_path, monkeypatch, no_align, custom_aligner, all_silent, task
):
    audio_languages = {"silence.wav": "en", "one.wav": "uk", "two.wav": "ja"}

    def transcribe(audio, **kwargs):
        return {
            "segments": (
                []
                if all_silent or audio == "silence.wav"
                else [{"text": "Test", "start": 0, "end": 1}]
            ),
            "language": audio_languages[audio],
        }

    alignment_calls = []

    def load_align_model(
        language, device, *, model_name=None, model_dir=None, model_cache_only=False
    ):
        alignment_calls.append((language, model_name))
        assert model_cache_only
        if language == "en" and model_name is None:
            raise ValueError("The English alignment model is not cached")
        if language == "uk" and custom_aligner and model_name is None:
            raise ValueError("Only the custom Ukrainian alignment model is cached")
        return object(), {"language": language}

    monkeypatch.setattr(transcription, "load_audio", lambda path: path)
    monkeypatch.setattr(
        transcription,
        "load_model",
        lambda *a, **kw: SimpleNamespace(transcribe=transcribe),
    )
    monkeypatch.setattr(transcription, "load_align_model", load_align_model)
    monkeypatch.setattr(
        transcription,
        "align",
        lambda segments, *a, **kw: {"segments": segments, "word_segments": []},
    )
    argv = [
        "whisperx",
        *audio_languages,
        "--model_cache_only",
        "True",
        "--output_dir",
        str(tmp_path),
        "--output_format",
        "json",
        "--task",
        task,
    ]
    if custom_aligner is not None:
        argv.extend(["--align_model", custom_aligner])
    if no_align:
        argv.append("--no_align")
    monkeypatch.setattr(sys, "argv", argv)

    cli()

    assert alignment_calls == (
        []
        if no_align or all_silent or task == "translate"
        else [("uk", custom_aligner), ("ja", None)]
    )
    for audio, language in audio_languages.items():
        result = json.loads((tmp_path / audio.replace(".wav", ".json")).read_text())
        assert result["language"] == ("en" if task == "translate" else language)
        if all_silent:
            assert result["segments"] == []
