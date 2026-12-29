"""CLI --best_of / --condition_on_previous_text must reach the ASR options.

Both flags are defined in whisperx.__main__ but transcribe_task used to drop
them: best_of never entered asr_options (so load_model's default of 5 always
won) and condition_on_previous_text was hardcoded to False.
"""

import argparse
from unittest import mock

import whisperx.transcribe as transcribe_module


def _args(tmp_path, **overrides):
    args = {
        "model": "small",
        "batch_size": 8,
        "model_dir": None,
        "model_cache_only": False,
        "output_dir": str(tmp_path),
        "output_format": "txt",
        "device": "cpu",
        "device_index": 0,
        "compute_type": "float32",
        "verbose": False,
        "align_model": None,
        "interpolate_method": "nearest",
        "no_align": True,
        "task": "transcribe",
        "return_char_alignments": False,
        "hf_token": None,
        "vad_method": "silero",
        "vad_onset": 0.5,
        "vad_offset": 0.363,
        "chunk_size": 30,
        "diarize": False,
        "min_speakers": None,
        "max_speakers": None,
        "diarize_model": "pyannote/speaker-diarization-community-1",
        "print_progress": False,
        "speaker_embeddings": False,
        "interleaved_context": False,
        "language": "en",
        "temperature": 0.0,
        "temperature_increment_on_fallback": None,
        "threads": 0,
        "beam_size": 5,
        "patience": 1.0,
        "length_penalty": 1.0,
        "compression_ratio_threshold": 2.4,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "initial_prompt": None,
        "hotwords": None,
        "suppress_tokens": "-1",
        "suppress_numerals": False,
        "highlight_words": False,
        "max_line_count": None,
        "max_line_width": None,
        "audio": ["clip.wav"],
        "best_of": 5,
        "condition_on_previous_text": False,
    }
    args.update(overrides)
    return args


def _run(tmp_path, **overrides):
    fake_model = mock.MagicMock()
    fake_model.transcribe.return_value = {"segments": [], "language": "en"}
    with (
        mock.patch.object(
            transcribe_module, "load_model", return_value=fake_model
        ) as load_model,
        mock.patch.object(transcribe_module, "load_audio", return_value=[0.0]),
    ):
        transcribe_module.transcribe_task(
            _args(tmp_path, **overrides), argparse.ArgumentParser()
        )
    return load_model.call_args.kwargs["asr_options"]


def test_cli_best_of_and_condition_on_previous_text_are_honoured(tmp_path):
    asr_options = _run(tmp_path, best_of=1, condition_on_previous_text=True)

    assert asr_options["best_of"] == 1
    assert asr_options["condition_on_previous_text"] is True


def test_cli_defaults_are_preserved(tmp_path):
    asr_options = _run(tmp_path)

    assert asr_options["best_of"] == 5
    assert asr_options["condition_on_previous_text"] is False
