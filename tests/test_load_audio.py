"""Regression tests for FFmpeg-backed audio loading."""

import errno
import shutil
import subprocess
import wave
from unittest.mock import patch

import numpy as np
import pytest

from whisperx import load_audio


def test_missing_ffmpeg_has_actionable_error():
    original = FileNotFoundError(errno.ENOENT, "No such file or directory", "ffmpeg")
    with (
        patch("whisperx.audio.subprocess.run", side_effect=original),
        pytest.raises(FileNotFoundError, match=r"FFmpeg.*PATH") as exc,
    ):
        load_audio("example.wav")
    assert exc.value.__cause__ is original
    assert exc.value.errno == errno.ENOENT


def test_ffmpeg_decode_failure_preserves_diagnostics():
    original = subprocess.CalledProcessError(
        1, ["ffmpeg"], stderr=b"Invalid data found when processing input"
    )
    with (
        patch("whisperx.audio.subprocess.run", side_effect=original),
        pytest.raises(RuntimeError, match="Invalid data found") as exc,
    ):
        load_audio("example.wav")
    assert exc.value.__cause__ is original


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is not installed")
def test_load_audio_decodes_wav(tmp_path):
    samples = np.array([-32768, -16384, 0, 16384, 32767], dtype="<i2")
    path = tmp_path / "example.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(samples.tobytes())

    result = load_audio(str(path))
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, samples.astype(np.float32) / 32768.0)
