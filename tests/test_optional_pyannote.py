"""whisperx must keep working when pyannote-audio is not installed.

pyannote-audio (and with it pyannote-core, torchcodec and, transitively,
torchaudio) is skipped on Linux aarch64 (see pyproject.toml). CI runs on x86_64
where it *is* installed, so each check runs in a subprocess that hides those
packages from the import system, mirroring a real aarch64 install.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]

_HIDE_PACKAGES = textwrap.dedent(
    """
    import importlib.machinery

    _HIDDEN = {"pyannote", "torchcodec", "torchaudio"}
    _orig_find_spec = importlib.machinery.PathFinder.find_spec

    def _find_spec(cls, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in _HIDDEN:
            return None  # behave exactly like an uninstalled package
        return _orig_find_spec(fullname, path, target)

    importlib.machinery.PathFinder.find_spec = classmethod(_find_spec)
    """
)


def _run_without_pyannote(code: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [sys.executable, "-c", _HIDE_PACKAGES + textwrap.dedent(code)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return proc


def test_package_hiding_works():
    _run_without_pyannote(
        """
        import importlib.util
        for name in ("pyannote", "torchcodec", "torchaudio"):
            assert importlib.util.find_spec(name) is None, name
        """
    )


def test_cli_and_asr_modules_import_without_pyannote():
    _run_without_pyannote(
        """
        import whisperx.asr
        from whisperx.transcribe import transcribe_task
        from whisperx.vads import Pyannote, Silero, Vad
        assert Pyannote is None
        """
    )


def test_silero_vad_runs_without_pyannote():
    _run_without_pyannote(
        """
        from unittest import mock
        import numpy as np
        from whisperx.vads import Silero

        get_ts = lambda waveform, **kw: [{"start": 0, "end": 16000}]
        with mock.patch("torch.hub.load", return_value=(object(), (get_ts, None, None, None, None))):
            vad = Silero(vad_onset=0.5, chunk_size=30)
            segs = vad({"waveform": np.zeros(16000, dtype=np.float32), "sample_rate": 16000})
            merged = Silero.merge_chunks(segs, chunk_size=30, onset=0.5, offset=0.363)
        assert [(m["start"], m["end"]) for m in merged] == [(0.0, 1.0)]
        """
    )


@pytest.mark.parametrize("vad_kwargs", [{"vad_method": "silero"}, {}], ids=["silero", "default"])
def test_load_model_uses_silero_without_pyannote(vad_kwargs):
    _run_without_pyannote(
        f"""
        import gc
        import weakref
        from unittest import mock
        import whisperx.asr as asr
        from whisperx.vads import Silero

        fake_model = mock.MagicMock()
        fake_model.model.is_multilingual = True
        get_ts = lambda waveform, **kw: []
        with mock.patch("torch.hub.load", return_value=(object(), (get_ts, None, None, None, None))), \\
             mock.patch.object(asr, "Tokenizer"):
            pipe = asr.load_model("tiny", device="cpu", compute_type="float32",
                                  language="en", model=fake_model, **{vad_kwargs!r})
        assert isinstance(pipe.vad_model, Silero)

        # A cached import error must not retain the model through its traceback.
        ref = weakref.ref(fake_model)
        del pipe, fake_model
        gc.collect()
        assert ref() is None
        """
    )


def test_assign_word_speakers_works_without_pyannote():
    _run_without_pyannote(
        """
        import pandas as pd
        import whisperx

        diarize_df = pd.DataFrame([{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}])
        result = whisperx.assign_word_speakers(
            diarize_df,
            {"segments": [{"start": 0.2, "end": 1.8, "text": "hi",
                           "words": [{"word": "hi", "start": 0.2, "end": 1.8}]}]},
        )
        assert result["segments"][0]["speaker"] == "SPEAKER_00"
        assert result["segments"][0]["words"][0]["speaker"] == "SPEAKER_00"
        """
    )


def test_diarization_pipeline_raises_clear_error_without_pyannote():
    _run_without_pyannote(
        """
        from whisperx.diarize import DiarizationPipeline
        try:
            DiarizationPipeline()
        except ImportError as e:
            assert "pyannote-audio" in str(e)
        else:
            raise AssertionError("expected ImportError")
        """
    )


# --- dependency metadata -------------------------------------------------------

LINUX_AARCH64 = {"sys_platform": "linux", "platform_machine": "aarch64"}
PYANNOTE_PLATFORMS = [
    {"sys_platform": "linux", "platform_machine": "x86_64"},
    {"sys_platform": "darwin", "platform_machine": "arm64"},
    {"sys_platform": "win32", "platform_machine": "AMD64"},
]


def _base_requirements():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10; tomli is a pytest dependency there
        import tomli as tomllib
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    return {r.name: r for r in map(Requirement, deps)}


def test_pyannote_skipped_on_linux_aarch64():
    reqs = _base_requirements()
    for name in ("pyannote-audio", "torchcodec", "torchaudio"):
        assert reqs[name].marker.evaluate(LINUX_AARCH64) is False, name


@pytest.mark.parametrize("env", PYANNOTE_PLATFORMS, ids=lambda e: e["sys_platform"])
def test_torchaudio_matches_torch_wherever_pyannote_is_installed(env):
    """pyannote-audio requires torchaudio unconstrained; without a pin next to
    torch~=2.8.0, resolvers pick torchaudio 2.11 and imports crash (#1530)."""
    reqs = _base_requirements()
    assert reqs["pyannote-audio"].marker.evaluate(env) is True
    assert reqs["torchaudio"].marker.evaluate(env) is True
    assert Version("2.8.0") in reqs["torchaudio"].specifier
    assert Version("2.11.0") not in reqs["torchaudio"].specifier


def test_scipy_is_a_direct_dependency():
    """interpolate_nans(method="nearest") (the alignment default) needs SciPy,
    which previously only arrived through pyannote-audio."""
    reqs = _base_requirements()
    assert "scipy" in reqs
    assert reqs["scipy"].marker is None
