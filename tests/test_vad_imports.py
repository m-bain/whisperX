import subprocess
import sys
from textwrap import dedent

import pytest


def test_silero_does_not_load_pyannote_audio():
    """Use a fresh interpreter so other tests cannot preload either backend."""
    script = dedent("""
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        import whisperx

        model = SimpleNamespace(model=SimpleNamespace(is_multilingual=True))
        with patch("torch.hub.load", return_value=(None, (None,) * 5)):
            pipeline = whisperx.load_model("tiny", "cpu", model=model, vad_method="silero")

        from whisperx.vads import Silero
        assert isinstance(pipeline.vad_model, Silero)
        assert "pyannote.audio" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


def test_pyannote_remains_the_default_when_installed():
    from types import SimpleNamespace
    from unittest.mock import patch

    pytest.importorskip("pyannote.audio")
    import whisperx
    from whisperx.vads import Pyannote

    model = SimpleNamespace(model=SimpleNamespace(is_multilingual=True))
    with patch("whisperx.vads.pyannote.load_vad_model") as load_vad:
        pipeline = whisperx.load_model("tiny", "cpu", model=model)

    assert isinstance(pipeline.vad_model, Pyannote)
    load_vad.assert_called_once()
