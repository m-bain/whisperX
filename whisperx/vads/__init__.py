from whisperx.log_utils import get_logger

# pyannote-audio is not installed on every platform (e.g. Linux aarch64, see
# pyproject.toml), so the Pyannote VAD is optional. Silero needs no pyannote.
try:
    from whisperx.vads.pyannote import Pyannote as Pyannote

    PYANNOTE_IMPORT_ERROR = None
except (ImportError, OSError) as e:  # missing, or broken (e.g. ABI mismatch)
    Pyannote = None
    PYANNOTE_IMPORT_ERROR = e
    if not (isinstance(e, ModuleNotFoundError) and (e.name or "").startswith("pyannote")):
        # Installed but failed to load: surface the real error instead of hiding it.
        get_logger(__name__).warning(f"pyannote-audio is installed but failed to import: {e!r}")

from whisperx.vads.silero import Silero as Silero
from whisperx.vads.vad import Vad as Vad
