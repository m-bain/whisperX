from typing import TYPE_CHECKING

from whisperx.log_utils import get_logger
from whisperx.vads.silero import Silero as Silero
from whisperx.vads.vad import Vad as Vad

if TYPE_CHECKING:
    from whisperx.vads.pyannote import Pyannote as _Pyannote

    Pyannote: type[_Pyannote] | None
    PYANNOTE_IMPORT_ERROR: ImportError | OSError | None

__all__ = ["Pyannote", "PYANNOTE_IMPORT_ERROR", "Silero", "Vad"]


def __getattr__(name: str):
    if name not in ("Pyannote", "PYANNOTE_IMPORT_ERROR"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # Resolve both exports together, only when the optional backend is requested.
    try:
        from whisperx.vads.pyannote import Pyannote

        error = None
    except (ImportError, OSError) as e:  # missing, or broken (e.g. ABI mismatch)
        Pyannote = None
        # The traceback would otherwise keep the first caller's model alive.
        error = e.with_traceback(None)
        if not (isinstance(e, ModuleNotFoundError) and (e.name or "").startswith("pyannote")):
            get_logger(__name__).warning(f"pyannote-audio is installed but failed to import: {e!r}")

    globals().update(Pyannote=Pyannote, PYANNOTE_IMPORT_ERROR=error)
    return globals()[name]
