from typing import TYPE_CHECKING

from whisperx.vads.silero import Silero as Silero
from whisperx.vads.vad import Vad as Vad

if TYPE_CHECKING:
    from whisperx.vads.pyannote import Pyannote as Pyannote

__all__ = ["Pyannote", "Silero", "Vad"]


def __getattr__(name: str):
    # Keep the public import without loading pyannote.audio for Silero.
    if name == "Pyannote":
        from whisperx.vads.pyannote import Pyannote

        return Pyannote
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
