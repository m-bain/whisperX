from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from whisperx.asr import WhisperModel, load_model
from whisperx.vads import Vad


class SingleChunkVad(Vad):
    def __call__(self, audio):
        return [SimpleNamespace(start=0, end=1, speaker=None)]


def test_language_detection_keeps_translation_task(monkeypatch):
    tokens = ["hello", "<|endoftext|>", "<|startoftranscript|>", "<|fr|>",
              "<|transcribe|>", "<|translate|>", "<|notimestamps|>"]
    model = WhisperModel.__new__(WhisperModel)
    model.hf_tokenizer = Tokenizer(WordLevel({token: i for i, token in enumerate(tokens)}))
    model.feat_kwargs = {}
    model.max_length = 448
    model.encode = Mock()
    model.model = Mock(is_multilingual=True)
    model.model.generate.return_value = [SimpleNamespace(sequences_ids=[[0]], scores=[-0.5])]
    pipe = load_model("tiny", "cpu", model=model, task="translate", vad_model=SingleChunkVad(0.5))
    monkeypatch.setattr(pipe, "detect_language", lambda audio: "fr")
    audio = np.zeros(16000, dtype=np.float32)

    for task, expected in [(None, "translate"), ("transcribe", "transcribe"), (None, "translate")]:
        pipe.transcribe(audio, task=task, num_workers=0)
        prompt = model.model.generate.call_args.args[1][0]
        assert tokens[prompt[2]] == f"<|{expected}|>"
