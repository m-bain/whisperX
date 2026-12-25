import numpy as np
import pytest
import torch

from whisperx.audio import log_mel_spectrogram


@pytest.mark.parametrize("n_mels", [80, 128])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_log_mel_accepts_double_precision_waveforms(n_mels, as_tensor):
    waveform = np.sin(2 * np.pi * 440 * np.arange(1600) / 16000)
    reference = log_mel_spectrogram(waveform.astype(np.float32), n_mels)
    audio = torch.from_numpy(waveform) if as_tensor else waveform

    features = log_mel_spectrogram(audio, n_mels)

    torch.testing.assert_close(features, reference)
