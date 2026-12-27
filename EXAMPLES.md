# More Examples

## Other Languages

For non-English ASR, we recommend the `large` Whisper model. WhisperX selects an alignment model for the chosen language from [the default models](whisperx/alignment.py).

If your language has no default, use `--align_model` to try a language-specific wav2vec2 model from the [Hugging Face Hub](https://huggingface.co/models).

### Swahili

    whisperx --model large --language sw path/to/swahili.wav

WhisperX uses [a wav2vec2 model fine-tuned on Swahili](https://huggingface.co/eddiegulay/wav2vec2-large-xlsr-mvc-swahili) for word-level timestamps. If timestamps drift on a quiet recording, try normalizing the audio before alignment. In the [Python example](README.md#python-usage-), replace step 2 with the following code.

```python
from transformers import Wav2Vec2FeatureExtractor

model_a, metadata = whisperx.load_align_model(language_code="sw", device=device)
extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_a.name_or_path)
normalized = extractor(audio, sampling_rate=16000, return_tensors="np").input_values[0]
result = whisperx.align(result["segments"], model_a, metadata, normalized, device)
```

### French
    whisperx --model large --language fr examples/sample_fr_01.wav


https://user-images.githubusercontent.com/36994049/208298804-31c49d6f-6787-444e-a53f-e93c52706752.mov


### German
    whisperx --model large --language de examples/sample_de_01.wav


https://user-images.githubusercontent.com/36994049/208298811-e36002ba-3698-4731-97d4-0aebd07e0eb3.mov


### Italian
    whisperx --model large --language de examples/sample_it_01.wav


https://user-images.githubusercontent.com/36994049/208298819-6f462b2c-8cae-4c54-b8e1-90855794efc7.mov


### Japanese
    whisperx --model large --language ja examples/sample_ja_01.wav


https://user-images.githubusercontent.com/19920981/208731743-311f2360-b73b-4c60-809d-aaf3cd7e06f4.mov
