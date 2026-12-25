# Command-line options

This page groups the options accepted by the `whisperx` command. Run
`whisperx --help` for the parser's concise help text. Boolean options accept
values such as `True` and `False` (for example, `--highlight_words True`).

`audio` is one or more input files and is required.

## Model and inference

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `small` | Whisper model name or path. |
| `--model_dir` | `None` | Directory in which to store or find model files. |
| `--model_cache_only` | `False` | Use cached models from `--model_dir` without attempting downloads. |
| `--device` | automatic | PyTorch inference device, such as `cpu`, `cuda`, or `npu`. |
| `--device_index` | `0` | Device index for FasterWhisper inference. |
| `--batch_size` | `8` | Preferred inference batch size. Reduce it to lower memory use. |
| `--compute_type` | `default` | Computation type: `default`, `float16`, `float32`, or `int8`. `default` uses float16 on GPU and float32 on CPU. |
| `--fp16` | `True` | Enable or disable FP16 inference. |
| `--threads` | `0` | Number of Torch CPU threads; `0` keeps the framework default. |

## Output and logging

| Option | Default | Description |
| --- | --- | --- |
| `--output_dir`, `-o` | `.` | Directory for transcription outputs. |
| `--output_format`, `-f` | `all` | Output format: `all`, `srt`, `vtt`, `txt`, `tsv`, `json`, or `aud`. |
| `--verbose` | `True` | Print progress and debug messages. |
| `--log-level` | `None` | Logging level: `debug`, `info`, `warning`, `error`, or `critical`. Overrides `--verbose`. |
| `--print_progress` | `False` | Print progress during transcription and alignment. |
| `--version`, `-V` | — | Show the installed WhisperX version and exit. |
| `--python-version`, `-P` | — | Show the Python version and implementation and exit. |

## Recognition and context

| Option | Default | Description |
| --- | --- | --- |
| `--task` | `transcribe` | `transcribe` for same-language speech recognition or `translate` for translation to English. |
| `--language` | `None` | Spoken language code. If omitted, Whisper detects the language. |
| `--temperature` | `0` | Sampling temperature. |
| `--best_of` | `5` | Number of candidates when sampling with a non-zero temperature. |
| `--beam_size` | `5` | Beam count for beam search when temperature is zero. |
| `--patience` | `1.0` | Beam-decoding patience. |
| `--length_penalty` | `1.0` | Token-length penalty coefficient. |
| `--suppress_tokens` | `-1` | Comma-separated token IDs to suppress. `-1` suppresses most special characters except common punctuation. |
| `--suppress_numerals` | `False` | Suppress numeric and currency symbols, which can be difficult for alignment. |
| `--initial_prompt` | `None` | Optional prompt text for the first window. |
| `--hotwords` | `None` | Hotwords or hint phrases, such as `"WhisperX, PyAnnote, GPU"`, to improve recognition of rare terms. |
| `--condition_on_previous_text` | `False` | Pass the previous window's output as a prompt to the next window. |
| `--interleaved_context` | `False` | Re-run the first batch of streams with wrap-around context. |
| `--temperature_increment_on_fallback` | `0.2` | Temperature increase when decoding falls back after a failed threshold check. |
| `--compression_ratio_threshold` | `2.4` | Treat decoding as failed when the gzip compression ratio exceeds this value. |
| `--logprob_threshold` | `-1.0` | Log-probability threshold for a failed decoding result. |
| `--no_speech_threshold` | `0.6` | Silence threshold for the no-speech token when decoding has already failed the log-probability check. |

## Alignment and VAD

| Option | Default | Description |
| --- | --- | --- |
| `--align_model` | `None` | Phoneme-level alignment model name. By default, a model is selected for the detected language. |
| `--interpolate_method` | `nearest` | How to assign timestamps to unaligned words: `nearest`, `linear`, or `ignore`. |
| `--no_align` | `False` | Skip phoneme alignment. |
| `--return_char_alignments` | `False` | Include character-level alignments in JSON output. |
| `--vad_method` | `pyannote` | Voice-activity detector: `pyannote` or `silero`. |
| `--vad_onset` | `0.500` | VAD onset threshold. Lower it if speech is being missed. |
| `--vad_offset` | `0.363` | VAD offset threshold. |
| `--chunk_size` | `30` | Chunk size in seconds for merging VAD segments. Reduce it for shorter chunks. |

## Speaker diarization

| Option | Default | Description |
| --- | --- | --- |
| `--diarize` | `False` | Assign speaker labels to segments and words. |
| `--diarize_model` | `pyannote/speaker-diarization-community-1` | Speaker-diarization model name. |
| `--min_speakers` | `None` | Minimum number of speakers, when known. |
| `--max_speakers` | `None` | Maximum number of speakers, when known. |
| `--speaker_embeddings` | `False` | Include speaker embeddings in JSON output; requires `--diarize`. |
| `--hf_token` | `None` | Hugging Face access token for gated PyAnnote models. |

## Subtitle and segment formatting

These options cannot be combined with `--no_align` where noted by the parser.

| Option | Default | Description |
| --- | --- | --- |
| `--max_line_width` | `None` | Maximum characters per subtitle line. |
| `--max_line_count` | `None` | Maximum number of lines per segment. |
| `--highlight_words` | `False` | Underline each word as it is spoken in SRT and VTT output. |
| `--segment_resolution` | `sentence` | Segment resolution: `sentence` or `chunk`. |
