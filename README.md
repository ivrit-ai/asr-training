# Training

ASR training recipes created for ivrit.ai
This is not yet properly documented - Soon to come.

# Evaluation

## Running the entire evaluation bench

The `run_bench.py` will run the suite of eval datasets using a specified engine.

Example command line is:

```bash
python run_bench.py \
    --engine engines/faster_whisper_engine.py \
    --model /path-to-your-ct2-whisper-model \
    --output-dir /path-to-eval-result-csvs \
    --overwrite
```

This will use the "faster-whisper" engine, so a CT2 model is required.
Other engines include:

- HF Transformers
- Remote runpod container running faster-whisper
- OpenAI Whisper API
- Amazon Transcribe API
- Google Speech API

The above are not yet documented but feel free to look at the code on how to run them.

### Commercial APIs and audio LLMs

| Engine file | `--model` examples | Credentials |
| --- | --- | --- |
| `assemblyai_engine.py` | `assemblyai-stt-3-7`, `universal-2` | `ASSEMBLYAI_API_KEY` |
| `speechmatics_engine.py` | `enhanced`, `standard`, `melia-1` | `SPEECHMATICS_API_KEY` |
| `azure_fast_transcription_engine.py` | `fast`, `llm-speech`, `MAI-Transcribe-2.5` | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_ENDPOINT` |
| `google_chirp3_engine.py` | `chirp_3` | `GOOGLE_CLOUD_PROJECT` + ADC, `CHIRP3_GCS_BUCKET` for clips over 55 s |
| `gemini_engine.py` | `gemini-3.5-transcribe`, `gemini-3.8-flash@he` | `GEMINI_API_KEY` |
| `openai_api_engine.py` | `gpt-transcribe`, `whisper-1` | `OPENAI_API_KEY` |
| `openai_audio_llm_engine.py` | `gpt-audio-1.5@he` | `OPENAI_API_KEY` |
| `elevenlabs_engine.py` | `scribe_v3` | `ELEVENLABS_API_KEY` |

For general audio LLMs (Gemini Flash, gpt-audio) the part after `@` picks the prompt: `empty` (audio only), `en` or `he`.
Run all three and report the mean and the range; sampling settings are left at each vendor's defaults.

### Open models outside the default environment

- `nemo_engine.py`: NeMo checkpoints (a Hugging Face id or a local `.nemo` file). Needs `nemo_toolkit[asr]`.
- `transformers_pipeline_engine.py`: any `automatic-speech-recognition` pipeline model, e.g. TDT or CTC ports. Some need a newer `transformers` than the pinned one.

Run these in a separate environment so they don't disturb the pinned versions in `requirements.txt`.

## Datasets in the suite

The following datasets are part of the evaluation suite:

| Label             | Dataset                                                                                                      | Split      | Text Column   | Dataset Configuration Name | Gated |
| ----------------- | ------------------------------------------------------------------------------------------------------------ | ---------- | ------------- | -------------------------- | ----- |
| ivrit_ai_eval_d1  | [ivrit-ai/eval-d1](https://huggingface.co/datasets/ivrit-ai/eval-d1)                                         | test       | text          | -                          | ❌    |
| saspeech          | [upai-inc/saspeech](https://huggingface.co/datasets/ivrit-ai/saspeech)                                       | test       | text          | -                          | ❌    |
| fleurs            | [google/fleurs](https://huggingface.co/datasets/google/fleurs)                                               | test       | transcription | he_il                      | ❌    |
| common_voice_17   | [mozilla-foundation/common_voice_17_0](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0) | test       | sentence      | he                         | ✅    |
| hebrew_speech_kan | [imvladikon/hebrew_speech_kan](https://huggingface.co/datasets/imvladikon/hebrew_speech_kan)                 | validation | sentence      | -                          | ❌    |

## Leaderboard

We publish the results on the [HF Leaderboard](https://huggingface.co/spaces/ivrit-ai/hebrew-transcription-leaderboard).
Contact us to add your model to the leaderboard.

## Common Problems

## `Unable to load any of {libcudnn_ops.so.9.1.0, libcudnn_ops.so.9.1, libcudnn_ops.so.9, libcudnn_ops.so}`

If the evaluation engine `faster-whisper` is used the following error may show up.

The CTranslate 2 engine depends on CUDNN to run on Nvidia GPUs. This library is actually installed already using pip but is not on the dynamic library path most likely.
The following line will put it on path for the current session. If you use a virtual env - make sure it's active before running it so it can infer the correct pip folder.

```
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:`python3 -c 'import os; import nvidia.cublas.lib; import nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))'`
```

# Usage Guidance

See [examples](./examples) for how to use the models.

# Model Format Generator

This script allows you to convert ASR models (like Whisper) to various formats including:
- CT2 (CTranslate2)
- ONNX
- GGML

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python generate_model_format.py -m MODEL_NAME -f FORMAT1,FORMAT2 -o OUTPUT_DIR
```

### Examples

Convert to all formats:
```bash
python generate_model_format.py -m ivrit-ai/whisper-large-v3
```

Convert to specific formats:
```bash
python generate_model_format.py -m ivrit-ai/whisper-large-v3 -f ct2,ggml
```

Specify output directory and custom quantization for CT2:
```bash
python generate_model_format.py -m ivrit-ai/whisper-large-v3 -f ct2,ggml -o my_models -q float32
```

### Parameters

- `-m, --model`: Model name or path (default: openai/whisper-large-v3)
- `-o, --output`: Base output directory (default: model-name)
- `-f, --formats`: Comma-separated list of output formats (default: all, options: ct2,onnx,ggml)
- `-q, --quant`: Quantization type for CT2 format (default: float16)
- `-h, --help`: Show help message

## Output Structure

The script creates a directory structure as follows:
```
output_dir/
  ├── ct2/         # CT2 model files
  ├── onnx/        # ONNX model files
  └── ggml/        # GGML model files
```
