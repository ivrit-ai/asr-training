# Handoff: engines for the Hebrew ASR leaderboard update

Status: work in progress. Written in a cloud session without API keys or a GPU. Nothing here has run against a real API or model.
Do not merge as is. Test each engine first.

## Goal

Update the Hebrew transcription leaderboard (HF Space `ivrit-ai/hebrew-transcription-leaderboard`, data in `benchmark.csv`)
with open and commercial models that are missing, and add a separate category for general LLMs that take audio.
The full plan (missing models, priorities, run protocol for audio LLMs) is in the plan doc
"עדכון לידרבורד ASR בעברית: מודלים חסרים ותוכנית הרצה" (Claude Doc, shared in the ivrit.ai thread).

## Engine contract (important)

`evaluate_model.process_entry` always calls `transcribe_fn(list_of_entries)` and expects a list of `(text, seconds)`.
Engines that take a single entry break. This work fixes `openai_api_engine.py` and `elevenlabs_engine.py`.
Not checked: `faster_whisper`, `amazon_transcribe`, `google_speech`, `openai_whisper`, `transformers`, `runpod_faster_whisper`, `whisper_cpp`.
Check them before re-running old rows.

## What was done

| File | What | `--model` | Credentials |
| --- | --- | --- | --- |
| `engines/assemblyai_engine.py` | new | `assemblyai-stt-3-7`, `universal-2` | `ASSEMBLYAI_API_KEY` |
| `engines/speechmatics_engine.py` | new | `enhanced`, `standard`, `melia-1` | `SPEECHMATICS_API_KEY` |
| `engines/azure_fast_transcription_engine.py` | new, REST | `fast`, `llm-speech`, `MAI-Transcribe-2.5` | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_ENDPOINT` |
| `engines/google_chirp3_engine.py` | new, STT v2, `eu`, `iw-IL` | `chirp_3` | `GOOGLE_CLOUD_PROJECT` + ADC; `CHIRP3_GCS_BUCKET` for clips over 55 s |
| `engines/gemini_engine.py` | new | `gemini-3.5-transcribe`; `gemini-3.8-flash@empty`, `@en`, `@he` | `GEMINI_API_KEY` |
| `engines/openai_audio_llm_engine.py` | new, chat completions with `input_audio` | `gpt-audio-1.5@empty`, `@en`, `@he` | `OPENAI_API_KEY` |
| `engines/nemo_engine.py` | new, generic NeMo | HF/NGC id or local `.nemo` | needs `nemo_toolkit[asr]` in a separate env |
| `engines/transformers_pipeline_engine.py` | new, generic HF ASR pipeline | HF id (e.g. TDT or CTC ports) | may need a newer `transformers` than the pin |
| `engines/openai_api_engine.py` | fix | `gpt-transcribe` now sends `languages=["he"]`; accepts lists | `OPENAI_API_KEY` |
| `engines/elevenlabs_engine.py` | fix | accepts lists (for `scribe_v3`) | `ELEVENLABS_API_KEY` |
| `README.md`, `requirements.txt` | docs; adds `assemblyai`, `speechmatics-batch`, `google-genai`, `requests` | | |

Audio-LLM protocol built in: vendor default sampling (no temperature override; Google advises against lowering it on Gemini 3),
three prompt variants (`empty`, `en`, `he`) so results can be reported as mean and range, and light cleanup of wrappers
(code fences, a "Transcript:" label, surrounding quotes).

## Verified vs not

Call shapes come from each vendor's official docs and SDK source (checked 2026-12-14), and were smoke-tested
only with stub SDKs (list contract, parameters passed). Not verified against the live services:

- **AssemblyAI:** `language_code="he"` with `speech_models=["assemblyai-stt-3-7"]`. 3.7 keeps disfluencies by default; consider `disfluencies=False`.
- **Speechmatics:** `melia-1` with Hebrew (`language="multi"` plus `language_hints=["he"]`) is not explicitly documented.
- **Azure:** the MAI-Transcribe response shape (assumed `combinedPhrases`, as in fast transcription). MAI is only served in some regions.
- **chirp_3:** the `batch_recognize` path for long clips. Hebrew is only in region `eu`.
- **Gemini:** inline audio via `Part.from_bytes` with `gemini-3.5-transcribe` (the docs only show the Files API). google-genai 3.x defaults to API `v1`; if `audio_transcription_config` is rejected, try `http_options=types.HttpOptions(api_version="v1beta")`.
- **OpenAI:** whether `gpt-audio-1.5` accepts `modalities=["text"]` (the examples use text plus audio); which `response_format` values `gpt-transcribe` accepts.
- **NeMo and pipeline:** loading the specific Hebrew checkpoints (`dm15/parakeet-tdt-0.6b-hebrew`, `thewh1teagle/parakeet-tdt-0.6b-v3-he`, Nemotron-3.5-Transcribe-30B-A4B).

## Known gaps

- No engine yet for VibeVoice-ASR or MaorB/kol-stream-he-en.
- The `transformers==4.48.1` pin blocks newer HF models; use a separate env.
- Common Voice is not in `run_bench.py`'s dataset list, and the cleaned FLEURS and CV sets are local and not wired in.

## How to test each engine

1. Start small: one dataset, a few clips, one worker.
2. Per engine, with its env vars set:
   `./evaluate_model.py --engine engines/<file> --model <model> --dataset google/fleurs:test:transcription --name he_il --output /tmp/<name>.csv --workers 1`
   Stop after a few rows, read `predicted_text`, and compare WER with the vendor's own numbers where they exist.
3. For audio LLMs, run all three prompt variants and look for refusals, translation into English, or repeated text.
4. Add a small unit test per engine with a mocked client (list in, list of `(str, float)` out).

## Decision 2026-12-14: move evaluation to its own repo

Yanir decided the benchmark code should leave asr-training and live in a new repo
(working name `ivrit-ai/hebrew-asr-bench`). The static leaderboard page only reads its results files.
Do this before the smoke tests, so testing and the first PR happen in the new repo.

What moves (self-contained, no imports from the training code):
- `evaluate_model.py` (includes `HebrewTextNormalizer`, keep it byte-for-byte so old and new WER stay comparable)
- `run_bench.py`
- `engines/` (all of it, including this branch's work)
- `examples/audio.opus` if useful for a tiny local smoke test
- the evaluation part of `README.md` (run_bench usage, dataset table, engine table)

What stays in asr-training: training, merging, dataset creation and preprocessing scripts.
In asr-training, replace the moved files with a pointer in README to the new repo (separate PR there).

Suggested layout of the new repo:
- `hebrew_asr_bench/` or flat scripts, as you prefer; keep the `--engine path` interface so existing commands still work
- `datasets.yaml` (or keep the list in `run_bench.py`) with the five current sets, plus Common Voice and the cleaned FLEURS-he / CV-he once they are published as versioned HF datasets
- `results/<model>/<dataset>.csv` per run, plus one `results/summary.json` that the leaderboard page reads (model, engine, category: open / commercial / audio-LLM, prompt variant, WER per set with bootstrap 95% CI, date, dataset version)
- dependency groups instead of one pinned file: `core` (datasets, jiwer, pandas, openai-whisper normalizer, hebrew), `api` (vendor SDKs), `nemo`, `hf-new` (newer transformers); NeMo and new transformers in separate envs
- CI: unit tests with mocked clients for every engine; no real API calls in CI

Keeping history (optional): `git filter-repo --path evaluate_model.py --path run_bench.py --path engines/`
on a fresh clone of asr-training at this branch, then push that as the new repo's main.

## Next steps

- [ ] Create the new repo and move the evaluation code (section above)
- [ ] Run the smoke test above for each engine and fix what breaks
- [ ] Check the list contract in the older engines listed above
- [ ] Add mocked unit tests
- [ ] Write VibeVoice and kol-stream engines if still wanted
- [ ] Add results/summary.json export for the leaderboard page
- [ ] Open a PR in the new repo, and a pointer PR in asr-training
