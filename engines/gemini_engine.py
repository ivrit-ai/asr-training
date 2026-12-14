"""Gemini API engine (google-genai SDK).

Two families, chosen by --model:

* Dedicated transcription models (id contains "transcribe", e.g. gemini-3.5-transcribe):
  generate_content with audio_transcription_config, language he-IL, no prompt.

* General multimodal models (e.g. gemini-3.8-flash), for the "LLMs that take audio" category.
  Add a prompt variant after "@": gemini-3.8-flash@empty, @en, @he (default @he).
  Run every variant and report the mean and the range, per the leaderboard protocol.
  Sampling settings (temperature, thinking level) are left at the vendor defaults on purpose:
  Google advises against lowering the temperature of Gemini 3 models.

Environment: GEMINI_API_KEY (or GOOGLE_API_KEY).
"""

import io
import re
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from google import genai
from google.genai import types
from retry import retry

PROMPTS = {
    "empty": None,
    "en": "Transcribe this audio.",
    "he": "תמלל את ההקלטה בעברית מילה במילה. החזר רק את התמלול, בלי שום טקסט נוסף.",
}

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_LABEL = re.compile(r"^(transcript(ion)?|תמלול)\s*:\s*", re.IGNORECASE)


def clean_llm_output(text: str) -> str:
    """Remove wrappers a chat model may add around the transcript (code fences, a label, quotes)."""
    text = (text or "").strip()
    text = _FENCE.sub("", text).strip()
    text = _LABEL.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1].strip()
    return text


def parse_model_path(model_path: str):
    model, _, variant = model_path.partition("@")
    return model, (variant or "he")


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "gemini-3.5-transcribe"
    model, variant = parse_model_path(model_path)
    dedicated = "transcribe" in model

    if dedicated:
        config = types.GenerateContentConfig(
            audio_transcription_config=types.AudioTranscriptionConfig(language_codes=["he-IL"])
        )
        prompt = None
        print(f"Initializing Gemini transcription model {model}")
    else:
        if variant not in PROMPTS:
            raise ValueError(f"Unknown prompt variant '{variant}'. Use one of: {', '.join(PROMPTS)}")
        config = None  # vendor defaults
        prompt = PROMPTS[variant]
        print(f"Initializing Gemini model {model}, prompt variant '{variant}'")

    client = genai.Client()

    @retry(tries=5, delay=2, backoff=2, max_delay=60)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        audio = types.Part.from_bytes(data=wav_buffer.getvalue(), mime_type="audio/wav")
        contents = [audio] if prompt is None else [prompt, audio]

        start_time = time.time()
        response = client.models.generate_content(model=model, contents=contents, config=config)
        transcription_time = time.time() - start_time

        text = response.text or ""
        return (text.strip() if dedicated else clean_llm_output(text)), transcription_time

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
