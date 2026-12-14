"""Azure AI Speech fast transcription (REST).

--model selects the flavour:
  fast                 standard fast transcription, locale he-IL
  llm-speech           LLM Speech (enhancedMode, task=transcribe), locale he-IL
  MAI-Transcribe-2.5   MAI model via enhancedMode.model (any id starting with "MAI-"), locale he

Environment: AZURE_SPEECH_KEY, and AZURE_SPEECH_ENDPOINT
(e.g. https://<resource>.cognitiveservices.azure.com). MAI models are only served in some regions.
"""

import io
import json
import os
import time
from typing import Callable

import requests
import soundfile
from dotenv import load_dotenv
from retry import retry

API_VERSION = "2025-10-15"


def build_definition(model_path: str) -> dict:
    if model_path == "fast":
        return {"locales": ["he-IL"]}
    if model_path == "llm-speech":
        return {"locales": ["he-IL"], "enhancedMode": {"enabled": True, "task": "transcribe"}}
    if model_path.startswith("MAI-"):
        return {"locales": ["he"], "enhancedMode": {"enabled": True, "model": model_path}}
    raise ValueError(f"Unknown Azure model '{model_path}'. Use fast, llm-speech or a MAI-Transcribe model id.")


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "fast"
    definition = json.dumps(build_definition(model_path))

    endpoint = os.environ["AZURE_SPEECH_ENDPOINT"].rstrip("/")
    url = f"{endpoint}/speechtotext/transcriptions:transcribe?api-version={API_VERSION}"
    headers = {"Ocp-Apim-Subscription-Key": os.environ["AZURE_SPEECH_KEY"]}

    print(f"Initializing Azure fast transcription, model: {model_path}")

    session = requests.Session()

    @retry(tries=4, delay=2, backoff=2)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")

        start_time = time.time()
        response = session.post(
            url,
            headers=headers,
            files={
                "audio": ("audio.wav", wav_buffer.getvalue(), "audio/wav"),
                "definition": (None, definition),
            },
            timeout=600,
        )
        transcription_time = time.time() - start_time
        if response.status_code >= 400:
            raise RuntimeError(f"Azure returned {response.status_code}: {response.text[:500]}")

        combined = response.json().get("combinedPhrases") or []
        text = " ".join(phrase.get("text", "") for phrase in combined).strip()
        return text, transcription_time

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
