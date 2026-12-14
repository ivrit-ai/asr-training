"""OpenAI audio-capable chat models (Chat Completions with input_audio), for the
"LLMs that take audio" category. Dedicated transcription models stay in openai_api_engine.py.

--model is the chat model plus a prompt variant after "@": gpt-audio-1.5@empty, @en, @he
(default @he). Run every variant and report the mean and the range.
Sampling settings are left at the vendor defaults.

Environment: OPENAI_API_KEY.
"""

import base64
import io
import re
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from openai import OpenAI
from retry import retry

PROMPTS = {
    "empty": None,
    "en": "Transcribe this audio.",
    "he": "תמלל את ההקלטה בעברית מילה במילה. החזר רק את התמלול, בלי שום טקסט נוסף.",
}

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_LABEL = re.compile(r"^(transcript(ion)?|תמלול)\s*:\s*", re.IGNORECASE)


def clean_llm_output(text: str) -> str:
    text = (text or "").strip()
    text = _FENCE.sub("", text).strip()
    text = _LABEL.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1].strip()
    return text


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "gpt-audio-1.5"
    model, _, variant = model_path.partition("@")
    variant = variant or "he"
    if variant not in PROMPTS:
        raise ValueError(f"Unknown prompt variant '{variant}'. Use one of: {', '.join(PROMPTS)}")
    prompt = PROMPTS[variant]

    print(f"Initializing OpenAI audio chat model {model}, prompt variant '{variant}'")
    client = OpenAI()

    @retry(tries=5, delay=2, backoff=2, max_delay=60)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        content = [
            {
                "type": "input_audio",
                "input_audio": {"data": base64.b64encode(wav_buffer.getvalue()).decode(), "format": "wav"},
            }
        ]
        if prompt is not None:
            content.insert(0, {"type": "text", "text": prompt})

        start_time = time.time()
        response = client.chat.completions.create(
            model=model,
            modalities=["text"],
            messages=[{"role": "user", "content": content}],
        )
        transcription_time = time.time() - start_time

        return clean_llm_output(response.choices[0].message.content), transcription_time

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
