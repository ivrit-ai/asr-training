import io
import os
import time
from typing import Callable

import requests
import soundfile
from dotenv import load_dotenv
from retry import retry

API_URL = "https://tts-api.yoob.com/v1/audio/transcriptions"


class RetryableError(Exception):
    pass


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "yoob-asr-pro-v1"

    print("Initializing Yoob ASR client, model_path: ", model_path)

    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + os.environ["YOOB_API_KEY"]

    @retry(RetryableError, tries=6, delay=2, backoff=2)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(
            wav_buffer,
            entry["audio"]["array"],
            entry["audio"]["sampling_rate"],
            format="WAV",
        )
        wav_buffer.seek(0)

        start_time = time.time()
        try:
            r = session.post(
                API_URL,
                files={"file": ("audio.wav", wav_buffer, "audio/wav")},
                data={"model": model_path, "language": "he", "response_format": "json"},
                timeout=900,
            )
        except requests.RequestException as e:
            print(f"Exception calling Yoob ASR API: {e}")
            raise RetryableError(str(e))
        transcription_time = time.time() - start_time

        if r.status_code == 429 or r.status_code >= 500:
            print(f"Yoob ASR API returned {r.status_code}, retrying")
            raise RetryableError(f"http {r.status_code}")
        r.raise_for_status()
        return (r.json().get("text") or "").strip(), transcription_time

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
