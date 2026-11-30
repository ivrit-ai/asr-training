import io
import os
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from openai import OpenAI

BASE_URL = "https://tts-api.yoob.com/v1"


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs["model_path"]

    print("Initializing Yoob ASR client, model_path: ", model_path)

    api_key = os.environ["YOOB_API_KEY"]

    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(
            wav_buffer,
            entry["audio"]["array"],
            entry["audio"]["sampling_rate"],
            format="WAV",
        )
        wav_buffer.seek(0)

        client = OpenAI(base_url=BASE_URL, api_key=api_key, max_retries=0)

        try:
            start_time = time.time()
            response = client.audio.transcriptions.create(
                model=model_path,
                file=("audio.wav", wav_buffer, "audio/wav"),
                language="he",
            )
            transcription_time = time.time() - start_time

            return response.text.strip(), transcription_time
        except Exception as e:
            print(f"Exception calling Yoob ASR API: {e}")
            raise e

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
