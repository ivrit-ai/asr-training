import io
import os
import time
from typing import Callable

import assemblyai as aai
import soundfile
from dotenv import load_dotenv
from retry import retry


def create_app(**kwargs) -> Callable:
    load_dotenv()

    # e.g. "assemblyai-stt-3-7" or "universal-2"
    model_path = kwargs.get("model_path") or "assemblyai-stt-3-7"

    print(f"Initializing AssemblyAI client, model: {model_path}")

    aai.settings.api_key = os.environ["ASSEMBLYAI_API_KEY"]
    config = aai.TranscriptionConfig(speech_models=[model_path], language_code="he")
    transcriber = aai.Transcriber(config=config)

    @retry(tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")

        start_time = time.time()
        transcript = transcriber.transcribe(wav_buffer.getvalue())
        transcription_time = time.time() - start_time

        # AssemblyAI reports failures as a status, not an exception.
        if transcript.status == aai.TranscriptStatus.error:
            raise RuntimeError(f"AssemblyAI transcription failed: {transcript.error}")

        return transcript.text or "", transcription_time

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
