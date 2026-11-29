import io
import os
import threading
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from retry import retry
from soniox.client import SonioxClient
from soniox.types import RealtimeSTTConfig


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs["model_path"]

    print("Initializing Soniox client")

    api_key = os.environ["SONIOX_API_KEY"]
    client = SonioxClient(api_key=api_key)

    @retry(tries=3, delay=1, backoff=2)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(
            wav_buffer,
            entry["audio"]["array"],
            entry["audio"]["sampling_rate"],
            format="WAV",
        )
        wav_buffer.seek(0)

        try:
            start_time = time.time()
            result = client.stt.transcribe_and_wait_with_tokens(
                file=wav_buffer,
                model=model_path,
                delete_after=True,
            )
            transcription_time = time.time() - start_time

            text = "".join(token.text for token in result.tokens)
            return text, transcription_time
        except Exception as e:
            print(f"Exception calling Soniox API: {e}")
            raise e

    @retry(tries=3, delay=1, backoff=2)
    def transcribe_one_realtime(entry):
        pcm = io.BytesIO()
        soundfile.write(pcm, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="RAW", subtype="PCM_16")
        pcm = pcm.getvalue()
        chunks = (pcm[i : i + 4096] for i in range(0, len(pcm), 4096))
        config = RealtimeSTTConfig(
            model=model_path,
            audio_format="pcm_s16le",
            sample_rate=entry["audio"]["sampling_rate"],
            num_channels=1,
        )

        try:
            start_time = time.time()
            tokens = []
            with client.realtime.stt.connect(config=config) as session:
                threading.Thread(target=session.send_bytes, args=(chunks,), daemon=True).start()
                for event in session.receive_events():
                    if event.error_code is not None:
                        raise RuntimeError(f"{event.error_code}: {event.error_message}")
                    tokens.extend(token.text for token in event.tokens if token.is_final)
                    if event.finished:
                        break
            transcription_time = time.time() - start_time

            return "".join(tokens), transcription_time
        except Exception as e:
            print(f"Exception in Soniox real-time session: {e}")
            raise e

    if model_path.startswith("stt-rt-"):
        transcribe_one = transcribe_one_realtime

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
