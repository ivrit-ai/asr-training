import io
import json
import os
import threading
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from retry import retry
from websockets.sync.client import connect

URL = "wss://stt-rt.soniox.com/transcribe-websocket"
CHUNK_SECONDS = 0.12
TIMEOUT_MARGIN_SECONDS = 7


def to_pcm16(entry):
    """Same 16-bit samples the batch engine puts in its WAV, as raw little-endian PCM."""
    audio = entry["audio"]["array"]
    buffer = io.BytesIO()
    soundfile.write(buffer, audio, entry["audio"]["sampling_rate"], format="RAW", subtype="PCM_16", endian="LITTLE")
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    return buffer.getvalue(), channels


def send_audio(ws, pcm, chunk_bytes, stop):
    """Send the audio in 120 ms chunks at real-time speed, then an empty frame to end the stream."""
    start = time.monotonic()
    try:
        for i, offset in enumerate(range(0, len(pcm), chunk_bytes)):
            if stop.wait(max(0.0, start + i * CHUNK_SECONDS - time.monotonic())):
                return
            ws.send(pcm[offset : offset + chunk_bytes])
        ws.send("")
    except Exception:
        stop.set()


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path", "stt-rt-v6")

    print(f"Initializing Soniox real-time engine, model: {model_path}")

    api_key = os.environ["SONIOX_API_KEY"]
    headers = {"Authorization": f"Bearer {api_key}"}

    @retry(tries=3, delay=1, backoff=2)
    def transcribe_one(entry):
        pcm, channels = to_pcm16(entry)
        rate = entry["audio"]["sampling_rate"]
        audio_seconds = len(pcm) / (2 * channels * rate)
        final_tokens = []

        try:
            start_time = time.time()
            with connect(URL, additional_headers=headers, open_timeout=5, close_timeout=2) as ws:
                deadline = time.monotonic() + audio_seconds + TIMEOUT_MARGIN_SECONDS
                config = {"model": model_path, "audio_format": "pcm_s16le", "sample_rate": rate, "num_channels": channels}
                ws.send(json.dumps(config))

                stop = threading.Event()
                chunk_bytes = int(rate * CHUNK_SECONDS) * 2 * channels
                sender = threading.Thread(target=send_audio, args=(ws, pcm, chunk_bytes, stop), daemon=True)
                sender.start()
                try:
                    while True:
                        message = json.loads(ws.recv(timeout=max(0.0, deadline - time.monotonic())))
                        if message.get("error_code") is not None:
                            raise RuntimeError(f"{message['error_code']}: {message.get('error_message')}")
                        final_tokens.extend(t["text"] for t in message.get("tokens", []) if t.get("is_final"))
                        if message.get("finished"):
                            break
                finally:
                    stop.set()
                    sender.join(timeout=2)
            transcription_time = time.time() - start_time

            text = "".join(final_tokens)
            return text, transcription_time
        except Exception as e:
            print(f"Exception in Soniox real-time session: {e}")
            raise e

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
