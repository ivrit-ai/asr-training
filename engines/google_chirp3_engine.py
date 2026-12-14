"""Google Cloud Speech-to-Text v2 with chirp_3.

chirp_3 lists Hebrew as iw-IL in the "eu" location only, and needs a regional endpoint.
Clips up to 55 s go inline through recognize (the sync limit is 1 minute / 10 MB).
Longer clips are uploaded to a GCS bucket and sent through batch_recognize; set
CHIRP3_GCS_BUCKET to an existing bucket in the EU for that.

Environment: GOOGLE_CLOUD_PROJECT, Google application default credentials,
optional CHIRP3_LOCATION (default "eu"), CHIRP3_GCS_BUCKET for long clips.
"""

import io
import os
import time
import uuid
from typing import Callable

import soundfile
from dotenv import load_dotenv
from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
from retry import retry

SYNC_MAX_SECONDS = 55


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "chirp_3"
    project = os.environ["GOOGLE_CLOUD_PROJECT"]
    location = os.environ.get("CHIRP3_LOCATION", "eu")
    bucket_name = os.environ.get("CHIRP3_GCS_BUCKET")

    print(f"Initializing Google STT v2, model: {model_path}, location: {location}")

    client = SpeechClient(client_options=ClientOptions(api_endpoint=f"{location}-speech.googleapis.com"))
    recognizer = f"projects/{project}/locations/{location}/recognizers/_"
    config = cloud_speech.RecognitionConfig(
        auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
        language_codes=["iw-IL"],
        model=model_path,
    )

    bucket = None
    if bucket_name:
        from google.cloud import storage

        bucket = storage.Client(project=project).bucket(bucket_name)

    def join_results(results):
        return " ".join(r.alternatives[0].transcript.strip() for r in results if r.alternatives).strip()

    def recognize_long(wav_bytes):
        if bucket is None:
            raise RuntimeError(f"Clip longer than {SYNC_MAX_SECONDS}s: set CHIRP3_GCS_BUCKET to use batch_recognize")
        blob = bucket.blob(f"chirp3-eval/{uuid.uuid4()}.wav")
        blob.upload_from_string(wav_bytes, content_type="audio/wav")
        uri = f"gs://{bucket.name}/{blob.name}"
        try:
            request = cloud_speech.BatchRecognizeRequest(
                recognizer=recognizer,
                config=config,
                files=[cloud_speech.BatchRecognizeFileMetadata(uri=uri)],
                recognition_output_config=cloud_speech.RecognitionOutputConfig(
                    inline_response_config=cloud_speech.InlineOutputConfig()
                ),
            )
            response = client.batch_recognize(request=request).result(timeout=900)
            return join_results(response.results[uri].transcript.results)
        finally:
            blob.delete()

    @retry(tries=4, delay=2, backoff=2)
    def transcribe_one(entry):
        array, sr = entry["audio"]["array"], entry["audio"]["sampling_rate"]
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, array, sr, format="WAV")
        wav_bytes = wav_buffer.getvalue()

        start_time = time.time()
        if len(array) / sr <= SYNC_MAX_SECONDS:
            response = client.recognize(
                request=cloud_speech.RecognizeRequest(recognizer=recognizer, config=config, content=wav_bytes)
            )
            text = join_results(response.results)
        else:
            text = recognize_long(wav_bytes)
        transcription_time = time.time() - start_time

        return text, transcription_time

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
