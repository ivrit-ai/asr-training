"""Generic NVIDIA NeMo ASR engine, for Hebrew NeMo checkpoints such as Parakeet fine-tunes.

--model is either a Hugging Face / NGC model id (loaded with ASRModel.from_pretrained)
or a path to a local .nemo file (loaded with ASRModel.restore_from).

Needs nemo_toolkit[asr], which is not in requirements.txt because it pins its own
torch and transformers versions. Install it in a separate environment.
"""

import time
from typing import Callable

import librosa
import numpy as np
import torch

TARGET_SR = 16000


def create_app(**kwargs) -> Callable:
    from nemo.collections.asr.models import ASRModel

    model_path = kwargs["model_path"]
    device = kwargs.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading NeMo model {model_path} on {device}")
    if model_path.endswith(".nemo"):
        model = ASRModel.restore_from(model_path, map_location=device)
    else:
        model = ASRModel.from_pretrained(model_path, map_location=device)
    model.eval()

    def to_16k(entry):
        array = np.asarray(entry["audio"]["array"], dtype=np.float32)
        sr = entry["audio"]["sampling_rate"]
        if sr != TARGET_SR:
            array = librosa.resample(array, orig_sr=sr, target_sr=TARGET_SR)
        return array

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        audios = [to_16k(entry) for entry in entries]

        start_time = time.time()
        with torch.inference_mode():
            hypotheses = model.transcribe(audios, batch_size=len(audios), verbose=False)
        elapsed = time.time() - start_time

        # Some NeMo versions return (best, all) for RNNT/TDT models.
        if isinstance(hypotheses, tuple):
            hypotheses = hypotheses[0]
        per_entry_time = elapsed / len(entries)
        texts = [h.text if hasattr(h, "text") else str(h) for h in hypotheses]
        return [(text.strip(), per_entry_time) for text in texts]

    return transcribe
