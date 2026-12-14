"""Hugging Face transformers ASR pipeline engine, for models that transformers_engine.py
(Whisper only) does not cover, e.g. TDT/Parakeet ports or CTC models.

Several of these models need a newer transformers than the one pinned in requirements.txt,
so run this engine in a separate environment with the transformers version the model card asks for.

--model is the Hugging Face model id.
"""

import time
from typing import Callable

import numpy as np
import torch
from transformers import pipeline


def create_app(**kwargs) -> Callable:
    model_path = kwargs["model_path"]
    device = kwargs.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading transformers ASR pipeline {model_path} on {device}")
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_path,
        device=device,
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    )

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        inputs = [
            {"raw": np.asarray(e["audio"]["array"], dtype=np.float32), "sampling_rate": e["audio"]["sampling_rate"]}
            for e in entries
        ]

        start_time = time.time()
        outputs = asr(inputs, batch_size=len(inputs))
        elapsed = time.time() - start_time

        per_entry_time = elapsed / len(entries)
        return [(out["text"].strip(), per_entry_time) for out in outputs]

    return transcribe
