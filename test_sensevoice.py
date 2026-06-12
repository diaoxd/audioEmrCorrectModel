#!/usr/bin/env python3
"""Test SenseVoiceSmall model with local audio file."""

import os, time

MODEL_DIR = os.path.join(os.path.dirname(__file__), "sensevoice_model/iic/SenseVoiceSmall")
AUDIO_PATH = os.path.join(MODEL_DIR, "example/zh.mp3")

print(f"Model: {MODEL_DIR}")
print(f"Audio: {AUDIO_PATH}\n")

print("Loading model...")
start = time.time()

from funasr import AutoModel

model = AutoModel(
    model=MODEL_DIR,
    device="mps",
)

print(f"Model loaded in {time.time() - start:.1f}s\n")

print("Transcribing...")
start = time.time()

result = model.generate(
    input=AUDIO_PATH,
    language="zh",
    use_itn=True,
    cache={},
)

elapsed = time.time() - start
print(f"Transcription done in {elapsed:.1f}s\n")

print("=" * 50)
print("Result:")
print(result)
print("=" * 50)

text = result[0]["text"] if isinstance(result, list) else result["text"]
print(f"\nTranscribed text:\n  {text}")
