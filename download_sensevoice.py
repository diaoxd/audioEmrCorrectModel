#!/usr/bin/env python3
"""Download SenseVoiceSmall model from ModelScope to local directory."""

import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), "sensevoice_model")

print(f"Downloading SenseVoiceSmall to: {MODEL_DIR}")
print("This is ~234MB, may take a minute...\n")

from modelscope import snapshot_download

snapshot_download("iic/SenseVoiceSmall", cache_dir=MODEL_DIR)

print("\nDone! Model saved to:", MODEL_DIR)
