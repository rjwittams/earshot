"""Which checkpoint the scripts work on: ASR_MODEL=nano (default) or large (cohere-transcribe-2.0).

models/<name> holds the Hugging Face download; fp32 ONNX exports go to onnx/fp32 (nano) or onnx/fp32-<name>.
"""

import os

MODEL = os.environ.get("ASR_MODEL", "nano")
MODEL_DIR = f"models/{MODEL}"
FP32_DIR = "onnx/fp32" if MODEL == "nano" else f"onnx/fp32-{MODEL}"
