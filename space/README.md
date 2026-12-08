---
title: Earshot
emoji: 👂
colorFrom: indigo
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Speech to text on your device, on its GPU
models:
- rjwittams/cohere-transcribe-2-nano-onnx-q4
- rjwittams/cohere-transcribe-2-onnx-q4
- Wespeaker/wespeaker-voxceleb-resnet34-LM
- CohereLabs/cohere-transcribe-2.0-nano
- CohereLabs/cohere-transcribe-2.0
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Earshot

Speech to text that stays on your device: Cohere Transcribe 2 runs in your browser on WebGPU (WebAssembly as a
fallback), with word timestamps, speaker labels from WeSpeaker voice prints, and live transcription of the
microphone, another tab or a file. Nothing is uploaded.

Source: [github.com/rjwittams/earshot](https://github.com/rjwittams/earshot)
