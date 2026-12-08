"""Write the browser assets: mel filterbank, vocab, and a feature reference for tests."""

import json
import os

import numpy as np
import soundfile as sf
from transformers import AutoProcessor

from paths import MODEL_DIR
OUT = "app/assets"
TEST_CLIP = "en_us-1671__row_000110"


def main():
    os.makedirs(OUT, exist_ok=True)
    p = AutoProcessor.from_pretrained(MODEL_DIR)
    fe = p.feature_extractor
    # [128, 257] float32, row-major
    fe.mel_filters.numpy().astype(np.float32).tofile(f"{OUT}/mel_filters.bin")

    tok = json.load(open(f"{MODEL_DIR}/tokenizer.json"))
    vocab = [None] * len(tok["model"]["vocab"])
    for piece, i in tok["model"]["vocab"].items():
        vocab[i] = piece
    special = sorted(t["id"] for t in tok["added_tokens"] if t.get("special"))
    langs = p.prompt_slots["language"]["values"] if hasattr(p, "prompt_slots") else None
    prompt_ids = {
        name: tok["model"]["vocab"].get(name) for name in vocab if name and name.startswith("<|")
    }
    json.dump({"vocab": vocab, "special": special, "ids": prompt_ids, "languages": langs}, open(f"{OUT}/tokenizer.json", "w"), ensure_ascii=False)

    # reference: features for a test clip, without dither, to check the JS port
    fe.dither = 0.0
    audio, sr = sf.read(f"{MODEL_DIR}/tests/audio/{TEST_CLIP}.wav", dtype="float32")
    f = fe(audio, sampling_rate=sr, return_tensors="np")
    n = int(f["attention_mask"].sum())
    os.makedirs("tests/fixtures", exist_ok=True)
    audio.astype(np.float32).tofile("tests/fixtures/audio.f32")
    f["input_features"][0, :n].astype(np.float32).tofile("tests/fixtures/features.f32")
    print("frames", n, "special", len(special), "prompt ids", len(prompt_ids), "langs", langs)


if __name__ == "__main__":
    main()
