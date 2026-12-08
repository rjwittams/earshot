"""Greedy-decode test clips with onnxruntime and compare with the reference transcripts.

usage: check_onnx.py <onnx_dir> [limit] [mode]
"""

import json
import sys
import time
import unicodedata

import numpy as np
import onnxruntime as ort
import soundfile as sf
from transformers import AutoProcessor

MODEL_DIR = "models/nano"
EOS = 3


def main():
    d = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    mode = sys.argv[3] if len(sys.argv) > 3 else "verbatim"
    so = ort.SessionOptions()
    enc = ort.InferenceSession(f"{d}/encoder.onnx", so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(f"{d}/decoder.onnx", so, providers=["CPUExecutionProvider"])
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    samples = json.load(open(f"{MODEL_DIR}/tests/samples.json"))["samples"][:limit]
    ok, errs, words, t_enc, t_dec = 0, 0, 0, 0.0, 0.0
    gerrs, gwords = 0, 0
    for s in samples:
        o = s["outputs"][mode]
        audio, sr = sf.read(f"{MODEL_DIR}/tests/{s['audio']}", dtype="float32")
        fe = processor.feature_extractor(audio, sampling_rate=sr, return_tensors="np")
        n = int(fe["attention_mask"].sum())
        feats = fe["input_features"][:, :n].astype(np.float32)
        t0 = time.time()
        ck, cv = enc.run(["cross_k", "cross_v"], {"features": feats})
        t1 = time.time()
        pk = np.zeros((ck.shape[0], 4, 0, ck.shape[3]), np.float32)
        pv = pk.copy()
        ids = np.array([o["decoder_prompt_ids"]], np.int64)
        toks = []
        for _ in range(256):
            logits, pk, pv = dec.run(None, {"input_ids": ids, "past_k": pk, "past_v": pv, "cross_k": ck, "cross_v": cv})
            t = int(logits.argmax(-1)[0])
            if t == EOS:
                break
            toks.append(t)
            ids = np.array([[t]], np.int64)
        t2 = time.time()
        t_enc += t1 - t0
        t_dec += t2 - t1
        text = processor.tokenizer.decode(toks, skip_special_tokens=True).strip()
        ref = o["transcript"]
        # character error count for CJK, word errors otherwise
        unit = list if s["language"] in ("zh", "ja", "ko") else str.split
        e = edit_distance(unit(ref), unit(text))
        errs += e
        words += len(unit(ref))
        gt = normalize(s["reference"])
        gerrs += edit_distance(unit(gt), unit(normalize(text)))
        gwords += len(unit(gt))
        match = text == ref
        ok += match
        print(("OK  " if match else "DIFF"), s["sample_id"], f"err={e}", "" if match else f"\n     got: {text}\n     ref: {ref}")
    print(f"{ok}/{len(samples)} exact, vs fp32 output: {100 * errs / words:.2f}%, vs human reference (normalized): {100 * gerrs / gwords:.2f}%  enc {t_enc:.1f}s dec {t_dec:.1f}s")


def normalize(t):
    t = unicodedata.normalize("NFKC", t).lower()
    t = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t)
    return " ".join(t.split())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


if __name__ == "__main__":
    main()
