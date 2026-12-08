"""Greedy-decode the test clips with the torch wrappers and compare with samples.json."""

import json
import sys

import soundfile as sf
import torch
from transformers import AutoProcessor

from wrappers import MODEL_DIR, DecoderWrapper, EncoderWrapper, load_model

EOS = 3


def features_for(processor, path):
    audio, sr = sf.read(path, dtype="float32")
    fe = processor.feature_extractor(audio, sampling_rate=sr, return_tensors="pt")
    n = int(fe["attention_mask"].sum())
    return fe["input_features"][:, :n]  # drop the padded trailing frame


def greedy(enc, dec, feats, prompt, max_new=256):
    ck, cv, *_ = enc(feats)
    L, kvh, d = ck.shape[0], dec.kvh, dec.d
    pk = torch.zeros(L, kvh, 0, d)
    pv = torch.zeros(L, kvh, 0, d)
    ids = torch.tensor([prompt])
    out = []
    for _ in range(max_new):
        logits, pk, pv = dec(ids, pk, pv, ck, cv)
        t = int(logits.argmax(-1))
        if t == EOS:
            break
        out.append(t)
        ids = torch.tensor([[t]])
    return out


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = load_model()
    enc, dec = EncoderWrapper(model).eval(), DecoderWrapper(model).eval()
    samples = json.load(open(f"{MODEL_DIR}/tests/samples.json"))["samples"]
    ok = 0
    with torch.no_grad():
        for s in samples[:limit]:
            o = s["outputs"]["verbatim"]
            feats = features_for(processor, f"{MODEL_DIR}/tests/{s['audio']}")
            toks = greedy(enc, dec, feats, o["decoder_prompt_ids"])
            text = processor.tokenizer.decode(toks, skip_special_tokens=True).strip()
            match = text == o["transcript"]
            ok += match
            print(("OK  " if match else "DIFF"), s["sample_id"], "|", text)
            if not match:
                print("     ref:", o["transcript"])
    print(f"{ok}/{min(limit, len(samples))} match")


if __name__ == "__main__":
    main()
