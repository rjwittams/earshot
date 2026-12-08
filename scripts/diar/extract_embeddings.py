"""Per-segment embeddings: mean and std of every ASR encoder layer's output, plus a WeSpeaker ResNet34 baseline.

  PYTHONPATH=scripts .venv/bin/python scripts/diar/extract_embeddings.py --seg data/diar/segments \
      --wespeaker data/diar/wespeaker/voxceleb_resnet34_LM.onnx --out data/diar/emb.npz

Output npz: enc_mean / enc_std [N, L+1, E] float16 (index 0 = subsampler output, i = conformer layer i-1),
wespeaker [N, 256], plus rec/spk/dur arrays aligned with segments.jsonl. Each segment is encoded on its own.
"""

import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort
import torch
import torchaudio.compliance.kaldi as kaldi
from transformers import AutoProcessor

from paths import MODEL_DIR
from wrappers import conformer_block, load_model

SR = 16000


@torch.inference_mode()
def encoder_taps(enc, feats):
    x = enc.subsampler(feats)
    pos = torch.arange(x.shape[1])[None]
    pe = enc.rotary_emb(x, pos)
    taps = [x[0]]
    for layer in enc.layers:
        x = conformer_block(layer, x, pe)
        taps.append(x[0])
    return torch.stack(taps)  # [L+1, S, E]


def wespeaker_feats(wav):
    w = torch.from_numpy(wav.astype(np.float32))[None]  # int16-scale, as WeSpeaker expects
    f = kaldi.fbank(w, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                    sample_frequency=SR, window_type="hamming", energy_floor=0.0)
    return (f - f.mean(0, keepdim=True)).numpy()[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="data/diar/segments")
    ap.add_argument("--wespeaker", default="data/diar/wespeaker/voxceleb_resnet34_LM.onnx")
    ap.add_argument("--out", default="data/diar/emb.npz")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    meta = [json.loads(l) for l in open(os.path.join(args.seg, "segments.jsonl"))]
    model = load_model()
    enc = model.model.encoder
    fe = AutoProcessor.from_pretrained(MODEL_DIR).feature_extractor
    ws = ort.InferenceSession(args.wespeaker, providers=["CPUExecutionProvider"])
    means, stds, wes, frames = [], [], [], []
    t_enc = t_ws = 0.0
    cur, npz = None, None
    for i, m in enumerate(meta):
        if m["rec"] != cur:
            cur, npz = m["rec"], np.load(os.path.join(args.seg, f"{m['rec']}.npz"))
        wav = npz[m["key"]]
        audio = wav.astype(np.float32) / 32768.0
        f = fe(audio, sampling_rate=SR, return_tensors="np")
        n = int(f["attention_mask"].sum())
        feats = torch.from_numpy(f["input_features"][:, :n].astype(np.float32))
        t0 = time.time()
        taps = encoder_taps(enc, feats)
        t1 = time.time()
        e = ws.run(None, {"feats": wespeaker_feats(wav)})[0][0]
        t2 = time.time()
        t_enc += t1 - t0
        t_ws += t2 - t1
        means.append(taps.mean(1).numpy().astype(np.float16))
        stds.append(taps.std(1).numpy().astype(np.float16))
        wes.append(e)
        frames.append(taps.shape[1])
        if i == 0:
            print(f"{len(audio) / SR:.2f} s -> {n} feature frames -> {taps.shape[1]} encoder frames "
                  f"({len(audio) / SR / taps.shape[1] * 1000:.1f} ms/frame)")
        if i % 100 == 0:
            print(i, len(meta), f"enc {t_enc:.1f}s wespeaker {t_ws:.1f}s", flush=True)
    dur = np.array([m["end"] - m["start"] for m in meta])
    print(f"audio {dur.sum():.0f} s; encoder (all layers, CPU) {t_enc:.1f} s; wespeaker {t_ws:.1f} s; "
          f"mean {dur.sum() / np.sum(frames) * 1000:.1f} ms/encoder frame")
    np.savez(args.out, enc_mean=np.stack(means), enc_std=np.stack(stds), wespeaker=np.stack(wes),
             rec=np.array([m["rec"] for m in meta]), spk=np.array([m["spk"] for m in meta]), dur=dur,
             t_enc=t_enc, t_ws=t_ws)


if __name__ == "__main__":
    main()
