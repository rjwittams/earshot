"""Compare the fused decoder against the traced one: same greedy tokens, logits close.

usage: check_fused.py <variant dir with encoder.onnx + decoder.onnx> <fused decoder.onnx> [n_clips]
"""

import json
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
from transformers import AutoProcessor

from paths import MODEL_DIR
L, KVH, D = 4, 4, 128


def main():
    var, fused_path = sys.argv[1], sys.argv[2]
    n_clips = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    so = ort.SessionOptions()
    enc = ort.InferenceSession(f"{var}/encoder.onnx", so)
    old = ort.InferenceSession(f"{var}/decoder.onnx", so)
    new = ort.InferenceSession(fused_path, so)
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    proc.feature_extractor.dither = 0.0
    samples = json.load(open(f"{MODEL_DIR}/tests/samples.json"))["samples"][:: max(1, 28 // n_clips)][:n_clips]
    same, worst = 0, 0.0
    for s in samples:
        a, _ = sf.read(f"{MODEL_DIR}/tests/{s['audio']}", dtype="float32")
        inp = proc.apply_transcription_request(a, language=s["language"])
        feats = inp["input_features"].numpy().transpose(0, 2, 1) if inp["input_features"].shape[1] == 128 else inp["input_features"].numpy()
        ck, cv = enc.run(["cross_k", "cross_v"], {"features": feats.astype(np.float32)})
        prompt = inp["decoder_input_ids"][0].tolist()
        toks = {}
        for name in ("old", "new"):
            ids, out, diffs = prompt, [], []
            pk = np.zeros((L, KVH, 0, D), np.float32); pv = pk.copy()
            pkl = [np.zeros((1, KVH, 0, D), np.float32) for _ in range(L)]; pvl = [x.copy() for x in pkl]
            P = 0
            while len(out) < 200:
                x = np.array([ids], np.int64)
                if name == "old":
                    logits, pk, pv = old.run(None, {"input_ids": x, "past_k": pk, "past_v": pv, "cross_k": ck, "cross_v": cv})
                else:
                    feed = {"input_ids": x, "cross_k": ck, "cross_v": cv,
                            "seqlens_k": np.array([P + len(ids) - 1], np.int32), "total_seq_len": np.array(P + len(ids), np.int32)}
                    for i in range(L):
                        feed[f"past_k_{i}"], feed[f"past_v_{i}"] = pkl[i], pvl[i]
                    r = new.run(None, feed)
                    logits = r[0]
                    pkl = r[1::2]; pvl = r[2::2]
                P += len(ids)
                if name == "new" and len(out) < len(toks["old"][1]):
                    diffs.append(np.abs(logits - toks["old"][1][len(out)]).max())
                best = int(logits[0].argmax())
                out.append(logits.copy()) if False else None
                if best == 3:
                    break
                out.append(best)
                ids = [best]
            toks[name] = (out, None)
            if name == "old":
                # rerun old to capture logits per step for comparison
                ids, steps = prompt, []
                pk = np.zeros((L, KVH, 0, D), np.float32); pv = pk.copy()
                for t in [None] + out:
                    if t is not None:
                        ids = [t]
                    logits, pk, pv = old.run(None, {"input_ids": np.array([ids], np.int64), "past_k": pk, "past_v": pv, "cross_k": ck, "cross_v": cv})
                    steps.append(logits)
                toks["old"] = (out, steps)
            else:
                d = max(diffs) if diffs else 0
        eq = toks["old"][0] == toks["new"][0]
        same += eq
        worst = max(worst, d)
        print(f"{s['sample_id'][:28]:28} {'same' if eq else 'DIFF'} {len(toks['old'][0])}/{len(toks['new'][0])} tokens, max |dlogit| {d:.4f}")
    print(f"{same}/{len(samples)} identical, worst logit diff {worst:.4f}")


if __name__ == "__main__":
    main()
