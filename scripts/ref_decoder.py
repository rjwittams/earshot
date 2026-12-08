"""Numpy reference of the WebGPU decoder (app/gpu_decoder.js), reading decoder.bin, checked against ONNX Runtime.

One token per step (the prompt is fed token by token, as the GPU runtime does), fp32 throughout.

usage: ref_decoder.py onnx/q4 [n_clips]
"""

import json
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
from transformers import AutoProcessor

from paths import MODEL_DIR


class Ref:
    def __init__(self, d):
        meta = json.load(open(f"{d}/decoder.json"))
        self.cfg = c = meta["config"]
        raw = np.fromfile(f"{d}/decoder.bin", dtype=np.uint8)
        idx = meta["tensors"]

        def get(name):
            t = idx[name]
            return raw[t["offset"]: t["offset"] + t["size"]].view(t["dtype"]).reshape(t["shape"])

        def deq(name):
            K, N, bs = idx[name]["K"], idx[name]["N"], idx[name]["block"]
            q = get(name + ".q").reshape(N, K // 2)
            q = np.stack([q & 15, q >> 4], -1).reshape(N, K // bs, bs).astype(np.float32)
            return (q * get(name + ".s")[:, :, None] + get(name + ".m")[:, :, None]).reshape(N, K)

        self.W = {k: deq(k) for k, v in idx.items() if "K" in v}
        self.w = {k: get(k) for k, v in idx.items() if "K" not in v and not k.endswith((".q", ".s", ".m"))}
        D = c["head_dim"]
        inv = 1.0 / c["rope_theta"] ** (np.arange(0, D, 2, dtype=np.float64) / D)
        ang = np.arange(4096)[:, None] * inv[None]
        self.cos, self.sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    def rms(self, x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.cfg["eps"]) * w

    def rope(self, x, p):
        h = x.shape[-1] // 2
        c, s = self.cos[p], self.sin[p]
        a, b = x[..., :h], x[..., h:]
        return np.concatenate([a * c - b * s, b * c + a * s], -1)

    def attend(self, q, K, V):
        """q [H, D], K/V [KVH, T, D] -> [H*D]"""
        H, D = q.shape
        rep = H // K.shape[0]
        out = np.empty((H, D), np.float32)
        for h in range(H):
            s = K[h // rep] @ q[h] * D ** -0.5
            s = np.exp(s - s.max())
            out[h] = (s / s.sum()) @ V[h // rep]
        return out.reshape(-1)

    def decode(self, prompt, ck, cv, max_new=200):
        c, W, w = self.cfg, self.W, self.w
        H, KVH, D, E = c["heads"], c["kv_heads"], c["head_dim"], c["hidden"]
        kc = [np.zeros((KVH, 0, D), np.float32) for _ in range(c["layers"])]
        vc = [np.zeros((KVH, 0, D), np.float32) for _ in range(c["layers"])]
        out, all_logits = [], []
        tok, p = prompt[0], 0
        while len(out) < max_new:
            x = W["emb"][tok].copy()
            for i in range(c["layers"]):
                l = f"l{i}"
                qkv = W[f"{l}.qkv"] @ self.rms(x, w[f"{l}.ln1"])
                q = self.rope(self.rms(qkv[:E].reshape(H, D), w[f"{l}.qn"]), p)
                k = self.rope(self.rms(qkv[E:E + KVH * D].reshape(KVH, D), w[f"{l}.kn"]), p)
                v = qkv[E + KVH * D:].reshape(KVH, D)
                kc[i] = np.concatenate([kc[i], k[:, None]], 1)
                vc[i] = np.concatenate([vc[i], v[:, None]], 1)
                x = x + W[f"{l}.o"] @ self.attend(q, kc[i], vc[i])
                q = self.rms((W[f"{l}.cq"] @ self.rms(x, w[f"{l}.ln2"])).reshape(H, D), w[f"{l}.cqn"])
                x = x + W[f"{l}.co"] @ self.attend(q, ck[i], cv[i])
                gu = W[f"{l}.gateup"] @ self.rms(x, w[f"{l}.ln3"])
                g, u = gu[: c["inter"]], gu[c["inter"]:]
                x = x + W[f"{l}.down"] @ (g / (1 + np.exp(-g)) * u)
            logits = W["lm"] @ self.rms(x, w["norm"])
            p += 1
            if p < len(prompt):
                tok = prompt[p]
                continue
            all_logits.append(logits)
            tok = int(logits.argmax())
            if tok == 3:
                break
            out.append(tok)
        return out, all_logits


def ort_decode(sess, prompt, ck, cv):
    L = ck.shape[0]
    _, KVH, _, D = next(i.shape for i in sess.get_inputs() if i.name == "past_k_0")
    cache = {f"past_{kv}_{i}": np.zeros((1, KVH, 0, D), np.float32) for i in range(L) for kv in "kv"}
    ids, past, out, all_logits = prompt, 0, [], []
    names = [o.name for o in sess.get_outputs()]
    while len(out) < 200:
        r = dict(zip(names, sess.run(None, {"input_ids": np.array([ids], np.int64), "cross_k": ck, "cross_v": cv, **cache,
                                             "seqlens_k": np.array([past + len(ids) - 1], np.int32),
                                             "total_seq_len": np.array(past + len(ids), np.int32)})))
        past += len(ids)
        cache = {k: r[k.replace("past", "present")] for k in cache}
        all_logits.append(r["logits"][0])
        t = int(r["logits"].argmax())
        if t == 3:
            break
        out.append(t)
        ids = [t]
    return out, all_logits


def main():
    d = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    ref = Ref(d)
    enc = ort.InferenceSession(f"{d}/encoder.onnx")
    dec = ort.InferenceSession(f"{d}/decoder.onnx")
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    proc.feature_extractor.dither = 0.0
    samples = json.load(open(f"{MODEL_DIR}/tests/samples.json"))["samples"][:: max(1, 28 // n)][:n]
    for s in samples:
        a, _ = sf.read(f"{MODEL_DIR}/tests/{s['audio']}", dtype="float32")
        inp = proc.apply_transcription_request(a, language=s["language"])
        feats = inp["input_features"].numpy()
        if feats.shape[1] == 128:
            feats = feats.transpose(0, 2, 1)
        ck, cv = enc.run(["cross_k", "cross_v"], {"features": feats.astype(np.float32)})
        prompt = inp["decoder_input_ids"][0].tolist()
        a_toks, a_log = ref.decode(prompt, ck, cv)
        b_toks, b_log = ort_decode(dec, prompt, ck, cv)
        diff = max(np.abs(x - y).max() for x, y in zip(a_log, b_log))
        print(f"{s['sample_id'][:28]:28} {'same' if a_toks == b_toks else 'DIFF'} {len(a_toks)}/{len(b_toks)} tokens, max |dlogit| {diff:.5f}")


if __name__ == "__main__":
    main()
