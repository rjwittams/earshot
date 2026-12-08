"""Pack the 4-bit decoder for the hand-written WebGPU runtime (app/gpu_decoder.js).

Reads the quantized tensors straight out of <variant>/decoder.onnx (the fused build_decoder.py graph, after
quantize.py and fix_gather.py), so the weights are bit-identical to what ONNX Runtime runs. Each 4-bit matrix is
stored row-major by output: q [N, K/2] bytes (low nibble = even k), and per-block (32 or 64) f32 scale and min
(min = -zero_point * scale), so dequantization is q * scale + min. Matrices that share an input are
concatenated by rows: q|k|v and gate|up.

Writes <variant>/decoder.bin (tensors aligned to 256 bytes) and <variant>/decoder.json (config + index).

usage: export_webgpu.py onnx/q4
"""

import json
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ALIGN = 256


def main():
    d = sys.argv[1]
    m = onnx.load(f"{d}/decoder.onnx")
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    nodes = {n.name: n for n in m.graph.node}
    attrs = lambda n: {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}

    def mat(prefix):
        n = nodes[f"{prefix}_Q4"]
        a = attrs(n)
        K, N, bs = a["K"], a["N"], a["block_size"]
        assert a["bits"] == 4 and bs % 8 == 0, a
        nb = K // bs
        q = init[n.input[1]].reshape(N, K // 2)
        s = init[n.input[2]].reshape(N, nb).astype(np.float32)
        zp = init[n.input[3]].reshape(N, -1)
        z = np.stack([zp & 15, zp >> 4], -1).reshape(N, -1)[:, :nb].astype(np.float32)
        return {"q": q, "s": s, "m": -z * s, "K": K, "N": N, "bs": bs}

    def cat(*ms):
        assert len({x["K"] for x in ms}) == 1
        return {"q": np.concatenate([x["q"] for x in ms]), "s": np.concatenate([x["s"] for x in ms]),
                "m": np.concatenate([x["m"] for x in ms]), "K": ms[0]["K"], "N": sum(x["N"] for x in ms), "bs": ms[0]["bs"]}

    def norm_w(name):
        n = nodes[name]
        return init[n.input[2] if n.op_type == "SkipSimplifiedLayerNormalization" else n.input[1]].astype(np.float32)

    gqa = attrs(nodes["l0.gqa"])
    L = sum(1 for k in nodes if k.endswith(".gqa"))
    emb_q = init["emb_packed"]
    V = emb_q.shape[0]
    E = emb_q.shape[1] * 2
    emb_s = init["emb_scales"].reshape(V, -1).astype(np.float32) if "emb_scales" in init else None
    if emb_s is None:  # find the scales initializer used by the rewritten gather
        cands = [k for k, v in init.items() if k.startswith("emb") and v.dtype == np.float32 and v.ndim == 2]
        emb_s = init[cands[0]].astype(np.float32)
    ebs = E // emb_s.shape[1]
    emb_z = init["emb_zp"].reshape(V, -1)[:, : E // ebs].astype(np.float32)

    tensors = {"emb": {"q": emb_q, "s": emb_s, "m": -emb_z * emb_s, "K": E, "N": V, "bs": ebs}}
    for i in range(L):
        p = f"l{i}"
        tensors[f"{p}.qkv"] = cat(mat(f"{p}.q"), mat(f"{p}.k"), mat(f"{p}.v"))
        tensors[f"{p}.o"] = mat(f"{p}.o")
        tensors[f"{p}.cq"] = mat(f"{p}.cq")
        tensors[f"{p}.co"] = mat(f"{p}.co")
        tensors[f"{p}.gateup"] = cat(mat(f"{p}.gate"), mat(f"{p}.up"))
        tensors[f"{p}.down"] = mat(f"{p}.down")
        for ln in ("ln1", "ln2", "ln3", "qn", "kn", "cqn"):
            tensors[f"{p}.{ln}"] = norm_w(f"{p}.{ln}")
    tensors["norm"] = norm_w("norm")
    tensors["lm"] = mat("lm_head")

    index, blobs, off = {}, [], 0

    def put(name, arr):
        nonlocal off
        b = np.ascontiguousarray(arr).tobytes()
        index[name] = {"offset": off, "size": len(b), "dtype": str(arr.dtype), "shape": list(arr.shape)}
        pad = (-len(b)) % ALIGN
        blobs.append(b + b"\0" * pad)
        off += len(b) + pad

    for name, t in tensors.items():
        if isinstance(t, dict):
            put(name + ".q", t["q"]); put(name + ".s", t["s"]); put(name + ".m", t["m"])
            index[name] = {"K": t["K"], "N": t["N"], "block": t["bs"]}
        else:
            put(name, t)

    eps = attrs(nodes["l0.ln1"])["epsilon"]
    H, KVH = gqa["num_heads"], gqa["kv_num_heads"]
    cfg = {"layers": L, "hidden": E, "heads": H, "kv_heads": KVH, "head_dim": E // H, "vocab": V,
           "inter": tensors["l0.down"]["K"], "eps": eps, "rope_theta": 10000.0}
    with open(f"{d}/decoder.bin", "wb") as f:
        for b in blobs:
            f.write(b)
    json.dump({"config": cfg, "tensors": index}, open(f"{d}/decoder.json", "w"), indent=0)
    print(f"{d}/decoder.bin", round(off / 2**20, 1), "MB", cfg)


if __name__ == "__main__":
    main()
