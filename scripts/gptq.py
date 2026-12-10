"""GPTQ for the 4-bit encoder: the same MatMulNBits graph and layout as quantize.py's (asym, block 32), with the
4-bit weights chosen by GPTQ (Frantar et al. 2022, arxiv.org/abs/2210.17323) instead of rounding each to nearest.

    gptq.py <fp32 encoder.onnx> <4-bit encoder.onnx> <calibration manifest.jsonl> <out encoder.onnx> [--clips 160]
    gptq.py <fp32 encoder.onnx> <4-bit encoder.onnx> --check

GPTQ rounds a weight matrix one input column at a time and spreads each column's rounding error over the columns
not yet rounded, weighted by how the layer's real inputs correlate (H = sum of x xT over calibration frames), so
the layer's output moves less than with round-to-nearest. Every input here comes from the fp32 encoder
(not from the already-quantized layers before it). The groups' scales and zero points use ONNX Runtime's own rule
(MlasQuantizeBlockwise): range widened to include 0, scale = range / 15, zero point rounded. --check runs the
same code with H = I, where GPTQ reduces to round-to-nearest, and must reproduce the 4-bit file byte for byte.

Calibration as cohere-metal's tools/export_compact.py: 160 clips of LibriSpeech dev-clean, which shares no
speakers with the test sets. Runs on CUDA (feta).
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

GROUP, BITS = 32, 4
QMAX = (1 << BITS) - 1


def attr(node, name):
    return helper.get_attribute_value(next(a for a in node.attribute if a.name == name))


def params(w):
    """Scale and zero point of each row of a group [N, GROUP], as ONNX Runtime's range2scalezp (fp32)."""
    lo = torch.clamp(w.min(1).values, max=0.0)
    hi = torch.clamp(w.max(1).values, min=0.0)
    # a true division (CUDA turns division by a Python number into multiplying by its reciprocal, 1 ulp off)
    scale = (hi - lo) / torch.full_like(hi, QMAX)
    zp_f = torch.where(scale != 0, -lo / torch.where(scale != 0, scale, 1.0), lo)
    zp = torch.where(zp_f < 0, 0.0, torch.where(zp_f > QMAX, float(QMAX), torch.round(zp_f + 0.0)))
    # roundf rounds halves away from zero; torch.round to even: fix the halves (zp_f >= 0 here)
    zp = torch.where((zp_f >= 0) & (zp_f <= QMAX) & (zp_f - torch.floor(zp_f) == 0.5), torch.floor(zp_f) + 1, zp)
    return scale, zp


def quant(w, scale, zp):
    """Each row's 4-bit code for column w [N], as MlasQuantizeBlockwise: clamp(roundf(w * (1 / scale) + zp))."""
    one = torch.ones_like(scale)
    recip = torch.where(scale != 0, one / torch.where(scale != 0, scale, one), 0.0)
    # w * recip + zp as one fused multiply-add (the product isn't rounded: exact in float64), rounded once to fp32,
    # then roundf (halves away from zero)
    v = (w.double() * recip.double() + zp.double()).float().double()
    f = torch.floor(v)
    frac = v - f  # exact; adding 0.5 instead would round 0.49999997 up
    r = torch.where((frac > 0.5) | ((frac == 0.5) & (v >= 0)), f + 1, f)
    return torch.clamp(r, 0, QMAX).float()


def gptq(W, H, block=128, damp=0.01):
    """W [N, K] (rows = outputs), H [K, K]. Returns codes [N, K] uint8, scales [N, K/GROUP], zero points same."""
    W = W.clone()
    N, K = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(K, device=H.device, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).to(W.dtype)
    codes = torch.zeros(N, K, dtype=torch.uint8, device=W.device)
    scales = torch.zeros(N, K // GROUP, dtype=W.dtype, device=W.device)
    zps = torch.zeros_like(scales)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1, Err1, Hinv1 = W[:, i1:i2].clone(), torch.zeros(N, i2 - i1, dtype=W.dtype, device=W.device), Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % GROUP == 0:
                s, z = params(W1[:, i:i + GROUP])
                scales[:, col // GROUP], zps[:, col // GROUP] = s, z
            s, z = scales[:, col // GROUP], zps[:, col // GROUP]
            w = W1[:, i]
            q = quant(w, s, z)
            codes[:, col] = q.to(torch.uint8)
            err = (w - (q - z) * s) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return codes, scales, zps


def pack(codes, scales, zps):
    """MatMulNBits layout: B [N, K/32, 16] two codes a byte (low nibble first), scales [N, K/32], zero points
    [N, ceil(K/32 / 2)] two a byte."""
    c = codes.cpu().numpy()
    N, K = c.shape
    B = (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8).reshape(N, K // GROUP, GROUP // 2)
    z = zps.cpu().numpy().astype(np.uint8)
    if z.shape[1] % 2:
        z = np.concatenate([z, np.zeros((N, 1), np.uint8)], 1)
    Z = (z[:, 0::2] | (z[:, 1::2] << 4)).astype(np.uint8)
    return B, scales.cpu().numpy().astype(np.float32), Z


def hessians(fp32_path, inputs, manifest, clips):
    """sum of x xT over calibration frames for each MatMul input, from the fp32 encoder on CUDA."""
    import onnxruntime as ort
    import soundfile as sf
    from transformers import AutoProcessor

    m = onnx.load(fp32_path)
    m.graph.output.extend(helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None) for n in inputs)
    ort.preload_dlls()
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CUDAExecutionProvider"])
    del m
    proc = AutoProcessor.from_pretrained(Path(__file__).resolve().parent.parent / "models/nano")
    proc.feature_extractor.dither = 0.0
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines()]
    random.Random(0).shuffle(rows)
    H, frames = {}, 0
    for k, c in enumerate(rows[:clips]):
        audio, sr = sf.read(c["wav"], dtype="float32")
        fe = proc.feature_extractor(audio, sampling_rate=sr, return_tensors="np")
        n = int(fe["attention_mask"].sum())
        outs = sess.run(inputs, {"features": fe["input_features"][:, :n].astype(np.float32)})
        for name, x in zip(inputs, outs):
            x = torch.from_numpy(x.reshape(-1, x.shape[-1])).to("cuda", torch.float64)
            H[name] = H.get(name, 0) + x.T @ x
        frames += outs[0].reshape(-1, outs[0].shape[-1]).shape[0]
        if k % 20 == 0:
            print(f"calibration {k}/{clips}", flush=True)
    return {n: (h / frames) for n, h in H.items()}


def main():
    a = sys.argv[1:]
    fp32_path, q_path = a[0], a[1]
    check = "--check" in a
    q = onnx.load(q_path)
    f = onnx.load(fp32_path)
    finit = {i.name: i for i in f.graph.initializer}
    nodes = [n for n in q.graph.node if n.op_type == "MatMulNBits"]
    assert all(attr(n, "bits") == BITS and attr(n, "block_size") == GROUP for n in nodes)
    inputs = sorted({n.input[0] for n in nodes})
    H = None
    if not check:
        clips = int(a[a.index("--clips") + 1]) if "--clips" in a else 160
        H = hessians(fp32_path, inputs, a[2], clips)
    qinit = {i.name: i for i in q.graph.initializer}
    worst = 0
    for k, n in enumerate(nodes):
        wname = n.input[1].removesuffix("_Q4")
        W = torch.from_numpy(numpy_helper.to_array(finit[wname]).T.copy()).to("cuda", torch.float32)  # [N, K]
        Kdim = W.shape[1]
        h = torch.eye(Kdim, device="cuda", dtype=torch.float64) if check else H[n.input[0]]
        B, S, Z = pack(*gptq(W, h))
        old = [numpy_helper.to_array(qinit[x]) for x in n.input[1:4]]
        if check:
            same = [np.array_equal(B, old[0]), np.array_equal(S.reshape(old[1].shape), old[1]), np.array_equal(Z, old[2])]
            if not all(same):
                bad = (B != old[0]).mean()
                print(n.name, "differs", same, f"{100 * bad:.4f}% of code bytes", flush=True)
                worst = max(worst, bad)
            continue
        for name, arr in zip(n.input[1:4], (B, S.reshape(old[1].shape), Z)):
            qinit[name].CopyFrom(numpy_helper.from_array(arr, name))
        if k % 25 == 0:
            print(f"gptq {k}/{len(nodes)} {n.name}", flush=True)
    if check:
        print("identical to round-to-nearest" if worst == 0 else f"worst {100 * worst:.4f}% of bytes differ")
        return
    out = Path(a[3])
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(q, str(out), save_as_external_data=True, location=out.name + ".data")
    print("wrote", out)


if __name__ == "__main__":
    main()
