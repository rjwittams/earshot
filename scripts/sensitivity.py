"""Which encoder weights hurt most at 4-bit? Fake-quantize groups and measure encoder output drift."""

import json

import soundfile as sf
import torch
from transformers import AutoProcessor

from wrappers import MODEL_DIR, EncoderWrapper, load_model

CLIPS = ["en_us-1852__row_000300", "fr_fr-1735__row_000425", "cmn_hans_cn-1759__row_000709", "pl_pl-1735__row_000378"]


def fake_quant(w, bits=4, block=32):
    """Symmetric RTN along the input dim, like MatMulNBits with is_symmetric=True."""
    out_f, in_f = w.shape
    wb = w.reshape(out_f, in_f // block, block)
    qmax = 2 ** (bits - 1) - 1
    scale = wb.abs().amax(-1, keepdim=True) / qmax
    q = torch.clamp(torch.round(wb / scale.clamp(min=1e-12)), -qmax - 1, qmax)
    return (q * scale).reshape(out_f, in_f)


def linears(module):
    for name, m in module.named_modules():
        if isinstance(m, torch.nn.Linear):
            yield name, m
        elif isinstance(m, torch.nn.Conv1d) and m.kernel_size == (1,):
            yield name, m


def main():
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    model = load_model()
    enc = EncoderWrapper(model).eval()
    feats = []
    for c in CLIPS:
        a, sr = sf.read(f"{MODEL_DIR}/tests/audio/{c}.wav", dtype="float32")
        f = proc.feature_extractor(a, sampling_rate=sr, return_tensors="pt")
        feats.append(f["input_features"][:, : int(f["attention_mask"].sum())])

    @torch.no_grad()
    def outputs():
        return [enc(f) for f in feats]

    ref = outputs()

    def drift():
        out = outputs()
        # relative error of the cross-attention K/V the decoder actually sees
        num = sum(((o[0] - r[0]).norm() ** 2 + (o[1] - r[1]).norm() ** 2) for o, r in zip(out, ref))
        den = sum((r[0].norm() ** 2 + r[1].norm() ** 2) for r in ref)
        return float((num / den).sqrt())

    def with_quant(mods, bits=4):
        saved = [m.weight.data.clone() for m in mods]
        for m in mods:
            w = m.weight.data
            m.weight.data = fake_quant(w.reshape(w.shape[0], -1), bits).reshape(w.shape)
        d = drift()
        for m, s in zip(mods, saved):
            m.weight.data = s
        return d

    e = model.model.encoder
    results = {}
    every = [m for _, m in linears(e)]
    results["all_4bit"] = with_quant(every)
    results["all_8bit"] = with_quant(every, 8)
    for kind in ["feed_forward1", "self_attn", "conv", "feed_forward2", "subsampler"]:
        results[f"type:{kind}"] = with_quant([m for n, m in linears(e) if kind in n])
    for i, layer in enumerate(e.layers):
        results[f"layer:{i}"] = with_quant([m for _, m in linears(layer)])
    print(json.dumps(results, indent=1))
    json.dump(results, open("onnx/sensitivity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
