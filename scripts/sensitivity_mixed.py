"""Compare asym 4-bit with a few 8-bit layers, via fake quantization (encoder output drift)."""
import torch
import sensitivity as S


def fq_asym(w, bits=4, block=32):
    o, i = w.shape
    wb = w.reshape(o, i // block, block)
    lo, hi = wb.amin(-1, keepdim=True), wb.amax(-1, keepdim=True)
    qmax = 2**bits - 1
    scale = ((hi - lo) / qmax).clamp(min=1e-12)
    zp = torch.round(-lo / scale).clamp(0, qmax)
    q = torch.clamp(torch.round(wb / scale) + zp, 0, qmax)
    return ((q - zp) * scale).reshape(o, i)


S.fake_quant = fq_asym
_orig_main = S.main


def main():
    from transformers import AutoProcessor
    import soundfile as sf
    proc = AutoProcessor.from_pretrained(S.MODEL_DIR)
    model = S.load_model()
    enc = S.EncoderWrapper(model).eval()
    feats = []
    for c in S.CLIPS:
        a, sr = sf.read(f"{S.MODEL_DIR}/tests/audio/{c}.wav", dtype="float32")
        f = proc.feature_extractor(a, sampling_rate=sr, return_tensors="pt")
        feats.append(f["input_features"][:, : int(f["attention_mask"].sum())])
    with torch.no_grad():
        ref = [enc(f) for f in feats]
    e = model.model.encoder
    orig = {m: m.weight.data.clone() for _, m in S.linears(e)}

    def run(eight_layers, eight_sub=False):
        for n, m in S.linears(e):
            w = orig[m]
            idx = int(n.split(".")[1]) if n.startswith("layers.") else None
            bits = 8 if (idx in eight_layers) or (eight_sub and n.startswith("subsampler")) else 4
            m.weight.data = fq_asym(w.reshape(w.shape[0], -1), bits).reshape(w.shape)
        with torch.no_grad():
            out = [enc(f) for f in feats]
        num = sum(((o[0] - r[0]).norm() ** 2 + (o[1] - r[1]).norm() ** 2) for o, r in zip(out, ref))
        den = sum((r[0].norm() ** 2 + r[1].norm() ** 2) for r in ref)
        return float((num / den).sqrt())

    for label, layers, sub in [("asym all 4", [], False), ("asym +sub8", [], True), ("asym 0-4 @8", range(5), True),
                               ("asym 0-7 @8", range(8), True), ("asym 0-4,20-23 @8", [*range(5), *range(20, 24)], True)]:
        print(f"{label:22s} drift={run(set(layers), sub):.4f}")


main()
