"""Which decoder weights cost accuracy at 4 bits? Fake-quantize the transformers decoder group by group and decode a
panel (FLEURS, librispeech.py fleurs), greedy, on CUDA (feta).

    decoder_sensitivity.py <model dir> <manifest.jsonl> <refs.jsonl> <out dir> [config ...]

Quantization follows ONNX Runtime's MatMulNBits rule (MlasQuantizeBlockwise), which the shipped decoder uses:
asymmetric, blocks of 64 along the input, range widened to include 0, scale = range / (2^bits - 1), zero point
rounded. The embedding and the output projection are tied in transformers but quantized separately in the ONNX
graph (Gather and MatMul), so they are untied here; both are blocked along the hidden size.

A config names the groups kept at 8 bits (the rest at 4), "+"-joined: emb, lm, self, cross, mlp, l0..l3; or
"fp32" (nothing quantized) and "all4" (everything at 4 bits). Each writes <out dir>/<config>.jsonl in
librispeech.py's row format, so librispeech.py score compares them.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from librispeech import MAX_LENGTH, done_ids  # noqa: E402


def fake_quant(w: torch.Tensor, bits: int, block: int = 64) -> torch.Tensor:
    """w [out, in], blocked along in."""
    o, i = w.shape
    wb = w.reshape(o, i // block, block).double()
    lo, hi = wb.amin(-1, keepdim=True).clamp(max=0), wb.amax(-1, keepdim=True).clamp(min=0)
    qmax = 2**bits - 1
    scale = (hi - lo) / qmax
    safe = torch.where(scale == 0, torch.ones_like(scale), scale)
    zp = torch.round(-lo / safe).clamp(0, qmax)
    q = torch.clamp(torch.round(wb / safe) + zp, 0, qmax)
    return ((q - zp) * scale).reshape(o, i).to(w.dtype)


def groups(name: str) -> set[str]:
    g = set()
    if "embed_tokens" in name:
        g.add("emb")
    elif name == "lm_head":
        g.add("lm")
    else:
        g.add("self" if ".self_attn." in name else "cross" if ".encoder_attn." in name else "mlp")
        g.add(f"l{name.split('.layers.')[1].split('.')[0]}")
    return g


def main():
    import soundfile as sf
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model_dir, manifest, _refs, out_dir, *configs = sys.argv[1:]
    proc = AutoProcessor.from_pretrained(model_dir)
    proc.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.float32).to("cuda").eval()
    lm = model.get_output_embeddings()
    lm.weight = torch.nn.Parameter(lm.weight.detach().clone())  # untie from the embedding
    mats = {n: m for n, m in model.named_modules()
            if (n.startswith("model.decoder.") and isinstance(m, (torch.nn.Linear, torch.nn.Embedding))) or n == "lm_head"}
    orig = {n: m.weight.detach().clone() for n, m in mats.items()}
    print(f"{len(mats)} matrices")
    clips = [json.loads(line) for line in Path(manifest).read_text().splitlines()]
    audio = {c["id"]: sf.read(c["wav"], dtype="float32")[0] for c in clips}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        keep8 = set() if cfg in ("fp32", "all4") else set(cfg.split("+"))
        with torch.no_grad():
            for n, m in mats.items():
                w = orig[n]
                m.weight.copy_(w if cfg == "fp32" else fake_quant(w, 8 if groups(n) & keep8 else 4))
        out = f"{out_dir}/{cfg}.jsonl"
        done = done_ids(out)
        t0 = time.perf_counter()
        with open(out, "a") as fh:
            for c in clips:
                if c["id"] in done:
                    continue
                inp = proc.apply_transcription_request(audio[c["id"]], language=c.get("lang", "en"), transcript_mode="verbatim").to("cuda")
                with torch.no_grad():
                    o = model.generate(**inp, do_sample=False, num_beams=1, max_length=MAX_LENGTH)
                hyp = proc.decode(o.sequences if hasattr(o, "sequences") else o, skip_special_tokens=True)[0].strip()
                fh.write(json.dumps({"id": c["id"], "hyp": hyp, "proc_s": 0.0}) + "\n")
        print(f"{cfg}: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
