"""Word error rate of Earshot's ONNX models on LibriSpeech, on an NVIDIA GPU (run on feta).

    librispeech.py prep <LibriSpeech/test-clean> <out dir>        manifest.jsonl + refs.jsonl
    librispeech.py run <onnx dir> <manifest.jsonl> <out.jsonl> [--mode verbatim|clean] [--encoder encoder.onnx]
                       [--decoder path/decoder.onnx] [--limit N]
    librispeech.py score <refs.jsonl> <out.jsonl>...

Decodes greedily, as the browser does: the same prompt (language given as English), features without dither,
up to 512 tokens. Everything runs on the GPU through ONNX Runtime's CUDA provider. The one exception ONNX Runtime
insists on is shape arithmetic (Shape/Gather/Unsqueeze/Concat/Div on a few int64 values, which it keeps on the CPU
by design); any other operator placed on the CPU is an error rather than a silent slowdown. Its GroupQueryAttention
runs on CUDA in fp16 only, so the fp32 decoder needs an fp16 copy (--decoder): onnxruntime.transformers.float16
convert_float_to_float16 of decoder.onnx. The browser decodes with its own WGSL decoder, so this changes rounding in
the decoder only; the encoder, which quantization experiments change, is the browser's own file.

Scoring follows cohere-metal's bench (github.com/BradleyFarquharson/cohere-metal, MIT), so the numbers line up
with its README: both sides through Whisper's English normalizer (transformers' EnglishTextNormalizer, no
spelling map), WER as total edits over total reference words.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

EOS, MAX_LENGTH = 3, 512


def prep(root: Path, out: Path) -> None:
    import soundfile as sf

    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "manifest.jsonl").open("w") as m, (out / "refs.jsonl").open("w") as r:
        for trans in sorted(root.glob("*/*/*.trans.txt")):
            for line in trans.read_text().splitlines():
                cid, _, text = line.partition(" ")
                wav = trans.parent / f"{cid}.flac"
                dur = round(sf.info(str(wav)).duration, 4)
                m.write(json.dumps({"id": cid, "wav": str(wav), "dur": dur}) + "\n")
                r.write(json.dumps({"id": cid, "ref": text, "dur": dur}) + "\n")
                n += 1
    print(f"{n} clips")


SHAPE_OPS = {"Shape", "Gather", "Unsqueeze", "Concat", "Div"}  # on int64 shape values, kept on the CPU by ONNX Runtime


def cpu_ops(path: str) -> set[str]:
    """The operator types ONNX Runtime places on the CPU for this model (from its verbose placement log)."""
    import re
    import subprocess

    code = ("import onnxruntime as ort, sys; ort.preload_dlls(); so = ort.SessionOptions(); so.log_severity_level = 0; "
            "ort.InferenceSession(sys.argv[1], so, providers=['CUDAExecutionProvider'])")
    log = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True).stderr
    ops, on_cpu = set(), False
    for line in log.splitlines():
        if "VerifyEachNodeIsAssignedToAnEp" not in line:
            continue
        if m := re.search(r"placed on \[(\w+)\]", line):
            on_cpu = m.group(1) == "CPUExecutionProvider"
        elif on_cpu and (m := re.search(r"\]\s+(\w+) \(", line)):
            ops.add(m.group(1))
    return ops


def session(path: str):
    import onnxruntime as ort

    ort.preload_dlls()  # CUDA and cuDNN from the nvidia-* wheels
    so = ort.SessionOptions()
    cpu = cpu_ops(path)
    if cpu - SHAPE_OPS:
        raise SystemExit(f"{path}: {sorted(cpu - SHAPE_OPS)} would run on the CPU")
    if not cpu:
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    s = ort.InferenceSession(path, so, providers=["CUDAExecutionProvider"])
    if s.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit(f"{path}: not on the GPU ({s.get_providers()})")
    return s


def run(onnx_dir: str, manifest: str, out: str, mode: str, encoder: str, decoder: str, limit: int) -> None:
    import soundfile as sf
    import torch
    from transformers import AutoProcessor

    assert torch.cuda.is_available(), "no CUDA"
    here = Path(__file__).resolve().parent.parent
    proc = AutoProcessor.from_pretrained(here / "models/nano")
    proc.feature_extractor.dither = 0.0  # as the browser
    tok = proc.tokenizer
    enc = session(f"{onnx_dir}/{encoder}")
    dec = session(decoder or f"{onnx_dir}/decoder.onnx")
    kvt = {"tensor(float16)": np.float16}.get(dec.get_inputs()[1].type, np.float32)
    prompt = [13764, *tok.convert_tokens_to_ids(["<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>", "<|en|>"])]
    fused = "past_k_0" in [i.name for i in dec.get_inputs()]
    assert fused, "expects the fused decoder (build_decoder.py)"
    fp16 = enc.get_inputs()[0].type == "tensor(float16)"  # features in fp16 (both encoders take fp32 so far)
    clips = [json.loads(line) for line in Path(manifest).read_text().splitlines()][:limit]
    done = set()
    if Path(out).exists():
        done = {json.loads(line)["id"] for line in Path(out).read_text().splitlines() if line.strip()}
    with open(out, "a") as fh:
        for k, c in enumerate(clips):
            if c["id"] in done:
                continue
            audio, sr = sf.read(c["wav"], dtype="float32")
            t0 = time.perf_counter()
            fe = proc.feature_extractor(audio, sampling_rate=sr, return_tensors="np")
            n = int(fe["attention_mask"].sum())
            feats = fe["input_features"][:, :n].astype(np.float16 if fp16 else np.float32)
            ck, cv = (x.astype(kvt) for x in enc.run(["cross_k", "cross_v"], {"features": feats}))
            L, heads, dim = ck.shape[0], 4, ck.shape[3]
            cache = {f"past_{kv}_{i}": np.zeros((1, heads, 0, dim), kvt) for i in range(L) for kv in "kv"}
            ids, past, toks = np.array([prompt], np.int64), 0, []
            while len(prompt) + len(toks) < MAX_LENGTH:
                m = ids.shape[1]
                outs = dict(zip([x.name for x in dec.get_outputs()], dec.run(None, {
                    "input_ids": ids, "cross_k": ck, "cross_v": cv, **cache,
                    "seqlens_k": np.array([past + m - 1], np.int32), "total_seq_len": np.array(past + m, np.int32)})))
                past += m
                cache = {key: outs[key.replace("past", "present")] for key in cache}
                t = int(outs["logits"].argmax(-1).reshape(-1)[0])
                if t == EOS:
                    break
                toks.append(t)
                ids = np.array([[t]], np.int64)
            hyp = tok.decode(toks, skip_special_tokens=True).strip()
            fh.write(json.dumps({"id": c["id"], "hyp": hyp, "proc_s": time.perf_counter() - t0, "tokens": len(toks)}) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"{k}/{len(clips)} {hyp[:70]}", flush=True)


def edits(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def score(refs_path: str, outs: list[str]) -> None:
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    norm = EnglishTextNormalizer({})
    refs = {r["id"]: r for r in map(json.loads, Path(refs_path).read_text().splitlines())}
    print(f"{'run':40} {'clips':>5} {'WER':>6} {'RTFx':>6} {'p50 ms':>7}")
    for o in outs:
        rows = [json.loads(line) for line in Path(o).read_text().splitlines() if line.strip()]
        errs = words = 0
        for row in rows:
            ref, hyp = norm(refs[row["id"]]["ref"]).split(), norm(row["hyp"]).split()
            errs += edits(ref, hyp)
            words += len(ref)
        secs = sum(refs[r["id"]]["dur"] for r in rows)
        proc = [r["proc_s"] for r in rows]
        print(f"{o:40} {len(rows):5} {100 * errs / max(1, words):5.2f}% {secs / max(1e-9, sum(proc)):6.0f} {1000 * float(np.median(proc)):7.1f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d  # noqa: E731
    if a[0] == "prep":
        prep(Path(a[1]), Path(a[2]))
    elif a[0] == "run":
        run(a[1], a[2], a[3], opt("--mode", "verbatim"), opt("--encoder", "encoder.onnx"), opt("--decoder", ""), int(opt("--limit", "100000")))
    elif a[0] == "score":
        score(a[1], [x for x in a[2:] if not x.startswith("--")])
