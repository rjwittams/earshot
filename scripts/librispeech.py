"""Word error rate of Earshot's ONNX models on LibriSpeech, on an NVIDIA GPU (run on feta).

    librispeech.py prep <LibriSpeech/test-clean> <out dir>        manifest.jsonl + refs.jsonl
    librispeech.py fleurs <fleurs dir> <out dir> [--per N]           the same from FLEURS test, N clips a language
    librispeech.py run <onnx dir> <manifest.jsonl> <out.jsonl> [--mode verbatim|clean] [--encoder encoder.onnx]
                       [--decoder path/decoder.onnx] [--limit N] [--timestamps]
    librispeech.py ref <model dir> <manifest.jsonl> <out.jsonl> [--mode verbatim|clean] [--limit N]
    librispeech.py score <refs.jsonl> <out.jsonl>...
    librispeech.py times <reference out.jsonl> <out.jsonl>...

With --timestamps each row also has "words": [[word, start, end], ...], from Earshot's align.onnx placed by
transformers' own code (align_word_timestamps' steps, with a numpy Viterbi for torchaudio's), which the browser's src/align.ts is tested against. `ref` runs
Cohere's transformers model in fp32 on CUDA (greedy, same prompt) and writes rows of the same shape, words
included. `times` compares word times with a reference run, on the clips whose words are the same in both.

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


FLEURS = {"de_de": "de", "el_gr": "el", "en_us": "en", "es_419": "es", "fr_fr": "fr", "it_it": "it", "ja_jp": "ja",
          "ko_kr": "ko", "nl_nl": "nl", "pl_pl": "pl", "pt_br": "pt", "vi_vn": "vi", "cmn_hans_cn": "zh"}
CHARS = {"zh", "ja", "ko"}  # scored by characters (CER), the rest by words


def prep_fleurs(root: Path, out: Path, per: int) -> None:
    """The first `per` clips (64 for English) of each language's FLEURS test.tsv, one recording per sentence, as
    Whisper Notes' 544-clip panel (40 a language, 64 English) has; its own clip list is not published."""
    import soundfile as sf

    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "manifest.jsonl").open("w") as m, (out / "refs.jsonl").open("w") as r:
        for code, lang in FLEURS.items():
            seen, k = set(), 0
            for line in (root / code / "test.tsv").read_text().splitlines():
                sid, name, raw = line.split("\t")[:3]
                wav = root / code / "test" / name
                if sid in seen or not wav.exists():
                    continue
                seen.add(sid)
                dur = round(sf.info(str(wav)).duration, 4)
                cid = f"{code}/{name}"
                m.write(json.dumps({"id": cid, "wav": str(wav), "dur": dur, "lang": lang}) + "\n")
                r.write(json.dumps({"id": cid, "ref": raw, "dur": dur, "lang": lang}) + "\n")
                k += 1
                if k == (64 if lang == "en" else per):
                    break
            n += k
            print(code, k)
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


def session(path: str, allow: frozenset = frozenset()):
    import onnxruntime as ort

    ort.preload_dlls()  # CUDA and cuDNN from the nvidia-* wheels
    so = ort.SessionOptions()
    cpu = cpu_ops(path)
    if cpu - SHAPE_OPS - allow:
        raise SystemExit(f"{path}: {sorted(cpu - SHAPE_OPS - allow)} would run on the CPU")
    if not cpu:
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    s = ort.InferenceSession(path, so, providers=["CUDAExecutionProvider"])
    if s.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit(f"{path}: not on the GPU ({s.get_providers()})")
    return s


def done_ids(out: str) -> set[str]:
    if not Path(out).exists():
        return set()
    return {json.loads(line)["id"] for line in Path(out).read_text().splitlines() if line.strip()}


def forced_align(log_probs, targets, blank: int):
    """torchaudio.functional.forced_align for one row, in numpy: the Viterbi path of the CTC labels `targets` over
    the frames (blank between them, skipping a blank only between different labels). torchaudio has no build for
    torch 2.12; this is the same recursion as forcedAlign in src/align.ts, which matches torchaudio's on the fixtures
    in tests/fixtures/align.json. Returns (frame labels [1, T], frame scores [1, T])."""
    import torch

    lp = log_probs[0].numpy().astype(np.float64)
    labels = targets[0].tolist()
    T, L = lp.shape[0], len(labels)
    S = 2 * L + 1
    tok = np.array([blank if s % 2 == 0 else labels[s >> 1] for s in range(S)])
    skip = np.zeros(S, bool)  # state s may come from s - 2: a label after a different label
    for s in range(3, S, 2):
        skip[s] = tok[s] != tok[s - 2]
    alpha = np.full(S, -np.inf)
    alpha[0] = lp[0, blank]
    if S > 1:
        alpha[1] = lp[0, labels[0]]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        lo, hi = max(0, S - 2 * (T - t)), min(S, 2 * t + 2)  # states that can still reach the end, as torchaudio
        x1 = np.concatenate([[-np.inf], alpha[:-1]])
        x2 = np.where(skip, np.concatenate([[-np.inf, -np.inf], alpha[:-2]]), -np.inf)
        best, ptr = alpha.copy(), np.zeros(S, np.int8)
        ptr[x1 > best], best = 1, np.maximum(best, x1)
        ptr[x2 > best], best = 2, np.maximum(best, x2)
        nxt = np.full(S, -np.inf)
        nxt[lo:hi] = best[lo:hi] + lp[t, tok[lo:hi]]
        back[t, lo:hi] = ptr[lo:hi]
        alpha = nxt
    s = S - 2 if S > 1 and alpha[S - 2] > alpha[S - 1] else S - 1
    if alpha[s] == -np.inf:
        raise ValueError("the labels don't fit the frames")
    path = np.zeros(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = tok[s]
        if t > 0:
            s -= int(back[t, s])
    scores = lp[np.arange(T), path]
    return torch.from_numpy(path)[None], torch.from_numpy(scores)[None]


def merge_tokens(tokens, scores, blank: int):
    """torchaudio.functional.merge_tokens: one span per run of the same non-blank label."""
    from types import SimpleNamespace

    t, spans, k = tokens.tolist(), [], 0
    while k < len(t):
        e = k + 1
        while e < len(t) and t[e] == t[k]:
            e += 1
        if t[k] != blank:
            spans.append(SimpleNamespace(token=t[k], start=k, end=e, score=float(scores[k:e].mean())))
        k = e
    return spans


def word_times(proc, text: str, ctc_logits, boundary_logits, mask) -> tuple[list, str | None]:
    """Transformers' alignment of `text` on given head logits: [[word, start, end], ...] and its error. Calls
    align_word_timestamps' own steps (_align_row, _audio_outputs) with the numpy Viterbi above in torchaudio's
    place."""
    import torch
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as pm
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    if not text:
        return [], None
    pm.forced_align, pm.merge_tokens = forced_align, merge_tokens
    logits = CohereAsrV2AlignmentLogits(word_timestamp_logits=ctc_logits, word_boundary_logits=boundary_logits)
    mask = torch.as_tensor(mask)
    aligned = [proc._align_row(text, "en", 0, logits, mask)]
    r = proc._audio_outputs([text], ["en"], aligned, mask, None)[0]
    return [[c["text"], *c["timestamp"]] for c in r["chunks"]], r["alignment_error"]


def run(onnx_dir: str, manifest: str, out: str, mode: str, encoder: str, decoder: str, limit: int, timestamps: bool = False) -> None:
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
    prompt_of = lambda lang: [13764, *tok.convert_tokens_to_ids(["<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>", f"<|{lang}|>"])]  # noqa: E731
    fused = "past_k_0" in [i.name for i in dec.get_inputs()]
    assert fused, "expects the fused decoder (build_decoder.py)"
    fp16 = enc.get_inputs()[0].type == "tensor(float16)"  # features in fp16 (both encoders take fp32 so far)
    # the alignment heads are small; ONNX Runtime keeps one Slice of theirs on the CPU
    align = session(f"{onnx_dir}/align.onnx", frozenset({"Slice"})) if timestamps else None
    clips = [json.loads(line) for line in Path(manifest).read_text().splitlines()][:limit]
    done = done_ids(out)
    with open(out, "a") as fh:
        for k, c in enumerate(clips):
            if c["id"] in done:
                continue
            audio, sr = sf.read(c["wav"], dtype="float32")
            t0 = time.perf_counter()
            fe = proc.feature_extractor(audio, sampling_rate=sr, return_tensors="np")
            n = int(fe["attention_mask"].sum())
            feats = fe["input_features"][:, :n].astype(np.float16 if fp16 else np.float32)
            ck, cv, h_ts, h_wb = enc.run(["cross_k", "cross_v", "h_ts", "h_wb"], {"features": feats})
            ck, cv = ck.astype(kvt), cv.astype(kvt)
            L, heads, dim = ck.shape[0], 4, ck.shape[3]
            cache = {f"past_{kv}_{i}": np.zeros((1, heads, 0, dim), kvt) for i in range(L) for kv in "kv"}
            prompt = prompt_of(c.get("lang", "en"))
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
            row = {"id": c["id"], "hyp": hyp, "proc_s": time.perf_counter() - t0, "tokens": len(toks)}
            if align:
                row["words"], row["alignment_error"] = onnx_word_times(proc, align, hyp, h_ts, h_wb, feats, fe["attention_mask"][:, :n])
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"{k}/{len(clips)} {hyp[:70]}", flush=True)


CTC_VOCAB = 14965  # the word timestamp head's labels; the last is the blank


def onnx_word_times(proc, align, text, h_ts, h_wb, feats, mask):
    """align.onnx gives the CTC logits of the transcript's labels only, plus the blank, and the boundary head's
    log-sigmoids. Spread back to the full vocabulary (other labels at -inf, which log_softmax leaves out of every
    path) and un-sigmoided, they go through transformers' alignment unchanged."""
    import torch

    if not text:
        return [], None
    _, labels, _ = proc._alignment_targets(text, "en")
    if not labels:
        return [], None
    ctc, boundary = align.run(["ctc", "boundary"], {"h_ts": h_ts.astype(np.float32), "h_wb": h_wb.astype(np.float32),
                                                     "features": feats.astype(np.float32), "labels": np.array(labels, np.int64)})
    full = np.full((1, ctc.shape[0], CTC_VOCAB), -np.inf, np.float32)
    full[0][:, labels] = ctc[:, :-1]
    full[0][:, CTC_VOCAB - 1] = ctc[:, -1]
    b = np.minimum(boundary.astype(np.float64), -1e-12)
    logits = b - np.log(-np.expm1(b))  # inverse of log-sigmoid
    return word_times(proc, text, torch.from_numpy(full), torch.from_numpy(logits[None].astype(np.float32)), mask)


def ref(model_dir: str, manifest: str, out: str, mode: str, limit: int) -> None:
    """Cohere's transformers model, fp32 on CUDA, greedy, with word times."""
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_dir)
    proc.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.float32).to("cuda").eval()
    clips = [json.loads(line) for line in Path(manifest).read_text().splitlines()][:limit]
    done = done_ids(out)
    with open(out, "a") as fh:
        for k, c in enumerate(clips):
            if c["id"] in done:
                continue
            audio, _ = sf.read(c["wav"], dtype="float32")
            t0 = time.perf_counter()
            inp = proc.apply_transcription_request(audio, language=c.get("lang", "en"), transcript_mode=mode).to("cuda")
            with torch.no_grad():
                o = model.generate(**inp, return_alignment_logits=True, do_sample=False, num_beams=1, max_length=MAX_LENGTH)
            hyp = proc.decode(o.sequences, skip_special_tokens=True)[0].strip()
            words, err = word_times(proc, hyp, o.alignment_logits.word_timestamp_logits, o.alignment_logits.word_boundary_logits, inp["attention_mask"])
            fh.write(json.dumps({"id": c["id"], "hyp": hyp, "proc_s": time.perf_counter() - t0, "tokens": int(o.sequences.shape[1]),
                                 "words": words, "alignment_error": err}) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"{k}/{len(clips)} {hyp[:70]}", flush=True)


def times(ref_path: str, outs: list[str]) -> None:
    """Word start and end differences from the reference, on clips whose timed words match exactly."""
    load = lambda p: {r["id"]: r for r in map(json.loads, Path(p).read_text().splitlines()) if r.get("words") is not None}  # noqa: E731
    ref_rows = load(ref_path)
    print(f"{'run':40} {'clips':>5} {'bounds':>7} {'mean ms':>7} {'p95 ms':>6} {'max ms':>6} {'<=10ms':>7} {'<=20ms':>7}")
    for o in outs:
        rows, diffs = load(o), []
        same = [i for i in rows if i in ref_rows and [w[0] for w in rows[i]["words"]] == [w[0] for w in ref_rows[i]["words"]]]
        for i in same:
            for (_, s1, e1), (_, s2, e2) in zip(rows[i]["words"], ref_rows[i]["words"]):
                diffs += [abs(s1 - s2), abs(e1 - e2)]
        d = 1000 * np.array(diffs or [0.0])
        print(f"{o:40} {len(same):5} {len(diffs):7} {d.mean():7.1f} {np.percentile(d, 95):6.0f} {d.max():6.0f} "
              f"{100 * (d <= 10.5).mean():6.1f}% {100 * (d <= 20.5).mean():6.1f}%")
        print(f"{'':40} ({len(rows)} clips timed, {len(rows) - len(same)} with other words left out)")


def edits(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def units(text: str, lang: str) -> list[str]:
    """English through Whisper's English normalizer (as cohere-metal's bench), other languages through its basic
    one; words, or characters without spaces for Chinese, Japanese and Korean. Brackets are dropped first but not
    what is inside them: Whisper's normalizers delete a bracketed span as a sound note ("(laughs)"), and the model
    sometimes brackets a whole sentence (a FLEURS Chinese clip at 4 bits), which then scored as all deletions."""
    import re

    from transformers.models.whisper.english_normalizer import BasicTextNormalizer, EnglishTextNormalizer

    global _norms
    if "_norms" not in globals():
        _norms = (EnglishTextNormalizer({}), BasicTextNormalizer())
    t = (_norms[0] if lang == "en" else _norms[1])(re.sub(r"[()\[\]（）【】]", " ", text))
    return list(t.replace(" ", "")) if lang in CHARS else t.split()


def score(refs_path: str, outs: list[str]) -> None:
    refs = {r["id"]: r for r in map(json.loads, Path(refs_path).read_text().splitlines())}
    langs = sorted({r.get("lang", "en") for r in refs.values()})
    print(f"{'run':40} {'clips':>5} {'WER':>6} {'RTFx':>6} {'p50 ms':>7}")
    per: dict[str, dict[str, tuple]] = {}
    hyps: dict[str, dict[str, str]] = {}
    for o in outs:
        rows = [json.loads(line) for line in Path(o).read_text().splitlines() if line.strip()]
        hyps[o] = {r["id"]: r["hyp"] for r in rows}
        errs = words = 0
        for lang in langs:
            e = w = 0
            for row in rows:
                ref = refs[row["id"]]
                if ref.get("lang", "en") == lang:
                    r = units(ref["ref"], lang)
                    e, w = e + edits(r, units(row["hyp"], lang)), w + len(r)
            per.setdefault(lang, {})[o] = (e, w)
            errs, words = errs + e, words + w
        secs = sum(refs[r["id"]]["dur"] for r in rows)
        proc = [r["proc_s"] for r in rows]
        print(f"{o:40} {len(rows):5} {100 * errs / max(1, words):5.2f}% {secs / max(1e-9, sum(proc)):6.0f} {1000 * float(np.median(proc)):7.1f}")
    if len(langs) > 1:  # edits per language, and how many clips' text differs from the first run's
        print(f"\n{'lang':5} {'units':>6} " + " ".join(f"{Path(o).stem[:14]:>14}" for o in outs) + "   text differs from first")
        for lang in langs:
            w = next(iter(per[lang].values()))[1]
            ids = [i for i in hyps[outs[0]] if refs[i].get("lang", "en") == lang]
            diff = [sum(hyps[o].get(i) != hyps[outs[0]][i] for i in ids) for o in outs[1:]]
            print(f"{lang:5} {w:6} " + " ".join(f"{per[lang][o][0]:5} {100 * per[lang][o][0] / max(1, w):6.2f}%" for o in outs)
                  + f"   {diff} of {len(ids)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d  # noqa: E731
    if a[0] == "prep":
        prep(Path(a[1]), Path(a[2]))
    elif a[0] == "fleurs":
        prep_fleurs(Path(a[1]), Path(a[2]), int(opt("--per", "40")))
    elif a[0] == "run":
        run(a[1], a[2], a[3], opt("--mode", "verbatim"), opt("--encoder", "encoder.onnx"), opt("--decoder", ""), int(opt("--limit", "100000")),
            "--timestamps" in a)
    elif a[0] == "ref":
        ref(a[1], a[2], a[3], opt("--mode", "verbatim"), int(opt("--limit", "100000")))
    elif a[0] == "times":
        times(a[1], a[2:])
    elif a[0] == "score":
        score(a[1], [x for x in a[2:] if not x.startswith("--")])
