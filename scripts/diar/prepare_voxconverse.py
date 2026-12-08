"""Cut speaker-labelled, non-overlapped 1-10 s segments out of VoxConverse dev parquet shards.

Needs pyarrow, which the project venv lacks, so run it in a throwaway uv env:
  uv run --no-project --with pyarrow --with soundfile --with numpy python -I scripts/diar/prepare_voxconverse.py \
      data/diar/raw/voxconverse/data/dev-0000[01]-of-00005.parquet --out data/diar/segments

Writes <out>/<rec>.npz (int16 audio of each segment) and <out>/segments.jsonl (rec, spk, start, end, idx).
Selection: per speaker, the parts of their turns that no other speaker overlaps; turns are cut into chunks of
2-8 s (pieces shorter than 1 s dropped), at most 2 chunks per turn and 8 per speaker per recording, spread over
the recording. Recordings need >= 2 speakers with >= 2 segments each.
"""

import argparse
import io
import json
import os
import random

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SR = 16000


def subtract(iv, others):
    """iv = (s, e); others = list of (s, e). Returns the parts of iv not covered by others."""
    parts = [iv]
    for os_, oe in others:
        nxt = []
        for s, e in parts:
            if oe <= s or os_ >= e:
                nxt.append((s, e))
                continue
            if os_ > s:
                nxt.append((s, os_))
            if oe < e:
                nxt.append((oe, e))
        parts = nxt
    return parts


def chunks(s, e, rng):
    out = []
    while e - s >= 1.0:
        n = min(rng.uniform(2.0, 8.0), e - s)
        if e - s - n < 1.0 and e - s <= 10.0:
            n = e - s
        out.append((s, s + n))
        s += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquets", nargs="+")
    ap.add_argument("--out", default="data/diar/segments")
    ap.add_argument("--per-spk", type=int, default=8)
    ap.add_argument("--max-recs", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(0)
    meta = []
    nrec = 0
    for path in args.parquets:
        t = pq.read_table(path)
        for i in range(t.num_rows):
            if nrec >= args.max_recs:
                break
            r = t.slice(i, 1).to_pylist()[0]
            rec = os.path.splitext(os.path.basename(r["audio"]["path"]))[0]
            turns = list(zip(r["timestamps_start"], r["timestamps_end"], r["speakers"]))
            per_spk = {}
            for k, (s, e, spk) in enumerate(turns):
                others = [(os_, oe) for j, (os_, oe, sp2) in enumerate(turns) if sp2 != spk]
                cs = []
                for ps, pe in subtract((s, e), others):
                    cs += chunks(ps + 0.05, pe - 0.05, rng)
                if len(cs) > 2:
                    cs = rng.sample(cs, 2)
                per_spk.setdefault(spk, []).extend(cs)
            sel = {}
            for spk, cs in per_spk.items():
                cs.sort()
                if len(cs) > args.per_spk:  # spread over the recording
                    idx = np.linspace(0, len(cs) - 1, args.per_spk).round().astype(int)
                    cs = [cs[j] for j in idx]
                if len(cs) >= 2:
                    sel[spk] = cs
            if len(sel) < 2:
                continue
            audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
            assert sr == SR, sr
            if audio.ndim > 1:
                audio = audio[:, 0]
            arrs = {}
            for spk, cs in sel.items():
                for s, e in cs:
                    k = f"s{len(arrs)}"
                    arrs[k] = audio[int(s * SR): int(e * SR)]
                    meta.append(dict(rec=rec, spk=spk, start=round(s, 3), end=round(e, 3), key=k))
            np.savez(os.path.join(args.out, f"{rec}.npz"), **arrs)
            nrec += 1
            print(rec, {k: len(v) for k, v in sel.items()}, flush=True)
    with open(os.path.join(args.out, "segments.jsonl"), "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    spk = {(m["rec"], m["spk"]) for m in meta}
    dur = sum(m["end"] - m["start"] for m in meta)
    print(f"{nrec} recordings, {len(spk)} speakers, {len(meta)} segments, {dur / 3600:.2f} h")


if __name__ == "__main__":
    main()
