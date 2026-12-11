"""VoxConverse recordings for the speaker-labelling test (vox_label.ts): audio cut into the chunks the app transcribes.

  uv run --no-project --with pyarrow --with soundfile --with numpy python -I scripts/diar/vox_prep.py \
      data/diar/raw/voxconverse/data/dev-0000[01]-of-00005.parquet --out data/diar/vox

Writes, per recording <rec>:
  <out>/audio/<rec>.wav           the whole recording (16 kHz mono)
  <out>/chunks/<rec>.<k>.wav      the chunks src/asr.ts splitAudio makes (35 s, split at the quietest 0.1 s of the last 5 s)
  <out>/ref/<rec>.json            the reference turns: {"turns": [[start, end, speaker], ...], "duration": s, "starts": [chunk start s, ...]}
and <out>/manifest.jsonl ({"id": "<rec>.<k>", "wav": path}) for scripts/librispeech.py run --timestamps.
"""

import argparse
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SR, CHUNK_S, OVERLAP_S, WIN = 16000, 35, 5, 1600


def split_audio(audio):
    """src/asr.ts splitAudio, sample for sample."""
    size, ctx, n = CHUNK_S * SR, OVERLAP_S * SR, len(audio)
    if n <= (CHUNK_S - OVERLAP_S) * SR:
        return [(0, n)]
    chunks, idx = [], 0
    sq = audio.astype(np.float64) ** 2
    while idx < n:
        if idx + size >= n:
            chunks.append((idx, n))
            break
        s, e = max(idx, idx + size - ctx), min(idx + size, n)
        split = (s + e) // 2
        if e - s > WIN:
            best = np.inf
            for i in range(s, e - WIN, WIN):
                en = sq[i:i + WIN].sum()
                if en < best:
                    best, split = en, i
        split = max(idx + 1, min(split, n))
        chunks.append((idx, split))
        idx = split
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for d in ("audio", "chunks", "ref"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    rows = []
    for p in a.parquet:
        t = pq.read_table(p)
        for r in t.to_pylist():
            rec = os.path.splitext(os.path.basename(r["audio"]["path"]))[0]
            audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(1)
            assert sr == SR, (rec, sr)
            sf.write(f"{a.out}/audio/{rec}.wav", audio, SR, subtype="PCM_16")
            chunks = split_audio(audio)
            for k, (s, e) in enumerate(chunks):
                path = f"{a.out}/chunks/{rec}.{k}.wav"
                sf.write(path, audio[s:e], SR, subtype="PCM_16")
                rows.append({"id": f"{rec}.{k}", "wav": os.path.abspath(path)})
            turns = sorted(zip(r["timestamps_start"], r["timestamps_end"], r["speakers"]))
            json.dump({"turns": turns, "duration": len(audio) / SR, "starts": [s / SR for s, _ in chunks]}, open(f"{a.out}/ref/{rec}.json", "w"))
            print(rec, f"{len(audio) / SR / 60:.1f} min", len(set(r["speakers"])), "speakers", len(chunks), "chunks", flush=True)
    with open(f"{a.out}/manifest.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
