// The app's own speaker labelling (src/speakers.ts) on VoxConverse, for scripts/diar/vox_score.py. Run on feta:
//   node scripts/diar/vox_label.ts <vox dir> <words.jsonl> <out dir> <wespeaker.onnx> [python]
// <vox dir> is vox_prep.py's; <words.jsonl> is scripts/librispeech.py run --timestamps over its manifest. Each
// recording is labelled from scratch (no saved voices), chunk by chunk as the app does while transcribing.
// Voice prints: filterbank from src/fbank.ts here, WeSpeaker on the GPU in embed_worker.py.
// Writes <out dir>/<rec>.json: {"words": [[start, end, speaker | null, text], ...], "speakers": n}.

import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const mem = new Map<string, string>();
globalThis.localStorage = { getItem: (k: string) => mem.get(k) ?? null, setItem: (k: string, v: string) => { mem.set(k, v); }, removeItem: (k: string) => { mem.delete(k); } } as Storage;
const { Speakers } = await import("../../src/speakers.ts");
const { reloadVoices } = await import("../../src/voicestore.ts");
const { fbank } = await import("../../src/fbank.ts");
import type { Word } from "../../src/types.ts";

const [vox, wordsPath, out, onnx, python = "python3"] = process.argv.slice(2);
const SR = 16000;

/** 16-bit PCM WAV (as vox_prep.py writes it) to float32. */
function readWav(path: string) {
  const b = readFileSync(path);
  let o = 12;
  while (o < b.length) {
    const id = b.toString("ascii", o, o + 4), size = b.readUInt32LE(o + 4);
    if (id === "data") { const s = new Int16Array(b.buffer.slice(b.byteOffset + o + 8, b.byteOffset + o + 8 + size)); return Float32Array.from(s, (x) => x / 32768); }
    o += 8 + size + (size & 1);
  }
  throw new Error(`${path}: no data chunk`);
}

/** The GPU worker: one request at a time, in order. */
const worker = spawn(python, [join(dirname(fileURLToPath(import.meta.url)), "embed_worker.py"), onnx], { stdio: ["pipe", "pipe", "inherit"] });
let pending: Buffer[] = [], waiting: ((b: Buffer) => void)[] = [], have = 0;
worker.stdout.on("data", (d: Buffer) => {
  pending.push(d); have += d.length;
  while (have >= 1024 && waiting.length) {
    const all = Buffer.concat(pending); waiting.shift()!(all.subarray(0, 1024)); pending = [all.subarray(1024)]; have -= 1024;
  }
});
let runs = 0;
const embedder = {
  async embed(audio: Float32Array) {
    const { data, frames } = fbank(audio);
    const head = Buffer.alloc(4); head.writeUInt32LE(frames);
    const got = new Promise<Buffer>((r) => waiting.push(r));
    worker.stdin.write(Buffer.concat([head, Buffer.from(data.buffer, data.byteOffset, data.byteLength)]));
    const b = await got; runs++;
    const e = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + 1024));
    let n = 0; for (const v of e) n += v * v; n = Math.sqrt(n) || 1;
    return Float32Array.from(e, (v) => v / n);
  },
};

const byRec = new Map<string, { k: number; words: [string, number, number][] }[]>();
for (const line of readFileSync(wordsPath, "utf8").split("\n")) {
  if (!line.trim()) continue;
  const r = JSON.parse(line), [rec, k] = r.id.split(".");
  if (!byRec.has(rec)) byRec.set(rec, []);
  byRec.get(rec)!.push({ k: Number(k), words: r.words || [] });
}
mkdirSync(out, { recursive: true });
const recs = readdirSync(join(vox, "ref")).map((f) => f.replace(/\.json$/, "")).filter((r) => byRec.has(r)).sort();
const t0 = performance.now();
for (const rec of recs) {
  const ref = JSON.parse(readFileSync(join(vox, "ref", `${rec}.json`), "utf8"));
  const chunks = byRec.get(rec)!.sort((a, b) => a.k - b.k);
  if (chunks.length !== ref.starts.length) { console.error(`${rec}: ${chunks.length} of ${ref.starts.length} chunks transcribed, skipped`); continue; }
  const audio = readWav(join(vox, "audio", `${rec}.wav`));
  const audioOf = (a: number, b: number) => audio.subarray(Math.max(0, Math.round(a * SR)), Math.min(audio.length, Math.round(b * SR)));
  reloadVoices(); mem.clear();
  const sp = new Speakers(embedder);
  const segs = chunks.map((c) => {
    const off = ref.starts[c.k], end = ref.starts[c.k + 1] ?? ref.duration;
    const words: Word[] = c.words.map(([text, s, e]) => ({ text, start: s + off, end: e + off }));
    return { start: off, end, words };
  });
  for (let i = 0; i < segs.length; i++) await sp.label(segs.slice(0, i + 1), audioOf); // as each chunk is done
  const words = segs.flatMap((s) => s.words.map((w) => [w.start, w.end, w.speaker == null ? null : sp.who(w.speaker), w.text]));
  const n = new Set(words.map((w) => w[2]).filter((x) => x != null)).size;
  writeFileSync(join(out, `${rec}.json`), JSON.stringify({ words, speakers: n }));
  console.log(`${rec}: ${words.length} words, ${n} speakers (reference ${new Set(ref.turns.map((t: unknown[]) => t[2])).size}), ${runs} prints, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
worker.stdin.end();
