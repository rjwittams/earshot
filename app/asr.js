// Cohere Transcribe 2 Nano in the browser with onnxruntime-web.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { logMel, SAMPLE_RATE } from "./features.js";
import { Tokenizer } from "./tokenizer.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

export const LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];
const DECODER_START = 13764; // "▁"
const EOS = 3;
const MAX_LENGTH = 512;
const LAYERS = 4, KV_HEADS = 4, HEAD_DIM = 128;
const CHUNK_S = 35, OVERLAP_S = 5, ENERGY_WIN = 1600;
const CACHE_NAME = "cohere-transcribe-web-v1";

// Model storage: the Origin Private File System first (Safari keeps large files there reliably),
// then the Cache API. A "<name>.ok" marker holding the byte length is written after the data, so
// an interrupted write is never mistaken for a complete file.
const storeName = (url) => CACHE_NAME + "_" + new URL(url, location.href).pathname.replace(/[^\w.-]+/g, "_");

async function opfsDir() {
  try { return await navigator.storage.getDirectory(); } catch { return null; }
}

async function opfsRead(dir, name) {
  try {
    const ok = await (await (await dir.getFileHandle(name + ".ok")).getFile()).text();
    const file = await (await dir.getFileHandle(name)).getFile();
    if (String(file.size) !== ok) return null;
    return new Uint8Array(await file.arrayBuffer());
  } catch { return null; }
}

async function opfsWrite(dir, name, buf) {
  try {
    const put = async (n, data) => {
      const w = await (await dir.getFileHandle(n, { create: true })).createWritable();
      await w.write(data);
      await w.close();
    };
    await put(name, buf);
    await put(name + ".ok", String(buf.length));
    return true;
  } catch { return false; }
}

/** Returns { buf, source: "opfs" | "cache" | "network" }. */
async function fetchCached(url, onProgress) {
  const name = storeName(url);
  const dir = await opfsDir();
  if (dir) {
    const buf = await opfsRead(dir, name);
    if (buf) { onProgress?.(buf.length, buf.length); return { buf, source: "opfs" }; }
  }
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onProgress?.(buf.length, buf.length);
      if (dir && (await opfsWrite(dir, name, buf))) await cache.delete(url); // migrate
      return { buf, source: "cache" };
    }
  } catch {
    cache = null; // Cache API unavailable (e.g. insecure context)
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress?.(got, total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  if (!(dir && (await opfsWrite(dir, name, buf)))) {
    try { await cache?.put(url, new Response(buf)); } catch { /* quota: fine, just not cached */ }
  }
  return { buf, source: "network" };
}

/** Split long audio at the quietest 0.1 s window in the last 5 s of each 35 s chunk (as transformers does). */
export function splitAudio(audio) {
  const size = CHUNK_S * SAMPLE_RATE, ctx = OVERLAP_S * SAMPLE_RATE;
  if (audio.length <= (CHUNK_S - OVERLAP_S) * SAMPLE_RATE) return [{ start: 0, audio }];
  const chunks = [];
  let idx = 0;
  while (idx < audio.length) {
    if (idx + size >= audio.length) { chunks.push([idx, audio.length]); break; }
    const s = Math.max(idx, idx + size - ctx), e = Math.min(idx + size, audio.length);
    let split = Math.floor((s + e) / 2);
    if (e - s > ENERGY_WIN) {
      let best = Infinity;
      for (let i = s; i < e - ENERGY_WIN; i += ENERGY_WIN) {
        let en = 0;
        for (let j = i; j < i + ENERGY_WIN; j++) en += audio[j] * audio[j];
        if (en < best) { best = en; split = i; }
      }
    }
    split = Math.max(idx + 1, Math.min(split, audio.length));
    chunks.push([idx, split]);
    idx = split;
  }
  return chunks.map(([a, b]) => ({ start: a, audio: audio.subarray(a, b) }));
}

export class Transcriber {
  static async load({ base = "./", model = "q4", device = "auto", decoderDevice = null, onProgress } = {}) {
    const t = new Transcriber();
    const webgpu = device !== "wasm" && "gpu" in navigator && (await navigator.gpu.requestAdapter().catch(() => null));
    t.device = webgpu ? "webgpu" : "wasm";
    const [mel, tok] = await Promise.all([
      fetch(`${base}assets/mel_filters.bin`).then((r) => r.arrayBuffer()),
      Tokenizer.load(`${base}assets/tokenizer.json`),
    ]);
    t.mel = new Float32Array(mel);
    t.tokenizer = tok;

    // ask the browser not to evict the stored model under storage pressure (Safari may say no)
    t.persisted = await navigator.storage?.persist?.().catch(() => false);
    const progress = { enc: [0, 0], dec: [0, 0] };
    const report = () => onProgress?.(progress.enc[0] + progress.dec[0], progress.enc[1] + progress.dec[1]);
    let t0 = performance.now();
    const [enc, dec] = await Promise.all([
      fetchCached(`${base}models/${model}/encoder.onnx`, (g, n) => { progress.enc = [g, n]; report(); }),
      fetchCached(`${base}models/${model}/decoder.onnx`, (g, n) => { progress.dec = [g, n]; report(); }),
    ]);
    const encBuf = enc.buf, decBuf = dec.buf;
    t.source = enc.source === dec.source ? enc.source : `${enc.source}+${dec.source}`;
    t.loadMs = performance.now() - t0;
    t0 = performance.now();
    t.decoderDevice = decoderDevice || t.device;
    const opts = (dev, outs) => ({
      executionProviders: [dev],
      graphOptimizationLevel: "all",
      ...(dev === "webgpu" && outs.length ? { preferredOutputLocation: Object.fromEntries(outs.map((o) => [o, "gpu-buffer"])) } : {}),
    });
    // keep cross K/V on the GPU only if the decoder runs there too
    const encOuts = t.decoderDevice === "webgpu" ? ["cross_k", "cross_v"] : [];
    t.encoder = await ort.InferenceSession.create(encBuf, opts(t.device, encOuts));
    t.decoder = await ort.InferenceSession.create(decBuf, opts(t.decoderDevice, ["present_k", "present_v"]));
    t.initMs = performance.now() - t0;
    return t;
  }

  prompt(language, mode) {
    const tk = this.tokenizer;
    return [
      DECODER_START,
      tk.id("<|startofcontext|>"),
      tk.id("<|startoftranscript|>"),
      tk.id("<|pnc|>"),
      tk.id(`<|${mode}|>`),
      tk.id(language ? `<|${language}|>` : "<|unklang|>"),
    ];
  }

  /** Transcribe one ≤35 s chunk. onToken(textSoFar) is called as tokens arrive. */
  async transcribeChunk(audio, { language = null, mode = "verbatim", onToken } = {}) {
    const timing = {};
    let t0 = performance.now();
    const { data, frames } = logMel(audio, this.mel);
    timing.features = performance.now() - t0;

    t0 = performance.now();
    const feats = new ort.Tensor("float32", data, [1, frames, 128]);
    const enc = await this.encoder.run({ features: feats }, ["cross_k", "cross_v"]);
    const crossK = enc.cross_k, crossV = enc.cross_v;
    timing.encoder = performance.now() - t0;

    t0 = performance.now();
    let pastK = new ort.Tensor("float32", new Float32Array(0), [LAYERS, KV_HEADS, 0, HEAD_DIM]);
    let pastV = new ort.Tensor("float32", new Float32Array(0), [LAYERS, KV_HEADS, 0, HEAD_DIM]);
    const prompt = this.prompt(language, mode);
    let ids = prompt;
    const out = [];
    try {
      while (prompt.length + out.length < MAX_LENGTH) {
        const r = await this.decoder.run({
          input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
          past_k: pastK, past_v: pastV, cross_k: crossK, cross_v: crossV,
        });
        pastK.dispose?.(); pastV.dispose?.();
        pastK = r.present_k; pastV = r.present_v;
        const logits = r.logits.data;
        let best = 0;
        for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        r.logits.dispose?.();
        if (best === EOS) break;
        out.push(best);
        ids = [best];
        onToken?.(this.tokenizer.decode(out));
      }
    } finally {
      pastK.dispose?.(); pastV.dispose?.(); crossK.dispose?.(); crossV.dispose?.();
    }
    timing.decoder = performance.now() - t0;
    timing.tokens = out.length;
    return { text: this.tokenizer.decode(out).trim(), tokens: out, timing };
  }

  /** Transcribe audio of any length. Returns segments with start/end seconds. */
  async transcribe(audio, { language = null, mode = "verbatim", onSegment, onToken } = {}) {
    const segments = [];
    for (const chunk of splitAudio(audio)) {
      const start = chunk.start / SAMPLE_RATE;
      const end = start + chunk.audio.length / SAMPLE_RATE;
      const r = await this.transcribeChunk(chunk.audio, {
        language, mode, onToken: (text) => onToken?.(segments, { start, end, text }),
      });
      const seg = { start, end, text: r.text, timing: r.timing };
      segments.push(seg);
      onSegment?.(seg, segments);
    }
    return segments;
  }
}
