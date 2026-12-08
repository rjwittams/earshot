// Cohere Transcribe 2 Nano in the browser with onnxruntime-web.
import * as ort from "onnxruntime-web/webgpu";
import { logMel, SAMPLE_RATE } from "./features.ts";
import { Tokenizer } from "./tokenizer.ts";
import { CtcTokenizer, alignmentTargets, ctcFrames, timeWords } from "./align.ts";
import { GpuDecoder } from "./gpu_decoder.ts";
import { exclusive } from "./ortlock.ts";
import type { ChunkResult, ChunkTranscriber, Segment, TranscribeOptions, Word } from "./types.ts";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

export const LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];
const DECODER_START = 13764; // "▁"
const EOS = 3;
const MAX_LENGTH = 512;
const MAX_LAYERS = 32; // only for naming the cache outputs to keep on the GPU; real sizes come from cross_k
const CHUNK_S = 35, OVERLAP_S = 5, ENERGY_WIN = 1600;
const CACHE_NAME = "cohere-transcribe-web-v1";

export type Device = "webgpu" | "wasm";
/** Where the decoder runs: an ONNX Runtime session on a device, or the hand-written WebGPU decoder. */
export type DecoderDevice = Device | "custom";
export type EncoderFile = "encoder-fp16.onnx" | "encoder.onnx";
/** Bytes downloaded so far and in all (0 when unknown). */
export type ProgressFn = (got: number, total: number) => void;
/** Where a model file came from. */
export type StoreSource = "opfs" | "cache" | "network";

/** A model's manifest.json: its files with their hashes (and sizes). */
export interface Manifest { files: Record<string, { sha256: string; size?: number }> }

export interface LoadOptions {
  base?: string;
  model?: string;
  dir?: string;
  device?: "auto" | Device;
  decoderDevice?: DecoderDevice | null;
  /** "fp16" or "fp32" forces one encoder (fp16 still needs shader-f16) */
  encoder?: "fp16" | "fp32" | null;
  onProgress?: ProgressFn;
}

/** Milliseconds per stage of one chunk (and its token count). */
export type ChunkTiming = { features: number; encoder: number; decoder: number; tokens: number; align?: number };

export interface ChunkOptions extends TranscribeOptions {
  /** called with the text so far as tokens arrive */
  onToken?: (text: string) => void;
}

export interface TranscriberResult extends ChunkResult {
  tokens: number[];
  timing: ChunkTiming;
  alignmentError?: string | null;
}

/** A transcribed chunk of long audio, times in seconds from the audio's start. */
export interface TimedSegment extends Segment { timing: ChunkTiming }

export interface TranscribeAllOptions extends TranscribeOptions {
  /** a chunk is done; segments are in time order. A promise it returns is awaited before the chunk after next
   * (e.g. labelling speakers, so it keeps up). */
  onSegment?: (seg: TimedSegment, segments: TimedSegment[]) => void | Promise<unknown>;
  /** where to go next, asked before each chunk (e.g. the playback position): the first chunk not yet done that
   * ends after it, else the nearest one before it. Without it, chunks go in order. */
  priority?: () => number;
  /** the segments so far and the chunk in progress */
  onToken?: (segments: TimedSegment[], partial: Segment) => void;
  /** segments from an earlier, interrupted run of the same audio: their chunks aren't transcribed again */
  have?: Segment[];
}

/** What transcribeChunkNow hands finish(). */
interface FinishInputs {
  frames: number;
  feats: ort.Tensor;
  enc: ort.InferenceSession.ReturnType;
  timestamps: boolean;
  language: string | null;
}

// Model storage: the Origin Private File System first (Safari keeps large files there reliably),
// then the Cache API. A "<name>.ok" marker holding the byte length is written after the data, so
// an interrupted write is never mistaken for a complete file.
// Stored copies are keyed by the file's hash from the model's manifest.json, so a republished model is fetched again.
const storePath = (url: string) => new URL(url, location.href).pathname.replace(/[^\w.-]+/g, "_");
const storeName = (url: string, hash: string) => `${CACHE_NAME}_${hash.slice(0, 16)}_` + storePath(url);

/** Delete stored files of the model under `dirUrl` that its current manifest no longer references (old versions);
 * other models' files are left alone, so switching between models doesn't re-download them. */
async function pruneStore(keep: Set<string>, dirUrl: string) {
  const dir = await opfsDir();
  if (!dir) return;
  const prefix = storePath(dirUrl);
  try {
    for await (const name of dir.keys()) {
      if (name.startsWith(CACHE_NAME) && stripName(name).startsWith(prefix) && !keep.has(name.replace(/\.ok$/, "")))
        await dir.removeEntry(name).catch(() => {});
    }
  } catch { /* keys() unsupported: leave it */ }
}

const stripName = (name: string) => name.replace(/\.ok$/, "").slice(CACHE_NAME.length + 18); // drop the prefix and hash

/** Bytes stored on this device per model, given each model's directory URL: { q4: 300e6, "large-q4": 1.3e9 }. */
export async function storedModels(dirs: Record<string, string>): Promise<Record<string, number>> {
  const dir = await opfsDir(), out: Record<string, number> = {};
  if (!dir) return out;
  const prefixes = Object.entries(dirs).map(([id, url]) => [id, storePath(url)]);
  try {
    for await (const [name, handle] of dir.entries()) {
      if (!name.startsWith(CACHE_NAME) || name.endsWith(".ok")) continue;
      const id = prefixes.find(([, p]) => stripName(name).startsWith(p))?.[0];
      if (id) out[id] = (out[id] || 0) + (await (handle as FileSystemFileHandle).getFile()).size; // only files are stored
    }
  } catch { /* entries() unsupported */ }
  return out;
}

/** Which of a model's files a device loads: the hand-written decoder on WebGPU (if the model has one), and the fp16
 * encoder where WebGPU has shader-f16 (~1.7x faster, same accuracy on the test clips), fp32 otherwise. encoder
 * "fp16" or "fp32" forces one (fp16 still needs shader-f16). */
function pickFiles(manifest: Manifest, webgpu: GPUAdapter | null, decoderDevice: DecoderDevice | null, encoder: "fp16" | "fp32" | null) {
  const device: Device = webgpu ? "webgpu" : "wasm";
  let dec: DecoderDevice = decoderDevice || (device === "webgpu" && manifest.files["decoder.bin"] ? "custom" : device);
  if (dec === "custom" && (device !== "webgpu" || !manifest.files["decoder.bin"])) dec = device;
  const f16 = webgpu?.features?.has("shader-f16") && manifest.files["encoder-fp16.onnx"] && encoder !== "fp32";
  const encoderFile: EncoderFile = f16 ? "encoder-fp16.onnx" : "encoder.onnx";
  // a model file may keep its weights in "<name>.data" (see load)
  const withData = (f: string) => (manifest.files[`${f}.data`] ? [f, `${f}.data`] : [f]);
  const files = [...withData(encoderFile), ...(dec === "custom" ? ["decoder.bin", "decoder.json"] : withData("decoder.onnx")), ...withData("align.onnx")];
  return { decoderDevice: dec, encoderFile, files };
}

/** What loading the model under `dir` would download on this device, without downloading it: the bytes still to
 * fetch (0 when every file is stored here already). Fetches only its manifest. */
export async function modelDownload(dir: string, { device = "auto", decoderDevice = null, encoder = null }: Pick<LoadOptions, "device" | "decoderDevice" | "encoder"> = {}) {
  const webgpu = device !== "wasm" && "gpu" in navigator ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  const manifest: Manifest = await (await fetch(`${dir}manifest.json`, { cache: "no-store" })).json();
  const { files } = pickFiles(manifest, webgpu, decoderDevice ?? null, encoder ?? null);
  const opfs = await opfsDir();
  let cache: Cache | null = null;
  try { cache = await caches.open(CACHE_NAME); } catch { /* no Cache API */ }
  let bytes = 0;
  for (const f of files) {
    const url = `${dir}${f}`, { sha256, size = 0 } = manifest.files[f];
    let here = false;
    if (opfs) {
      try {
        const name = storeName(url, sha256);
        const ok = await (await (await opfs.getFileHandle(name + ".ok")).getFile()).text();
        here = String((await (await opfs.getFileHandle(name)).getFile()).size) === ok;
      } catch { /* not stored */ }
    }
    if (!here && cache) here = !!(await cache.match(`${url}?v=${sha256.slice(0, 16)}`).catch(() => null));
    if (!here) bytes += size;
  }
  return bytes;
}

/** Delete every stored file of the model under `dirUrl` (it downloads again next time it's used). */
export async function deleteStoredModel(dirUrl: string): Promise<void> {
  const dir = await opfsDir();
  if (!dir) return;
  const prefix = storePath(dirUrl);
  for await (const name of dir.keys()) if (name.startsWith(CACHE_NAME) && stripName(name).startsWith(prefix)) await dir.removeEntry(name).catch(() => {});
}

async function opfsDir() {
  try { return await navigator.storage.getDirectory(); } catch { return null; }
}

async function opfsRead(dir: FileSystemDirectoryHandle, name: string): Promise<Uint8Array<ArrayBuffer> | null> {
  try {
    const ok = await (await (await dir.getFileHandle(name + ".ok")).getFile()).text();
    const file = await (await dir.getFileHandle(name)).getFile();
    if (String(file.size) !== ok) return null;
    return new Uint8Array(await file.arrayBuffer());
  } catch { return null; }
}

async function opfsWrite(dir: FileSystemDirectoryHandle, name: string, buf: Uint8Array<ArrayBuffer>): Promise<boolean> {
  try {
    const put = async (n: string, data: Uint8Array<ArrayBuffer> | string) => {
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
async function fetchCached(url: string, hash: string, onProgress?: ProgressFn): Promise<{ buf: Uint8Array<ArrayBuffer>; source: StoreSource }> {
  const name = storeName(url, hash);
  const cacheKey = `${url}?v=${hash.slice(0, 16)}`;
  const dir = await opfsDir();
  if (dir) {
    const buf = await opfsRead(dir, name);
    if (buf) { onProgress?.(buf.length, buf.length); return { buf, source: "opfs" }; }
  }
  let cache: Cache | null = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(cacheKey);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onProgress?.(buf.length, buf.length);
      if (dir && (await opfsWrite(dir, name, buf))) await cache.delete(cacheKey); // migrate
      return { buf, source: "cache" };
    }
  } catch {
    cache = null; // Cache API unavailable (e.g. insecure context)
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body!.getReader();
  const parts: Uint8Array<ArrayBuffer>[] = [];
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
    try { await cache?.put(cacheKey, new Response(buf)); } catch { /* quota: fine, just not cached */ }
  }
  return { buf, source: "network" };
}

/** Split long audio at the quietest 0.1 s window in the last 5 s of each 35 s chunk (as transformers does). */
export function splitAudio(audio: Float32Array): { start: number; audio: Float32Array }[] {
  const size = CHUNK_S * SAMPLE_RATE, ctx = OVERLAP_S * SAMPLE_RATE;
  if (audio.length <= (CHUNK_S - OVERLAP_S) * SAMPLE_RATE) return [{ start: 0, audio }];
  const chunks: [number, number][] = [];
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

export class Transcriber implements ChunkTranscriber {
  /** where the encoder (and alignment) run */
  device!: Device;
  decoderDevice!: DecoderDevice;
  encoderFile!: EncoderFile;
  manifest!: Manifest;
  /** where the model files came from, e.g. "opfs" or "opfs+network" */
  source!: string;
  /** whether the browser agreed not to evict the stored model */
  persisted!: boolean | undefined;
  /** why the fp16 encoder or the hand-written decoder failed (and a fallback is used) */
  encoderError?: string;
  decoderError?: string;
  /** ms to fetch the model files, and to create the sessions */
  loadMs!: number;
  initMs!: number;
  mel!: Float32Array;
  tokenizer!: Tokenizer;
  ctcTokenizer!: CtcTokenizer;
  encoder!: ort.InferenceSession;
  decoder?: ort.InferenceSession;
  align!: ort.InferenceSession;
  gpuDecoder?: GpuDecoder;
  /** for the benchmark: decode with ONNX Runtime's decoder even when the hand-written one is loaded */
  useOrtDecoder?: boolean;
  loadOrtDecoder!: (onProgress?: ProgressFn) => Promise<ort.InferenceSession>;

  static async load({ base = "./", model = "q4", dir = `${base}models/${model}/`, device = "auto", decoderDevice = null, encoder = null, onProgress }: LoadOptions = {}): Promise<Transcriber> {
    const t = new Transcriber();
    const webgpu = device !== "wasm" && "gpu" in navigator && (await navigator.gpu.requestAdapter().catch(() => null));
    t.device = webgpu ? "webgpu" : "wasm";
    const [mel, tok, ctcTok] = await Promise.all([
      fetch(`${base}assets/mel_filters.bin`).then((r) => r.arrayBuffer()),
      Tokenizer.load(`${base}assets/tokenizer.json`),
      CtcTokenizer.load(`${base}assets/ctc_tokenizer.json`),
    ]);
    t.mel = new Float32Array(mel);
    t.tokenizer = tok;
    t.ctcTokenizer = ctcTok;

    // ask the browser not to evict the stored model under storage pressure (Safari may say no)
    t.persisted = await navigator.storage?.persist?.().catch(() => false);
    // decoder: ONNX Runtime session, or the hand-written WebGPU runtime (?decoder=custom) with its own weight file
    // ("custom" is the default on WebGPU; ?decoder=webgpu picks ONNX Runtime's)
    const manifest: Manifest = await (await fetch(`${dir}manifest.json`, { cache: "no-store" })).json();
    t.manifest = manifest;
    const pick = pickFiles(manifest, webgpu || null, decoderDevice, encoder);
    t.decoderDevice = pick.decoderDevice;
    const custom = t.decoderDevice === "custom";
    t.encoderFile = pick.encoderFile;
    // A model file may keep its weights in "<name>.data": ONNX Runtime then uploads them straight to the GPU
    // instead of copying them through its WebAssembly heap, which never shrinks (~450 MB less memory for Nano).
    type Bufs = Record<string, Uint8Array<ArrayBuffer>>;
    const withData = (f: string) => (manifest.files[`${f}.data`] ? [f, `${f}.data`] : [f]);
    const fetchFile = (f: string, onProg?: ProgressFn) => fetchCached(`${dir}${f}`, manifest.files[f].sha256, onProg);
    // sessions are created in the model queue: two WebGPU sessions being created at once fail (the voice model may be loading)
    const session = (f: string, bufs: Bufs, o: ort.InferenceSession.SessionOptions) => exclusive(() => ort.InferenceSession.create(bufs[f],
      bufs[`${f}.data`] ? { ...o, externalData: [{ path: `${f}.data`, data: bufs[`${f}.data`] }] } : o));
    const loadSession = async (f: string, o: ort.InferenceSession.SessionOptions, onProg?: ProgressFn) => {
      const bufs: Bufs = {};
      for (const x of withData(f)) bufs[x] = (await fetchFile(x, onProg)).buf;
      return session(f, bufs, o);
    };
    const files = pick.files;
    const progress = Object.fromEntries(files.map((f) => [f, [0, 0]]));
    const report = () => {
      const sum = (i: number) => files.reduce((a, f) => a + progress[f][i], 0);
      onProgress?.(sum(0), sum(1));
    };
    let t0 = performance.now();
    const got = await Promise.all(files.map((f) => fetchFile(f, (g, n) => { progress[f] = [g, n]; report(); })));
    // no closure may reference `got` or `bufs`: t.loadOrtDecoder would keep the downloaded weights alive with them
    let bufs: Bufs | null = {};
    for (let i = 0; i < files.length; i++) bufs[files[i]] = got[i].buf;
    const decJson = custom ? JSON.parse(new TextDecoder().decode(bufs["decoder.json"])) : null;
    // keep every stored file of this model (e.g. the comparison decoder the benchmark loads); drop the rest
    pruneStore(new Set(Object.entries(manifest.files).map(([f, m]) => storeName(`${dir}${f}`, m.sha256))), dir);
    try { (await caches.open(CACHE_NAME)).keys().then((ks) => ks.forEach((k) => !/\?v=/.test(k.url) && caches.open(CACHE_NAME).then((c) => c.delete(k)))); } catch { /* no Cache API */ }
    const sources = [...new Set(got.map((x) => x.source))];
    t.source = sources.join("+");
    t.loadMs = performance.now() - t0;
    t0 = performance.now();
    const opts = (dev: string, outs: string[]): ort.InferenceSession.SessionOptions => ({
      executionProviders: [dev],
      logSeverityLevel: 3, // errors only: the graphs carry harmless unused-initializer warnings
      graphOptimizationLevel: "all",
      ...(dev === "webgpu" && outs.length ? { preferredOutputLocation: Object.fromEntries(outs.map((o) => [o, "gpu-buffer" as const])) } : {}),
    });
    // keep cross K/V on the GPU only if the decoder runs there too
    const encOuts = [...(t.decoderDevice !== "wasm" ? ["cross_k", "cross_v"] : []), "h_ts", "h_wb"];
    try {
      t.encoder = await session(t.encoderFile, bufs, opts(t.device, encOuts));
    } catch (e) {
      if (t.encoderFile === "encoder.onnx") throw e;
      // fp16 kernels missing on this browser: fall back to the fp32 encoder
      console.warn("fp16 encoder failed, using fp32:", e);
      t.encoderError = (e as Error).message;
      t.encoderFile = "encoder.onnx";
      t.encoder = await loadSession("encoder.onnx", opts(t.device, encOuts), onProgress);
    }
    // KV caches stay on the GPU; names cover both the traced and the fused (per-layer) decoder
    const kvOuts = ["present_k", "present_v", ...[...Array(MAX_LAYERS).keys()].flatMap((i) => [`present_k_${i}`, `present_v_${i}`])];
    if (custom) {
      try {
        t.gpuDecoder = await GpuDecoder.create(await ort.env.webgpu.device, decJson, bufs["decoder.bin"].buffer, MAX_LENGTH);
      } catch (e) {
        // unexpected WebGPU limits etc.: fall back to ONNX Runtime's decoder
        console.warn("custom WebGPU decoder failed, using ONNX Runtime's:", e);
        t.decoderError = (e as Error).message;
        t.decoderDevice = "webgpu";
        t.decoder = await loadSession("decoder.onnx", opts("webgpu", kvOuts));
      }
    } else t.decoder = await session("decoder.onnx", bufs, opts(t.decoderDevice, kvOuts));
    t.align = await session("align.onnx", bufs, opts(t.device, []));
    bufs = null; // the weights live on the GPU (or in ONNX Runtime) now
    t.initMs = performance.now() - t0;
    // for the benchmark: ONNX Runtime's decoder alongside the hand-written one (downloaded once on demand)
    t.loadOrtDecoder = async (onProgress) => {
      if (t.decoder) return t.decoder;
      t.decoder = await loadSession("decoder.onnx", opts(t.device, kvOuts), onProgress);
      return t.decoder;
    };
    return t;
  }

  prompt(language: string | null | undefined, mode: string): number[] {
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

  /**
   * Transcribe one ≤35 s chunk. onToken(textSoFar) is called as tokens arrive. With timestamps, the result
   * also has words: [{ text, start, end }] in seconds from the chunk's start.
   */
  transcribeChunk(audio: Float32Array, opts?: ChunkOptions): Promise<TranscriberResult> { return exclusive(() => this.transcribeChunkNow(audio, opts)); }
  async transcribeChunkNow(audio: Float32Array, { language = null, mode = "verbatim", onToken, timestamps = false }: ChunkOptions = {}): Promise<TranscriberResult> {
    const timing: ChunkTiming = { features: 0, encoder: 0, decoder: 0, tokens: 0 };
    let t0 = performance.now();
    const { data, frames } = logMel(audio, this.mel);
    timing.features = performance.now() - t0;

    t0 = performance.now();
    const feats = new ort.Tensor("float32", data, [1, frames, 128]);
    const enc = await this.encoder.run({ features: feats }, ["cross_k", "cross_v", ...(timestamps ? ["h_ts", "h_wb"] : [])]);
    const crossK = enc.cross_k, crossV = enc.cross_v;
    // run() returns once the GPU work is queued; wait for it so the encoder's time isn't billed to the decoder
    if (this.device === "webgpu") await (await ort.env.webgpu.device).queue.onSubmittedWorkDone();
    timing.encoder = performance.now() - t0;

    t0 = performance.now();
    const prompt = this.prompt(language, mode);
    if (this.gpuDecoder && !this.useOrtDecoder) {
      let out: number[];
      try {
        this.gpuDecoder.setCross(crossK.gpuBuffer, crossV.gpuBuffer, crossK.dims[2]);
        out = await this.gpuDecoder.decode(prompt, { eos: EOS, maxLength: MAX_LENGTH, onToken: (o) => onToken?.(this.tokenizer.decode(o)) });
      } finally {
        crossK.dispose?.(); crossV.dispose?.();
      }
      return this.finish(out, timing, t0, { frames, feats, enc, timestamps, language });
    }
    // fused decoder (build_decoder.py): per-layer caches, sequence lengths passed in
    const decoder = this.decoder!; // loaded whenever the hand-written decoder isn't used
    const fused = decoder.inputNames.includes("past_k_0");
    // cache sizes from the decoder's own input shapes: past_k_<i> [1, kv heads, past, head dim] (fused) or
    // past_k [layers, kv heads, past, head dim] (traced); cross_k gives the layer count
    const meta = (n: string) => {
      const m = decoder.inputMetadata?.find?.((m) => m.name === n);
      // the head counts and sizes are fixed numbers; only the sequence dims are symbolic
      return m?.isTensor ? (m.shape as readonly number[]) : undefined;
    };
    const LAYERS = crossK.dims[0];
    const [, KV_HEADS = 4, , HEAD_DIM = 128] = meta(fused ? "past_k_0" : "past_k") || [];
    const empty = (shape: number[]) => new ort.Tensor("float32", new Float32Array(0), shape);
    let cache: Record<string, ort.Tensor> = fused
      ? Object.fromEntries([...Array(LAYERS).keys()].flatMap((i) => [[`past_k_${i}`, empty([1, KV_HEADS, 0, HEAD_DIM])], [`past_v_${i}`, empty([1, KV_HEADS, 0, HEAD_DIM])]]))
      : { past_k: empty([LAYERS, KV_HEADS, 0, HEAD_DIM]), past_v: empty([LAYERS, KV_HEADS, 0, HEAD_DIM]) };
    let ids = prompt;
    let past = 0;
    const out: number[] = [];
    try {
      while (prompt.length + out.length < MAX_LENGTH) {
        const feed: Record<string, ort.Tensor> = {
          input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
          cross_k: crossK, cross_v: crossV, ...cache,
        };
        if (fused) {
          feed.seqlens_k = new ort.Tensor("int32", Int32Array.of(past + ids.length - 1), [1]);
          feed.total_seq_len = new ort.Tensor("int32", Int32Array.of(past + ids.length), []);
        }
        const r = await decoder.run(feed);
        past += ids.length;
        for (const t of Object.values(cache)) t.dispose?.();
        cache = Object.fromEntries(Object.keys(cache).map((k) => [k, r[k.replace("past", "present")]]));
        const logits = r.logits.data as Float32Array; // float32 logits on the CPU
        let best = 0;
        for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        r.logits.dispose?.();
        if (best === EOS) break;
        out.push(best);
        ids = [best];
        onToken?.(this.tokenizer.decode(out));
      }
    } finally {
      for (const t of Object.values(cache)) t.dispose?.();
      crossK.dispose?.(); crossV.dispose?.();
    }
    return this.finish(out, timing, t0, { frames, feats, enc, timestamps, language });
  }

  /** Text, timings and (optionally) word timestamps for decoded tokens. */
  async finish(out: number[], timing: ChunkTiming, t0: number, { frames, feats, enc, timestamps, language }: FinishInputs): Promise<TranscriberResult> {
    timing.decoder = performance.now() - t0;
    timing.tokens = out.length;
    const text = this.tokenizer.decode(out).trim();
    const result: TranscriberResult = { text, tokens: out, timing };
    if (timestamps) {
      const ta = performance.now();
      try {
        const targets = alignmentTargets(text, out, language, this.tokenizer, this.ctcTokenizer);
        if (targets.labels.length) {
          const r = await this.align.run({
            h_ts: enc.h_ts, h_wb: enc.h_wb, features: feats,
            labels: new ort.Tensor("int64", BigInt64Array.from(targets.labels, BigInt), [targets.labels.length]),
          });
          const S = ctcFrames(frames);
          // both outputs are float32 (read back from the GPU when they live there)
          const ctc = r.ctc.data instanceof Float32Array ? r.ctc.data : (await r.ctc.getData()) as Float32Array;
          const boundary = r.boundary.data instanceof Float32Array ? r.boundary.data : (await r.boundary.getData()) as Float32Array;
          const timed = timeWords(targets, ctc, S, boundary, frames);
          result.words = timed.words;
          result.alignmentError = timed.error;
        } else result.words = [];
      } finally {
        enc.h_ts.dispose?.(); enc.h_wb.dispose?.();
      }
      timing.align = performance.now() - ta;
    }
    return result;
  }

  /** Transcribe audio of any length. Returns segments with start/end seconds. */
  async transcribe(audio: Float32Array, { language = null, mode = "verbatim", onSegment, onToken, priority, timestamps = true, have = [] }: TranscribeAllOptions = {}): Promise<TimedSegment[]> {
    const segments: TimedSegment[] = [], left = splitAudio(audio);
    // chunks split the same way as before (the same audio, decoded the same way) are done already
    for (const h of [...have].sort((a, b) => a.start - b.start)) {
      const i = left.findIndex((c) => Math.abs(c.start / SAMPLE_RATE - h.start) < 1e-3 && Math.abs(c.start / SAMPLE_RATE + c.audio.length / SAMPLE_RATE - h.end) < 1e-3);
      if (i < 0) continue;
      left.splice(i, 1);
      segments.push({ ...h, timing: { features: 0, encoder: 0, decoder: 0, tokens: 0 } });
    }
    const endOf = (c: { start: number; audio: Float32Array }) => (c.start + c.audio.length) / SAMPLE_RATE;
    let waitFor: void | Promise<unknown> = undefined;
    while (left.length) {
      const t = priority?.() ?? 0, after = left.findIndex((c) => endOf(c) > t);
      const [chunk] = left.splice(after >= 0 ? after : left.length - 1, 1); // left stays in time order
      const start = chunk.start / SAMPLE_RATE;
      const end = start + chunk.audio.length / SAMPLE_RATE;
      const [chars, secs] = segments.reduce(([c, d], x) => [c + x.text.length, d + x.end - x.start], [0, 0]);
      const rate = secs > 5 && chars ? chars / secs : 14; // characters a second
      const r = await this.transcribeChunk(chunk.audio, {
        // the partial text has no timings yet: give it the span it likely covers at the pace heard so far, so
        // it doesn't spread over the whole chunk and then shrink back as tokens arrive
        language, mode, timestamps, onToken: (text) => onToken?.(segments, { start, end: Math.min(end, start + text.length / rate), text }),
      });
      const seg: TimedSegment = { start, end, text: r.text, timing: r.timing };
      if (r.words) seg.words = r.words.map((w): Word => ({ ...w, start: w.start + start, end: w.end + start }));
      const at = segments.findIndex((x) => x.start > start);
      segments.splice(at < 0 ? segments.length : at, 0, seg);
      await waitFor; // the previous chunk's follow-up work (it ran alongside this chunk)
      waitFor = onSegment?.(seg, segments);
    }
    await waitFor;
    return segments;
  }
}
