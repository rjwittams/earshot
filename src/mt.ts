// Translation with Mozilla's Firefox Translations models (Bergamot: Marian compiled to WebAssembly, on the CPU, so it
// doesn't compete with transcription for the GPU). There's one small model per direction to or from English; other
// pairs go through English.
//
// The models are a copy of Mozilla's (rjwittams/firefox-translations-models on Hugging Face, gzipped, with Mozilla's
// registry trimmed to them): Mozilla's own storage only answers its own sites and localhost. The runtime is the
// bergamot-translator npm package
// (its WebAssembly from jsDelivr, its JavaScript half copied into vendor/bergamot). Both are kept on this device after
// the first time, like the speech models.

import { fetchCached, type ProgressFn } from "./modelstore.ts";

export const REGISTRY = "https://huggingface.co/rjwittams/firefox-translations-models/resolve/main/models.json";
export const RUNTIME_WASM = "https://cdn.jsdelivr.net/npm/@browsermt/bergamot-translator@0.4.9/worker/bergamot-translator-worker.wasm";
export const RUNTIME_HASH = "npm-0.4.9";
export const RUNTIME_BYTES = 5_174_294;

export interface RegFile { path: string; uncompressedHash?: string; uncompressedSize?: number; /** gzipped, as downloaded (our copy adds it) */ size?: number }
export type Role = "model" | "lexicalShortlist" | "vocab" | "srcVocab" | "trgVocab";
export interface RegModel { architecture: string; releaseStatus: string | null; sourceLanguage: string; targetLanguage: string; files: Partial<Record<Role, RegFile>> }

// The Emscripten module's interface, as much of it as we use (bergamot-translator 0.4.x).
interface Vec<T> { size(): number; get(i: number): T; push_back(v: T): void; delete(): void }
interface Aligned { getByteArrayView(): Uint8Array; size(): number }
type Responses = Vec<{ getTranslatedText(): string }>;
interface Bergamot {
  asm: Record<string, (...a: unknown[]) => unknown>;
  AlignedMemory: new (bytes: number, align: number) => Aligned;
  AlignedMemoryList: new () => Vec<Aligned>;
  TranslationModel: new (config: string, model: Aligned, lex: Aligned, vocabs: Vec<Aligned>, qe: Aligned | null) => { delete(): void };
  BlockingService: new (o: { cacheSize: number }) => {
    translate(m: unknown, msgs: Vec<string>, opts: Vec<object>): Responses;
    translateViaPivoting(a: unknown, b: unknown, msgs: Vec<string>, opts: Vec<object>): Responses;
  };
  VectorString: new () => Vec<string>;
  VectorResponseOptions: new () => Vec<object>;
}

/** The runtime's int8 matrix products: Firefox can supply fast native ones; elsewhere the ones built into the wasm. */
const GEMM = {
  int8_prepare_a: "int8PrepareAFallback", int8_prepare_b: "int8PrepareBFallback",
  int8_prepare_b_from_transposed: "int8PrepareBFromTransposedFallback",
  int8_prepare_b_from_quantized_transposed: "int8PrepareBFromQuantizedTransposedFallback",
  int8_prepare_bias: "int8PrepareBiasFallback", int8_multiply_and_add_bias: "int8MultiplyAndAddBiasFallback",
  int8_select_columns_of_b: "int8SelectColumnsOfBFallback",
};

/** Marian's options, as Firefox and the npm package set them (greedy decoding, int8 matrix products). */
const CONFIG = `
beam-size: 1
normalize: 1.0
word-penalty: 0
cpu-threads: 0
gemm-precision: int8shiftAlphaAll
skip-cost: true
alignment: soft
quiet: true
quiet-translation: true
max-length-break: 128
mini-batch-words: 1024
workspace: 128
max-length-factor: 2.0
`;

export interface Registry { baseUrl: string; models: Record<string, (RegModel | number)[]> }

/** The model for one direction in the registry: the released one where there's a choice. */
export function pickEntry(reg: Registry, from: string, to: string): RegModel | null {
  const list = (reg.models[`${from}-${to}`] || []).filter((x): x is RegModel => typeof x === "object");
  return list.find((m) => m.releaseStatus?.startsWith("Release")) || list[0] || null;
}
/** What one direction downloads. */
export const entryBytes = (e: RegModel) => Object.values(e.files).reduce((a, f) => a + (f!.size ?? f!.uncompressedSize ?? 0), 0);
/** Where a model file is and the key it's stored under on this device. */
export const fileUrl = (reg: Registry, f: RegFile) => `${reg.baseUrl}/${f.path}`;
export const fileKey = (f: RegFile) => f.uncompressedHash || f.path.replace(/\W/g, "").slice(-16);
/** The directory holding one direction's files (all of them under it), for counting and deleting what's stored. */
export const directionDir = (reg: Registry, from: string, to: string) => `${reg.baseUrl}/models/${from}-${to}/`;

async function gunzip(b: Uint8Array<ArrayBuffer>): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}

/** The list of translation models (a few KB; fetched each time the page needs it, so a new model shows up). */
export async function loadRegistry(): Promise<Registry> {
  let res: Response;
  try { res = await fetch(REGISTRY); } catch { throw new Error(`couldn't reach ${new URL(REGISTRY).host}; this device may be offline`); }
  if (!res.ok) throw new Error(`the list of translation models: ${new URL(REGISTRY).host} answered ${res.status}`);
  return res.json();
}

export interface PairInfo { from: string; to: string; bytes: number; architecture: string }

export class Translator {
  b: Bergamot | null = null;
  service: InstanceType<Bergamot["BlockingService"]> | null = null;
  registry: Registry | null = null;
  models = new Map<string, Promise<unknown>>();
  /** base URL of our files (vendor/), since a worker's own URL is under js/ */
  base: string;
  constructor(base = new URL("../", import.meta.url).href) { this.base = base; }

  async catalog(): Promise<Registry> {
    return (this.registry ??= await loadRegistry());
  }

  /** The model for one direction (one of the two languages is English). */
  async entry(from: string, to: string): Promise<RegModel | null> {
    return pickEntry(await this.catalog(), from, to);
  }

  /** The directions a translation from `from` to `to` needs: one, or two through English. */
  route(from: string, to: string): [string, string][] {
    return from === "en" || to === "en" ? [[from, to]] : [[from, "en"], ["en", to]];
  }

  /** What translating from→to needs, or null if there's no model for part of it. */
  async plan(from: string, to: string): Promise<PairInfo[] | null> {
    const out: PairInfo[] = [];
    for (const [a, z] of this.route(from, to)) {
      const e = await this.entry(a, z);
      if (!e) return null;
      out.push({ from: a, to: z, architecture: e.architecture, bytes: e.files.model?.uncompressedSize || 0 });
    }
    return out;
  }

  async runtime(): Promise<Bergamot> {
    if (this.b) return this.b;
    const [{ buf }, glue] = await Promise.all([
      fetchCached(RUNTIME_WASM, RUNTIME_HASH),
      fetch(`${this.base}vendor/bergamot/bergamot-translator.js`).then((r) => r.text()),
    ]);
    const mod = await WebAssembly.compile(buf);
    this.b = await new Promise<Bergamot>((resolve, reject) => {
      const Module = {
        print: () => {}, printErr: (s: string) => console.debug("bergamot:", s),
        onAbort: (e: unknown) => reject(new Error(`the translation runtime stopped: ${e}`)),
        instantiateWasm(info: WebAssembly.Imports, accept: (i: WebAssembly.Instance) => void) {
          const gemm = Object.fromEntries(Object.entries(GEMM).map(([k, name]) => [k, (...a: unknown[]) => (Module as unknown as Bergamot).asm[name](...a)]));
          WebAssembly.instantiate(mod, { ...info, wasm_gemm: gemm }).then(accept, reject);
          return {};
        },
        onRuntimeInitialized: () => queueMicrotask(() => resolve(Module as unknown as Bergamot)),
      };
      // the JavaScript half is a classic script that fills in a global Module
      new Function("Module", glue)(Module);
    });
    this.service = new this.b.BlockingService({ cacheSize: 0 });
    return this.b;
  }

  model(from: string, to: string, onProgress?: ProgressFn): Promise<unknown> {
    const key = `${from}-${to}`;
    let m = this.models.get(key);
    if (!m) {
      m = this.loadModel(from, to, onProgress);
      m.catch(() => this.models.delete(key));
      this.models.set(key, m);
    }
    return m;
  }

  async loadModel(from: string, to: string, onProgress?: ProgressFn) {
    const [b, e, reg] = await Promise.all([this.runtime(), this.entry(from, to), this.catalog()]);
    if (!e) throw new Error(`no translation model from ${from} to ${to}`);
    const roles = Object.keys(e.files) as Role[], got = new Map<Role, number>(), total = new Map<Role, number>();
    const bufs = await Promise.all(roles.map(async (r) => {
      const f = e.files[r]!;
      const { buf } = await fetchCached(fileUrl(reg, f), fileKey(f), (g, t) => {
        got.set(r, g); total.set(r, t);
        const sum = (m: Map<Role, number>) => [...m.values()].reduce((a, x) => a + x, 0);
        onProgress?.(sum(got), sum(total));
      });
      return gunzip(buf);
    }));
    const mem = (r: Role, align: number) => {
      const i = roles.indexOf(r);
      if (i < 0) return null;
      const m = new b.AlignedMemory(bufs[i].byteLength, align);
      m.getByteArrayView().set(bufs[i]);
      return m;
    };
    const vocabs = new b.AlignedMemoryList();
    for (const v of (e.files.vocab ? ["vocab"] : ["srcVocab", "trgVocab"]) as Role[]) vocabs.push_back(mem(v, 64)!);
    return new b.TranslationModel(CONFIG, mem("model", 256)!, mem("lexicalShortlist", 64)!, vocabs, null);
  }

  /** Downloads (or loads from this device) what from→to needs. */
  async prepare(from: string, to: string, onProgress?: ProgressFn): Promise<void> {
    const route = this.route(from, to), done = route.map(() => [0, 0]);
    await Promise.all(route.map(([a, z], i) => this.model(a, z, (g, t) => {
      done[i] = [g, t || 0];
      onProgress?.(done.reduce((s, d) => s + d[0], 0), done.reduce((s, d) => s + d[1], 0));
    })));
  }

  /** Translates each text (a sentence or a few). Blocks this thread while it works, so run it in a worker. */
  async translate(texts: string[], from: string, to: string): Promise<{ texts: string[]; ms: number }> {
    if (from === to) return { texts, ms: 0 };
    const ms = await Promise.all(this.route(from, to).map(([a, z]) => this.model(a, z)));
    const b = this.b!, keep: number[] = [];
    const msgs = new b.VectorString(), opts = new b.VectorResponseOptions();
    texts.forEach((t, i) => { if (t.trim()) { msgs.push_back(t); opts.push_back({ qualityScores: false, alignment: false, html: false }); keep.push(i); } });
    const t0 = performance.now(), out = texts.map(() => "");
    try {
      if (!keep.length) return { texts: out, ms: 0 };
      const res = ms.length === 1 ? this.service!.translate(ms[0], msgs, opts) : this.service!.translateViaPivoting(ms[0], ms[1], msgs, opts);
      keep.forEach((i, k) => { out[i] = res.get(k).getTranslatedText(); });
      res.delete();
      return { texts: out, ms: performance.now() - t0 };
    } finally { msgs.delete(); opts.delete(); }
  }
}
