// Model files on this device: which files a model needs here, where they are stored, and fetching them.
// No ONNX Runtime here, so the page can ask what's stored without loading it.

export const LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];
export const CACHE_NAME = "cohere-transcribe-web-v1";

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

// Model storage: the Origin Private File System first (Safari keeps large files there reliably),
// then the Cache API. A "<name>.ok" marker holding the byte length is written after the data, so
// an interrupted write is never mistaken for a complete file.
// Stored copies are keyed by the file's hash from the model's manifest.json, so a republished model is fetched again.
const storePath = (url: string) => new URL(url, location.href).pathname.replace(/[^\w.-]+/g, "_");
export const storeName = (url: string, hash: string) => `${CACHE_NAME}_${hash.slice(0, 16)}_` + storePath(url);

/** Delete stored files of the model under `dirUrl` that its current manifest no longer references (old versions);
 * other models' files are left alone, so switching between models doesn't re-download them. */
export async function pruneStore(keep: Set<string>, dirUrl: string) {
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
export function pickFiles(manifest: Manifest, webgpu: GPUAdapter | null, decoderDevice: DecoderDevice | null, encoder: "fp16" | "fp32" | null) {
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
export async function modelDownload(dir: string, { device = "auto", decoderDevice = null, encoder = null }: { device?: "auto" | Device; decoderDevice?: DecoderDevice | null; encoder?: "fp16" | "fp32" | null } = {}) {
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
export async function fetchCached(url: string, hash: string, onProgress?: ProgressFn): Promise<{ buf: Uint8Array<ArrayBuffer>; source: StoreSource }> {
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

