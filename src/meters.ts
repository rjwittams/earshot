// Measurements for the page's readout. Import this before anything creates a GPU device or WebAssembly
// module: it wraps createBuffer/destroy and WebAssembly instantiation to count what ONNX Runtime and the
// hand-written decoder hold. Browsers expose little else, so each figure says when it isn't available.

import type { Transcriber } from "./asr.ts";

// Browser APIs the DOM typings don't have yet (Chromium only).
interface PressureRecord { state: string }
interface PressureObserverCtor {
  new (cb: (recs: PressureRecord[]) => void): { observe(source: "cpu"): Promise<void> };
}
type ExtraGlobals = { PressureObserver?: PressureObserverCtor };
type ExtraPerformance = Performance & {
  measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }>;
  memory?: { usedJSHeapSize: number };
};
type ExtraNavigator = Navigator & { deviceMemory?: number };
const perf = performance as ExtraPerformance;

/** What WebAssembly.instantiate(Streaming) resolve to: { module, instance }, or an Instance. */
type Instantiated = { instance?: WebAssembly.Instance; exports?: WebAssembly.Exports };
type Instantiate = (...args: unknown[]) => Promise<Instantiated>;

/** A snapshot; null fields are not available in this browser. */
export interface Snapshot {
  gpuBytes: number | null;
  gpuPeakBytes: number | null;
  /** JS + WebAssembly, Chromium only (needs cross-origin isolation) */
  pageBytes: number | null;
  jsHeapBytes: number | null;
  wasmBytes: number | null;
  /** share of the last 5 s the main thread was kept busy */
  mainThreadBusy: number;
  /** share of the last 10 s the model was running */
  modelBusy: number;
  cpuPressure: string | null;
  cores: number | null;
  deviceMemoryGB: number | null;
  storageUsed: number | null;
  storageQuota: number | null;
}

const gpu = { live: 0, peak: 0, sizes: new WeakMap<GPUBuffer, number>() };
if (globalThis.GPUDevice) {
  const create = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (this: GPUDevice, desc: GPUBufferDescriptor) {
    const b = create.call(this, desc);
    gpu.sizes.set(b, desc.size);
    gpu.live += desc.size;
    gpu.peak = Math.max(gpu.peak, gpu.live);
    return b;
  };
  const destroy = GPUBuffer.prototype.destroy;
  GPUBuffer.prototype.destroy = function (this: GPUBuffer) {
    const s = gpu.sizes.get(this);
    if (s) { gpu.live -= s; gpu.sizes.delete(this); }
    return destroy.call(this);
  };
}

const wasmMemories: WebAssembly.Memory[] = [];
// both are overloaded; the wrapper only passes the arguments through and looks at the result
const wasm = WebAssembly as unknown as Record<"instantiate" | "instantiateStreaming", Instantiate | undefined>;
for (const k of ["instantiate", "instantiateStreaming"] as const) {
  const orig = wasm[k];
  if (!orig) continue;
  wasm[k] = async function (this: unknown, ...args: unknown[]) {
    const r = await orig.apply(this, args);
    for (const v of Object.values((r.instance || r).exports || {})) if (v instanceof WebAssembly.Memory) wasmMemories.push(v);
    return r;
  };
}

// Main-thread load: a 100 ms timer that fires late was kept waiting by other work on the thread.
const lags: [number, number][] = [];
let last = performance.now();
setInterval(() => {
  const now = performance.now();
  lags.push([now, Math.max(0, now - last - 100)]);
  last = now;
  while (lags.length && lags[0][0] < now - 5000) lags.shift();
}, 100);

// The model's own busy time: intervals spent inside transcribeChunkNow (not counting waits for the model lock).
const runs: [number, number][] = [];
type AsyncFn = (...a: never[]) => Promise<unknown>;
export function trackModel(asr: Transcriber): void { trackRuns(asr, "transcribeChunkNow"); }
/** Count obj[method]'s time as model busy time too (e.g. the voice model's run). */
export function trackRuns<K extends string>(obj: Record<K, AsyncFn>, method: K): void {
  const inner = obj[method].bind(obj);
  obj[method] = async (...a) => {
    const t0 = performance.now();
    try { return await inner(...a); } finally { runs.push([t0, performance.now()]); }
  };
}

let cpuPressure: string | null = null;
try {
  // inside a frame that doesn't allow it (e.g. the Hugging Face Space page) asking would only log a violation
  const policy = (document as Document & { featurePolicy?: { allowsFeature(f: string): boolean } }).featurePolicy;
  if ("PressureObserver" in globalThis && policy?.allowsFeature("compute-pressure") !== false) {
    const obs = new (globalThis as ExtraGlobals).PressureObserver!((recs) => (cpuPressure = recs.at(-1)!.state));
    obs.observe("cpu").catch(() => {});
  }
} catch { /* not allowed here */ }

let pageBytes: number | null = null, pageMeasuring = false;
async function measurePage() {
  if (pageMeasuring || !globalThis.crossOriginIsolated || !perf.measureUserAgentSpecificMemory) return;
  pageMeasuring = true;
  try { pageBytes = (await perf.measureUserAgentSpecificMemory()).bytes; } catch { /* unsupported */ }
  pageMeasuring = false;
}
measurePage();
setInterval(measurePage, 10000);

let storage: StorageEstimate | null = null;
async function measureStorage() {
  try { storage = await navigator.storage.estimate(); } catch { /* unsupported */ }
}
measureStorage();
setInterval(measureStorage, 10000);

/** A snapshot; null fields are not available in this browser. */
export function snapshot(): Snapshot {
  const nav = navigator as ExtraNavigator;
  const now = performance.now();
  const busyMs = (since: number) => runs.reduce((a, [s, e]) => a + Math.max(0, Math.min(e, now) - Math.max(s, since)), 0);
  const wasm = wasmMemories.reduce((a, m) => a + m.buffer.byteLength, 0);
  return {
    gpuBytes: globalThis.GPUDevice ? gpu.live : null,
    gpuPeakBytes: globalThis.GPUDevice ? gpu.peak : null,
    pageBytes, // JS + WebAssembly, Chromium only (needs cross-origin isolation)
    jsHeapBytes: perf.memory?.usedJSHeapSize ?? null,
    wasmBytes: wasmMemories.length ? wasm : null,
    mainThreadBusy: Math.min(1, lags.reduce((a, [, l]) => a + l, 0) / 5000),
    modelBusy: Math.min(1, busyMs(now - 10000) / 10000),
    cpuPressure,
    cores: navigator.hardwareConcurrency || null,
    deviceMemoryGB: nav.deviceMemory ?? null,
    storageUsed: storage?.usage ?? null,
    storageQuota: storage?.quota ?? null,
  };
}

/** Peak GPU bytes from now on (e.g. for one run). */
export function resetGpuPeak(): void { gpu.peak = gpu.live; }
