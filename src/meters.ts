// Measurements for the page's readout. What the models hold is counted where they run (usage.ts, imported first
// so it sees every GPU buffer and WebAssembly module the page makes); the rest is the page's own. Browsers expose
// little else, so each figure says when it isn't available.

import { usage as pageUsage } from "./usage.ts";
import type { Usage } from "./usage.ts";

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

// Main-thread load: a 100 ms timer that fires late was kept waiting by other work on the thread.
const lags: [number, number][] = [];
let last = performance.now();
setInterval(() => {
  const now = performance.now();
  lags.push([now, Math.max(0, now - last - 100)]);
  last = now;
  while (lags.length && lags[0][0] < now - 5000) lags.shift();
}, 100);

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

/** Where the model counts come from: this page's, or the latest from the model worker. */
let modelUsage: () => Usage = pageUsage;
/** Take the model counts from `get` (polled once a second), e.g. the model worker's. */
export function countModelsWith(get: () => Promise<Usage>): void {
  let last: Usage | null = null;
  const poll = () => get().then((u) => (last = u)).catch(() => {});
  poll();
  setInterval(poll, 1000);
  modelUsage = () => {
    const here = pageUsage(); // the page may hold GPU buffers too (e.g. a model loaded here as a fallback)
    if (!last) return here;
    const add = (a: number | null, b: number | null) => (a == null && b == null ? null : (a || 0) + (b || 0));
    return { gpuBytes: add(here.gpuBytes, last.gpuBytes), gpuPeakBytes: add(here.gpuPeakBytes, last.gpuPeakBytes),
      wasmBytes: add(here.wasmBytes, last.wasmBytes), modelBusy: Math.min(1, here.modelBusy + last.modelBusy) };
  };
}

/** A snapshot; null fields are not available in this browser. */
export function snapshot(): Snapshot {
  const nav = navigator as ExtraNavigator;
  const m = modelUsage();
  return {
    gpuBytes: m.gpuBytes,
    gpuPeakBytes: m.gpuPeakBytes,
    pageBytes, // JS + WebAssembly, Chromium only (needs cross-origin isolation)
    jsHeapBytes: perf.memory?.usedJSHeapSize ?? null,
    wasmBytes: m.wasmBytes,
    mainThreadBusy: Math.min(1, lags.reduce((a, [, l]) => a + l, 0) / 5000),
    modelBusy: m.modelBusy,
    cpuPressure,
    cores: navigator.hardwareConcurrency || null,
    deviceMemoryGB: nav.deviceMemory ?? null,
    storageUsed: storage?.usage ?? null,
    storageQuota: storage?.quota ?? null,
  };
}
