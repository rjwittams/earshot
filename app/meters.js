// Measurements for the page's readout. Import this before anything creates a GPU device or WebAssembly
// module: it wraps createBuffer/destroy and WebAssembly instantiation to count what ONNX Runtime and the
// hand-written decoder hold. Browsers expose little else, so each figure says when it isn't available.

const gpu = { live: 0, peak: 0, sizes: new WeakMap() };
if (globalThis.GPUDevice) {
  const create = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (desc) {
    const b = create.call(this, desc);
    gpu.sizes.set(b, desc.size);
    gpu.live += desc.size;
    gpu.peak = Math.max(gpu.peak, gpu.live);
    return b;
  };
  const destroy = GPUBuffer.prototype.destroy;
  GPUBuffer.prototype.destroy = function () {
    const s = gpu.sizes.get(this);
    if (s) { gpu.live -= s; gpu.sizes.delete(this); }
    return destroy.call(this);
  };
}

const wasmMemories = [];
for (const k of ["instantiate", "instantiateStreaming"]) {
  const orig = WebAssembly[k];
  if (!orig) continue;
  WebAssembly[k] = async function (...args) {
    const r = await orig.apply(this, args);
    for (const v of Object.values((r.instance || r).exports || {})) if (v instanceof WebAssembly.Memory) wasmMemories.push(v);
    return r;
  };
}

// Main-thread load: a 100 ms timer that fires late was kept waiting by other work on the thread.
const lags = [];
let last = performance.now();
setInterval(() => {
  const now = performance.now();
  lags.push([now, Math.max(0, now - last - 100)]);
  last = now;
  while (lags.length && lags[0][0] < now - 5000) lags.shift();
}, 100);

// The model's own busy time: intervals spent inside transcribeChunkNow (not counting waits for the model lock).
const runs = [];
export function trackModel(asr) { trackRuns(asr, "transcribeChunkNow"); }
/** Count obj[method]'s time as model busy time too (e.g. the voice model's run). */
export function trackRuns(obj, method) {
  const inner = obj[method].bind(obj);
  obj[method] = async (...a) => {
    const t0 = performance.now();
    try { return await inner(...a); } finally { runs.push([t0, performance.now()]); }
  };
}

let cpuPressure = null;
try {
  if ("PressureObserver" in globalThis) {
    const obs = new PressureObserver((recs) => (cpuPressure = recs.at(-1).state));
    obs.observe("cpu").catch(() => {});
  }
} catch { /* not allowed here */ }

let pageBytes = null, pageMeasuring = false;
async function measurePage() {
  if (pageMeasuring || !globalThis.crossOriginIsolated || !performance.measureUserAgentSpecificMemory) return;
  pageMeasuring = true;
  try { pageBytes = (await performance.measureUserAgentSpecificMemory()).bytes; } catch { /* unsupported */ }
  pageMeasuring = false;
}
measurePage();
setInterval(measurePage, 10000);

let storage = null;
async function measureStorage() {
  try { storage = await navigator.storage.estimate(); } catch { /* unsupported */ }
}
measureStorage();
setInterval(measureStorage, 10000);

/** A snapshot; null fields are not available in this browser. */
export function snapshot() {
  const now = performance.now();
  const busyMs = (since) => runs.reduce((a, [s, e]) => a + Math.max(0, Math.min(e, now) - Math.max(s, since)), 0);
  const wasm = wasmMemories.reduce((a, m) => a + m.buffer.byteLength, 0);
  return {
    gpuBytes: globalThis.GPUDevice ? gpu.live : null,
    gpuPeakBytes: globalThis.GPUDevice ? gpu.peak : null,
    pageBytes, // JS + WebAssembly, Chromium only (needs cross-origin isolation)
    jsHeapBytes: performance.memory?.usedJSHeapSize ?? null,
    wasmBytes: wasmMemories.length ? wasm : null,
    mainThreadBusy: Math.min(1, lags.reduce((a, [, l]) => a + l, 0) / 5000),
    modelBusy: Math.min(1, busyMs(now - 10000) / 10000),
    cpuPressure,
    cores: navigator.hardwareConcurrency || null,
    deviceMemoryGB: navigator.deviceMemory ?? null,
    storageUsed: storage?.usage ?? null,
    storageQuota: storage?.quota ?? null,
  };
}

/** Peak GPU bytes from now on (e.g. for one run). */
export function resetGpuPeak() { gpu.peak = gpu.live; }
