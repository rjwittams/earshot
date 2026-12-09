// What the models hold and how busy they are, counted where they run (the page, or the model worker). Import
// this before anything creates a GPU device or WebAssembly module: it wraps createBuffer/destroy and WebAssembly
// instantiation to count what ONNX Runtime and the hand-written decoder hold.

/** What WebAssembly.instantiate(Streaming) resolve to: { module, instance }, or an Instance. */
type Instantiated = { instance?: WebAssembly.Instance; exports?: WebAssembly.Exports };
type Instantiate = (...args: unknown[]) => Promise<Instantiated>;

/** null fields are not available here */
export interface Usage {
  gpuBytes: number | null;
  gpuPeakBytes: number | null;
  wasmBytes: number | null;
  /** share of the last 10 s the models were running */
  modelBusy: number;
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

// The model's own busy time: intervals spent inside transcribeChunkNow (not counting waits for the model lock).
const runs: [number, number][] = [];
type AsyncFn = (...a: never[]) => Promise<unknown>;
/** Count obj[method]'s time as model busy time too (e.g. the voice model's run). */
export function trackRuns<K extends string>(obj: Record<K, AsyncFn>, method: K): void {
  const inner = obj[method].bind(obj);
  obj[method] = async (...a) => {
    const t0 = performance.now();
    try { return await inner(...a); } finally { runs.push([t0, performance.now()]); }
  };
}

/** The counts now. */
export function usage(): Usage {
  const now = performance.now();
  const busy = runs.reduce((a, [s, e]) => a + Math.max(0, Math.min(e, now) - Math.max(s, now - 10000)), 0);
  while (runs.length && runs[0][1] < now - 10000) runs.shift();
  return {
    gpuBytes: globalThis.GPUDevice ? gpu.live : null,
    gpuPeakBytes: globalThis.GPUDevice ? gpu.peak : null,
    wasmBytes: wasmMemories.length ? wasmMemories.reduce((a, m) => a + m.buffer.byteLength, 0) : null,
    modelBusy: Math.min(1, busy / 10000),
  };
}

/** Peak GPU bytes from now on (e.g. for one run). */
export function resetGpuPeak(): void { gpu.peak = gpu.live; }
