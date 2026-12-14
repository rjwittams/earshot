// ONNX Runtime Web 1.31's WebGPU allocator zero-fills every buffer it reuses from its cache with
// GPUCommandEncoder.clearBuffer, ending the open compute pass first (buffer_manager.cc, BufferManager::Create).
// With dynamic shapes every intermediate tensor is allocated on its own, so nearly every kernel gets a pass of its
// own, and the GPU idles between passes: the encoder's 1,590 dispatches took 1,549 passes, about 25 ms a run.
//
// This shim keeps the pass open instead: an end() is deferred, a clear that follows it is done by a small compute
// dispatch inside the pass (same result: the buffer range is zeroed, in order), and the next beginComputePass
// carries on in that pass. Anything else on the encoder ends the pass first.
//
// Inside skipClears() those clears are dropped altogether. That is only for sessions whose kernels overwrite every
// output element. The speech encoder's outputs were bit-identical with and without them (1 to 35 s, buffers reused
// across lengths), and zeroing its large intermediates costs ~20 ms on a 35 s chunk.

const ZERO_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let i = g.x + g.y * n.x * 256u;
  if (i < arrayLength(&buf)) { buf[i] = 0u; }
}`;

type Open = { pass: GPUComputePassEncoder; ended: boolean };
const pipelines = new WeakMap<GPUDevice, GPUComputePipeline>();
const encDevice = new WeakMap<GPUCommandEncoder, GPUDevice>();
const open = new WeakMap<GPUCommandEncoder, Open>();
const passEnc = new WeakMap<GPUComputePassEncoder, GPUCommandEncoder>();

export const passMergeStats = { merged: 0, zeroDispatches: 0, skipped: 0, realClears: 0 };
let skipping = false;

/** Run fn (one model call, under the ortlock queue) with the allocator's zero-fills dropped. */
export async function skipClears<T>(fn: () => Promise<T>): Promise<T> {
  skipping = true;
  try { return await fn(); } finally { skipping = false; }
}

function pipeline(dev: GPUDevice): GPUComputePipeline {
  let p = pipelines.get(dev);
  if (!p) {
    p = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: ZERO_WGSL }), entryPoint: "main" } });
    pipelines.set(dev, p);
  }
  return p;
}

let installed = false;

/** Patch the WebGPU prototypes (in this realm) before ONNX Runtime creates its device. */
export function installPassMerge(): void {
  if (installed || typeof GPUCommandEncoder === "undefined") return;
  installed = true;
  const E = GPUCommandEncoder.prototype, P = GPUComputePassEncoder.prototype, D = GPUDevice.prototype;

  const createEncoder = D.createCommandEncoder;
  D.createCommandEncoder = function (this: GPUDevice, d?: GPUCommandEncoderDescriptor) {
    const e = createEncoder.call(this, d);
    encDevice.set(e, this);
    return e;
  };

  const realEnd = P.end;
  /** really end a deferred pass, if the encoder has one */
  const flush = (e: GPUCommandEncoder) => {
    const o = open.get(e);
    if (o) { open.delete(e); realEnd.call(o.pass); }
  };

  P.end = function (this: GPUComputePassEncoder) {
    const e = passEnc.get(this);
    const o = e && open.get(e);
    if (o && o.pass === this) { o.ended = true; return; }
    return realEnd.call(this);
  };

  const begin = E.beginComputePass;
  E.beginComputePass = function (this: GPUCommandEncoder, d?: GPUComputePassDescriptor) {
    const o = open.get(this);
    if (o && o.ended && !d?.timestampWrites) { o.ended = false; passMergeStats.merged++; return o.pass; }
    flush(this);
    const pass = begin.call(this, d);
    passEnc.set(pass, this);
    if (!d?.timestampWrites) open.set(this, { pass, ended: false });
    return pass;
  };

  const clear = E.clearBuffer;
  E.clearBuffer = function (this: GPUCommandEncoder, buffer: GPUBuffer, offset = 0, size?: number) {
    const o = open.get(this), dev = encDevice.get(this);
    const bytes = size ?? buffer.size - offset;
    if (o && o.ended && skipping) { passMergeStats.skipped++; return; }
    if (o && o.ended && dev && (buffer.usage & GPUBufferUsage.STORAGE) && offset % 256 === 0 && bytes % 4 === 0 && bytes > 0) {
      const p = pipeline(dev);
      const words = bytes / 4, groups = Math.ceil(words / 256);
      const x = Math.min(groups, 65535), y = Math.ceil(groups / x);
      o.pass.setPipeline(p);
      o.pass.setBindGroup(0, dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer, offset, size: bytes } }] }));
      o.pass.dispatchWorkgroups(x, y);
      passMergeStats.zeroDispatches++;
      return;
    }
    flush(this);
    passMergeStats.realClears++;
    return clear.call(this, buffer, offset, size);
  };

  for (const name of ["copyBufferToBuffer", "copyBufferToTexture", "copyTextureToBuffer", "copyTextureToTexture", "resolveQuerySet", "beginRenderPass", "finish", "insertDebugMarker", "pushDebugGroup", "popDebugGroup"] as const) {
    const f = (E as any)[name];
    if (!f) continue;
    (E as any)[name] = function (this: GPUCommandEncoder, ...a: unknown[]) { flush(this); return f.apply(this, a); };
  }
}
