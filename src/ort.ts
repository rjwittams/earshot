// ONNX Runtime Web, from the CDN. Imported by URL rather than through the page's import map, so the model worker
// (which has no import map) loads the same build. Its types are onnxruntime-common's (tsconfig "paths").
export * from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

// Keep ONNX Runtime's kernels in shared compute passes (see pass_merge.ts). Patches this realm's WebGPU prototypes.
import { installPassMerge } from "./pass_merge.ts";
installPassMerge();
