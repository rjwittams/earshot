// Voice prints: a 256-number embedding of who is speaking, from WeSpeaker's ResNet34 (CC BY 4.0, trained on
// VoxCeleb for speaker verification, so prints are meant to be compared across recordings as well as within one).

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { fbank, NMEL } from "./fbank.js";
import { exclusive } from "./ortlock.js";

export class VoiceModel {
  static async load(url = "models/wespeaker/voxceleb_resnet34_LM.onnx", { device = "webgpu" } = {}) {
    const m = new VoiceModel();
    const providers = device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
    m.session = await ort.InferenceSession.create(url, { executionProviders: providers, logSeverityLevel: 3 });
    return m;
  }
  /** A unit-length voice print for 16 kHz audio (at least ~1 s for a useful one). */
  async embed(audio) {
    const { data, frames } = fbank(audio);
    const out = await exclusive(async () => {
      const t0 = performance.now();
      try { return await this.session.run({ feats: new ort.Tensor("float32", data, [1, frames, NMEL]) }); }
      finally { this.lastRunMs = performance.now() - t0; } // the model's own time, not the wait for the lock
    });
    const e = out.embs.data;
    let n = 0;
    for (const v of e) n += v * v;
    n = Math.sqrt(n) || 1;
    return Float32Array.from(e, (v) => v / n);
  }
}

export const cosine = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
