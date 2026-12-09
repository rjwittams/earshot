// Voice prints: a 256-number embedding of who is speaking, from WeSpeaker's ResNet34 (CC BY 4.0, trained on
// VoxCeleb for speaker verification, so prints are meant to be compared across recordings as well as within one).

import * as ort from "./ort.ts";
import { fbank, NMEL } from "./fbank.ts";
import { exclusive } from "./ortlock.ts";
import { fetchCached, VOICE_KEY } from "./modelstore.ts";
import type { VoiceEmbedder } from "./types.ts";

export class VoiceModel implements VoiceEmbedder {
  session!: ort.InferenceSession;
  /** ms of the last model run (not counting the wait for the model lock) */
  lastRunMs?: number;

  static async load(url = "models/wespeaker/voxceleb_resnet34_LM.onnx", { device = "webgpu" }: { device?: "webgpu" | "wasm" } = {}): Promise<VoiceModel> {
    const m = new VoiceModel();
    const providers = device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
    // fetch first, then build the session in the model queue: ONNX Runtime's WebGPU backend fails if two sessions
    // are created at once (the speech model may be loading too)
    const { buf: bytes } = await fetchCached(url, VOICE_KEY); // kept on this device, like the speech models
    m.session = await exclusive(() => ort.InferenceSession.create(bytes, { executionProviders: providers, logSeverityLevel: 3 }));
    return m;
  }
  /** A unit-length voice print for 16 kHz audio (at least ~1 s for a useful one). */
  async embed(audio: Float32Array): Promise<Float32Array> {
    const { data, frames } = fbank(audio);
    const out = await exclusive(async () => {
      const t0 = performance.now();
      try { return await this.session.run({ feats: new ort.Tensor("float32", data, [1, frames, NMEL]) }); }
      finally { this.lastRunMs = performance.now() - t0; } // the model's own time, not the wait for the lock
    });
    const e = out.embs.data as Float32Array; // float32 embedding
    let n = 0;
    for (const v of e) n += v * v;
    n = Math.sqrt(n) || 1;
    return Float32Array.from(e, (v) => v / n);
  }
}

