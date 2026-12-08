// node tests/features.test.ts — compares the JS log-mel port with transformers' output.
import { readFileSync } from "node:fs";
import { logMel } from "../src/features.ts";

const f32 = (p: URL) => {
  const b = readFileSync(p);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};
const mel = f32(new URL("../app/assets/mel_filters.bin", import.meta.url));
const audio = f32(new URL("./fixtures/audio.f32", import.meta.url));
const ref = f32(new URL("./fixtures/features.f32", import.meta.url));

const { data, frames } = logMel(audio, mel);
if (data.length !== ref.length) throw new Error(`length ${data.length} (${frames} frames) != ${ref.length}`);
let maxErr = 0;
for (let i = 0; i < ref.length; i++) maxErr = Math.max(maxErr, Math.abs(data[i] - ref[i]));
console.log(`frames=${frames} max abs err=${maxErr.toExponential(2)}`);
if (maxErr > 1e-3) throw new Error("feature mismatch");
console.log("ok");
