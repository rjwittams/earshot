// node tests/live.test.mjs — drives LiveSession's VAD/commit logic with a stub model.
import { readFileSync } from "node:fs";
import { LiveSession } from "../app/live.js";

const wav = readFileSync(new URL("./fixtures/long.wav", import.meta.url));
const pcm = new Int16Array(wav.buffer, wav.byteOffset + 44, (wav.length - 44) / 2);
const audio = Float32Array.from(pcm, (v) => v / 32768);

const calls = [];
const stub = {
  async transcribeChunk(a) {
    calls.push(a.length / 16000);
    return { text: `[${(a.length / 16000).toFixed(1)}s]` };
  },
};
let last;
const s = new LiveSession(stub, { onUpdate: (u) => (last = u) });
s.running = true;
for (let i = 0; i < audio.length; i += 683) {
  s.ingest(audio.subarray(i, i + 683));
  await new Promise((r) => setImmediate(r));
}
const { finals } = await s.stop();
console.log("model calls", calls.length);
for (const f of finals) console.log(f.start.toFixed(2), f.end.toFixed(2), f.text);
