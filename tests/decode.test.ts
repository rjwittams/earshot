// node --test tests/decode.test.ts — finding the frames of an MP3 (tone.mp3: 3 s of 440 Hz, 22.05 kHz, with an ID3 tag)
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { mp3Frames, bestLag } from "../src/decode.ts";

const bytes = readFileSync(new URL("./fixtures/tone.mp3", import.meta.url));

test("finds every frame after the ID3 tag", async () => {
  const f = await mp3Frames(new Blob([bytes]));
  assert.ok(f);
  assert.equal(f.sampleRate, 22050);
  assert.equal(f.perFrame, 576);
  const tag = 10 + ((bytes[6] << 21) | (bytes[7] << 14) | (bytes[8] << 7) | bytes[9]);
  assert.equal(f.offsets[0], tag);
  // 117 audio frames (what ffprobe counts) and the LAME Info frame before them
  assert.equal(f.offsets.length, 118);
  for (let i = 1; i < f.offsets.length; i++) assert.equal(f.offsets[i], f.offsets[i - 1] + f.sizes[i - 1]);
  assert.equal(f.offsets.at(-1)! + f.sizes.at(-1)!, bytes.length);
});

test("isn't fooled by a file that isn't MP3", async () => {
  assert.equal(await mp3Frames(new Blob([new Uint8Array(5000).fill(0xff)])), null);
  assert.equal(await mp3Frames(new Blob([readFileSync(new URL("./fixtures/align.json", import.meta.url))])), null);
});

test("bestLag finds a shift", () => {
  const a = Float32Array.from({ length: 4000 }, (_, i) => Math.sin(i * 0.05) * Math.sin(i * 0.0071));
  const b = a.subarray(137);
  const m = bestLag(a, b, 100, 50, 200, 1000);
  assert.equal(m.lag, 137);
  assert.ok(m.corr > 0.999);
});
