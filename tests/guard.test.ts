// node --test tests/guard.test.ts — a chunk's decode guarded against silence and repetition loops (asr.ts).
import { test } from "node:test";
import assert from "node:assert/strict";

const { hasLoop, quietMiddle, guardedChunk } = await import("../src/guard.ts");
const SR = 16000;
const tone = (s: number) => Float32Array.from({ length: s * SR }, (_, i) => 0.3 * Math.sin(i / 7));

test("loops are told from ordinary repetition", () => {
  assert.ok(hasLoop("Thank you. Thank you. Thank you. Thank you. Thank you. Thank you."));
  assert.ok(hasLoop("and then we went and then we went and then we went and then we went home"));
  assert.ok(!hasLoop("No, no, no, I said the other one. The red one, not the blue one, the red one."));
  assert.ok(!hasLoop("short"));
});

test("the cut goes in the quietest spot near the middle", () => {
  const a = tone(10);
  a.fill(0, 5.5 * SR, 5.7 * SR);
  const cut = quietMiddle(a);
  assert.ok(cut >= 5.5 * SR && cut <= 5.7 * SR, String(cut / SR));
});

test("silence isn't decoded; a looping decode is done again in halves, words moved to their place", async () => {
  let calls = 0;
  const quiet = await guardedChunk(async () => { calls++; return { text: "x", tokens: [], timing: { features: 0, encoder: 0, decoder: 0, tokens: 0 } }; }, new Float32Array(20 * SR));
  assert.equal(calls, 0);
  assert.equal(quiet.text, "");

  const audio = tone(20);
  audio.fill(0, 10 * SR, 10.2 * SR);
  const seen: number[] = [];
  const r = await guardedChunk(async (a, o) => {
    seen.push(a.length / SR);
    const t = { features: 1, encoder: 1, decoder: 1, tokens: 3 };
    if (a.length === audio.length) return { text: "la la la la la la la la la la la", tokens: [1], timing: t, words: [], language: "en" };
    assert.equal(o.language, "en"); // the halves keep the language heard
    return { text: a.length > 9.5 * SR && seen.length === 2 ? "first half" : "second half", tokens: [2], timing: t, words: [{ text: "w", start: 1, end: 2 }] };
  }, audio, { timestamps: true });
  assert.equal(seen.length, 3);
  assert.equal(r.text, "first half second half");
  assert.equal(r.timing.encoder, 3);
  assert.ok(r.words![1].start > 10 && r.words![1].start < 11.5, String(r.words![1].start));
});
