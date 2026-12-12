// Finding the pauses to shorten, from a loudness envelope of 10 ms RMS frames.
import { test } from "node:test";
import assert from "node:assert/strict";
import { findPauses, clearOfWords, timeSaved, DEFAULT_PAUSES } from "../src/silence.ts";

const STEP = 0.01;
/** An envelope from [seconds, rms] pieces, with a little jitter so it isn't perfectly flat. */
function env(...pieces: [number, number][]) {
  const out: number[] = [];
  let k = 0;
  for (const [s, v] of pieces) for (let i = 0; i < Math.round(s / STEP); i++) out.push(v * (1 + 0.1 * Math.sin(k++)));
  return out;
}
const SPEECH = 0.1, ROOM = 0.002; // about -20 dBFS and -54 dBFS

test("a long pause between speech is cut, keeping its edges", () => {
  const { cuts } = findPauses(env([2, SPEECH], [2, ROOM], [2, SPEECH]), STEP);
  assert.equal(cuts.length, 1);
  const [a, b] = cuts[0];
  assert.ok(Math.abs(a - 2.1) < 0.03, `starts ${DEFAULT_PAUSES.pre} s after speech: ${a}`);
  const kept = 2 - (b - a);
  assert.ok(Math.abs(kept - DEFAULT_PAUSES.cap) < 0.03, `keeps the cap: ${kept}`);
});

test("short pauses are left alone", () => {
  const { cuts } = findPauses(env([2, SPEECH], [0.25, ROOM], [2, SPEECH]), STEP);
  assert.deepEqual(cuts, []);
});

test("a medium pause keeps its pads and a share of the rest", () => {
  const { cuts } = findPauses(env([2, SPEECH], [0.6, ROOM], [2, SPEECH]), STEP);
  assert.equal(cuts.length, 1);
  const kept = 0.6 - (cuts[0][1] - cuts[0][0]);
  const want = DEFAULT_PAUSES.pre + DEFAULT_PAUSES.post + DEFAULT_PAUSES.ratio * (0.6 - DEFAULT_PAUSES.pre - DEFAULT_PAUSES.post);
  assert.ok(Math.abs(kept - want) < 0.03, `kept ${kept}, want ${want}`);
});

test("silence at the start and end isn't between speech, so it stays", () => {
  const { cuts } = findPauses(env([3, ROOM], [2, SPEECH], [3, ROOM]), STEP);
  assert.deepEqual(cuts, []);
});

test("a click inside a pause doesn't split it", () => {
  const { cuts } = findPauses(env([2, SPEECH], [1, ROOM], [0.04, SPEECH], [1, ROOM], [2, SPEECH]), STEP);
  assert.equal(cuts.length, 1);
});

test("the threshold follows the room: a noisy room's pauses are still found", () => {
  const noisy = 0.01; // about -40 dBFS of room noise
  const { cuts, threshold } = findPauses(env([2, SPEECH], [2, noisy], [2, SPEECH], [2, noisy], [2, SPEECH]), STEP);
  assert.equal(cuts.length, 2);
  assert.ok(threshold > -40 && threshold <= -32, `threshold ${threshold}`);
});

test("words veto the parts of a cut they overlap", () => {
  const parts = clearOfWords(1, 3, [{ start: 1.9, end: 2.1 }]);
  assert.equal(parts.length, 2);
  assert.ok(parts[0][1] <= 1.9 - DEFAULT_PAUSES.post + 1e-9 && parts[1][0] >= 2.1 + DEFAULT_PAUSES.pre - 1e-9);
  assert.deepEqual(clearOfWords(1, 3, []), [[1, 3]]);
});

test("time saved counts sped-up cuts at a fraction and jumped ones in full", () => {
  assert.ok(Math.abs(timeSaved([[0, 1]]) - 0.75) < 1e-9);
  assert.ok(Math.abs(timeSaved([[0, 3]]) - 3) < 1e-9);
});

/** A media element whose clock runs at speed(playbackRate) (() => 1: a browser that takes the rate but plays at
 * the normal speed). */
function fakePlayer(speed: (rate: number) => number) {
  const el = new EventTarget() as EventTarget & Record<string, unknown>;
  let t = 0, at = performance.now(), rate = 1;
  const now = () => t + ((performance.now() - at) / 1000) * speed(rate);
  Object.defineProperties(el, {
    currentTime: { get: now, set: (v: number) => { t = v; at = performance.now(); el.dispatchEvent(new Event("seeking")); queueMicrotask(() => el.dispatchEvent(new Event("seeked"))); } },
    playbackRate: { get: () => rate, set: (v: number) => { t = now(); at = performance.now(); rate = v; } },
    paused: { value: false }, seeking: { value: false },
  });
  return el as unknown as HTMLMediaElement;
}
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

test("where speeding up doesn't make the time go faster, short pauses are jumped over instead", async () => {
  (globalThis as { window?: unknown }).window ??= globalThis;
  const { PauseSkipper } = await import("../src/silence.ts");
  const p = fakePlayer(() => 1); // takes the rate, plays at 1x
  const s = new PauseSkipper(p, () => 1, () => []);
  s.setEnabled(true);
  try {
    s.setCuts([[0.05, 1.05], [1.4, 2.4]]); // two 1 s pauses: short enough to be sped through
    await sleep(1300);
    assert.equal(s.noFast, true);
    // the second pause is jumped: we're past it soon after reaching it
    await sleep(250);
    assert.ok(p.currentTime > 2.4, `at ${p.currentTime}`);
  } finally { s.setEnabled(false); }
});

test("where speeding up works, short pauses are sped through", async () => {
  (globalThis as { window?: unknown }).window ??= globalThis;
  const { PauseSkipper } = await import("../src/silence.ts");
  const p = fakePlayer((r) => r);
  const s = new PauseSkipper(p, () => 1, () => []);
  s.setEnabled(true);
  try {
    s.setCuts([[0.05, 1.05]]);
    await sleep(500); // 1 s of pause at 4x: about 0.3 s
    assert.equal(s.noFast, false);
    assert.ok(p.currentTime > 1.05, `at ${p.currentTime}`);
    assert.equal(p.playbackRate, 1);
  } finally { s.setEnabled(false); }
});

test("marked words become stretches to jump: each run, up to the next word that isn't skipped", async () => {
  const { skipStretches } = await import("../src/silence.ts");
  const w = (start: number) => ({ start, end: start + 0.4 });
  const words = [w(0), w(1), w(2), w(3), w(4), w(10), w(11)];
  const ad = new Set([1, 2, 3, 6]);
  assert.deepEqual(skipStretches(words, (i) => ad.has(i), 12), [[0.95, 3.85], [10.95, 11.9]]);
});

test("marked stretches are jumped whole, with pauses off; one sought into on purpose plays", async () => {
  (globalThis as { window?: unknown }).window ??= globalThis;
  const { PauseSkipper } = await import("../src/silence.ts");
  const p = fakePlayer((r) => r);
  const s = new PauseSkipper(p, () => 1, () => []);
  s.setJumps(() => [[0.2, 5], [6, 9]]);
  try {
    await sleep(400);
    assert.ok(p.currentTime >= 5 && p.currentTime < 5.5, `at ${p.currentTime}`);
    p.currentTime = 6.5; // the listener clicks into the second
    await sleep(300);
    assert.ok(p.currentTime > 6.5 && p.currentTime < 7.2, `played on, at ${p.currentTime}`);
  } finally { s.setJumps(() => []); s.setEnabled(false); }
});
