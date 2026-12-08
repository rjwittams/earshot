// node --test tests/speakers.test.mjs — saved voices (several prints per name) and merging speakers by name.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import type { Word } from "../src/types.ts";

const store = new Map<string, string>();
// only what speakers.ts uses
globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, String(v)); } } as Storage;
const { Speakers, cosine } = await import("../src/speakers.ts");

// prints are 256-d unit vectors; a voice is a direction, a recording condition nudges it
const unit = (v: number[]) => { const n = Math.hypot(...v); return v.map((x) => x / n); };
const axis = (i: number, j: number | null = null, mix = 0) => unit(Array.from({ length: 256 }, (_, k) => (k === i ? 1 - mix : 0) + (k === j ? mix : 0)));
const ALICE_MIC = axis(0), ALICE_TAB = axis(0, 1, 0.6), ALICE_FAR = axis(0, 1, 0.7), BOB = axis(5);

/** A Speakers whose model returns the print queued for each phrase. */
function session(prints: number[][]) {
  const queue = [...prints];
  return new Speakers({ embed: async () => Float32Array.from(queue.shift()!) });
}
// one segment per print: a 2 s phrase each
const segs = (n: number): { start: number; end: number; words: Word[] }[] => Array.from({ length: n }, (_, i) => ({ start: i * 3, end: i * 3 + 2, words: [{ text: "hello.", start: i * 3, end: i * 3 + 2 }] }));
const audioOf = () => new Float32Array(0);

beforeEach(() => store.clear());

test("naming someone in a recording that sounds different keeps a second print, and both are recognised", async () => {
  const a = session([ALICE_MIC]);
  await a.label(segs(1), audioOf);
  a.rename(0, "Alice");
  const b = session([ALICE_TAB]);
  await b.label(segs(1), audioOf);
  assert.ok(cosine(ALICE_MIC, ALICE_TAB) < 0.7 && cosine(ALICE_MIC, ALICE_TAB) > 0.5); // the setup: same voice, different conditions
  b.rename(0, "Alice");
  const [v] = Speakers.saved();
  assert.equal(v.prints.length, 2);
  // a third recording through the tab is matched to the tab print, well above the threshold
  const c = session([axis(0, 1, 0.62)]);
  await c.label(segs(1), audioOf);
  assert.equal(c.nameOf(0), "Alice");
});

test("naming the same voice again merges into its print instead of adding one", async () => {
  const a = session([ALICE_MIC]);
  await a.label(segs(1), audioOf);
  a.rename(0, "Alice");
  const b = session([axis(0, 2, 0.1)]);
  await b.label(segs(1), audioOf);
  b.rename(0, "Alice"); // recognised already, confirmed by naming
  assert.equal(Speakers.saved()[0].prints.length, 1);
  assert.equal(Speakers.saved()[0].prints[0].n, 2);
});

test("renaming twice in one recording updates that recording's print rather than adding another", async () => {
  const a = session([ALICE_TAB]);
  await a.label(segs(1), audioOf);
  a.rename(0, "Alice");
  a.rename(0, "Alice");
  assert.equal(Speakers.saved()[0].prints.length, 1);
});

test("giving a speaker another speaker's name merges them, and later phrases go to the merged speaker", async () => {
  const s = session([ALICE_MIC, BOB, ALICE_FAR, ALICE_FAR]);
  const words = segs(3);
  await s.label(words, audioOf);
  assert.ok(cosine(ALICE_MIC, ALICE_FAR) < 0.42);
  assert.deepEqual(words.map((x) => x.words[0].speaker), [0, 1, 2]); // Alice heard two ways became two speakers
  s.rename(0, "Alice");
  assert.equal(s.rename(2, "Alice"), 0);
  const more = segs(1);
  await s.label(more, audioOf);
  assert.equal(more[0].words[0].speaker, 0);
  assert.equal(s.nameOf(0), "Alice");
});

test("voices saved before several prints existed still load", () => {
  store.set("voices", JSON.stringify([{ name: "Old", print: ALICE_MIC, n: 4 }]));
  assert.deepEqual(Speakers.saved()[0].prints.map((p) => p.n), [4]);
});
