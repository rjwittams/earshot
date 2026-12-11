// node --test tests/speakers.test.mjs — saved voices (several prints per name) and merging speakers by name.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { reloadVoices } from "../src/voicestore.ts";
import type { Word } from "../src/types.ts";

const store = new Map<string, string>();
// only what speakers.ts uses
globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, String(v)); }, removeItem: (k: string) => { store.delete(k); } } as Storage;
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

beforeEach(() => { store.clear(); reloadVoices(); });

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

test("correcting a name given in this recording renames that voice instead of saving another", async () => {
  const a = session([ALICE_MIC]);
  await a.label(segs(1), audioOf);
  a.rename(0, "Alcie");
  a.rename(0, "Alice");
  assert.deepEqual(Speakers.saved().map((v) => [v.name, v.prints.length]), [["Alice", 1]]);
  assert.equal(a.nameOf(0), "Alice");
});

test("correcting a name keeps the voice's prints from other recordings under the old name", async () => {
  const a = session([ALICE_MIC]);
  await a.label(segs(1), audioOf);
  a.rename(0, "Bob"); // a mistake, in an earlier recording
  const b = session([BOB]);
  await b.label(segs(1), audioOf);
  b.rename(0, "Bob");
  b.rename(0, "Robert"); // this one is Robert after all: only this recording's print moves
  assert.deepEqual(Speakers.saved().map((v) => [v.name, v.prints.length]).sort(), [["Bob", 1], ["Robert", 1]]);
});

test("renaming someone recognised from a saved voice says they're someone else, and keeps that voice", async () => {
  const a = session([ALICE_MIC]);
  await a.label(segs(1), audioOf);
  a.rename(0, "Alice");
  const b = session([ALICE_MIC]);
  await b.label(segs(1), audioOf);
  assert.equal(b.nameOf(0), "Alice"); // recognised
  b.rename(0, "Carol");
  assert.deepEqual(Speakers.saved().map((v) => v.name).sort(), ["Alice", "Carol"]);
});

test("renaming a saved voice renames it everywhere, merging into a voice of that name", async () => {
  const a = session([ALICE_MIC]);
  await a.label(segs(1), audioOf);
  a.rename(0, "Al");
  const b = session([ALICE_TAB]);
  await b.label(segs(1), audioOf);
  b.rename(0, "Alice");
  Speakers.renameSaved("Al", "Alice");
  assert.deepEqual(Speakers.saved().map((v) => [v.name, v.prints.length]), [["Alice", 2]]);
  Speakers.renameSaved("Alice", "Alicia");
  assert.deepEqual(Speakers.saved().map((v) => v.name), ["Alicia"]);
});

test("who is who comes back from state() as it was left, without the voice model", async () => {
  const a = session([ALICE_MIC, BOB, ALICE_MIC]);
  const s = segs(3);
  await a.label(s, audioOf);
  a.rename(1, "Bob");
  const kept = structuredClone(a.state()); // as IndexedDB keeps it
  const b = new Speakers(null);
  b.restore(kept);
  assert.deepEqual(s.map((x) => x.words[0].speaker), [0, 1, 0]);
  assert.equal(b.nameOf(1), "Bob");
  assert.equal(b.nameOf(0), "Speaker 1");
  // each phrase's print came back too
  assert.deepEqual(b.phrasePrints().spans, [0, 2, 3, 5, 6, 8]);
  assert.equal(b.phrasePrints().prints.length, 3 * 256);
  assert.equal(b.phrasePrints().prints[256 * 1 + 5], 1); // the second phrase: Bob
  await b.label(segs(1), audioOf); // nothing to label with yet: left as it is
  assert.equal(b.clusters.length, 2);
});

test("labelling the same recording again gives a named voice its name back", async () => {
  const a = session([ALICE_MIC, BOB, ALICE_MIC, BOB]);
  await a.label(segs(4), audioOf);
  a.rename(0, "Alice");
  const again = session([ALICE_MIC, BOB, ALICE_MIC, BOB]);
  await again.label(segs(4), audioOf);
  assert.equal(again.nameOf(0), "Alice");
  assert.equal(again.nameOf(1), "Speaker 2");
});

// Tom, and Tom doing a commentator: far enough apart to be two speakers
const TOM = axis(10), TOM_COMMENTATOR = axis(20);

test("someone doing a voice is shown as them, saved apart, and recognised as them doing it later", async () => {
  const a = session([TOM, TOM_COMMENTATOR]);
  await a.label(segs(2), audioOf);
  assert.equal(a.clusters.length, 2);
  a.rename(0, "Tom");
  a.putUnder(1, 0, "voice", "a commentator");
  assert.equal(a.nameOf(1), "Tom as a commentator");
  assert.equal(a.personOf(1), 0);
  assert.equal(a.who(1), 1); // its own turns, shown in Tom's colour
  // Tom's own voice has only his own print; the commentator is kept apart
  assert.deepEqual(Speakers.saved().map((v) => [v.name, v.prints.length]), [["Tom", 1]]);
  assert.deepEqual(Speakers.acts().map((x) => [x.of, x.character, x.prints.length]), [["Tom", "a commentator", 1]]);
  // another episode: both recognised, the commentator as Tom doing it, never as Tom himself
  const b = session([TOM_COMMENTATOR, TOM]), bs = segs(2);
  await b.label(bs, audioOf);
  const [said, own] = bs.map((s) => s.words[0].speaker!);
  assert.equal(b.nameOf(said), "Tom as a commentator");
  assert.equal(b.nameOf(own), "Tom");
  assert.equal(b.personOf(said), own); // the stand-in for Tom gave way to Tom when he spoke
});

test("a voice under someone not yet named is saved once they are, and forgetting them forgets it", async () => {
  const a = session([TOM, TOM_COMMENTATOR]);
  await a.label(segs(2), audioOf);
  a.putUnder(1, 0, "voice", "");
  assert.equal(a.nameOf(1), "Speaker 1 as a voice");
  assert.equal(Speakers.acts().length, 0);
  a.rename(0, "Tom");
  assert.deepEqual(Speakers.acts().map((x) => [x.of, x.character]), [["Tom", ""]]);
  a.rename(0, "Thomas"); // a corrected name: the voice he does moves with him
  assert.deepEqual(Speakers.acts().map((x) => x.of), ["Thomas"]);
  Speakers.forget("Thomas");
  assert.equal(Speakers.acts().length, 0);
});

test("the same person split in two: shown as one, their print one more of theirs, and undone", async () => {
  const a = session([ALICE_MIC, BOB, axis(0, 1, 0.85)]);
  await a.label(segs(3), audioOf);
  assert.equal(a.clusters.length, 3);
  a.rename(0, "Alice");
  a.putUnder(2, 0, "same");
  assert.equal(a.nameOf(2), "Alice");
  assert.equal(a.who(2), 0); // her turns
  assert.equal(Speakers.saved()[0].prints.length, 2);
  a.ownSpeaker(2);
  assert.equal(a.nameOf(2), "Speaker 3");
  assert.equal(Speakers.saved()[0].prints.length, 1);
});

test("a speaker put under another brings the speakers under it along", async () => {
  const a = session([TOM, TOM_COMMENTATOR, BOB]);
  await a.label(segs(3), audioOf);
  a.putUnder(1, 0, "voice", "a commentator");
  a.putUnder(0, 2, "same");
  assert.equal(a.clusters[1].under, 2);
  assert.equal(a.personOf(1), 2);
  a.putUnder(2, 1, "same"); // under a voice of its own: refused
  assert.equal(a.clusters[2].under, undefined);
});

test("a best guess is clear by how far it's ahead of the next, not by its score", async () => {
  // Alice saved; Toby saved, sounding a little like her
  const s = session([ALICE_MIC]);
  await s.label(segs(1), audioOf);
  s.rename(0, "Alice");
  const t = session([axis(0, 3, 0.7)]);
  await t.label(segs(1), audioOf);
  t.rename(0, "Toby");
  const a = session([axis(0, 1, 0.5)]); // Alice 0.71, Toby 0.28: clear
  await a.label(segs(1), audioOf);
  const g = a.bestGuess(0)!;
  assert.equal(g.top.name, "Alice");
  assert.ok(g.clear, `${g.top.sim} vs ${g.next?.sim}`);
  const b = session([axis(0, 3, 0.45)]); // Toby 0.89, but Alice 0.77: higher, yet too close to call
  await b.label(segs(1), audioOf);
  const h = b.bestGuess(0)!;
  assert.equal(h.top.name, "Toby");
  assert.ok(!h.clear, `${h.top.sim} vs ${h.next?.sim}`);
});

test("parts of one person are numbered after them and carry a note", async () => {
  const a = session([ALICE_MIC, BOB, axis(0, 1, 0.85), axis(0, 2, 0.85)]);
  await a.label(segs(4), audioOf);
  a.rename(0, "Alice");
  a.putUnder(3, 0, "same");
  a.putUnder(2, 0, "same");
  assert.equal(a.partName(0), "Alice");
  assert.equal(a.partName(2), "Alice · 2");
  assert.equal(a.partName(3), "Alice · 3");
  assert.equal(a.nameOf(3), "Alice"); // in the transcript, just her
  a.setNote(2, " on the phone ");
  assert.equal(a.clusters[2].note, "on the phone");
  a.ownSpeaker(2);
  assert.equal(a.clusters[2].note, null);
  assert.equal(a.partName(3), "Alice · 2");
});

// ---- who said these words (Speakers.give) ----
/** One segment of `n` phrases, 2 s each, a pause between (so each is a phrase), two words a phrase. */
function turns(n: number) {
  const words: Word[] = [];
  for (let i = 0; i < n; i++) words.push({ text: "so", start: i * 3, end: i * 3 + 1 }, { text: "then.", start: i * 3 + 1, end: i * 3 + 2 });
  return [{ start: 0, end: n * 3, words }];
}

test("words given to another speaker take their print along: out of one sum, into the other's", async () => {
  const sp = session([ALICE_MIC, ALICE_MIC, BOB, BOB]);
  const s = turns(4);
  await sp.label(s, audioOf);
  assert.deepEqual(s[0].words.map((w) => w.speaker), [0, 0, 0, 0, 1, 1, 1, 1]);
  // the second phrase was Bob, really: re-printed on the way
  const sp2 = sp as unknown as { model: { embed: () => Promise<Float32Array> } };
  sp2.model = { embed: async () => Float32Array.from(BOB) };
  const to = await sp.give(s[0].words.slice(2, 4), 1, audioOf);
  assert.equal(to, 1);
  assert.deepEqual(s[0].words.map((w) => w.speaker), [0, 0, 1, 1, 1, 1, 1, 1]);
  assert.equal(sp.clusters[0].n, 1);
  assert.equal(sp.clusters[1].n, 3);
  assert.ok(cosine(sp.clusters[0].sum, ALICE_MIC) > 0.99); // Alice's sum is Alice's alone again
  assert.equal(sp.phraseSpans.length / 2, 4); // one print dropped, one made
});

test("half a phrase given to someone new: both halves printed again, and the new speaker isn't taken for the next voice heard", async () => {
  const sp = session([ALICE_MIC]);
  const s = [{ start: 0, end: 4, words: [{ text: "one", start: 0, end: 1 }, { text: "two", start: 1, end: 2 }, { text: "three", start: 2, end: 3 }, { text: "four", start: 3, end: 4 }] as Word[] }];
  await sp.label(s, audioOf);
  const prints = [ALICE_MIC, BOB]; // the half that stays, then the half given
  (sp as unknown as { model: unknown }).model = { embed: async () => Float32Array.from(prints.shift()!) };
  const to = await sp.give(s[0].words.slice(2), null, audioOf);
  assert.equal(to, 1);
  assert.ok(sp.clusters[1].made);
  assert.deepEqual(s[0].words.map((w) => w.speaker), [0, 0, 1, 1]);
  assert.equal(sp.clusters[0].n, 1);
  assert.ok(cosine(sp.clusters[1].sum, BOB) > 0.99);
  assert.deepEqual(sp.phraseSpans, [0, 2, 2, 4]);
});

test("a few words given to someone new change only their labels; what stays of the phrase is printed again", async () => {
  const sp = session([ALICE_MIC, ALICE_TAB]);
  const s = [{ start: 0, end: 2, words: [{ text: "well", start: 0, end: 1.5 }, { text: "yes.", start: 1.5, end: 2 }] as Word[] }];
  await sp.label(s, audioOf);
  const to = await sp.give(s[0].words.slice(1), null, audioOf); // half a second: too short for a print
  assert.deepEqual(s[0].words.map((w) => w.speaker), [0, to]);
  assert.equal(sp.clusters[to].n, 0);
  assert.equal(sp.clusters[0].n, 1);
  assert.ok(cosine(sp.clusters[0].sum, ALICE_TAB) > 0.99); // the print of what stays
  assert.deepEqual(sp.phraseSpans, [0, 1.5]);
});

test("a name keeps every print that sounds different (no cap), each marked with the show it came from", async () => {
  // eight conditions, each far enough from the others to be kept apart (cosine < SAME)
  for (let i = 0; i < 8; i++) {
    Speakers.show = i < 4 ? "Show A" : null;
    const s = session([axis(0, 10 + i, 0.6)]);
    await s.label(segs(1), audioOf);
    s.rename(0, "Alice");
  }
  Speakers.show = null;
  const prints = Speakers.saved()[0].prints;
  assert.equal(prints.length, 8);
  assert.deepEqual(prints.map((p) => p.show ?? null), ["Show A", "Show A", "Show A", "Show A", null, null, null, null]);
});

test("forgetting everyone leaves nothing saved", async () => {
  const s = session([ALICE_MIC]);
  await s.label(segs(1), audioOf);
  s.rename(0, "Alice");
  Speakers.forgetAll();
  reloadVoices();
  assert.equal(Speakers.saved().length, 0);
});
