// node --test tests/board.test.ts — who's who as a board: which column each speaker sits in, sure or guessed.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { reloadVoices } from "../src/voicestore.ts";

const store = new Map<string, string>();
globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, String(v)); }, removeItem: (k: string) => { store.delete(k); } } as Storage;
const { Speakers } = await import("../src/speakers.ts");
const { place } = await import("../src/board.ts");

const unit = (v: number[]) => { const n = Math.hypot(...v); return v.map((x) => x / n); };
const axis = (i: number, j: number | null = null, mix = 0) => unit(Array.from({ length: 256 }, (_, k) => (k === i ? 1 - mix : 0) + (k === j ? mix : 0)));

/** A made-up podcast: Maya and Tom saved; Maya recognised (not confirmed), Tom named here, a guest in two
 * speakers, Tom on the phone, and an ad read. */
function podcast() {
  localStorage.setItem("voices", JSON.stringify([{ name: "Maya", prints: [{ print: axis(0), n: 9 }] }, { name: "Tom", prints: [{ print: axis(5), n: 9 }] }]));
  const sp = new Speakers(null);
  const c = (print: number[], n: number, more = {}) => ({ sum: Float32Array.from(print.map((x) => x * n)), n, ...more });
  sp.clusters = [
    c(axis(0, 1, 0.2), 10, { name: "Maya", auto: true }), // 0
    c(axis(5), 10, { name: "Tom" }), // 1
    c(axis(10), 8), // 2: the guest
    c(axis(10, 11, 0.3), 2), // 3: sounds like the guest
    c(axis(20), 1), // 4: the ad
    c(axis(5, 6, 0.4), 3), // 5: Tom on the phone
  ];
  const talk = new Map([[0, 1200], [1, 1000], [2, 900], [3, 150], [4, 70], [5, 180]]);
  return { sp, talk };
}
const where = (cols: ReturnType<typeof place>, id: number) => {
  const col = cols.find((c) => c.cards.some((k) => k.id === id))!;
  return { key: col.key, guess: col.cards.find((k) => k.id === id)!.guess };
};

beforeEach(() => { store.clear(); reloadVoices(); });

test("known people come first, saved voices after, then speakers not known yet, alike ones together", () => {
  const { sp, talk } = podcast();
  const cols = place(sp, talk);
  assert.deepEqual(cols.map((c) => [c.key, c.known]), [["c1", true], ["v:Maya", true], ["c2", false], ["c4", false]]);
  assert.deepEqual(where(cols, 0), { key: "v:Maya", guess: true }); // recognised, not confirmed
  assert.deepEqual(where(cols, 1), { key: "c1", guess: false });
  assert.deepEqual(where(cols, 5), { key: "c1", guess: true }); // sounds like Tom
  assert.deepEqual(where(cols, 2), { key: "c2", guess: false });
  assert.deepEqual(where(cols, 3), { key: "c2", guess: true });
  assert.equal(cols.find((c) => c.key === "c2")!.why, "these sound alike");
  assert.deepEqual(where(cols, 4), { key: "c4", guess: false });
});

test("a guess says how close it is and whether it's well ahead of the next", () => {
  const { sp, talk } = podcast();
  const k = place(sp, talk).flatMap((c) => c.cards).find((x) => x.id === 5)!;
  assert.ok(k.sim! > 0.5 && k.clear);
  assert.deepEqual(k.to, { id: 1 });
});

test("confirming puts a speaker in the column for sure; rejecting moves it on and it isn't recognised as them again", () => {
  const { sp, talk } = podcast();
  sp.putUnder(5, 1, "same");
  assert.deepEqual(where(place(sp, talk), 5), { key: "c1", guess: false });
  sp.reject(0, { name: "Maya" });
  assert.equal(sp.clusters[0].name, null);
  sp.recognise(sp.clusters[0]);
  assert.equal(sp.clusters[0].name, null);
  assert.ok(!place(sp, talk).some((c) => c.key === "v:Maya")); // no one sounds like her now
});

test("rejecting a guess at another speaker here works both ways round", () => {
  const { sp, talk } = podcast();
  sp.reject(3, { id: 2 });
  const cols = place(sp, talk);
  assert.notEqual(where(cols, 3).key, "c2");
  assert.ok(!sp.suggest(2).some((s) => s.id === 3));
});

test("a speaker put on their own gets a column and isn't guessed as anyone", () => {
  const { sp, talk } = podcast();
  sp.alone(3);
  assert.deepEqual(where(place(sp, talk), 3), { key: "c3", guess: false });
  sp.rename(3, "Priya"); // naming them later counts
  assert.equal(sp.clusters[3].alone, false);
});

test("naming an unknown column moves it up, its guesses with it", () => {
  const { sp, talk } = podcast();
  sp.rename(2, "Priya");
  const cols = place(sp, talk);
  assert.deepEqual(cols.map((c) => c.key).slice(0, 2).sort(), ["c1", "c2"]);
  assert.deepEqual(where(cols, 3), { key: "c2", guess: true });
});

test("a host is remembered with the show, an ad reader on every show, a guest not at all", () => {
  Speakers.show = "Soil and Sky";
  try {
    let { sp, talk } = podcast();
    sp.setRole(1, "host"); // Tom, named
    sp.setRoleOfName("Maya", "host"); // a saved voice, not confirmed here
    sp.setRole(2, "guest");
    const cols = place(sp, talk);
    assert.deepEqual(cols.map((c) => [c.key, c.role]), [["c1", "host"], ["v:Maya", "host"], ["c2", "guest"], ["c4", null]]);
    // the ad reader has no name: they get one, so they're known on other shows
    const p = sp.setRole(4, "ad");
    assert.equal(sp.clusters[p].name, "Ad voice 1");
    assert.ok(Speakers.saved().some((v) => v.name === "Ad voice 1"));

    // the next episode: hosts are hosts again, the guest is nobody in particular
    reloadVoices();
    ({ sp, talk } = podcast());
    assert.equal(sp.roleOf(1), "host");
    assert.equal(sp.roleOfName("Maya"), "host");
    assert.equal(sp.roleOf(2), null);
    assert.equal(Speakers.savedRole("Ad voice 1"), "ad");

    // another show: Tom isn't a host there, the ad reader still reads ads, and Tom can read ads there too
    Speakers.show = "Night Kitchen";
    assert.equal(sp.roleOf(1), null);
    assert.equal(Speakers.savedRole("Ad voice 1"), "ad");
    sp.setRole(1, "ad");
    Speakers.show = "Soil and Sky";
    sp.clusters[1].role = undefined;
    assert.equal(sp.roleOf(1), "host"); // a host of this show, whatever he does elsewhere
    Speakers.show = "Night Kitchen";
    assert.equal(sp.roleOf(1), "ad");
  } finally { Speakers.show = null; }
});

test("no role forgets the remembered one; naming someone keeps the role set before; forgetting a voice forgets its roles", () => {
  Speakers.show = "Soil and Sky";
  try {
    const { sp } = podcast();
    sp.setRole(1, "host");
    sp.setRole(1, null);
    assert.equal(Speakers.savedRole("Tom"), null);
    assert.equal(sp.roleOf(1), null);
    sp.setRole(2, "host"); // unnamed: this recording only, until named
    assert.equal(sp.roleOf(2), "host");
    sp.rename(2, "Priya");
    assert.equal(Speakers.savedRole("Priya"), "host");
    sp.setRole(2, "guest"); // a guest now: no longer remembered as a host
    assert.equal(Speakers.savedRole("Priya"), null);
    sp.setRole(2, "ad");
    Speakers.forget("Priya");
    assert.equal(Speakers.savedRole("Priya"), null);
  } finally { Speakers.show = null; }
});

test("a guest who reads ads on other shows still reads ads there", () => {
  const { sp } = podcast();
  sp.setRole(1, "ad");
  Speakers.show = "Night Kitchen";
  try {
    sp.setRole(1, "guest");
    assert.equal(sp.roleOf(1), "guest");
    assert.equal(Speakers.savedRole("Tom"), "ad");
  } finally { Speakers.show = null; }
});
