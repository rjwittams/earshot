// node --test tests/marks.test.ts — what is playing: stretches marked as ads, theme, clips, or talk.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { markRange, markAt } from "../src/marks.ts";
import { reloadVoices } from "../src/voicestore.ts";

const store = new Map<string, string>();
globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, String(v)); }, removeItem: (k: string) => { store.delete(k); } } as Storage;
const { Speakers } = await import("../src/speakers.ts");
beforeEach(() => { store.clear(); reloadVoices(); });

test("marking a stretch cuts back or splits what was marked there, and joins runs of the same kind", () => {
  let m = markRange([], 10, 20, "ad");
  m = markRange(m, 14, 15, "talk");
  assert.deepEqual(m, [{ start: 10, end: 14, kind: "ad" }, { start: 14, end: 15, kind: "talk" }, { start: 15, end: 20, kind: "ad" }]);
  assert.equal(markAt(m, 14)?.kind, "talk"); // a mark runs up to, not including, its end
  assert.equal(markAt(m, 15)?.kind, "ad");
  assert.equal(markAt(m, 20), null);
  m = markRange(m, 14, 15, "ad");
  assert.deepEqual(m, [{ start: 10, end: 20, kind: "ad" }]);
  m = markRange(m, 5, 12, "theme");
  assert.deepEqual(m, [{ start: 5, end: 12, kind: "theme" }, { start: 12, end: 20, kind: "ad" }]);
});

test("an ad reader's words are an ad unless marked as talk; hand marks are kept with the speakers", () => {
  const sp = new Speakers(null);
  const unit = (i: number) => Float32Array.from({ length: 256 }, (_, k) => (k === i ? 3 : 0));
  sp.clusters = [{ sum: unit(0), n: 3, name: "Maya" }, { sum: unit(9), n: 3 }];
  assert.equal(sp.markOf(1, 1), null);
  sp.setRole(1, "ad");
  assert.deepEqual(sp.markOf(1, 1), { kind: "ad", why: "Ad voice 1 reads ads" });
  sp.mark(0.5, 1.4, "talk");
  assert.equal(sp.markOf(1, 1), null);
  assert.equal(sp.markOf(2, 1)?.kind, "ad");
  sp.mark(30, 40, "ad"); // the host reads a sponsor's message
  assert.deepEqual(sp.markOf(31, 0), { kind: "ad", why: "marked by hand" });
  const again = new Speakers(null);
  again.restore(JSON.parse(JSON.stringify(sp.state())));
  assert.equal(again.markOf(31, 0)?.kind, "ad");
  assert.equal(again.markOf(1, 1), null);
  again.reset();
  assert.deepEqual(again.marks, []);
});
