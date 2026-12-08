// node tests/align.test.ts — JS word alignment vs transformers' align_word_timestamps on the same logits.
import { readFileSync } from "node:fs";
import { CtcTokenizer, alignmentTargets, timeWords, ctcFrames } from "../src/align.ts";
import { Tokenizer } from "../src/tokenizer.ts";

/** One case of fixtures/align.json, as the Python side wrote it. */
interface Fixture {
  id: string;
  language: string;
  text: string;
  tokens: number[];
  words: [text: string, labels: number[]][];
  frames: number;
  ctc: number[];
  ctc_shape: number[];
  boundary: number[];
  expected: [text: string, start: number, end: number][];
}

const json = (p: string) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const ctcTok = new CtcTokenizer(json("../app/assets/ctc_tokenizer.json"));
const tok = new Tokenizer(json("../app/assets/tokenizer.json"));
const fixtures: Fixture[] = json("./fixtures/align.json");

let failures = 0, words = 0, maxDiff = 0;
for (const f of fixtures) {
  // groupBytes: false reproduces transformers exactly (byte-fallback characters stay untimed)
  const targets = alignmentTargets(f.text, f.tokens, f.language, tok, ctcTok, { groupBytes: false });
  const expWords = f.words.map(([w, l]) => `${w}:${l.join(",")}`).join(" ");
  const gotWords = targets.words.map((w) => `${w.text}:${w.labels.join(",")}`).join(" ");
  if (expWords !== gotWords) {
    failures++;
    const e = f.words.map(([w, l]) => `${w}:${l.join(",")}`), g = targets.words.map((w) => `${w.text}:${w.labels.join(",")}`);
    const i = e.findIndex((x, k) => x !== g[k]);
    console.log(`LABELS ${f.id}: first difference at word ${i}: expected ${e[i]} got ${g[i]}`);
    continue;
  }
  const S = f.ctc_shape[0];
  if (S !== ctcFrames(f.frames)) throw new Error(`frames ${S} vs ${ctcFrames(f.frames)}`);
  const r = timeWords(targets, Float32Array.from(f.ctc), S, Float32Array.from(f.boundary), f.frames);
  let diff = 0;
  r.words.forEach((w, i) => {
    const [t, s, e] = f.expected[i] || [];
    if (t !== w.text) diff = Infinity;
    else diff = Math.max(diff, Math.abs(s - w.start), Math.abs(e - w.end));
  });
  if (r.words.length !== f.expected.length) diff = Infinity;
  words += r.words.length;
  maxDiff = Math.max(maxDiff, diff);
  const ok = diff < 0.011;
  if (!ok) failures++;
  console.log(`${ok ? "ok  " : "FAIL"} ${f.id} ${r.words.length} words, max diff ${diff.toFixed(3)} s${r.error ? " " + r.error : ""}`);
  if (!ok) console.log("  got", r.words.slice(0, 5), "\n  exp", f.expected.slice(0, 5));
}
console.log(`${fixtures.length - failures}/${fixtures.length} ok, ${words} words, max diff ${maxDiff.toFixed(3)} s`);
if (failures) process.exit(1);

