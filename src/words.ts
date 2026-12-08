// Words of a transcript segment, ready to lay out.
import type { LabelledWord, Word } from "./types.ts";

/** A segment's timed words, each labelled with its text as written in the sentence (so trailing punctuation
 * stays with the word before it), and `until`: the next word's start (or the segment's end). */
export function labelled(s: { text?: string; words?: Word[]; end?: number }): LabelledWord[] {
  const text = (s.text || "").normalize("NFKC").trim(), words = s.words || [];
  let at = 0;
  const found = words.map((w) => { const i = text.indexOf(w.text, at); if (i >= 0) at = i + w.text.length; return i; });
  const first = found.findIndex((i) => i >= 0), out: LabelledWord[] = [];
  for (let k = 0; k < words.length; k++) {
    if (found[k] < 0) continue;
    let next = k + 1;
    while (next < words.length && found[next] < 0) next++;
    const w = words[k];
    out.push({ ...w, label: text.slice(k === first ? 0 : found[k], next < words.length ? found[next] : text.length).trim(),
      until: next < words.length ? words[next].start : Math.max(w.end, s.end ?? w.end) });
  }
  return out;
}

/** Words for a sentence with no timings yet: they share its audio in proportion to their length. */
export function spread(s: { text?: string; start: number; end: number }): Word[] {
  const words = (s.text || "").normalize("NFKC").trim().split(/\s+/).filter(Boolean);
  const total = words.reduce((a, w) => a + w.length + 1, 0), span = Math.max(0.1, s.end - s.start);
  let t = s.start;
  return words.map((w) => {
    const d = ((w.length + 1) / total) * span;
    const out = { text: w, start: t, end: t + d * 0.85 };
    t += d;
    return out;
  });
}

/** Text written without spaces between words (Chinese, Japanese). */
export const unspaced = (text: string) => /[぀-ヿ㐀-鿿]/.test(text) && !/ /.test(text.trim());
export const rtl = (text: string) => /[֐-ࣿיִ-﷿ﹰ-ﻼ]/.test(text);
