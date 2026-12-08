// Live transcript with motion: every word is its own absolutely positioned span, placed by Pretext's line
// layout (no DOM measurement), so an update can be diffed against the previous one word by word:
//  - words that survive glide to their new place (a change earlier in the line pushes them along),
//  - new or revised words fade in from a slight blur and offset, with a brief accent tint,
//  - dropped words fade out where they were,
//  - tentative words are faint and firm up the longer they survive unrevised; committed words are full ink.
// Right-to-left text falls back to plain DOM (Pretext gives no visual order), as does anything unexpected.
import { prepareWithSegments, layoutWithLines, clearCache } from "https://cdn.jsdelivr.net/npm/@chenglou/pretext@1.0.0/+esm";

// widths measured before a web font arrives are the fallback font's
document.fonts?.addEventListener?.("loadingdone", () => clearCache());

const RTL = /[֐-ࣿיִ-﷿ﹰ-ﻼ]/;
const graphemes = new Intl.Segmenter(undefined, { granularity: "grapheme" });
const EXIT_MS = 450;
const MAX_AGE = 4;

/** Longest common subsequence of a and b by key: pairs [i, j]. Common prefix and suffix are matched first. */
function match(a, b) {
  const pairs = [];
  let lo = 0;
  while (lo < a.length && lo < b.length && a[lo].key === b[lo].key) pairs.push([lo, lo++]);
  let ea = a.length, eb = b.length;
  const tail = [];
  while (ea > lo && eb > lo && a[ea - 1].key === b[eb - 1].key) tail.push([--ea, --eb]);
  const n = ea - lo, m = eb - lo;
  if (n && m) {
    const L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--)
      for (let j = m - 1; j >= 0; j--)
        L[i][j] = a[lo + i].key === b[lo + j].key ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    for (let i = 0, j = 0; i < n && j < m;) {
      if (a[lo + i].key === b[lo + j].key) { pairs.push([lo + i, lo + j]); i++; j++; }
      else if (L[i + 1][j] >= L[i][j + 1]) i++;
      else j++;
    }
  }
  return pairs.concat(tail.reverse());
}

export class KineticTranscript {
  /** @param {HTMLElement} el the transcript container; it is taken over until reset() */
  constructor(el) {
    this.el = el;
    this.words = []; // { key, text, final, age, x, y, el }
    this.last = null;
    this.ctx = document.createElement("canvas").getContext("2d");
    this.resize = new ResizeObserver(() => this.last && this.el.clientWidth !== this.width && this.update(this.last, { quiet: true }));
  }

  reset() {
    this.resize.disconnect();
    this.words = [];
    this.last = null;
    this.el.classList.remove("kinetic");
    this.el.style.height = "";
    this.el.textContent = "";
  }

  /**
   * @param {Array<{text: string, final: boolean}>} pieces committed utterances, then the tentative text
   * @returns {boolean} false if this text can't be laid out here (the caller renders it plainly)
   */
  update(pieces, { quiet = false } = {}) {
    pieces = pieces.map((p) => ({ ...p, text: p.text.replace(/\s+/g, " ").trim() })).filter((p) => p.text);
    const text = pieces.map((p) => p.text).join(" ");
    if (!text || RTL.test(text)) { if (this.last) this.reset(); return false; }

    if (!this.last) {
      this.el.textContent = "";
      this.el.classList.add("kinetic");
      this.layer = document.createElement("div");
      this.layer.className = "klayer";
      this.layer.setAttribute("aria-hidden", "true");
      this.sr = document.createElement("span");
      this.sr.className = "sr-only";
      this.el.append(this.layer, this.sr);
      this.resize.observe(this.el);
    }
    this.last = pieces;
    this.sr.textContent = text;

    const cs = getComputedStyle(this.el);
    const font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
    const lh = parseFloat(cs.lineHeight);
    this.width = this.el.clientWidth;
    const prep = prepareWithSegments(text, font);
    if (prep.segments.join("") !== text) { this.reset(); return false; } // offsets below assume no rewriting
    const { lines, height } = layoutWithLines(prep, this.width, lh);

    // piece index of each character offset
    const ends = [];
    pieces.reduce((o, p) => (ends.push(o + p.text.length), o + p.text.length + 1), 0);
    const pieceAt = (off) => ends.findIndex((e) => off < e);
    const segStart = [];
    prep.segments.reduce((o, s) => (segStart.push(o), o + s.length), 0);

    // positioned words of the new text
    this.ctx.font = font;
    const next = [];
    lines.forEach((line, li) => {
      let x = 0;
      for (let si = line.start.segmentIndex; si <= line.end.segmentIndex && si < prep.segments.length; si++) {
        let seg = prep.segments[si], w = prep.widths[si], off = segStart[si];
        const from = si === line.start.segmentIndex ? line.start.graphemeIndex : 0;
        const to = si === line.end.segmentIndex ? line.end.graphemeIndex : Infinity;
        if (si === line.end.segmentIndex && to === 0) break;
        if (from > 0 || to !== Infinity) { // a word broken across lines
          const gs = [...graphemes.segment(seg)];
          const part = gs.slice(from, to);
          off += part.length ? part[0].index : 0;
          seg = part.map((g) => g.segment).join("");
          w = this.ctx.measureText(seg).width;
        }
        if (prep.kinds[si] === "text" && seg) {
          const final = pieces[pieceAt(off)]?.final ?? false;
          next.push({ key: seg, text: seg, final, x, y: li * lh });
        }
        x += w;
      }
    });

    const old = this.words;
    const kept = new Set();
    for (const [i, j] of match(old, next)) {
      const o = old[i], n = next[j];
      kept.add(i);
      n.el = o.el;
      n.age = n.final ? MAX_AGE : Math.min(MAX_AGE, o.age + 1);
      n.lineChange = o.y !== n.y;
    }
    // words that left: fade out in place
    old.forEach((o, i) => {
      if (kept.has(i)) return;
      o.el.classList.add("exit");
      setTimeout(() => o.el.remove(), EXIT_MS);
    });
    const entering = [];
    for (const n of next) {
      if (!n.el) {
        n.el = document.createElement("span");
        n.el.className = "kw" + (quiet ? "" : " enter fresh");
        n.el.textContent = n.text;
        n.age = n.final ? MAX_AGE : 0;
        this.layer.append(n.el);
        if (!quiet) entering.push(n.el);
      } else if (n.lineChange) {
        n.el.classList.add("wrap"); // jump to the other line instead of sliding across the paragraph
        entering.push(n.el);
      }
      n.el.style.transform = `translate(${n.x.toFixed(2)}px, ${n.y}px)`;
      n.el.classList.toggle("final", n.final);
      n.el.dataset.age = n.age;
    }
    this.el.style.height = `${Math.max(height, lh)}px`;
    if (entering.length) {
      void this.layer.offsetWidth; // start the transitions from the entry state
      for (const el of entering) el.classList.remove("enter", "wrap");
      setTimeout(() => entering.forEach((el) => el.classList.remove("fresh")), 60);
    }
    this.words = next;
    return true;
  }
}
