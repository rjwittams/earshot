// The transcript view. Every way of showing the transcript is the same thing: words laid out in rows, with an
// optional strip of waveform above each row and the speakers marked. What differs is what sets a word's place
// along its row, the pace:
//
//  - text pace ("Script"): words flow like text, a paragraph per speaker turn (a screenplay), or per sentence
//    when speakers are off. With the waveform on, each word's audio (from its start to the next word's start)
//    is stretched under it, and a word is widened if its audio would otherwise be too squeezed to read;
//    pauses longer than REST_S are squeezed and marked //.
//  - time pace ("Timeline"): a fixed number of pixels per second; the audio wraps into rows of equal duration
//    and each word sits at its start time, on a second or third line where words would collide. Rows with no
//    words fold into one "no words" line. Speakers get a lane above the row.
//  - elastic time ("Timeline", one line): words at their real times where there's room; where they crowd, the
//    time axis stretches locally so no word is squeezed below MIN_SCALE of its width.
//
// Text pace and elastic time are the same flow layout (layoutFlow) with different settings: how many pixels a
// second of audio gets at least, how far a word may be squeezed, which pauses are folded, and whether a new
// speaker starts a paragraph or is marked on a lane.
//
// On a wide, fixed-height box the view is set in columns, newspaper style: the transcript is laid out at column
// width and then cut where a row, paragraph or gap starts, filling each column to the box's height; a screen of
// columns is a page, and scrolling moves down pages. Following the latest words shows the newest page.
//
// Every row keeps pieces mapping x to time, so the waveform, hover, the playhead and seeking work the same in
// both. Words are positioned elements that glide to their new place when a revision moves them, which is what
// live mode looks like: tentative words are faint and settle where they land once committed.

import { labelled, spread, unspaced, rtl } from "./words.ts";
import type { Loudness } from "./loudness.ts";
import type { CoverSpan } from "./overview.ts";
import type { Segment, Word } from "./types.ts";
import type { Line } from "./translation.ts";

/** What the page knows about speakers, for the marks. */
export interface SpeakerUI {
  /** speakers are being told apart */
  active(): boolean;
  name(id: number): string;
  /** a new chip (a button naming the speaker) */
  chip(id: number): HTMLElement;
  /** changes whenever a name or a label does */
  version?(): number;
  /** whose turn a speaker's words are (one person split in two is one turn); default: their own */
  who?(id: number): number;
  /** which of the speaker colours a speaker is shown in (a voice someone does: theirs); default: id */
  hue?(id: number): number;
  /** a voice someone does, not their own: "Tom as a commentator" */
  voice?(id: number): string | null;
  /** what a word (starting at t, by `speaker`) is part of: an ad, the theme, a clip (marks.ts) */
  mark?(t: number, speaker: number | null): { kind: string; why: string } | null;
}
export interface TranscriptViewOptions {
  loudness: Loudness;
  onSeek?: (t: number) => void;
}
/** pace: "text" | "time"; wave: draw the waveform; fit: time pace, one squeezed line of words per row;
 * columns: set in columns where the box is wide enough and has a fixed height; colEm: for each pace, the column
 * width chosen by dragging a divider, in ems of the transcript's type (null: the default, filling the width; 0: one
 * column). */
export interface ViewOptions {
  pace: "text" | "time";
  wave: boolean;
  fit: boolean;
  columns: boolean;
  colEm: ColumnWidths;
}
export type ColumnWidths = Record<"text" | "time", number | null>;

/** A word as laid out. */
interface PlacedWord {
  key: string;
  label: string;
  start: number;
  end: number;
  /** when the next word starts */
  until: number;
  /** segment index, or `p<i>` for a pending one */
  seg: number | string;
  /** the first word of its segment */
  first: boolean;
  tent: boolean;
  speaker?: number | null;
  guess?: boolean;
  /** the speaker as drawn */
  who: number | null;
  x: number;
  y: number;
  scale: number;
  lane: number;
  /** the width of its audio (px) */
  sound: number;
  /** time pace: the direction (degrees, 0 = right, clockwise) to the next word when that is on another line */
  to?: number;
}
/** A stretch of a row: x0..x1 shows t0..t1 (t1 < t0 right to left); rest: a squeezed pause. */
interface Piece { x0: number; x1: number; t0: number; t1: number; rest?: boolean }
interface Row {
  top: number;
  y: number;
  h: number;
  textY: number;
  pieces: Piece[];
  words: PlacedWord[];
  ruler: boolean;
  t0: number;
  t1: number;
  /** the column's offset */
  dx: number;
  /** time pace: the row's number */
  r?: number;
}
/** A paragraph's head: who and when. */
interface Head { x: number; y: number; start: number; speaker: number | null; guess: boolean; tent: boolean }
/** A paragraph's translation, set under it. */
interface Tr { x: number; y: number; w: number; h: number; start: number; text: string }
/** Time pace: rows with no words, folded into one line. */
interface Gap { x: number; y: number; from: number; to: number }
/** A turn on the speaker lane. */
interface Turn { speaker: number; start: number; end: number; guess?: boolean }
interface Cols { n: number; colW: number; H: number }
/** Column dividers: c is the divider's index (1 = after the first column); edge: the handle at the right of one column. */
type Deco = ({ kind: "head" } & Head) | ({ kind: "gap" } & Gap) | ({ kind: "tr" } & Tr)
  | { kind: "page"; x?: number; y: number; h: number } | { kind: "rule"; x: number; y: number; h: number; c: number }
  | { kind: "edge"; x: number; y: number; h: number }
  | { kind: "bar"; x: number; w: number; y: number; speaker: number; guess?: boolean }
  | { kind: "chip"; cont: boolean; x: number; y: number; speaker: number; guess?: boolean };
/** Every field a decoration may have, for its signature. */
interface DecoFields { kind: string; x?: number; y: number; w?: number; h?: number; speaker?: number | null; guess?: boolean; tent?: boolean; cont?: boolean; start?: number; from?: number }
interface Colors { tape: string; soft: string; muted: string; rule: string; ink: string; signal: string; spk: string[] }
/** A word's element, with the text it shows and the word it is. */
interface WordEl extends HTMLSpanElement { _label: string | null; _w: PlacedWord | null; _tf?: string; _look?: string }
/** A row's waveform strip, with the row and what it was last painted from. */
interface StripCanvas extends HTMLCanvasElement { _row?: Row; _sig?: string }

const REST_S = 0.6; // text pace: pauses longer than this are squeezed
const TEXT_PPS = 90; // text pace with the waveform: the fewest pixels a second of a word's audio gets
const ELASTIC_REST_S = 2; // elastic time: pauses longer than this are squeezed
const MIN_SCALE = 0.75; // elastic time: the narrowest a word is squeezed before time stretches instead
// a translation: its type size (of the transcript's), leading, gap above, and indent (its rule and padding, and a little slack)
const TR_SCALE = 0.84, TR_LINE = 1.45, TR_PAD = 6, TR_INDENT = 14;
const RULER_H = 11, LANE_GAP = 1, ROW_GAP = 12, GAP_H = 22, MAX_LANES = 3, SPK_H = 24, HEAD_H = 28, PARA_GAP = 14;
const COL_GAP = 48; // between columns
const COL_EM = { text: 28, time: 32 }; // the narrowest column by default, in ems of the transcript's type (~480 px in time)
const MIN_COL_EM = 12; // the narrowest a divider can make a column
const ROOMY = "(min-width: 861px) and (min-height: 600px)"; // the page's fit-to-window layout: the box has a fixed height

export class TranscriptView {
  el: HTMLElement;
  onSeek: TranscriptViewOptions["onSeek"];
  L: Loudness;
  /** set by the page */
  spk?: SpeakerUI;
  /** called after each layout */
  onLayout?: () => void;
  /** Words were selected (dragged across, or shift-clicked from the last one clicked) while speakers are on: the
   * first word's start, the last word's start, and where they are on screen. setPick(null) clears it. */
  onPick?: (from: number, to: number, at: DOMRect) => void;
  /** the selected words: the first's start and the last's (committed words only) */
  pick: [number, number] | null = null;
  /** the word clicked (or dragged) from */
  anchor: number | null = null;
  picking = false;
  /** a drag selected words: the click it ends with doesn't seek */
  picked = false;
  segments: Segment[] = [];
  pending: Segment[] = [];
  /** word elements by word key */
  words = new Map<string, WordEl>();
  rows: Row[] = [];
  /** waveform strips, by row: only for rows within a screen of the view (each canvas is a compositing layer of its
   * own, and 2000 of them took the compositor most of every frame) */
  canvases = new Map<number, StripCanvas>();
  playhead: number | null = null;
  timed: WordEl[] = [];
  /** the keys of every word laid out, with an element or not */
  keys = new Set<string>();
  nowEls: WordEl[] = [];
  /** the hovered word's [start, end] */
  hover: [number, number] | null = null;
  liveMode = false;
  /** live: the audio's duration when last painted */
  painted = 0;
  pageH = 0;
  opts: ViewOptions = { pace: "text", wave: false, fit: false, columns: true, colEm: { text: null, time: null } };
  /** A divider was dragged (or a column button pressed): the new widths, to remember. */
  onColumns?: (widths: ColumnWidths) => void;
  /** One column, but a divider could split it: the right-hand handle is shown. */
  canSplit = false;
  measure: CanvasRenderingContext2D;
  /** text widths at the current font */
  widths = new Map<string, number>();
  sr: HTMLDivElement;
  list?: PlacedWord[];
  heads: Head[] = [];
  gaps: Gap[] = [];
  /** translations of the transcript's sentences (set by the page), and where they're set */
  translations: Line[] = [];
  trLang: string | null = null;
  trs: Tr[] = [];
  lane: Turn[] = [];
  cols: Cols | null = null;
  pages = 0;
  /** Decoration elements near the view, by what they show and where. */
  decos = new Map<string, HTMLElement>();
  /** The band place() last used, so decorate() needn't measure the page again. */
  near: [number, number] | null = null;
  fontNow?: string;
  fullW?: number;
  laidBoxH?: number;
  laidOut?: number;
  W = 0;
  stripH = 0;
  /** the pauses Skip pauses would shorten ([from, to] s, in order), shaded in the waveform strips */
  pauses: [number, number][] = [];
  setPauses(p: [number, number][]) { this.pauses = p; this.paintAll(true); }
  lineH = 0;
  wave = false;
  noSpace = false;
  rtl = false;
  flow = false;
  /** time pace: pixels a second, and seconds a row */
  pps!: number;
  rowDur!: number; // undefined until a time-pace layout, as the live loop expects

  /** el: the container. loudness: a Loudness (loudness.js). spk (set later): what the page knows about speakers. */
  constructor(el: HTMLElement, { onSeek, loudness }: TranscriptViewOptions) {
    this.el = el; this.onSeek = onSeek; this.L = loudness;
    el.classList.add("tview");
    this.measure = document.createElement("canvas").getContext("2d")!; // a 2d context is always available for a fresh canvas
    this.sr = document.createElement("div");
    this.sr.className = "sr-only";
    el.append(this.sr);
    el.addEventListener("selectstart", (e) => { if (this.picking) e.preventDefault(); }); // dragging across words picks them
    const resized = new ResizeObserver(() => { // a new width or box height (or full screen's larger type): words jump, not glide
      if (this.el.clientWidth === this.fullW && this.boxH() === this.laidBoxH) return;
      el.classList.add("still");
      this.layout();
      requestAnimationFrame(() => requestAnimationFrame(() => el.classList.remove("still")));
    });
    resized.observe(el);
    if (el.parentElement) resized.observe(el.parentElement);
    document.fonts?.addEventListener("loadingdone", () => { this.widths.clear(); this.layout(); });
    let queued = false; // scrolling (the box, or the page): elements for the words coming into view
    addEventListener("scroll", () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; if (this.list?.length) { this.place(this.list); this.decorate(); this.markNow(); this.paintAll(); } });
    }, { capture: true, passive: true });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.paintAll(true));
  }

  /** pace: "text" | "time"; wave: draw the waveform; fit: time pace, one squeezed line of words per row;
   * columns: set in columns where the box is wide enough and has a fixed height. */
  set(opts: Partial<ViewOptions>) {
    Object.assign(this.opts, opts);
    this.el.dataset.pace = this.opts.pace;
    this.el.classList.toggle("fit", this.opts.pace === "time" && this.opts.fit);
    this.el.classList.toggle("wave", this.waveOn());
    this.widths.clear();
    this.dropDecos();
    this.layout();
  }
  waveOn() { return this.opts.pace === "time" || this.opts.wave; }

  clear() {
    for (const el of this.el.querySelectorAll(".tv-w, .tv-strip, .tv-deco")) el.remove();
    Object.assign(this, { segments: [], pending: [], rows: [], canvases: new Map(), hover: null, playhead: null, list: [], translations: [], trs: [] });
    this.decos.clear();
    this.words.clear();
    this.sr.textContent = "";
    this.el.style.height = "";
  }
  /** Something about speakers changed (a name, the labels): redraw the marks. */
  refresh() { this.dropDecos(); this.layout(); }
  dropDecos() { for (const e of this.decos.values()) e.remove(); this.decos.clear(); }

  live(on: boolean) {
    this.liveMode = on;
    if (!on) return;
    const loop = () => {
      if (!this.liveMode) return;
      const d = this.L.duration;
      if (d !== this.painted) { // the audio grew
        if (this.flow) { // the audio after the last word runs on along the last line
          if (this.wave && performance.now() - (this.laidOut || 0) > 250) this.layout();
        } else if (Math.floor(d / this.rowDur) !== Math.floor(this.painted / this.rowDur)) this.layout();
        else this.paintAt(d);
        this.painted = d;
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  /** segments: [{start, end, text, words}]; pending: the same, still being revised (faint; one without words
   * gets them spread over its span). */
  /** keep: a time whose words the caller will hold in place by scrolling; words that only move with it
   * don't glide. */
  update(segments: Segment[], pending: Segment[] = [], keep?: number) {
    this.segments = segments;
    this.pending = pending.filter((p) => p?.text?.trim());
    this.keep = keep ?? null;
    this.layout();
    this.keep = null;
  }
  keep: number | null = null;

  /** Translations to set under their paragraphs (Script only, for now); lang: theirs. */
  setTranslations(lines: Line[], lang: string | null) {
    this.translations = [...lines].sort((a, b) => mid(a) - mid(b));
    this.trLang = lang;
    this.layout();
  }

  /** Lays out the translations of the paragraph from..to as a block at y, W wide; returns the y below it. A sentence
   * goes with the paragraph its middle is in (a speaker's turn can start or end part way through a sentence). */
  trBlock(y: number, from: number, to: number, W: number, k: { i: number }): number {
    const t = this.translations, parts: string[] = [];
    for (; k.i < t.length && mid(t[k.i]) < to; k.i++) parts.push(t[k.i].text);
    if (!parts.length) return y;
    const noSpace = unspaced(parts.join(""));
    const text = parts.join(noSpace ? "" : " ");
    const size = parseFloat(this.fontNow!) * TR_SCALE, lineH = Math.round(size * TR_LINE);
    this.measure.font = `italic ${size}px ${this.fontNow!.replace(/^[\d.]+px\s*/, "")}`;
    const space = this.measure.measureText(" ").width;
    let lines = 1, x = 0;
    for (const word of noSpace ? [...text] : text.split(/\s+/)) { // wrap as the browser will, near enough
      const w = this.measure.measureText(word).width;
      if (x > 0 && x + w > W - TR_INDENT) { lines++; x = 0; }
      x += w + (noSpace ? 0 : space);
    }
    const h = lines * lineH + TR_PAD;
    this.trs.push({ x: 0, y: y + TR_PAD, w: W, h, start: from, text });
    return y + TR_PAD + h;
  }

  // ---- layout -----------------------------------------------------------------------------------------------
  font() {
    const cs = getComputedStyle(this.el);
    return `${cs.getPropertyValue("--tv-fs").trim() || "18px"} ${cs.fontFamily}`;
  }
  width(text: string) {
    let w = this.widths.get(text);
    if (w == null) {
      this.measure.font = this.fontNow!; // set by layout(), the only caller
      w = this.measure.measureText(text).width;
      this.widths.set(text, w);
    }
    return w;
  }

  /** All words in time order: committed ones from their alignment, pending ones faint. */
  wordList() {
    type Labelled = Word & { label: string };
    const list: PlacedWord[] = [], unplaced = { until: 0, who: null, x: 0, y: 0, scale: 1, lane: 0, sound: 0 }; // set by layout

    this.segments.forEach((s, i) => {
      const ws: Labelled[] = s.words?.length ? labelled(s) : spread(s).map((w) => ({ ...w, label: w.text, tent: true }));
      ws.forEach((w, k) => list.push({ ...unplaced, key: `${s.start.toFixed(2)}:${k}:${w.label}`, label: w.label, start: w.start, end: w.end, seg: i, first: k === 0,
        tent: !!w.tent, speaker: w.speaker }));
    });
    this.pending.forEach((p, i) => {
      const ws: Labelled[] = p.words?.length ? labelled(p) : spread(p).map((w) => ({ ...w, label: w.text }));
      ws.forEach((w, k) => list.push({ ...unplaced, key: `${p.start.toFixed(2)}:${k}:${w.label}`, label: w.label, start: w.start, end: w.end, seg: `p${i}`, first: k === 0,
        tent: true, speaker: w.speaker, guess: !!w.guess }));
    });
    // keyed by segment start, not index, so a segment inserted earlier (backfill) moves no other words, and a
    // pending segment's words keep their elements when it is committed
    const seen = new Set<string>();
    for (const w of list) { while (seen.has(w.key)) w.key += "'"; seen.add(w.key); }
    list.sort((a, b) => a.start - b.start);
    list.forEach((w, i) => (w.until = Math.max(w.end, list[i + 1]?.start ?? w.end + 0.3)));
    return list;
  }

  /** The height of the scrolling box the view sits in. */
  boxH() { return this.el.parentElement?.clientHeight || 0; }
  /** Columns for this width, or null: { n, colW, H } where H is a page's height. */
  columns(W: number, font: string): Cols | null {
    const H = this.boxH(), fs = parseFloat(font), pace = this.opts.pace, chosen = this.opts.colEm[pace];
    const fits = (em: number) => Math.floor((W + COL_GAP) / (em * fs + COL_GAP));
    this.canSplit = false;
    if (!this.opts.columns || H < 240 || !(matchMedia(ROOMY).matches || this.el.closest(".full"))) return null;
    const n = chosen === 0 ? 1 : fits(chosen ?? COL_EM[pace]);
    if (n < 2) { this.canSplit = fits(MIN_COL_EM) >= 2; return null; }
    // a dragged width is kept as it is (the room left over stays on the right); the default fills the width
    return { n, colW: chosen ? Math.round(chosen * fs) : Math.floor((W - (n - 1) * COL_GAP) / n), H };
  }

  /** Drag divider c (or the edge handle, c = 1) to set the column width; columns are added or dropped as they fit. */
  dragColumns(e: PointerEvent, c: number) {
    if (e.button !== 0) return;
    e.preventDefault();
    const pace = this.opts.pace, fs = parseFloat(this.fontNow || "18"), left = this.el.getBoundingClientRect().left;
    let frame = 0;
    document.documentElement.classList.add("col-resizing");
    const move = (ev: PointerEvent) => {
      const colW = (ev.clientX - left + COL_GAP / 2) / c - COL_GAP; // the divider sits half a gap after its column
      this.opts.colEm = { ...this.opts.colEm, [pace]: Math.max(MIN_COL_EM, Math.round((colW / fs) * 4) / 4) };
      if (!frame) frame = requestAnimationFrame(() => { frame = 0; this.relayoutStill(); });
    };
    const up = () => {
      removeEventListener("pointermove", move);
      document.documentElement.classList.remove("col-resizing");
      this.onColumns?.(this.opts.colEm);
    };
    addEventListener("pointermove", move);
    addEventListener("pointerup", up, { once: true });
  }
  /** One column (0) or the default columns (null) for this pace. */
  setColumns1(em: 0 | null) {
    this.opts.colEm = { ...this.opts.colEm, [this.opts.pace]: em };
    this.relayoutStill();
    this.onColumns?.(this.opts.colEm);
  }
  /** Lay out again with words jumping to their places, not gliding (resizes). */
  relayoutStill() {
    this.el.classList.add("still");
    this.layout();
    requestAnimationFrame(() => requestAnimationFrame(() => this.el.classList.remove("still")));
  }

  layout() {
    const fullW = (this.fullW = this.el.clientWidth);
    if (!fullW) return;
    const font = this.font();
    if (font !== this.fontNow) { this.fontNow = font; this.widths.clear(); } // e.g. full screen sets a larger size
    this.laidBoxH = this.boxH();
    const cols = this.columns(fullW, font);
    const W = (this.W = cols ? cols.colW : fullW); // rows are laid out at column width
    const before = this.keep != null ? this.heightAt(this.keep) : null;
    const list = (this.list = this.wordList());
    const spkOn = !!this.spk?.active();
    // speaker of each word as drawn: committed labels, and live guesses for words still being revised
    for (const w of list) w.who = spkOn && w.speaker != null && (!w.tent || w.guess) ? (this.spk!.who?.(w.speaker) ?? w.speaker) : null;
    this.wave = this.waveOn();
    this.stripH = this.opts.pace === "time" ? 36 : 22;
    this.lineH = Math.round(parseFloat(font) * (this.opts.pace === "time" ? 1.4 : 1.5));
    const text = [...this.segments, ...this.pending].map((s) => s.text).join(" ");
    this.noSpace = unspaced(text);
    this.rtl = rtl(text);
    const space = this.noSpace ? 0 : this.width(" ");
    this.flow = this.opts.pace === "text" || this.opts.fit;
    if (this.opts.pace === "text") this.layoutFlow(list, W, spkOn, { pps: this.wave ? TEXT_PPS : 0, minScale: 1, rest: REST_S, gap: space, paragraphs: true });
    else if (this.opts.fit) this.layoutFlow(list, W, spkOn, { pps: Math.min(170, Math.max(80, W / 5)), minScale: MIN_SCALE, rest: ELASTIC_REST_S, gap: Math.max(space, 5) });
    else this.layoutTime(list, W, spkOn);
    this.setColumns(cols);
    this.laidOut = performance.now();
    this.sr.textContent = this.segments.map((s) => s.text).join(" ");
    this.place(list, before != null ? this.heightAt(this.keep!) - before : 0);
    this.decorate();
    this.paintAll();
    this.onLayout?.();
  }

  /** Words flow into lines, each taking the wider of its text (squeezed at most to minScale) and its audio at
   * pps pixels a second; pauses longer than rest are folded and marked //. Text pace: a new paragraph at each
   * speaker turn (or each sentence, without speakers). Elastic time: one flow, speakers on a lane above lines. */
  layoutFlow(list: PlacedWord[], W: number, spkOn: boolean,
    { pps, minScale, rest, gap, paragraphs = false }: { pps: number; minScale: number; rest: number; gap: number; paragraphs?: boolean }) {
    type FlowRow = Row & { x: number };
    const rows: FlowRow[] = [], heads: Head[] = [], wave = this.wave, lane = !paragraphs && spkOn;
    const lineH = this.lineH, stripH = wave ? this.stripH + 2 : 0, ruler = !paragraphs;
    let y = 0, row: FlowRow | null = null, paraSpk: number | null | undefined, prevSeg: number | string | null = null;
    const trOn = paragraphs && this.translations.length > 0, tk = { i: 0 };
    let paraStart = 0;
    this.trs = [];
    const newRow = (): FlowRow => {
      if (row) y += row.h + (wave ? (ruler ? ROW_GAP : 8) : 0);
      const top = y, sy = y + (lane ? SPK_H : 0);
      const r = { top, y: sy, h: sy - top + stripH + lineH + (ruler ? 3 : 0), textY: sy + stripH + (ruler ? 3 : 0), pieces: [], words: [], x: 0, ruler,
        t0: 0, t1: 0, dx: 0 }; // times set below, dx by setColumns
      rows.push(r);
      return r;
    };
    for (const w of list) {
      if (paragraphs) {
        // a new paragraph where the speaker changes; a sentence nobody is known to have said yet (labelling still
        // running, or speakers off) starts its own, except one still being revised, which carries on the last
        const sentence = w.first && w.seg !== prevSeg;
        const turn = w.who != null ? w.who !== paraSpk : sentence && (!spkOn || !w.tent);
        if (!row || turn) {
          if (row) { const bottom = y + row.h; y = (trOn ? this.trBlock(bottom, paraStart, w.start, W, tk) : bottom) + PARA_GAP; }
          paraStart = w.start;
          row = null;
          heads.push({ x: 0, y, start: w.start, speaker: w.who, guess: !!w.guess, tent: w.tent && !w.guess });
          y += HEAD_H;
          row = newRow();
          paraSpk = w.who;
        }
        prevSeg = w.seg;
      } else if (!row) row = newRow();
      const tw = this.width(w.label), speech = Math.max(0.05, w.end - w.start), pause = Math.max(0, w.until - w.end);
      const shown = speech + Math.min(pause, rest);
      const slot = Math.max(tw * minScale + gap, shown * pps);
      const scale = Math.min(1, (slot - gap) / tw);
      if (row.x > 0 && row.x + tw * scale > W) row = newRow();
      const x = row.x, sp = (slot * speech) / shown;
      row.pieces.push({ x0: x, x1: x + sp, t0: w.start, t1: w.end });
      if (w.until > w.end) row.pieces.push({ x0: x + sp, x1: x + slot, t0: w.end, t1: w.until, rest: pause > rest });
      Object.assign(w, { x, y: row.textY, scale, lane: 0, sound: sp });
      row.words.push(w);
      row.x = x + slot;
    }
    // live: the audio after the last word runs on along the last line, at the same scale
    const lastEnd = list.at(-1)?.until ?? 0, d = this.L.duration;
    if (wave && this.liveMode && row && d > lastEnd && pps) {
      const x1 = Math.min(W, row.x + (d - lastEnd) * pps);
      if (x1 > row.x + 1) row.pieces.push({ x0: row.x, x1, t0: lastEnd, t1: lastEnd + (x1 - row.x) / pps });
    }
    if (this.rtl) { // right to left: mirror each line
      for (const r of rows) {
        for (const p of r.pieces) [p.x0, p.x1] = [W - p.x1, W - p.x0], [p.t0, p.t1] = [p.t1, p.t0];
        for (const w of r.words) w.x = W - w.x - this.width(w.label) * w.scale;
        r.pieces.reverse();
      }
    }
    for (const r of rows) [r.t0, r.t1] = span(r);
    this.rows = rows;
    this.heads = heads;
    this.gaps = [];
    this.lane = lane ? turns(list) : [];
    let end = row ? y + row.h : 0;
    if (row && trOn) end = this.trBlock(end, paraStart, Infinity, W, tk);
    this.el.style.height = `${end}px`;
  }

  /** Time pace: rows of equal duration; words at their start times, in lanes where they collide or squeezed. */
  layoutTime(list: PlacedWord[], W: number, spkOn: boolean) {
    this.trs = [];
    // ~7 s a row on a laptop, ~5 s on a phone
    this.pps = Math.min(120, Math.max(55, W / 7));
    const pps = this.pps, lineH = this.lineH;
    this.rowDur = W / pps;
    const extent = Math.max(this.L.duration, list.at(-1)?.end || 0, 0.1);
    const nRows = Math.ceil(extent / this.rowDur);
    const byRow = Array.from({ length: nRows }, (): PlacedWord[] => []);
    for (const w of list) byRow[Math.min(nRows - 1, Math.floor(w.start / this.rowDur))].push(w);
    const rows: Row[] = [], gaps: Gap[] = [];
    let y = 0, emptyFrom: number | null = null;
    const closeGap = (to: number) => {
      if (emptyFrom == null) return;
      gaps.push({ x: 0, from: emptyFrom * this.rowDur, to: to * this.rowDur, y });
      y += GAP_H; emptyFrom = null;
    };
    for (let r = 0; r < nRows; r++) {
      const ws = byRow[r], last = r === nRows - 1;
      if (!ws.length && !last) { if (emptyFrom == null) emptyFrom = r; continue; }
      closeGap(r);
      const t0 = r * this.rowDur, t1 = t0 + this.rowDur, ends: number[] = [], top = y;
      if (spkOn) y += SPK_H;
      const textY = y + this.stripH + 3;
      for (const w of ws) {
        const width = this.width(w.label);
        let x = Math.max(0, (w.start - t0) * pps);
        if (x + width > W) x = Math.max(0, W - width);
        let lane = ends.findIndex((e) => e + 6 <= x);
        if (lane < 0 && ends.length < MAX_LANES) lane = ends.length;
        if (lane < 0) { // all lanes busy: the one that frees up first, pushed right
          lane = ends.indexOf(Math.min(...ends));
          x = Math.min(ends[lane] + 6, Math.max(0, W - width));
        }
        ends[lane] = x + width;
        Object.assign(w, { x, y: textY + lane * (lineH + LANE_GAP), lane, scale: 1, sound: 0 });
      }
      // where the next word is on another line, the eye needs a pointer to it
      ws.forEach((w, i) => {
        const n = ws[i + 1];
        if (n && n.lane !== w.lane) w.to = (Math.atan2(n.y - w.y, n.x - (w.x + this.width(w.label))) * 180) / Math.PI;
      });
      rows.push({ r, t0, t1, dx: 0, top, y, textY, words: ws, ruler: true, pieces: [{ x0: 0, x1: W, t0, t1 }], h: y - top + this.stripH + 3 + Math.max(1, ends.length) * (lineH + LANE_GAP) });
      y += this.stripH + 3 + Math.max(1, ends.length) * (lineH + LANE_GAP) + ROW_GAP;
    }
    this.rows = rows;
    this.gaps = gaps;
    this.heads = [];
    this.lane = spkOn ? turns(list) : [];
    this.el.style.height = `${y}px`;
  }

  /** Cut the one-column layout into columns of the page's height where a row, paragraph or gap starts (a speaker's
   * head stays with its first line), and move everything to its column and page. */
  setColumns(cols: Cols | null) {
    this.cols = cols;
    this.pageH = cols ? cols.H : 0;
    for (const r of this.rows) r.dx = 0;
    for (const h of this.heads) h.x = 0;
    for (const g of this.gaps) g.x = 0;
    for (const t of this.trs) t.x = 0;
    if (!cols) return;
    const { n, colW, H } = cols, total = parseFloat(this.el.style.height) || 0;
    const kept = new Set(this.heads.map((h) => h.y + HEAD_H)); // first lines of paragraphs
    const starts = [...new Set([...this.heads.map((h) => h.y), ...this.gaps.map((g) => g.y),
      ...this.rows.filter((r) => !kept.has(r.top)).map((r) => r.top)])].sort((a, b) => a - b);
    const cuts: [number, number, number][] = []; // [from y, dx, dy]
    let col = 0, colTop = starts[0] ?? 0;
    starts.forEach((y0, i) => {
      const y1 = starts[i + 1] ?? total;
      if (y1 - colTop > H - 12 && y0 > colTop) { col++; colTop = y0; }
      const c = col % n;
      cuts.push([y0, (this.rtl ? n - 1 - c : c) * (colW + COL_GAP), Math.floor(col / n) * H - colTop]);
    });
    const at = (y: number) => {
      let lo = 0, hi = cuts.length - 1, f = 0;
      while (lo <= hi) { const m = (lo + hi) >> 1; if (cuts[m][0] <= y + 0.5) { f = m; lo = m + 1; } else hi = m - 1; }
      return cuts[f] || [0, 0, 0];
    };
    for (const r of this.rows) {
      const [, dx, dy] = at(r.top);
      r.dx = dx; r.top += dy; r.y += dy; r.textY += dy;
      for (const w of r.words) { w.x += dx; w.y += dy; }
    }
    for (const h of this.heads) { const [, dx, dy] = at(h.y); h.x = dx; h.y += dy; }
    for (const g of this.gaps) { const [, dx, dy] = at(g.y); g.x = dx; g.y += dy; }
    for (const t of this.trs) { const [, dx, dy] = at(t.y); t.x = dx; t.y += dy; }
    this.pages = Math.floor(col / n) + 1;
    this.el.style.height = `${this.pages * H}px`;
  }

  /** Where to scroll to show time t: the top of its page in columns, else with it a third of the way down. */
  scrollTarget(t: number, viewH: number) {
    const y = this.heightAt(t);
    return this.pageH ? Math.floor(y / this.pageH) * this.pageH : y - viewH / 3;
  }

  /** What's in view, give or take a screen, in the view's own coordinates: the box's visible part, and the
   * window's (when the page itself scrolls). */
  band(): [number, number] {
    const r = this.el.getBoundingClientRect(), box = (this.el.parentElement || this.el).getBoundingClientRect();
    const top = Math.max(box.top, 0), bottom = Math.min(box.bottom, innerHeight), m = Math.max(200, bottom - top);
    return [top - r.top - m, bottom - r.top + m];
  }
  /** Move word elements to their places, reusing an element of the same text where the key changed (a
   * tentative word that has just been committed glides instead of popping). Only words within a screen of the
   * view have elements (an hour is 10,000 words, and each one on the page cost style, paint and compositing even
   * out of sight); scrolling calls this again for the words coming into view. */
  place(list: PlacedWord[], shift = 0) {
    const old = this.words, next = new Map<string, WordEl>(), spare: WordEl[] = [];
    const [lo, hi] = (this.near = this.band());
    // near: a place in view or within a screen of it, before the caller scrolls by shift; nearNew: after
    const near = (y: number) => y > lo && y < hi, nearNew = (y: number) => near(y - shift);
    const tf = (w: PlacedWord, y = w.y) => `translate(${w.x}px, ${y}px)${w.scale !== 1 ? ` scaleX(${w.scale})` : ""}`;
    if (shift) { // the caller scrolls by shift: move every word with it at once, so only real moves glide
      const moved: WordEl[] = [];
      for (const el of old.values()) {
        const w = el._w!;
        if (near(w.y)) { el.style.transition = "none"; el.style.transform = el._tf = tf(w, w.y + shift); moved.push(el); }
        w.y += shift;
      }
      if (moved.length) {
        void this.el.offsetHeight; // commit those before the transitions come back
        for (const el of moved) el.style.transition = "";
      }
    }
    const jumped: WordEl[] = [], before = this.keys;
    const keys = (this.keys = new Set(list.map((w) => w.key)));
    for (const [k, el] of old) if (!keys.has(k)) spare.push(el);
    const headAt = new Set((this.heads || []).map((h) => h.start));
    const markOf = (w: PlacedWord | undefined) => (!w || w.tent || !this.spk?.active() ? null : this.spk.mark?.(w.start, w.speaker ?? null) ?? null);
    for (let wi = 0; wi < list.length; wi++) {
      const w = list[wi];
      if (!nearNew(w.y)) continue;
      let el = old.get(w.key);
      if (!el) {
        const i = spare.findIndex((e) => e._label === w.label && Math.abs(e._w!.start - w.start) < 3); // a nearby one only
        if (i >= 0) [el] = spare.splice(i, 1);
      }
      if (!el) {
        const e = (el = document.createElement("span") as WordEl); // its fields are set next
        e._label = null;
        // the handlers read the word it shows now (an element is reused for another word)
        e.onclick = () => { const x = e._w; if (this.picked) { this.picked = false; return; } if (x && !x.tent) this.onSeek?.(x.start); };
        e.onpointerdown = (ev) => this.pickDown(ev, e);
        e.onpointerenter = () => this.pickOver(e);
        e.onmouseenter = () => { const x = e._w; if (x) { this.hover = [x.start, x.end]; this.paintAt(x.start); } };
        e.onmouseleave = () => { const x = e._w; this.hover = null; if (x) this.paintAt(x.start); };
        if (!before.has(w.key)) { // a new word (not one scrolled into view)
          e.className = "tv-w enter";
          e.style.transform = `translate(${w.x}px, ${w.y + 6}px)`;
          requestAnimationFrame(() => e.classList.remove("enter"));
        } else e.className = "tv-w";
        this.el.append(e);
      }
      if (el._label !== w.label) { el.textContent = w.label; el._label = w.label; }
      const t = tf(w);
      if (el._tf !== t) {
        if (el._w && !near(el._w.y)) { el.classList.add("jump"); jumped.push(el); } // from out of sight: no glide
        el.style.transform = el._tf = t;
      }
      // (what a speaker's words look like by who they are: their colour, and whether it's a voice they do)
      const as = w.who != null ? this.spk!.voice?.(w.who) ?? null : null, hue = w.who != null ? this.hue(w.who) : null;
      // a stretch starting mid-paragraph is named over its first word (at a paragraph's start, by its head)
      const mk = markOf(w), mkStart = !!mk && markOf(list[wi - 1])?.kind !== mk.kind && !headAt.has(w.start);
      const look = `${w.tent}|${w.lane}|${hue}|${as}|${w.sound / w.scale}|${w.to?.toFixed(0)}|${w.start}|${w.end}|${mk?.kind}|${mk?.why}|${mkStart}`;
      if (el._look !== look) { // only what changed: a long transcript has tens of thousands of words to visit
        el._look = look;
        if (el.classList.contains("tent") && !w.tent) { // committed: its colour settles (the only colour that fades)
          const e = el;
          e.classList.add("settle");
          setTimeout(() => e.classList.remove("settle"), 450);
        }
        el.classList.toggle("tent", w.tent);
        el.style.setProperty("--lane", String(w.lane));
        el.style.setProperty("--c", hue != null ? `var(--spk${hue})` : "");
        el.classList.toggle("voice", !!as);
        el.style.setProperty("--sound", `${w.sound / w.scale}px`);
        el.classList.toggle("turn", w.to != null);
        if (w.to != null) el.style.setProperty("--to", `${w.to.toFixed(0)}deg`);
        if (mk) el.dataset.mk = mk.kind; else delete el.dataset.mk;
        el.classList.toggle("mk-start", mkStart);
        const mkSaid = mk ? `${{ ad: "Ad", theme: "Theme", clip: "Clip" }[mk.kind] ?? mk.kind} (${mk.why}). ` : "";
        el.title = w.tent ? "" : `${mkSaid}${as ? `${as}. ` : ""}${w.start.toFixed(2)}–${w.end.toFixed(2)} s`;
      }
      el._w = w;
      el.classList.toggle("sel", this.inPick(w));
      next.set(w.key, el);
    }
    if (jumped.length) requestAnimationFrame(() => { for (const el of jumped) el.classList.remove("jump"); });
    for (const [k, el] of old) if (keys.has(k) && !next.has(k)) el.remove(); // still there, but out of sight now
    for (const el of spare) { // fade out where they were
      el.classList.add("exit");
      el._w = null;
      setTimeout(() => el.remove(), 300);
    }
    this.words = next;
    // in time order, for finding the words being played without visiting every word each frame
    this.timed = [...next.values()].filter((e) => !e._w!.tent).sort((a, b) => a._w!.start - b._w!.start);
    const kept = new Set(next.values());
    this.nowEls = this.nowEls.filter((e) => kept.has(e));
  }

  /** Paragraph heads (text pace), the speaker lane and "no words" lines (time pace). Rebuilt only when they
   * change, so a speaker label being renamed survives live updates. */
  decorate() {
    const items: Deco[] = [], W = this.W;
    for (const h of this.heads) items.push({ kind: "head", ...h });
    for (const g of this.gaps || []) if (this.opts.pace === "time") items.push({ kind: "gap", ...g });
    for (const t of this.trs) items.push({ kind: "tr", ...t });
    if (this.cols) { // a rule between columns and a scroll stop at each page
      const { n, colW, H } = this.cols;
      for (let p = 0; p < this.pages; p++) {
        items.push({ kind: "page", y: p * H, h: H });
        for (let c = 1; c < n; c++) items.push({ kind: "rule", x: c * (colW + COL_GAP) - COL_GAP / 2, y: p * H, h: H - 12, c });
      }
    } else if (this.canSplit) items.push({ kind: "edge", x: (this.fullW ?? 0) + 1, y: 0, h: parseFloat(this.el.style.height) || 0 });
    if (this.opts.pace === "time") {
      let first = 0; // turns are in time order, and so are rows
      for (const row of this.rows) {
        const xOf = (t: number) => xIn(row, t);
        let chipEnd = -Infinity;
        while (first < this.lane.length && this.lane[first].end <= row.t0) first++;
        for (let j = first; j < this.lane.length && this.lane[j].start < row.t1; j++) {
          const tn = this.lane[j];
          if (tn.end <= row.t0) continue;
          const x0 = xOf(Math.max(tn.start, row.t0)), x1 = Math.min(W, xOf(Math.min(tn.end, row.t1)));
          items.push({ kind: "bar", x: row.dx + x0, w: Math.max(2, x1 - x0), y: row.top + 9, speaker: tn.speaker, guess: tn.guess });
          const cont = tn.start < row.t0;
          const cw = this.spk!.name(tn.speaker).length * 7 + 18;
          let x = Math.min(x0, W - cw);
          if (x < chipEnd + 4) { if (cont) continue; x = chipEnd + 4; } // a continuation label gives way
          chipEnd = x + cw;
          items.push({ kind: "chip", cont, x: row.dx + x, y: row.top, speaker: tn.speaker, guess: tn.guess });
        }
      }
    }
    // only decorations within a screen of the view get elements (a long transcript has thousands), kept by
    // what they show and where, so an update touches only the ones that changed
    const [lo, hi] = this.near ?? this.band(), ver = this.spk?.version?.() ?? 0, next = new Map<string, HTMLElement>();
    for (const i of items as (Deco & DecoFields)[]) {
      // every page's scroll stop, though: one appearing mid-scroll is a new snap point, and Safari snaps on to it
      // (which brings the next one into reach, and so on, a page a frame, until follow() pulls it back)
      if (i.kind !== "page" && (i.y + (i.h ?? 60) < lo || i.y > hi)) continue;
      let key = `${i.kind}${i.speaker ?? ""}${i.guess ? "?" : ""}${i.tent ? "~" : ""}${i.cont ? "c" : ""}@${(i.x ?? 0) | 0},${i.y | 0},${(i.w ?? 0) | 0},${(i.h ?? 0) | 0},${i.start ?? i.from ?? ""}|${W}|${this.opts.pace}`;
      if (i.kind === "head" || i.kind === "chip") key += `|${ver}`; // they show speakers' names
      if (i.kind === "tr") key += `|${(i as Tr).text}`;
      while (next.has(key)) key += "'";
      let e = this.decos.get(key);
      if (!e) { e = this.decoEl(i, W); this.el.append(e); }
      next.set(key, e);
    }
    for (const [k, e] of this.decos) if (!next.has(k)) e.remove();
    this.decos = next;
  }
  decoEl(i: Deco, W: number): HTMLElement {
    let e: HTMLElement;
    if (i.kind === "head") {
      e = document.createElement("div");
      e.className = "tv-deco tv-head" + (i.tent ? " tent" : "");
      if (i.speaker != null) e.append(this.chipFor(i.speaker, i.guess));
      const t = document.createElement("button");
      t.type = "button";
      t.className = "tv-time";
      t.textContent = clock(i.start);
      t.title = "Play from here";
      t.onclick = () => this.onSeek?.(i.start);
      e.append(t);
      const mk = i.tent || !this.spk?.active() ? null : this.spk.mark?.(i.start, i.speaker);
      if (mk) {
        const m = document.createElement("span");
        m.className = "tv-mk";
        m.dataset.mk = mk.kind;
        m.textContent = { ad: "Ad", theme: "Theme", clip: "Clip" }[mk.kind] ?? mk.kind;
        m.title = mk.why;
        e.append(m);
      }
      e.style.transform = `translate(${i.x || 0}px, ${i.y}px)`;
    } else if (i.kind === "tr") {
      e = document.createElement("div");
      e.className = "tv-deco tv-tr";
      if (this.trLang) e.lang = this.trLang;
      e.textContent = i.text;
      e.style.width = `${i.w}px`;
      e.style.transform = `translate(${i.x || 0}px, ${i.y}px)`;
    } else if (i.kind === "gap") {
      e = document.createElement("div");
      e.className = "tv-deco tv-gap";
      e.textContent = `${clock(i.from)}–${clock(i.to)}, no words`;
      e.style.width = `${W}px`;
      e.style.transform = `translate(${i.x || 0}px, ${i.y}px)`;
    } else if (i.kind === "page") {
      e = document.createElement("div");
      e.className = "tv-deco tv-page";
      e.setAttribute("aria-hidden", "true");
      e.style.height = `${i.h}px`;
      e.style.transform = `translateY(${i.y}px)`;
    } else if (i.kind === "rule" || i.kind === "edge") {
      // a divider to drag; the first on each page (and the edge of one column) also has a button
      const c = i.kind === "rule" ? i.c : 1;
      e = document.createElement("div");
      e.className = `tv-deco tv-rule${i.kind === "edge" ? " edge" : ""}`;
      e.title = "Drag to make the columns wider or narrower";
      e.style.height = `${i.h}px`;
      e.style.transform = `translate(${i.x}px, ${i.y}px)`;
      e.onpointerdown = (ev) => this.dragColumns(ev, c);
      if (c === 1) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "tv-cols";
        const one = i.kind === "rule";
        b.textContent = one ? "↔" : "⫼";
        b.title = b.ariaLabel = one ? "One column, the full width" : "Columns";
        b.onpointerdown = (ev) => ev.stopPropagation();
        b.onclick = () => this.setColumns1(one ? 0 : null);
        e.append(b);
      }
    } else if (i.kind === "bar") {
      e = document.createElement("div");
      e.className = "tv-deco tv-turn" + (i.guess ? " guess" : "");
      e.style.width = `${i.w}px`;
      e.style.setProperty("--c", `var(--spk${this.hue(i.speaker)})`);
      e.style.transform = `translate(${i.x}px, ${i.y}px)`;
    } else {
      e = this.chipFor(i.speaker, i.guess);
      e.classList.add("tv-deco", "tv-lane-chip");
      if (i.cont) { e.classList.add("cont"); e.title = `${this.spk!.name(i.speaker)}, continued. ${e.title}`; }
      e.style.transform = `translate(${i.x}px, ${i.y}px)`;
    }
    return e;
  }
  /** a speaker's colour: 0-5 */
  hue(id: number) { return (this.spk?.hue?.(id) ?? id) % 6; }
  chipFor(id: number, guess?: boolean) {
    const c = this.spk!.chip(id); // only called while speakers are active
    if (guess) { c.classList.add("guess"); c.title = `A first guess; checked when the sentence is done. ${c.title}`; }
    return c;
  }

  // ---- painting ---------------------------------------------------------------------------------------------
  colors(): Colors {
    const cs = getComputedStyle(this.el), v = (n: string) => cs.getPropertyValue(n).trim();
    return { tape: v("--tape"), soft: v("--tape-soft"), muted: v("--graphite"), rule: v("--rule"), ink: v("--ink"), signal: v("--signal"),
      spk: [0, 1, 2, 3, 4, 5].map((i) => v(`--spk${i}`)) };
  }
  paintAll(force = false) {
    if (!this.wave) { for (const c of this.canvases.values()) c.remove(); this.canvases.clear(); return; }
    const C = this.colors(), [lo, hi] = this.band(), H = this.stripH;
    const near = (i: number) => { const row = this.rows[i]; return !!row && row.y + H > lo && row.y < hi; };
    for (const [i, c] of this.canvases) if (!near(i)) { c.remove(); this.canvases.delete(i); }
    this.rows.forEach((row, i) => { if (near(i)) this.paint(row, i, C, force); });
  }
  paintAt(t: number) {
    if (!this.wave) return;
    for (const i of this.canvases.keys()) { // only rows with a strip: the others are out of sight
      const row = this.rows[i];
      if (!row) continue;
      const [a, b] = rowSpan(row);
      if (t >= a && t <= b) this.paint(row, i);
    }
    const last = this.rows.length - 1;
    if (this.liveMode && last >= 0 && t > span(this.rows[last])[1]) this.paint(this.rows[last], last);
  }

  paint(row: Row, i: number, C = this.colors(), force = false) {
    let c = this.canvases.get(i);
    if (!c) {
      const n = (c = document.createElement("canvas") as StripCanvas); // _row and _sig are set when painted
      n.className = "tv-strip";
      n.setAttribute("aria-hidden", "true");
      n.onpointerdown = (e) => { const t = n._row && tAt(n._row, e.offsetX); if (t != null) this.onSeek?.(Math.max(0, t)); };
      this.el.prepend(n);
      this.canvases.set(i, n);
    }
    c._row = row;
    const dpr = devicePixelRatio || 1, W = this.W, H = this.stripH, time = !!row.ruler;
    const [a, b] = span(row);
    const inRow = (t: number | null): t is number => t != null && t >= a && t <= b;
    const live = this.liveMode && this.L.duration >= a - 1 && this.L.duration <= b + 1 ? this.L.duration.toFixed(2) : "";
    const sig = [W, H, row.y, row.dx, row.pieces.map((p) => `${p.x0 | 0}:${p.x1 | 0}:${p.t0.toFixed(2)}:${p.t1.toFixed(2)}`).join(","),
      row.words.map((w) => `${w.key}${w.tent ? "~" : ""}${w.who ?? ""}`).join(","), inRow(this.playhead) ? this.playhead.toFixed(2) : this.playhead != null && this.playhead > b ? "after" : "",
      this.hover && this.hover[1] > a && this.hover[0] < b ? this.hover.join() : "", live].join("|");
    if (!force && c._sig === sig) return;
    c._sig = sig;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    c.style.width = `${W}px`;
    c.style.transform = `translate(${row.dx || 0}px, ${row.y}px)`;
    const g = c.getContext("2d")!; // always available for a canvas only ever used in 2d
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const top = time ? RULER_H : 0, half = (H - top - (time ? 6 : 3)) / 2, mid = top + 1 + half;
    const words = row.words, ph = this.playhead;
    const wordAt = (t: number) => { // the word whose audio t is in (words are in time order)
      let lo = 0, hi = words.length - 1, f = -1;
      while (lo <= hi) { const m = (lo + hi) >> 1; if (words[m].start <= t) { f = m; lo = m + 1; } else hi = m - 1; }
      return f >= 0 && t < words[f].until ? words[f] : null;
    };
    const xs = row.pieces;
    // the hovered word's audio, highlighted
    if (this.hover && this.hover[1] > a && this.hover[0] < b) {
      g.fillStyle = C.soft;
      for (const p of xs) {
        const lo = Math.max(this.hover[0], Math.min(p.t0, p.t1)), hi = Math.min(this.hover[1], Math.max(p.t0, p.t1));
        if (hi > lo) { const x0 = xAt(p, lo), x1 = xAt(p, hi); g.fillRect(Math.min(x0, x1), top, Math.abs(x1 - x0), H - top); }
      }
    }
    // the pauses that Skip pauses shortens: a shaded band, with a line along the foot
    for (const [pa, pb] of this.pauses) {
      if (pb < a || pa > b) continue;
      for (const p of xs) {
        const lo = Math.max(pa, Math.min(p.t0, p.t1)), hi = Math.min(pb, Math.max(p.t0, p.t1));
        if (hi <= lo) continue;
        const x0 = Math.min(xAt(p, lo), xAt(p, hi)), w = Math.max(1, Math.abs(xAt(p, hi) - xAt(p, lo)));
        g.fillStyle = C.rule; g.globalAlpha = 0.6; g.fillRect(x0, top, w, H - top);
        g.fillStyle = C.muted; g.globalAlpha = 0.8; g.fillRect(x0, H - 2, w, 2);
      }
    }
    g.globalAlpha = 1;
    g.fillStyle = C.rule;
    for (const p of xs) g.fillRect(p.x0, mid - 0.5, p.x1 - p.x0, 1);
    const core = (t: number) => !time || (t >= row.t0 && t < row.t1);
    for (const p of xs) {
      for (let x = Math.floor(p.x0); x < p.x1; x++) {
        const t = p.t0 + ((x + 0.5 - p.x0) / (p.x1 - p.x0)) * (p.t1 - p.t0);
        if (t < 0 || t > this.L.duration) continue;
        const w = wordAt(t);
        const amp = Math.max(0.5, this.L.amp(t) * half);
        g.fillStyle = !w ? C.muted : w.who != null ? C.spk[this.hue(w.who)] : w.tent ? C.muted : C.tape;
        g.globalAlpha = (!w ? 0.35 : w.tent ? (w.who != null ? 0.45 : 0.55) : 0.9) * (core(t) ? (ph != null && t > ph ? 0.4 : 1) : 0.3);
        g.fillRect(x, mid - amp, 1, amp * 2);
      }
    }
    g.globalAlpha = 1;
    // a tick where each word starts: the words hang from these
    for (const w of words) {
      const p = xs.find((q) => w.start >= Math.min(q.t0, q.t1) && w.start <= Math.max(q.t0, q.t1));
      if (!p) continue;
      g.fillStyle = w.tent ? C.muted : C.ink;
      g.fillRect(Math.round(xAt(p, w.start)), H - 4, 1, 4);
    }
    // a break mark where a pause was squeezed
    g.strokeStyle = C.muted; g.lineWidth = 1.2;
    for (const p of xs) if (p.rest) {
      const x = (p.x0 + p.x1) / 2;
      g.beginPath();
      for (const dx of [-2.5, 2.5]) { g.moveTo(x + dx - 2, mid + 6); g.lineTo(x + dx + 2, mid - 6); }
      g.stroke();
    }
    if (time) { // seconds along the top, the row's start time at its left
      g.fillStyle = C.muted;
      g.font = `10px ${getComputedStyle(this.el).fontFamily}`;
      const label = clock(row.t0), lw = g.measureText(label).width + 6;
      g.fillText(label, 0, 8);
      for (let s = Math.ceil(row.t0); s < row.t1; s++) {
        const p = xs.find((q) => s >= q.t0 && s <= q.t1 && !q.rest);
        if (!p) continue;
        const x = xAt(p, s);
        if (x > lw) g.fillRect(x, s % 5 ? 6 : 3, 1, s % 5 ? 3 : 6);
      }
    }
    if (inRow(ph)) {
      const p = xs.find((q) => ph >= Math.min(q.t0, q.t1) && ph <= Math.max(q.t0, q.t1));
      if (p && (!time || core(ph))) { g.fillStyle = C.ink; g.fillRect(Math.round(xAt(p, ph)) - 1, top, 2, H - top); }
    }
    if (live && time && core(this.L.duration)) {
      g.fillStyle = C.signal;
      g.beginPath(); g.arc(Math.min(W - 4, xIn(row, this.L.duration) + 4), mid, 3.5, 0, Math.PI * 2); g.fill();
    }
  }

  // ---- for the overview --------------------------------------------------------------------------------------
  /** What the words cover, in time order: [start, until, speaker colour or null, tentative]. */
  spans(): CoverSpan[] {
    const C = this.colors();
    return (this.list || []).map((w) => [w.start, w.until, w.who != null ? C.spk[this.hue(w.who)] : null, w.tent]);
  }
  /** The time range of the words between two heights of the view (e.g. the part scrolled into sight). */
  timeRange(top: number, bottom: number): [number, number] | null {
    let a = Infinity, b = -Infinity;
    for (const w of this.list || []) if (w.y + this.lineH > top && w.y < bottom) { a = Math.min(a, w.start); b = Math.max(b, w.until); }
    return a <= b ? [a, b] : null;
  }
  /** The earliest committed word whose line starts between two heights, or null. */
  firstWord(top: number, bottom: number): number | null {
    let t: number | null = null;
    for (const w of this.list || []) if (!w.tent && w.y >= top && w.y < bottom && (t == null || w.start < t)) t = w.start;
    return t;
  }
  /** The height in the view of the words at time t. */
  heightAt(t: number) {
    const list = this.list || [], i = lastAtOrBefore(list, t, (w) => w.start);
    return i >= 0 ? list[i].y : 0;
  }

  // ---- selecting words, to say who said them (who.ts) ----
  inPick(w: PlacedWord) { return !!this.pick && !w.tent && w.start >= this.pick[0] && w.start <= this.pick[1]; }
  setPick(p: [number, number] | null) {
    this.pick = p;
    for (const el of this.words.values()) if (el._w) el.classList.toggle("sel", this.inPick(el._w));
  }
  pickDown(ev: PointerEvent, e: WordEl) {
    const x = e._w;
    this.picked = false;
    if (!x || x.tent || ev.button !== 0 || !this.spk?.active() || !this.onPick) return;
    if (ev.shiftKey && this.anchor != null) { // from the word clicked last to this one
      ev.preventDefault();
      this.picked = true;
      this.setPick([Math.min(this.anchor, x.start), Math.max(this.anchor, x.start)]);
      this.pickDone();
      return;
    }
    this.anchor = x.start;
    this.picking = true;
    this.setPick(null);
    const up = () => { removeEventListener("pointerup", up); removeEventListener("pointercancel", up); this.picking = false; this.el.classList.remove("picking"); if (this.picked) this.pickDone(); };
    addEventListener("pointerup", up);
    addEventListener("pointercancel", up);
  }
  pickOver(e: WordEl) {
    const x = e._w;
    if (!this.picking || !x || x.tent || this.anchor == null) return;
    if (x.start === this.anchor && !this.picked) return; // still on the word it started on: a click
    this.picked = true;
    this.el.classList.add("picking"); // no text selection meanwhile
    getSelection()?.removeAllRanges();
    this.setPick([Math.min(this.anchor, x.start), Math.max(this.anchor, x.start)]);
  }
  pickDone() {
    const p = this.pick;
    if (!p) return;
    const els = [...this.words.values()].filter((el) => el._w && this.inPick(el._w)).sort((a, b) => a._w!.start - b._w!.start).map((el) => el.getBoundingClientRect());
    if (!els.length) return;
    const top = Math.min(...els.map((r) => r.top)), bottom = Math.max(...els.map((r) => r.bottom)), first = els[0];
    this.onPick?.(p[0], p[1], new DOMRect(first.left, top, first.width, bottom - top));
  }

  setPlayhead(t: number | null) {
    const prev = this.playhead;
    this.playhead = t;
    if (prev != null) this.paintAt(prev);
    if (t != null) this.paintAt(t);
    this.markNow();
  }
  /** Marks the word being played (and any it overlaps): near the last that starts by the playhead. */
  markNow() {
    const t = this.playhead, now: WordEl[] = [];
    if (t != null) {
      const i = lastAtOrBefore(this.timed, t, (e) => e._w!.start);
      for (let j = i; j >= 0 && j > i - 4; j--) { const w = this.timed[j]._w!; if (t < w.end) now.push(this.timed[j]); }
    }
    for (const el of this.nowEls) if (!now.includes(el)) el.classList.remove("now");
    for (const el of now) el.classList.add("now");
    this.nowEls = now;
  }
}

/** The index of the last item whose time is at or before t (-1 if none); items in time order. */
function lastAtOrBefore<T>(items: readonly T[], t: number, time: (x: T) => number) {
  let lo = 0, hi = items.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (time(items[m]) <= t) lo = m + 1; else hi = m; }
  return lo - 1;
}
/** span(row), worked out once per row (rows are rebuilt by each layout). */
const spans = new WeakMap<Row, [number, number]>();
const rowSpan = (row: Row) => { let s = spans.get(row); if (!s) spans.set(row, (s = span(row))); return s; };
const span = (row: Row): [number, number] => [Math.min(...row.pieces.map((p) => Math.min(p.t0, p.t1))), Math.max(...row.pieces.map((p) => Math.max(p.t0, p.t1)))];
/** x of time t in a row: inside its pieces, or clamped to the row's ends. */
function xIn(row: Row, t: number) {
  const ps = row.pieces;
  const p = ps.find((q) => t >= Math.min(q.t0, q.t1) && t <= Math.max(q.t0, q.t1));
  if (p) return xAt(p, t);
  return t < span(row)[0] ? Math.min(...ps.map((q) => q.x0)) : Math.max(...ps.map((q) => q.x1));
}
/** The speaker lane: turns of consecutive words by one speaker. */
function turns(list: PlacedWord[]) {
  const out: Turn[] = [];
  for (const w of list) {
    if (w.who == null) continue;
    const last = out.at(-1);
    if (last?.speaker === w.who) last.end = w.end;
    else out.push({ speaker: w.who, start: w.start, end: w.end, guess: w.guess });
  }
  return out;
}
const xAt = (p: Piece, t: number) => p.x0 + ((t - p.t0) / (p.t1 - p.t0 || 1)) * (p.x1 - p.x0);
function tAt(row: Row, x: number) {
  const p = row.pieces.find((q) => x >= q.x0 && x < q.x1);
  return p ? p.t0 + ((x - p.x0) / (p.x1 - p.x0)) * (p.t1 - p.t0) : null;
}
const mid = (l: Line) => (l.start + l.end) / 2;
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
