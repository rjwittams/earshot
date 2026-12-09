// Translating the transcript as it comes: sentence by sentence, in a worker (mt.ts), keeping what's been translated
// so a sentence is only translated once. The view shows the translations under their paragraphs.

import { connect, type Remote } from "./rpc.ts";
import type { Translator } from "./mt.ts";
import type { Segment } from "./types.ts";
import { unspaced } from "./words.ts";

/** A sentence of the transcript, or its translation, with the time it starts and ends. */
export interface Line { start: number; end: number; text: string }

const END = /[.!?。！？…]["'”’)\]]*$/;

/** The transcript's sentences, from its words (a segment without words is one sentence). */
export function sentences(segs: Segment[]): Line[] {
  const out: Line[] = [];
  const join = (ws: string[]) => (unspaced(ws.join("")) ? ws.join("") : ws.join(" ")).trim();
  for (const s of segs) {
    if (!s.words?.length) { if (s.text.trim()) out.push({ start: s.start, end: s.end, text: s.text.trim() }); continue; }
    let from = 0;
    s.words.forEach((w, i) => {
      if (END.test(w.text.trim()) || i === s.words!.length - 1) {
        const ws = s.words!.slice(from, i + 1);
        const text = join(ws.map((x) => x.text.trim()));
        if (text) out.push({ start: ws[0].start, end: ws.at(-1)!.end, text });
        from = i + 1;
      }
    });
  }
  return out;
}

// Common short words, for telling the languages written in the Latin alphabet apart.
const COMMON: Record<string, string[]> = {
  en: ["the", "and", "is", "that", "you", "of", "to", "it", "in", "what", "this", "i"],
  de: ["der", "die", "das", "und", "ist", "nicht", "ich", "sie", "es", "zu", "ein", "mit"],
  es: ["el", "la", "que", "de", "y", "los", "es", "en", "un", "por", "no", "se"],
  fr: ["le", "la", "les", "et", "est", "que", "de", "un", "une", "je", "pas", "vous"],
  it: ["il", "la", "che", "di", "e", "è", "non", "un", "per", "sono", "una", "del"],
  nl: ["de", "het", "een", "en", "is", "niet", "ik", "dat", "van", "je", "op", "zijn"],
  pl: ["nie", "to", "jest", "i", "w", "się", "na", "że", "z", "co", "jak", "ale"],
  pt: ["o", "a", "que", "de", "não", "é", "um", "uma", "os", "para", "com", "eu"],
};

/** A guess at the language of transcribed text (for when the language is set to Detect). */
export function guessLanguage(text: string): string | null {
  const sample = text.slice(0, 4000);
  const count = (re: RegExp) => (sample.match(re) || []).length;
  const n = sample.replace(/\s/g, "").length || 1;
  if (count(/[぀-ヿ]/g) > n * 0.05) return "ja";
  if (count(/[가-힯]/g) > n * 0.2) return "ko";
  if (count(/[一-鿿]/g) > n * 0.2) return "zh";
  if (count(/[؀-ۿ]/g) > n * 0.2) return "ar";
  if (count(/[Ͱ-Ͽ]/g) > n * 0.2) return "el";
  if (count(/[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]/gi) > n * 0.03) return "vi";
  const words = sample.toLowerCase().match(/[\p{L}']+/gu) || [];
  let best: string | null = null, top = 0;
  for (const [l, common] of Object.entries(COMMON)) {
    const set = new Set(common), hits = words.filter((w) => set.has(w)).length;
    if (hits > top) { top = hits; best = l; }
  }
  return top >= 3 ? best : null;
}

export interface TranslationEvents {
  /** the translations changed (more arrived, or the target did) */
  onLines(lines: Line[], lang: string | null): void;
  /** shows a download's progress (the page's progress line) */
  track?(label: string): { progress(got: number, total: number): void; done(): void };
  /** asked before translating from→to: resolves false if what it needs isn't stored and shouldn't be downloaded */
  onNeed?(from: string, to: string): Promise<boolean>;
  /** what's happening, for a status line ("" when there's nothing to say) */
  onStatus(text: string): void;
}

export class Translations {
  to: string | null = null;
  from: string | null = null;
  segs: Segment[] = [];
  /** translations by sentence, for the current from→to */
  done = new Map<string, string>();
  mt: Remote<Translator> | null = null;
  worker: Worker | null = null;
  running = false;
  timer = 0;
  /** the last time spent translating, for the readout */
  ms = 0;
  ev: TranslationEvents;
  constructor(ev: TranslationEvents) { this.ev = ev; }

  engine() {
    if (!this.mt) {
      this.worker = new Worker(new URL("./mt_worker.js", import.meta.url), { type: "module" });
      this.mt = connect<Translator>(this.worker);
    }
    return this.mt;
  }

  /** What the translation from→to would download, in MB (all of it; parts may be kept here already). */
  async size(from: string, to: string): Promise<number | null> {
    const plan = await this.engine().plan(from, to);
    return plan && Math.round(plan.reduce((n, p) => n + p.bytes, 0) / 1e6);
  }

  setTarget(to: string | null) {
    if (to === this.to) return;
    this.to = to;
    this.done.clear();
    this.emit();
    this.schedule(0);
  }

  /** The transcript changed (from: its language, or null to guess). Translates what's new, a little later. */
  sync(segs: Segment[], from: string | null) {
    this.segs = segs;
    const lang = from ?? guessLanguage(segs.map((s) => s.text).join(" "));
    if (lang !== this.from) { this.from = lang; this.done.clear(); this.emit(); }
    this.schedule(300);
  }

  /** Runs in ms, or sooner if already due sooner (the page syncs on every word, so a later sync mustn't put it off). */
  schedule(ms: number) {
    const due = performance.now() + ms;
    if (this.timer && due >= this.due) return;
    clearTimeout(this.timer);
    this.due = due;
    this.timer = setTimeout(() => { this.timer = 0; this.run(); }, ms) as unknown as number;
  }
  due = 0;

  key = (s: Line) => `${s.start.toFixed(2)}|${s.text}`;

  lines(): Line[] {
    if (!this.to || !this.from || this.to === this.from) return [];
    return sentences(this.segs).flatMap((s) => { const t = this.done.get(this.key(s)); return t ? [{ ...s, text: t }] : []; });
  }
  emit() { this.ev.onLines(this.lines(), this.to); }

  /** asked to run while running: run again after */
  again = false;
  async run() {
    if (this.running) { this.again = true; return; }
    this.again = false;
    const { to, from } = this;
    if (!to) { this.ev.onStatus(""); return; }
    if (!this.segs.length) return;
    if (!from) { this.ev.onStatus("Translation waits to know the language: pick it under Language."); return; }
    if (from === to) { this.ev.onStatus(""); return; }
    this.running = true;
    const name = new Intl.DisplayNames(["en"], { type: "language" }).of(to);
    try {
      if (this.ev.onNeed && !(await this.ev.onNeed(from, to))) return; // asked first, and the answer was no
      if (this.to !== to || this.from !== from) return; // changed while asking: run() again below
      const mt = this.engine(), job = this.ev.track?.(`the ${name} translation`) ?? { progress() {}, done() {} };
      try { await mt.prepare(from, to, job.progress); } finally { job.done(); }
      for (;;) {
        if (this.to !== to || this.from !== from) break; // changed while we worked: run() again below
        const todo = sentences(this.segs).filter((s) => !this.done.has(this.key(s))).slice(0, 12);
        if (!todo.length) break;
        this.ev.onStatus(`Translating to ${name}…`);
        const r = await mt.translate(todo.map((s) => s.text), from, to);
        this.ms += r.ms;
        if (this.to !== to || this.from !== from) break;
        todo.forEach((s, i) => this.done.set(this.key(s), r.texts[i]));
        this.emit();
      }
      this.ev.onStatus("");
    } catch (e) {
      console.error(e);
      this.ev.onStatus(`Translation failed: ${e instanceof Error ? e.message : e}`);
    } finally {
      this.running = false;
    }
    if (this.again || this.to !== to || this.from !== from) this.schedule(0);
  }
}
