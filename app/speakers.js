// Who said what. Each sentence is cut into phrases at pauses and sentence ends; every phrase of 1 s or more
// gets a voice print (speaker.js) and joins the closest speaker heard so far, or starts a new one. Shorter
// phrases (0.6-1 s, often a short answer like "Yes, sir") go to the closest speaker already heard without
// changing anyone's voice print; anything shorter takes the speaker of the phrase before it.
// Words are labelled in place with `speaker` (a number).
// In live mode, phrases of the sentence still being spoken can be guessed early (guess()): each finished phrase is
// matched to the closest voice heard so far, without changing anyone's voice print; the committed sentence's
// labelling replaces the guesses. Naming a speaker saves its average voice print in this
// browser (localStorage), so the same voice is recognised by name in later recordings.
//
// Thresholds are cosine similarities measured on VoxConverse (73 recordings, 305 speakers): different speakers
// in the same recording score above 0.42 about 0.6% of the time; for names across recordings, 0.5 (0.25%).

import { cosine } from "./speaker.js";

const JOIN = 0.42, NAMED = 0.5, MIN_PHRASE_S = 1.0, SHORT_PHRASE_S = 0.6, PAUSE_S = 0.4;
const STORE = "voices";

export class Speakers {
  constructor(model) {
    this.model = model;
    this.reset();
  }
  reset() { this.clusters = []; this.version = 0; this.lastSpeaker = null; this.guesses = []; this.guessStats = { agree: 0, total: 0 }; }

  /** Saved voices: [{ name, print: number[], n }]. */
  static saved() { try { return JSON.parse(localStorage.getItem(STORE)) || []; } catch { return []; } }
  static forget(name) { localStorage.setItem(STORE, JSON.stringify(Speakers.saved().filter((v) => v.name !== name))); }

  nameOf(id) { const c = this.clusters[id]; return c?.name || `Speaker ${id + 1}`; }
  named(id) { return !!this.clusters[id]?.name; }

  /** Give a speaker a name and remember their voice (merged with any saved voice of that name). */
  rename(id, name) {
    const c = this.clusters[id];
    name = name.trim();
    if (!c || !name) return;
    c.name = name;
    const voices = Speakers.saved(), old = voices.find((v) => v.name === name);
    const print = Array.from(unit(c.sum));
    if (old) {
      const n = old.n + c.n, merged = old.print.map((v, i) => (v * old.n + print[i] * c.n) / n);
      Object.assign(old, { print: Array.from(unit(merged)), n });
    } else voices.push({ name, print, n: c.n });
    localStorage.setItem(STORE, JSON.stringify(voices));
    this.version++;
  }

  /** Label the words of `segments` with speakers. audioOf(t0, t1) returns 16 kHz audio for a time range. */
  async label(segments, audioOf) {
    for (const s of segments) {
      if (!s.words?.length || s.speakersDone) continue;
      const ps = phrases(s.words);
      for (const p of ps) {
        if (p.end - p.start < MIN_PHRASE_S) continue;
        const print = await this.model.embed(audioOf(Math.max(0, p.start - 0.05), p.end + 0.05));
        p.speaker = this.assign(print);
      }
      for (const p of ps) { // short phrases: the closest speaker heard so far, if there is one
        if (p.speaker != null || p.end - p.start < SHORT_PHRASE_S || !this.clusters.some((c) => c.n > 0)) continue;
        const print = await this.model.embed(audioOf(Math.max(0, p.start - 0.05), p.end + 0.05));
        p.speaker = this.closest(print);
      }
      // short phrases: the speaker before them, else after, else the last one heard
      let last = this.lastSpeaker;
      for (const p of ps) { if (p.speaker == null) p.speaker = last; else last = p.speaker; }
      const firstKnown = ps.find((p) => p.speaker != null)?.speaker;
      for (const p of ps) if (p.speaker == null) p.speaker = firstKnown ?? 0;
      for (const p of ps) for (const w of p.words) {
        w.speaker = p.speaker;
        const g = this.guessAt((w.start + w.end) / 2);
        if (g) { this.guessStats.total++; if (g.speaker === w.speaker) this.guessStats.agree++; }
      }
      this.guesses = this.guesses.filter((g) => g.end > s.end);
      if (ps.length) this.lastSpeaker = ps.at(-1).speaker;
      if (this.clusters.length === 0) this.clusters.push({ sum: new Float32Array(256), n: 0 }); // nothing long enough
      s.speakersDone = true;
      this.version++;
    }
  }

  closest(print) { return this.nearest(print)[0]; }
  nearest(print) {
    let best = 0, bestSim = -2;
    this.clusters.forEach((c, i) => { if (c.n > 0) { const sim = cosine(print, unit(c.sum)); if (sim > bestSim) { bestSim = sim; best = i; } } });
    return [best, bestSim];
  }

  /** Guess the speaker of one finished phrase of the not-yet-committed `pending` segments (the earliest one not
   * guessed yet), given that audio up to `now` (s) has been heard. Returns whether it guessed anything, so a
   * caller can run it once per update and stay within a budget. A voice not close to anyone heard is left
   * unlabelled until its sentence is committed. */
  async guess(pending, audioOf, now) {
    if (!this.clusters.some((c) => c.n > 0)) return false;
    for (const [k, s] of pending.entries()) {
      if (!s?.words?.length) continue;
      const ps = phrases(s.words);
      for (const [i, p] of ps.entries()) {
        const len = p.end - p.start;
        const finished = i < ps.length - 1 || k < pending.length - 1 || now - p.end >= PAUSE_S;
        if (!finished || len < SHORT_PHRASE_S) continue;
        if (this.guesses.some((g) => Math.min(g.end, p.end) - Math.max(g.start, p.start) > len / 2)) continue;
        const print = await this.model.embed(audioOf(Math.max(0, p.start - 0.05), p.end + 0.05));
        const [id, sim] = this.nearest(print);
        this.guesses.push({ start: p.start, end: p.end, speaker: sim >= JOIN ? id : null });
        return true;
      }
    }
    return false;
  }
  guessAt(t) { return this.guesses.find((g) => t >= g.start && t <= g.end && g.speaker != null); }
  /** Mark pending words with guessed speakers (`speaker`, `guess: true`). */
  annotate(pending) {
    for (const s of pending) for (const w of s?.words || []) {
      const g = this.guessAt((w.start + w.end) / 2);
      if (g) Object.assign(w, { speaker: g.speaker, guess: true });
    }
  }

  /** Start from known voices (e.g. bundled with a demo clip): [{ name, print }]. They're named from the start and
   * anchor the clustering; anyone else who speaks still becomes "Speaker N". Nothing is saved. */
  seed(voices) {
    for (const v of voices) this.clusters.push({ sum: Float32Array.from(v.print, (x) => x * 3), n: 3, name: v.name, seeded: true });
    this.version++;
  }

  assign(print) {
    let best = -1, bestSim = -1;
    this.clusters.forEach((c, i) => { const sim = cosine(print, unit(c.sum)); if (sim > bestSim) { bestSim = sim; best = i; } });
    const empty = this.clusters.findIndex((c) => c.n === 0); // a placeholder from a sentence too short to judge
    if (empty >= 0) {
      Object.assign(this.clusters[empty], { sum: Float32Array.from(print), n: 1 });
      best = empty;
    } else if (best < 0 || bestSim < JOIN) {
      this.clusters.push({ sum: Float32Array.from(print), n: 1 });
      best = this.clusters.length - 1;
    } else {
      const c = this.clusters[best];
      for (let i = 0; i < print.length; i++) c.sum[i] += print[i];
      c.n++;
    }
    this.recognise(this.clusters[best]);
    return best;
  }

  /** Name a speaker after the closest saved voice, if close enough and not already taken in this recording. */
  recognise(c) {
    if (c.seeded || (c.name && !c.auto)) return;
    const p = unit(c.sum);
    let best = null, bestSim = NAMED;
    for (const v of Speakers.saved()) {
      const sim = cosine(p, v.print);
      if (sim >= bestSim && !this.clusters.some((o) => o !== c && o.name === v.name)) { best = v.name; bestSim = sim; }
    }
    if (best !== (c.auto ? c.name : null)) { c.name = best; c.auto = !!best; this.version++; }
  }
}

/** Words split at pauses of PAUSE_S or more and after sentence ends. */
export function phrases(words) {
  const out = [];
  let cur = null;
  words.forEach((w, i) => {
    const prev = words[i - 1];
    if (!cur || w.start - prev.end >= PAUSE_S || /[.?!。？！]$/.test(prev.text)) {
      cur = { words: [], start: w.start, end: w.end };
      out.push(cur);
    }
    cur.words.push(w);
    cur.end = w.end;
  });
  return out;
}

function unit(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return Float32Array.from(v, (x) => x / n);
}
