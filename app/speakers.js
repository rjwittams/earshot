// Who said what. Each sentence is cut into phrases at pauses and sentence ends; every phrase of 1 s or more
// gets a voice print (speaker.js) and joins the closest speaker heard so far, or starts a new one. Shorter
// phrases are too short to judge and take the speaker of the phrase before them (or after, at the start).
// Words are labelled in place with `speaker` (a number). Naming a speaker saves its average voice print in this
// browser (localStorage), so the same voice is recognised by name in later recordings.
//
// Thresholds are cosine similarities measured on VoxConverse (73 recordings, 305 speakers): different speakers
// in the same recording score above 0.42 about 0.6% of the time; for names across recordings, 0.5 (0.25%).

import { cosine } from "./speaker.js";

const JOIN = 0.42, NAMED = 0.5, MIN_PHRASE_S = 1.0, PAUSE_S = 0.4;
const STORE = "voices";

export class Speakers {
  constructor(model) {
    this.model = model;
    this.reset();
  }
  reset() { this.clusters = []; this.version = 0; }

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
      // short phrases: the speaker before them, else after, else the last one heard
      let last = this.lastSpeaker;
      for (const p of ps) { if (p.speaker == null) p.speaker = last; else last = p.speaker; }
      const firstKnown = ps.find((p) => p.speaker != null)?.speaker;
      for (const p of ps) if (p.speaker == null) p.speaker = firstKnown ?? 0;
      for (const p of ps) for (const w of p.words) w.speaker = p.speaker;
      if (ps.length) this.lastSpeaker = ps.at(-1).speaker;
      if (this.clusters.length === 0) this.clusters.push({ sum: new Float32Array(256), n: 0 }); // nothing long enough
      s.speakersDone = true;
      this.version++;
    }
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
    if (c.name && !c.auto) return;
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
