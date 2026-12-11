// Who said what. Each sentence is cut into phrases at pauses and sentence ends; every phrase of 1 s or more
// gets a voice print (speaker.js) and joins the closest speaker heard so far, or starts a new one. Shorter
// phrases (0.6-1 s, often a short answer like "Yes, sir") go to the closest speaker already heard without
// changing anyone's voice print; anything shorter takes the speaker of the phrase before it.
// Words are labelled in place with `speaker` (a number).
// In live mode, phrases of the sentence still being spoken can be guessed early (guess()): each finished phrase is
// matched to the closest voice heard so far, without changing anyone's voice print; the committed sentence's
// labelling replaces the guesses.
// Naming a speaker saves their voice print in this browser (localStorage), so the same voice is recognised by
// name in later recordings. A name keeps up to MAX_PRINTS prints: naming someone again merges into their closest
// print if it sounds the same (cosine >= SAME) and otherwise adds one, so a voice heard through different
// microphones, rooms or moods is matched by whichever print is closest, rather than by an average that matches
// none of them well. Naming a speaker with the name of another speaker in the same recording merges the two.
// A speaker can also be put under another (under(), from the walkthrough): the same person, whose voice split in two
// (their words shown as that person's, the print saved as one more of theirs), or that person doing a voice (an
// impression, a character): their words shown as that person's, marked as a voice, and the print saved apart, as
// that person doing that voice (localStorage "voice-acts"), never mixed into their own. A voice heard again is
// recognised as that person doing it.
//
// Thresholds are cosine similarities measured on VoxConverse (73 recordings, 305 speakers): different speakers
// in the same recording score above 0.42 about 0.6% of the time; for names across recordings, 0.5 (0.25%).

import type { Segment, VoiceEmbedder, Word } from "./types.ts";

/** A saved voice print and how many phrases are behind it; key: the recording-and-speaker it was first saved from. */
export interface SavedPrint { print: number[]; n: number; key?: string }
/** A voice saved under a name (localStorage). */
export interface SavedVoice { name: string; prints: SavedPrint[] }
/** A voice saved before names could have several prints. */
interface OldSavedVoice { name: string; print: number[]; n?: number; prints?: undefined }
/** A voice someone does, saved apart from their own: `of` doing it, as `character` ("" if not said). */
export interface SavedAct { of: string; character: string; prints: SavedPrint[] }
/** A known voice to start from (e.g. bundled with a demo clip). */
export interface SeedVoice { name: string; print: ArrayLike<number> }

/** One speaker of this recording. */
export interface Cluster {
  /** sum of the prints of the phrases joined (unit(sum) is the speaker's print) */
  sum: Float32Array;
  /** phrases joined (0: a placeholder) */
  n: number;
  name?: string | null;
  /** named by recognising a saved voice, not by the user */
  auto?: boolean;
  /** from seed(): named from the start, never saved */
  seeded?: boolean;
  /** merged into this speaker */
  merged?: number | null;
  /** the saved print this speaker added (see SavedPrint.key) */
  key?: string;
  /** under another speaker of this recording: as "same", the same person (their voice split in two); as "voice",
   * that person doing a voice, as `character` ("" if not said) */
  under?: number | null;
  as?: "same" | "voice" | null;
  character?: string | null;
  /** for a part (under someone as "same"): how it differs, as the user put it ("on the phone") */
  note?: string | null;
  /** saved voices the user said this speaker isn't (never recognised or guessed as them again) */
  not?: string[];
  /** speakers of this recording the user said this one isn't */
  apart?: number[];
  /** the user put them on their own: not guessed as anyone, until named or put under someone */
  alone?: boolean;
  /** someone new, made by hand for words given to them (not a placeholder for the next voice heard) */
  made?: boolean;
}

/** Who was who in one recording, kept with its transcript (store.ts) so it reopens as it was left. */
export interface SpeakerState {
  clusters: (Omit<Cluster, "sum"> & { sum: number[] })[];
  lastSpeaker: number | null;
  /** each phrase's voice print (kept since Dec 2026) */
  phrases?: PhrasePrints;
}
/** The voice print of every phrase that got one, packed: spans [t0, t1, t0, t1, ...] (s), prints DIM floats each,
 * in the same order. Who said a phrase is read from its words, which can be corrected after. */
export interface PhrasePrints { spans: number[]; prints: Float32Array }
const DIM = 256;

/** Someone a speaker sounds like: a saved voice (name) or another speaker of this recording (id). */
export type Suggestion = { name: string; id?: undefined; sim: number } | { id: number; name?: undefined; sim: number };

/** A guessed speaker for a span of the sentence still being spoken (null: not close to anyone heard). */
export interface Guess { start: number; end: number; speaker: number | null }

/** Words between pauses, and who said them once known. */
export interface Phrase { words: Word[]; start: number; end: number; speaker?: number | null }

/** What Speakers needs of a segment (a Segment fits); speakersDone: set once its words have speakers. */
export interface SpeakerSegment extends Pick<Segment, "end" | "words"> { speakersDone?: boolean }

/** 16 kHz audio for a time range (s). */
export type AudioOf = (t0: number, t1: number) => Float32Array;

/** Cosine similarity of two unit-length prints. */
export const cosine = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/** A best guess is clear when it's this far ahead of the next one, and at least SUGGEST similar. */
export const CLEAR = 0.15, SUGGEST = 0.3;
const JOIN = 0.42, NAMED = 0.5, SAME = 0.7, MAX_PRINTS = 5, MIN_PHRASE_S = 1.0, SHORT_PHRASE_S = 0.6, PAUSE_S = 0.4;
const STORE = "voices", ACTS = "voice-acts";
const newKey = () => `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;

export class Speakers {
  /** null until the voice model is loaded: labels restored with a transcript show meanwhile, nothing new is labelled */
  model: VoiceEmbedder | null;
  clusters!: Cluster[];
  /** bumped on every change to who is who, so views know to redraw */
  version!: number;
  lastSpeaker!: number | null;
  guesses!: Guess[];
  /** how often a guess agreed with the committed labelling */
  guessStats!: { agree: number; total: number };
  constructor(model: VoiceEmbedder | null) {
    this.model = model;
    this.reset();
  }
  /** every phrase's print, for regrouping, splitting and the map; prints grow by doubling */
  phraseSpans!: number[];
  phraseData!: Float32Array;
  reset() { this.phraseSpans = []; this.phraseData = new Float32Array(0); this.clusters = []; this.version = 0; this.lastSpeaker = null; this.guesses = []; this.guessStats = { agree: 0, total: 0 }; }
  /** Who is who now, to keep with the transcript. */
  state(): SpeakerState {
    return { clusters: this.clusters.map((c) => ({ ...c, sum: Array.from(c.sum) })), lastSpeaker: this.lastSpeaker, phrases: this.phrasePrints() };
  }
  /** The prints of the phrases labelled so far (a copy). */
  phrasePrints(): PhrasePrints { return { spans: [...this.phraseSpans], prints: this.phraseData.slice(0, (this.phraseSpans.length / 2) * DIM) }; }
  /** Keep a phrase's print. */
  keepPrint(t0: number, t1: number, print: Float32Array) {
    const n = this.phraseSpans.length / 2;
    if ((n + 1) * DIM > this.phraseData.length) { const d = new Float32Array(Math.max(64, n * 2) * DIM); d.set(this.phraseData); this.phraseData = d; }
    this.phraseData.set(print.subarray(0, DIM), n * DIM);
    this.phraseSpans.push(t0, t1);
  }
  /** Back to who was who when state() was taken (the words keep their own labels). */
  restore(st: SpeakerState) {
    this.reset();
    this.clusters = st.clusters.map((c) => ({ ...c, sum: Float32Array.from(c.sum) }));
    this.lastSpeaker = st.lastSpeaker;
    if (st.phrases) { this.phraseSpans = [...st.phrases.spans]; this.phraseData = Float32Array.from(st.phrases.prints); }
    this.version++;
  }

  /** Saved voices: [{ name, prints: [{ print: number[], n }] }] (n: phrases behind the print). */
  static saved(): SavedVoice[] {
    let v: (SavedVoice | OldSavedVoice)[];
    // (JSON.parse(null) is null: nothing saved yet)
    try { v = JSON.parse(localStorage.getItem(STORE) as string) || []; } catch { v = []; }
    return v.map((x) => (x.prints ? x : { name: x.name, prints: [{ print: x.print, n: x.n || 1 }] })); // one print, as saved before
  }
  /** Moves the print saved from one speaker of a recording (by its key) from one name to another (to: null drops
   * it); a name left with no prints is forgotten. */
  static movePrint(from: string, to: string | null, key: string | undefined) {
    if (!key) return; // the naming was weighted into an older print: nothing of its own to move
    const voices = Speakers.saved(), v = voices.find((x) => x.name === from), p = v?.prints.find((x) => x.key === key);
    if (!v || !p) return;
    v.prints.splice(v.prints.indexOf(p), 1);
    if (to) {
      let t = voices.find((x) => x.name === to);
      if (!t) voices.push((t = { name: to, prints: [] }));
      t.prints.push(p);
    }
    localStorage.setItem(STORE, JSON.stringify(voices.filter((x) => x.prints.length)));
  }
  /** Renames a saved voice everywhere (into another voice, if that name is saved too), and in this recording. */
  static renameSaved(from: string, to: string) {
    to = to.trim();
    if (!to || to === from) return;
    const voices = Speakers.saved(), v = voices.find((x) => x.name === from);
    if (!v) return;
    const t = voices.find((x) => x.name === to);
    if (t) { // the same person: their prints together, the best supported kept
      t.prints = [...t.prints, ...v.prints].sort((a, b) => b.n - a.n).slice(0, MAX_PRINTS);
      voices.splice(voices.indexOf(v), 1);
    } else v.name = to;
    localStorage.setItem(STORE, JSON.stringify(voices));
    const acts = Speakers.acts();
    for (const a of acts) if (a.of === from) {
      const t = acts.find((b) => b !== a && b.of === to && b.character === a.character);
      if (t) { t.prints = [...t.prints, ...a.prints].sort((x, y) => y.n - x.n).slice(0, MAX_PRINTS); a.prints = []; } else a.of = to;
    }
    Speakers.saveActs(acts);
  }
  /** Forgets a voice, and the voices they were heard doing. */
  static forget(name: string) {
    localStorage.setItem(STORE, JSON.stringify(Speakers.saved().filter((v) => v.name !== name)));
    Speakers.saveActs(Speakers.acts().filter((a) => a.of !== name));
  }
  /** Voices people were heard doing, each kept apart from their own. */
  static acts(): SavedAct[] {
    try { return JSON.parse(localStorage.getItem(ACTS) as string) || []; } catch { return []; }
  }
  static saveActs(acts: SavedAct[]) {
    const keep = acts.filter((a) => a.prints.length);
    if (keep.length) localStorage.setItem(ACTS, JSON.stringify(keep)); else localStorage.removeItem(ACTS);
  }
  static forgetAct(of: string, character: string) { Speakers.saveActs(Speakers.acts().filter((a) => a.of !== of || a.character !== character)); }
  static forgetAll() { localStorage.removeItem(STORE); localStorage.removeItem(ACTS); }
  /** Drops the print saved from one speaker of a recording (by its key), wherever it is. */
  static dropPrint(key: string | undefined) {
    if (!key) return;
    const voices = Speakers.saved();
    for (const v of voices) v.prints = v.prints.filter((p) => p.key !== key);
    localStorage.setItem(STORE, JSON.stringify(voices.filter((v) => v.prints.length)));
    const acts = Speakers.acts();
    for (const a of acts) a.prints = a.prints.filter((p) => p.key !== key);
    Speakers.saveActs(acts);
  }

  /** A speaker's name; under someone, theirs ("Tom", or "Tom as a commentator" for a voice Tom does). */
  nameOf(id: number): string {
    const c = this.clusters[id];
    if (c?.under != null) return c.as === "voice" ? `${this.nameOf(c.under)} as ${c.character || "a voice"}` : this.nameOf(c.under);
    return c?.name || `Speaker ${id + 1}`;
  }
  /** Whether a speaker has a name of their own (not "Speaker N", nor someone else's they're under). */
  named(id: number) { const c = this.clusters[id]; return !!c?.name && c.under == null; }
  /** Whose turn a speaker's words are: the speaker they're the same person as, else their own. */
  who(id: number) { let c; while ((c = this.clusters[id])?.under != null && c.as === "same") id = c.under; return id; }
  /** The person behind a speaker, through voices they do too (whose colour they're shown in). */
  personOf(id: number) { let c, n = 0; while ((c = this.clusters[id])?.under != null && n++ < 50) id = c.under; return id; }
  /** Who a speaker sounds closest to: saved voices (not one named here already) and other speakers of this
   * recording, most similar first, at least `min` similar. */
  suggest(id: number, min = SUGGEST): Suggestion[] {
    const c = this.clusters[id];
    if (!c || c.n === 0) return [];
    const p = unit(c.sum), out: Suggestion[] = [], saved = Speakers.saved();
    for (const v of saved) {
      if (c.not?.includes(v.name)) continue;
      if (this.clusters.some((o, i) => i !== id && o.merged == null && o.name === v.name && o.n > 0)) continue; // they're here: suggested as themselves
      const sim = Math.max(...v.prints.map((x) => cosine(p, x.print)));
      if (sim >= min) out.push({ name: v.name, sim });
    }
    this.clusters.forEach((o, i) => {
      if (i === id || o.n === 0 || o.merged != null || o.under != null || this.personOf(i) === id || this.isApart(id, i)) return;
      // someone named here: as close as to them here or to any saved print of theirs
      const v = o.name ? saved.find((x) => x.name === o.name) : null;
      const sim = Math.max(cosine(p, unit(o.sum)), ...(v ? v.prints.map((x) => cosine(p, x.print)) : []));
      if (sim >= min) out.push({ id: i, sim });
    });
    return out.sort((a, b) => b.sim - a.sim);
  }
  /** Whether the user said these two speakers aren't the same person (either way round, or through a name). */
  isApart(a: number, b: number) {
    const ca = this.clusters[a], cb = this.clusters[b];
    return !!(ca?.apart?.includes(b) || cb?.apart?.includes(a) || (cb?.name && ca?.not?.includes(cb.name)) || (ca?.name && cb?.not?.includes(ca.name)));
  }
  /** Say speaker `id` isn't `other` (a speaker here) or `name` (a saved voice): a recognised name comes off. */
  reject(id: number, other: { id?: number; name?: string }) {
    const c = this.clusters[id];
    if (!c) return;
    if (other.name) {
      c.not = [...new Set([...(c.not || []), other.name])];
      if (c.auto && c.name === other.name) { c.name = null; c.auto = false; }
    }
    if (other.id != null) c.apart = [...new Set([...(c.apart || []), other.id])];
    this.version++;
  }
  /** Put a speaker on their own: out from under anyone, recognised name off, guessed as no one. */
  alone(id: number) {
    const c = this.clusters[id];
    if (!c) return;
    if (c.under != null) this.ownSpeaker(id);
    if (c.auto && c.name) this.reject(id, { name: c.name });
    c.alone = true;
    this.version++;
  }
  /** How close a speaker is to their name (the saved voice they were recognised from), or null. */
  likeness(id: number) {
    const c = this.clusters[id], v = c?.name ? Speakers.saved().find((x) => x.name === c.name) : null;
    return v && c.n > 0 ? Math.max(...v.prints.map((x) => cosine(unit(c.sum), x.print))) : null;
  }
  /** A speaker's best suggestion, the one after it, and whether the best is clear: decided by how far it's ahead
   * (0.45 against 0.12 is clear; 0.55 against 0.51 isn't), not by the score alone. */
  bestGuess(id: number): { top: Suggestion; next: Suggestion | null; clear: boolean } | null {
    const s = this.suggest(id, -1);
    if (!s.length || s[0].sim < SUGGEST) return null;
    const next = s[1] ?? null;
    return { top: s[0], next, clear: s[0].sim - Math.max(0, next?.sim ?? 0) >= CLEAR };
  }
  /** Which part of their person a speaker is: 1 for the person, then 2, 3… for the speakers split off from them
   * as the same person (in the order they were first heard). */
  partNo(id: number) {
    const p = this.who(id);
    if (p === id) return 1;
    return 2 + this.clusters.flatMap((c, i) => (i !== p && c.merged == null && c.as === "same" && c.under != null && this.who(i) === p ? [i] : [])).indexOf(id);
  }
  /** A part's own label where parts are told apart: "Tom · 2" (a speaker's name otherwise). */
  partName(id: number) {
    const c = this.clusters[id];
    return c?.under != null && c.as === "same" ? `${this.nameOf(id)} · ${this.partNo(id)}` : this.nameOf(id);
  }
  /** Note how a part differs ("on the phone"). */
  setNote(id: number, note: string) {
    const c = this.clusters[id];
    if (!c || c.as !== "same") return;
    c.note = note.trim() || null;
    this.version++;
  }
  /** Speakers put directly under this one. */
  kids(id: number) { return this.clusters.flatMap((c, i) => (c.under === id && c.merged == null ? [i] : [])); }

  /** Put speaker `id` under `to`: the same person, or `to` doing a voice (as `character`). Speakers under `id` move
   * with it. Its print is saved as `to`'s (same) or as `to` doing that voice, once `to` has a name. */
  putUnder(id: number, to: number, as: "same" | "voice", character = "") {
    const c = this.clusters[id];
    to = this.who(to); // under the person, not under one of their split-off parts
    if (!c || !this.clusters[to] || c.merged != null || this.personOf(to) === id || to === id) return;
    if (this.clusters[to].as === "voice" && this.clusters[to].under != null) to = this.clusters[to].under!; // a voice of a voice: the person doing it
    if (c.name && !c.auto && !c.seeded) Speakers.dropPrint(c.key); // named as someone of their own before
    for (const k of this.kids(id)) this.clusters[k].under = to;
    Object.assign(c, { under: to, as, character: as === "voice" ? character.trim() : null, note: null, name: null, auto: false, alone: false });
    this.saveUnder(to);
    this.version++;
  }
  /** A speaker back on their own, unnamed, with what was saved from them under someone else forgotten. */
  ownSpeaker(id: number) {
    const c = this.clusters[id];
    if (!c || c.under == null) return;
    Speakers.dropPrint(c.key);
    Object.assign(c, { under: null, as: null, character: null, note: null, name: null, auto: false, key: undefined });
    this.version++;
  }
  /** Save the prints of the speakers under `id` with `id`'s name: one more of theirs, or apart as a voice they do.
   * (Nothing while `id` has no name, or a seeded one.) */
  saveUnder(id: number) {
    const p = this.clusters[id], name = p?.name;
    for (const k of this.kids(id)) {
      const c = this.clusters[k];
      Speakers.dropPrint(c.key);
      c.key = undefined;
      if (!name || p.seeded || c.n === 0 || (c.auto && c.as === "voice")) continue; // recognised: already saved as it is
      const print = Array.from(unit(c.sum)), key = (c.key = newKey());
      if (c.as === "same") {
        const voices = Speakers.saved();
        let v = voices.find((x) => x.name === name);
        if (!v) voices.push((v = { name, prints: [] }));
        v.prints.push({ print, n: c.n, key });
        capPrints(v.prints);
        localStorage.setItem(STORE, JSON.stringify(voices));
      } else {
        const acts = Speakers.acts(), character = c.character || "";
        let a = acts.find((x) => x.of === name && x.character === character);
        if (!a) acts.push((a = { of: name, character, prints: [] }));
        a.prints.push({ print, n: c.n, key });
        capPrints(a.prints);
        Speakers.saveActs(acts);
      }
    }
  }

  /** Give a speaker a name and remember their voice. If another speaker in this recording already has that
   * name, the two are one person: this one is merged into that one, whose id is returned (relabel the words
   * with it); otherwise returns id. Renaming someone named in this recording renames the voice that naming saved
   * (a corrected name isn't another person); renaming someone recognised from a saved voice says this is someone
   * else, and leaves that voice as it is (Speakers.renameSaved renames a saved voice everywhere). */
  rename(id: number, name: string) {
    let c = this.clusters[id];
    name = name.trim();
    if (!c || !name) return id;
    if (c.under != null) this.ownSpeaker(id); // named as someone of their own
    const mine = c.name && !c.auto && !c.seeded ? c.name : null; // named here, earlier
    const other = this.clusters.findIndex((o, i) => i !== id && o.merged == null && o.name === name);
    if (mine && mine !== name) Speakers.movePrint(mine, other >= 0 ? null : name, c.key); // merging: o's print takes it in
    if (other >= 0) {
      const o = this.clusters[other];
      for (let i = 0; i < o.sum.length; i++) o.sum[i] += c.sum[i];
      o.n += c.n;
      Object.assign(c, { merged: other, n: 0, name: null });
      for (const k of this.kids(id)) this.clusters[k].under = other;
      if (this.lastSpeaker === id) this.lastSpeaker = other;
      for (const g of this.guesses) if (g.speaker === id) g.speaker = other;
      c = o; id = other;
    }
    c.name = name;
    c.auto = false;
    c.alone = false;
    if (c.n > 0 && !c.seeded) this.remember(c, name);
    this.saveUnder(id);
    this.version++;
    return id;
  }
  /** Save a named speaker's print: into the closest print of that name if it sounds the same, else as another. */
  remember(c: Cluster, name: string) {
    const voices = Speakers.saved(), print = Array.from(unit(c.sum));
    let v = voices.find((x) => x.name === name);
    if (!v) voices.push((v = { name, prints: [] }));
    const mine = v.prints.find((p) => p.key && p.key === c.key);
    if (mine) Object.assign(mine, { print, n: c.n }); // named again in the same recording: this print, updated
    else {
      let best: SavedPrint | null = null, bestSim = SAME;
      for (const p of v.prints) { const sim = cosine(print, p.print); if (sim >= bestSim) { best = p; bestSim = sim; } }
      if (best) { // the same voice heard before: weighted into that print (capped, so it keeps adapting)
        best.print = Array.from(unit(best.print.map((x, i) => x * best.n + print[i] * c.n)));
        best.n = Math.min(50, best.n + c.n);
      } else {
        c.key = newKey();
        v.prints.push({ print, n: c.n, key: c.key });
        capPrints(v.prints);
      }
    }
    localStorage.setItem(STORE, JSON.stringify(voices));
  }

  /** Label the words of `segments` with speakers. audioOf(t0, t1) returns 16 kHz audio for a time range. */
  async label(segments: SpeakerSegment[], audioOf: AudioOf) {
    const model = this.model;
    if (!model) return;
    for (const s of segments) {
      if (!s.words?.length || s.speakersDone) continue;
      const ps = phrases(s.words);
      for (const p of ps) {
        if (p.end - p.start < MIN_PHRASE_S) continue;
        const print = await model.embed(audioOf(Math.max(0, p.start - 0.05), p.end + 0.05));
        this.keepPrint(p.start, p.end, print);
        p.speaker = this.assign(print);
      }
      for (const p of ps) { // short phrases: the closest speaker heard so far, if there is one
        if (p.speaker != null || p.end - p.start < SHORT_PHRASE_S || !this.clusters.some((c) => c.n > 0)) continue;
        const print = await model.embed(audioOf(Math.max(0, p.start - 0.05), p.end + 0.05));
        this.keepPrint(p.start, p.end, print);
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
      if (ps.length) this.lastSpeaker = ps[ps.length - 1].speaker ?? null; // every phrase has a speaker by now
      if (this.clusters.length === 0) this.clusters.push({ sum: new Float32Array(256), n: 0 }); // nothing long enough
      s.speakersDone = true;
      this.version++;
    }
  }

  /** Who said these words, if not who they're labelled as: `words` (one stretch, in order) are `to`'s now (null:
   * someone new; returns who). Prints follow the words: the print of each phrase they touch leaves the speaker it
   * was added to, and the words given, and whatever of each phrase stays behind, get prints of their own where
   * they're long enough (MIN_PHRASE_S). Without the voice model, or for a few words, only the labels change. */
  async give(words: readonly Word[], to: number | null, audioOf?: AudioOf) {
    if (to == null) { this.clusters.push({ sum: new Float32Array(DIM), n: 0, made: true }); to = this.clusters.length - 1; }
    if (!words.length || words.every((w) => w.speaker === to && !w.guess)) return to;
    const t0 = words[0].start, t1 = words[words.length - 1].end, model = audioOf ? this.model : null;
    const embed = (a: number, b: number) => model!.embed(audioOf!(Math.max(0, a - 0.05), b + 0.05));
    const touched = new Set<number>([to]), keep: [number, number, number][] = []; // what stays of a phrase, and whose
    for (let i = this.phraseSpans.length / 2 - 1; i >= 0; i--) {
      const a = this.phraseSpans[2 * i], b = this.phraseSpans[2 * i + 1];
      if (b <= t0 || a >= t1) continue;
      // whose sum it went into: the label its words had (a phrase's words are labelled together)
      const count = new Map<number, number>();
      for (const w of words) if (w.speaker != null && w.start < b && w.end > a) count.set(w.speaker, (count.get(w.speaker) || 0) + 1);
      const owner = [...count].sort((x, y) => y[1] - x[1])[0]?.[0];
      if (owner == null) continue;
      const c = this.clusters[owner];
      if (c && b - a >= MIN_PHRASE_S) { // short phrases were kept, but not added to anyone
        const p = this.phraseData.subarray(i * DIM, (i + 1) * DIM);
        for (let j = 0; j < DIM; j++) c.sum[j] -= p[j];
        if (--c.n <= 0) { c.n = 0; c.sum.fill(0); }
        touched.add(owner);
      }
      this.dropPhrase(i);
      if (t0 - a >= MIN_PHRASE_S) keep.push([a, t0, owner]);
      if (b - t1 >= MIN_PHRASE_S) keep.push([t1, b, owner]);
    }
    for (const w of words) { w.speaker = to; delete w.guess; }
    if (model) {
      for (const [a, b, owner] of t1 - t0 >= MIN_PHRASE_S ? [...keep, [t0, t1, to]] : keep) {
        const print = await embed(a, b), c = this.clusters[owner];
        this.keepPrint(a, b, print);
        for (let j = 0; j < DIM; j++) c.sum[j] += print[j];
        c.n++;
      }
    }
    for (const id of touched) { const c = this.clusters[id]; if (c && c.merged == null) this.recognise(c); }
    this.version++;
    return to;
  }
  /** How alike `print` and each speaker heard is (cosine, by id). */
  sims(print: Float32Array) {
    const out = new Map<number, number>();
    this.clusters.forEach((c, i) => { if (c.n > 0 && c.merged == null) out.set(i, cosine(print, unit(c.sum))); });
    return out;
  }
  /** Forget kept phrase print `i`. */
  dropPhrase(i: number) {
    const n = this.phraseSpans.length / 2;
    this.phraseData.copyWithin(i * DIM, (i + 1) * DIM, n * DIM);
    this.phraseSpans.splice(2 * i, 2);
  }

  closest(print: Float32Array) { return this.nearest(print)[0]; }
  nearest(print: Float32Array): [id: number, similarity: number] {
    let best = 0, bestSim = -2;
    this.clusters.forEach((c, i) => { if (c.n > 0 && c.merged == null) { const sim = cosine(print, unit(c.sum)); if (sim > bestSim) { bestSim = sim; best = i; } } });
    return [best, bestSim];
  }

  /** Guess the speaker of one finished phrase of the not-yet-committed `pending` segments (the earliest one not
   * guessed yet), given that audio up to `now` (s) has been heard. Returns whether it guessed anything, so a
   * caller can run it once per update and stay within a budget. A voice not close to anyone heard is left
   * unlabelled until its sentence is committed. */
  async guess(pending: readonly (Pick<Segment, "words"> | null | undefined)[], audioOf: AudioOf, now: number) {
    const model = this.model;
    if (!model || !this.clusters.some((c) => c.n > 0)) return false;
    for (const [k, s] of pending.entries()) {
      if (!s?.words?.length) continue;
      const ps = phrases(s.words);
      for (const [i, p] of ps.entries()) {
        const len = p.end - p.start;
        const finished = i < ps.length - 1 || k < pending.length - 1 || now - p.end >= PAUSE_S;
        if (!finished || len < SHORT_PHRASE_S) continue;
        if (this.guesses.some((g) => Math.min(g.end, p.end) - Math.max(g.start, p.start) > len / 2)) continue;
        const print = await model.embed(audioOf(Math.max(0, p.start - 0.05), p.end + 0.05));
        const [id, sim] = this.nearest(print);
        this.guesses.push({ start: p.start, end: p.end, speaker: sim >= JOIN ? id : null });
        return true;
      }
    }
    return false;
  }
  guessAt(t: number) { return this.guesses.find((g) => t >= g.start && t <= g.end && g.speaker != null); }
  /** Mark pending words with guessed speakers (`speaker`, `guess: true`). */
  annotate(pending: readonly (Pick<Segment, "words"> | null | undefined)[]) {
    for (const s of pending) for (const w of s?.words || []) {
      const g = this.guessAt((w.start + w.end) / 2);
      if (g) Object.assign(w, { speaker: g.speaker, guess: true });
    }
  }

  /** Start from known voices (e.g. bundled with a demo clip): [{ name, print }]. They're named from the start and
   * anchor the clustering; anyone else who speaks still becomes "Speaker N". Nothing is saved. */
  seed(voices: readonly SeedVoice[]) {
    for (const v of voices) this.clusters.push({ sum: Float32Array.from(v.print, (x) => x * 3), n: 3, name: v.name, seeded: true });
    this.version++;
  }

  assign(print: Float32Array) {
    let best = -1, bestSim = -1;
    this.clusters.forEach((c, i) => { if (c.merged != null) return; const sim = cosine(print, unit(c.sum)); if (sim > bestSim) { bestSim = sim; best = i; } });
    const empty = this.clusters.findIndex((c) => c.n === 0 && c.merged == null && !c.name && c.under == null && !c.made); // a placeholder from a sentence too short to judge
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

  /** Name a speaker after the closest saved voice, if close enough and not already taken in this recording; or,
   * if a voice someone was heard doing is closer, put them under that person (one already here, else a speaker
   * with no phrases of their own, so the voice has a name to go with). */
  recognise(c: Cluster) {
    if (c.seeded || c.alone || (c.name && !c.auto) || (c.under != null && !c.auto)) return;
    const p = unit(c.sum);
    let best: string | null = null, act: SavedAct | null = null, bestSim = NAMED;
    for (const v of Speakers.saved()) {
      const sim = Math.max(...v.prints.map((x) => cosine(p, x.print)));
      if (sim >= bestSim && !c.not?.includes(v.name) && !this.clusters.some((o) => o !== c && o.n > 0 && o.merged == null && o.under == null && o.name === v.name)) { best = v.name; bestSim = sim; }
    }
    for (const a of Speakers.acts()) {
      const sim = Math.max(...a.prints.map((x) => cosine(p, x.print)));
      if (sim >= bestSim && !c.not?.includes(a.of) && !this.clusters.some((o) => o !== c && o.as === "voice" && o.under != null && this.nameOf(o.under) === a.of && (o.character || "") === a.character)) {
        act = a; best = null; bestSim = sim;
      }
    }
    if (act) {
      let to = this.clusters.findIndex((o) => o !== c && o.merged == null && o.under == null && o.name === act.of);
      if (to < 0) { this.clusters.push({ sum: new Float32Array(p.length), n: 0, name: act.of, auto: true }); to = this.clusters.length - 1; }
      if (c.under !== to || c.character !== act.character) {
        Object.assign(c, { under: to, as: "voice", character: act.character, name: null, auto: true });
        this.version++;
      }
      return;
    }
    if (c.under != null) Object.assign(c, { under: null, as: null, character: null, name: null }); // was taken for a voice, wrongly
    if (best !== (c.auto ? c.name : null)) { c.name = best; c.auto = !!best; this.version++; }
    // standing in for them until they spoke: the voices they do are under them now
    const stub = best ? this.clusters.findIndex((o) => o !== c && o.n === 0 && o.auto && o.name === best) : -1;
    if (stub >= 0) {
      for (const k of this.kids(stub)) this.clusters[k].under = this.clusters.indexOf(c);
      Object.assign(this.clusters[stub], { name: null, auto: false });
    }
  }
}

/** Words split at pauses of PAUSE_S or more and after sentence ends. */
export function phrases(words: Word[]): Phrase[] {
  const out: Phrase[] = [];
  let cur: Phrase | null = null;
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

/** At most MAX_PRINTS, the least supported dropped. */
function capPrints(prints: SavedPrint[]) {
  if (prints.length > MAX_PRINTS) prints.splice(prints.indexOf(prints.reduce((a, b) => (b.n < a.n ? b : a))), 1);
}

function unit(v: Float32Array | number[]) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return Float32Array.from(v, (x) => x / n);
}
