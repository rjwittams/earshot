// Shortening pauses during playback. The pauses are found once from the recording's loudness (10 ms RMS frames),
// with a threshold set from the recording's own noise floor and speech level, so a quiet studio and a noisy room
// both work. Each long pause keeps its edges and a share of its length; the rest is played fast (short pauses) or
// jumped over (long ones). Words, once transcribed, are never sped up: they veto any part of a pause they overlap.
// See docs/research/silence-skipping.md for where the numbers come from.
// The same skipper jumps over whole stretches marked to skip (ads, the theme: marks.ts), whether or not pauses are
// being skipped. A stretch the listener seeks into on purpose plays.

export interface PauseOptions {
  /** pauses shorter than this are left alone (s) */
  minGap: number;
  /** kept after speech stops, for decays and final consonants (s) */
  pre: number;
  /** kept before speech starts, for soft onsets (s) */
  post: number;
  /** share of the rest of the pause that is kept */
  ratio: number;
  /** the most of a pause that is kept (s) */
  cap: number;
  /** sound shorter than this inside a pause (a click, a lip smack) doesn't end it (s) */
  island: number;
}
export const DEFAULT_PAUSES: PauseOptions = { minGap: 0.3, pre: 0.1, post: 0.07, ratio: 0.2, cap: 0.4, island: 0.1 };

export interface Pauses {
  /** the stretches to remove, [from, to] in seconds, in order */
  cuts: [number, number][];
  /** the level below which a frame counted as silent (dBFS) */
  threshold: number;
}

const dB = (x: number) => 20 * Math.log10(Math.max(x, 1e-6));
function percentile(sorted: Float32Array, p: number) { return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))]; }

/** Find the removable parts of the pauses in a loudness envelope (RMS per frame of `step` seconds). */
export function findPauses(env: ArrayLike<number>, step: number, o: PauseOptions = DEFAULT_PAUSES): Pauses {
  const n = env.length;
  if (n < 3) return { cuts: [], threshold: -Infinity };
  // the decision uses ~30 ms: each frame with its neighbours
  const level = new Float32Array(n);
  for (let i = 0; i < n; i++) level[i] = dB(((env[i - 1] ?? env[i]) + env[i] + (env[i + 1] ?? env[i])) / 3);
  // noise floor: the 10th percentile of frames that aren't digital silence; speech: the 95th
  const audible = level.filter((v) => v > -100).sort();
  if (!audible.length) return { cuts: [], threshold: -Infinity };
  const floor = percentile(audible, 0.1), speech = percentile(audible, 0.95);
  // 8 dB above the room, but well clear of speech, and between a quiet studio's -55 and a noisy room's -32 dBFS
  const threshold = Math.min(-32, Math.max(-55, Math.min(floor + 8, speech - 12)));
  // runs of silent frames, joined across sounds shorter than an island
  const runs: [number, number][] = [];
  for (let i = 0; i < n; ) {
    if (level[i] >= threshold) { i++; continue; }
    let j = i;
    while (j < n && level[j] < threshold) j++;
    const last = runs[runs.length - 1];
    if (last && (i - last[1]) * step < o.island) last[1] = j;
    else runs.push([i, j]);
    i = j;
  }
  const cuts: [number, number][] = [];
  for (const [i, j] of runs) {
    // a pause at the very start or end isn't between speech: leave it
    if (i === 0 || j === n) continue;
    const a = i * step, b = j * step, gap = b - a;
    if (gap < o.minGap) continue;
    const keep = Math.min(o.cap, o.pre + o.post + o.ratio * (gap - o.pre - o.post));
    const from = a + o.pre, to = b - (keep - o.pre);
    if (to - from > 0.05) cuts.push([from, to]);
  }
  return { cuts, threshold };
}

/** The parts of [from, to] that stay clear of words, with the same margins a pause keeps. */
export function clearOfWords(from: number, to: number, words: { start: number; end: number }[], o: PauseOptions = DEFAULT_PAUSES) {
  const out: [number, number][] = [];
  let a = from;
  for (const w of [...words].sort((x, y) => x.start - y.start)) {
    const ws = w.start - o.post, we = w.end + o.pre;
    if (we <= a || ws >= to) continue;
    if (ws - a > 0.05) out.push([a, ws]);
    a = Math.max(a, we);
  }
  if (to - a > 0.05) out.push([a, to]);
  return out;
}

/** How a cut is played: fast for short ones, a jump for long ones. */
export const FAST = 4, JUMP_OVER = 1.5;
/** shorter pauses aren't worth a jump where speeding up doesn't work (a seek stalls the sound briefly) */
const MIN_JUMP = 0.3;

/** Seconds a set of cuts takes off the listening time at the normal rate. */
export function timeSaved(cuts: [number, number][]) {
  let s = 0;
  for (const [a, b] of cuts) s += b - a > JUMP_OVER ? b - a : (b - a) * (1 - 1 / FAST);
  return s;
}

/** The stretches to jump for marked words (each run of words of a skipped kind): from just before the run's first
 * word to just before the next word that isn't skipped, so the pause after it goes too. `skip` says whether a word
 * is skipped; words in order. */
export function skipStretches(words: readonly { start: number; end: number }[], skip: (i: number) => boolean, end = Infinity): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < words.length; i++) {
    if (!skip(i)) continue;
    let j = i;
    while (j + 1 < words.length && skip(j + 1)) j++;
    const a = Math.max(0, words[i].start - 0.05), b = j + 1 < words.length ? Math.max(words[j].end, words[j + 1].start - 0.15) : Math.min(end, words[j].end + 0.5);
    if (b - a > 0.3) out.push([a, b]);
    i = j;
  }
  return out;
}

/**
 * Drives an audio element through the cuts. It runs on timers rather than animation frames, which stop in a
 * hidden tab: a sped-up stretch left running would carry on into speech.
 */
export class PauseSkipper {
  private cuts: [number, number][] = [];
  private timer = 0;
  private fast = false;
  /** where and when the sped-up stretch began (media s, performance.now() ms) */
  private fastFrom: { t: number; at: number } | null = null;
  /** speeding up was found not to work in this browser */
  noFast = false;
  private player: HTMLMediaElement;
  /** the rate the listener chose */
  private baseRate: () => number;
  /** the words transcribed between two times */
  private wordsIn: (from: number, to: number) => { start: number; end: number }[];
  /** stretches jumped over whole (ads, the theme), in order */
  private jumps: () => readonly [number, number][] = () => [];
  /** a jump the listener sought into: played, not jumped */
  private allowed: [number, number] | null = null;
  /** a seek of our own is under way */
  private jumping = false;
  constructor(player: HTMLMediaElement, baseRate: () => number, wordsIn: (from: number, to: number) => { start: number; end: number }[]) {
    this.player = player; this.baseRate = baseRate; this.wordsIn = wordsIn;
    player.addEventListener("seeked", () => {
      if (!this.jumping) { const t = player.currentTime; this.allowed = this.jumps().find(([a, b]) => t >= a - 0.1 && t < b) ?? null; }
      this.jumping = false;
    });
    for (const e of ["play", "seeked", "ratechange"]) player.addEventListener(e, () => this.tick());
    player.addEventListener("pause", () => this.stop());
    player.addEventListener("seeking", () => { this.fastFrom = null; }); // a jump isn't speed
    player.addEventListener("emptied", () => this.stop());
  }
  enabled = false;
  setCuts(cuts: [number, number][]) { this.cuts = cuts; this.tick(); }
  setEnabled(on: boolean) { this.enabled = on; if (on) this.tick(); else { this.stop(); this.tick(); } }
  /** The stretches to jump over whole (read when needed: they change as marks do). */
  setJumps(jumps: () => readonly [number, number][]) { this.jumps = jumps; this.tick(); }
  /** Look again now (what to skip changed). */
  refresh() { this.tick(); }
  private stop() {
    clearTimeout(this.timer);
    if (this.fast) { this.fast = false; this.player.playbackRate = this.baseRate(); }
  }
  /** the cut at or after t (index) */
  private next(t: number) {
    let lo = 0, hi = this.cuts.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (this.cuts[m][1] <= t) lo = m + 1; else hi = m; }
    return lo;
  }
  private tick() {
    clearTimeout(this.timer);
    const p = this.player;
    if (p.paused) { this.stop(); return; }
    if (p.seeking) return;
    const t = p.currentTime, base = this.baseRate();
    // marked stretches first: jumped over whole
    const jumps = this.jumps();
    if (this.allowed && !(t >= this.allowed[0] - 0.1 && t < this.allowed[1])) this.allowed = null;
    let toJump = Infinity;
    for (const j of jumps) {
      if (j[1] <= t || j === this.allowed || (this.allowed && j[0] === this.allowed[0])) continue;
      if (t >= j[0]) { this.endFast(base); this.jumping = true; p.currentTime = j[1]; return; } // "seeked" looks again
      toJump = j[0] - t;
      break;
    }
    if (!this.enabled || !this.cuts.length) {
      this.stop();
      if (toJump < Infinity) this.timer = window.setTimeout(() => this.tick(), Math.max(5, Math.min(0.25, toJump / p.playbackRate) * 1000));
      return;
    }
    if (this.fast && p.playbackRate !== Math.min(16, base * FAST)) this.fast = false; // the listener changed speed
    let wait = 0.25; // seconds of playing time until the next look
    const k = this.next(t);
    if (k < this.cuts.length) {
      const [a, b] = this.cuts[k];
      // inside a cut: what's left of it that's clear of words
      const part = t >= a ? clearOfWords(a, b, this.wordsIn(a - 1, b + 1)).find(([x, y]) => t >= x && t < y) : undefined;
      if (part) {
        const left = part[1] - t;
        // jumped over: long pauses, and every pause where speeding up doesn't work (see endFast)
        if (left > JUMP_OVER || (this.noFast && left > MIN_JUMP)) { this.endFast(base); p.currentTime = part[1]; return; } // "seeked" looks again
        if (this.noFast) { wait = left / base; this.timer = window.setTimeout(() => this.tick(), Math.max(5, wait * 1000)); return; }
        if (!this.fast) { this.fast = true; p.playbackRate = Math.min(16, base * FAST); this.fastFrom = { t, at: performance.now() }; }
        wait = left / p.playbackRate;
      } else {
        this.endFast(base);
        wait = Math.min(wait, (t < a ? a - t : 0.02) / base);
      }
    } else this.endFast(base);
    if (toJump < Infinity) wait = Math.min(wait, toJump / p.playbackRate);
    this.timer = window.setTimeout(() => this.tick(), Math.max(5, wait * 1000));
  }
  private endFast(base: number) {
    if (!this.fast) return;
    // Did the time actually go faster? iPad Safari takes the rate but mutes the sound and plays on at about the
    // normal speed, so a sped-up pause is silence for as long as the pause. Then pauses are jumped over instead.
    const f = this.fastFrom, wall = f ? (performance.now() - f.at) / 1000 : 0;
    const moved = f ? this.player.currentTime - f.t : 0, rate = Math.min(16, base * FAST);
    if (f && wall > 0.2 && moved >= 0 && moved < wall * (base + rate) / 2) this.noFast = true; // nearer the normal rate than the fast one
    this.fastFrom = null;
    this.fast = false; this.player.playbackRate = base;
  }
}
