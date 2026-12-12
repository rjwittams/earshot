// The whole recording at a glance, above the transcript: its waveform squeezed to the width, coloured by who is
// speaking, faint where nothing has been transcribed yet. A box marks the part of the transcript in view; click
// or drag anywhere to jump there (and play from there, if there is something to play). Live, it covers the
// whole session so far, rescaling as it grows, with "now" at the right.

import type { Loudness } from "./loudness.ts";

/** What the transcript covers: [start, end, speaker colour or null, tentative]. */
export type CoverSpan = [start: number, end: number, colour: string | null, tent: boolean];
export interface OverviewOptions {
  loudness: Loudness;
  onSeek?: (t: number, opts?: { dragging?: boolean }) => void;
}

const MIN_SPAN_S = 30; // live: the scale starts at 30 s across, so the first seconds aren't stretched wide

export class Overview {
  c: HTMLCanvasElement;
  L: Loudness;
  onSeek: OverviewOptions["onSeek"];
  g: CanvasRenderingContext2D;
  spans: CoverSpan[] = [];
  /** run ahead: the stretches transcribed so far (null: all of it) */
  done: [number, number][] | null = [];
  playhead: number | null = null;
  view: [number, number] | null = null;
  liveMode = false;
  active = false;
  w = 0;
  h = 0;

  /** loudness: a Loudness (loudness.js). onSeek(t): a click or drag at time t. */
  constructor(canvas: HTMLCanvasElement, { loudness, onSeek }: OverviewOptions) {
    this.c = canvas; this.L = loudness; this.onSeek = onSeek;
    this.g = canvas.getContext("2d")!; // a 2d context is always available for a fresh canvas
    new ResizeObserver(() => this.resize()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
    const at = (e: PointerEvent) => {
      const r = canvas.getBoundingClientRect();
      return Math.max(0, Math.min(this.L.duration, ((e.clientX - r.left) / r.width) * this.span()));
    };
    canvas.addEventListener("pointerdown", (e) => {
      if (!this.active || !this.L.duration) return;
      canvas.setPointerCapture(e.pointerId);
      this.onSeek?.(at(e));
      canvas.onpointermove = (m) => this.onSeek?.(at(m), { dragging: true });
    });
    canvas.addEventListener("pointerup", () => (canvas.onpointermove = null));
    canvas.addEventListener("keydown", (e) => {
      const steps: Partial<Record<string, number>> = { ArrowLeft: -5, ArrowRight: 5 }, step = steps[e.key];
      if (step && this.active) { e.preventDefault(); this.onSeek?.(Math.max(0, Math.min(this.L.duration, (this.playhead ?? this.view?.[0] ?? 0) + step))); }
    });
  }

  resize() {
    const dpr = devicePixelRatio || 1, r = this.c.getBoundingClientRect();
    this.w = r.width; this.h = r.height;
    this.c.width = Math.round(r.width * dpr); this.c.height = Math.round(r.height * dpr);
    this.g.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }
  span() { return this.liveMode ? Math.max(MIN_SPAN_S, this.L.duration) : this.L.duration; }

  clear() {
    Object.assign(this, { spans: [], done: [], playhead: null, view: null, active: false });
    this.live(false);
    this.c.tabIndex = -1;
    this.draw();
  }
  /** Something to show: a clip (whole, from the start) or a live session (growing). */
  start({ live = false }: { live?: boolean } = {}) {
    Object.assign(this, { spans: [], done: [], playhead: null, view: null, active: true });
    this.c.tabIndex = 0;
    this.live(live);
    this.draw();
  }
  live(on: boolean) {
    this.liveMode = on;
    if (!on) return;
    let last = -1;
    const loop = () => {
      if (!this.liveMode) return;
      if (this.L.duration !== last) { last = this.L.duration; this.draw(); }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  /** What has been transcribed: spans [start, end, colour or null, tentative]; done: the stretches transcribed (null: all). */
  /** The pauses Skip pauses shortens ([from, to] s): marked along the foot of the waveform. */
  pauses: [number, number][] = [];
  setPauses(p: [number, number][]) { this.pauses = p; this.draw(); }
  setTranscript(spans: CoverSpan[], done: [number, number][] | null = null) { this.spans = spans; this.done = done; this.draw(); }
  /** Redrawn only when the playhead moves a pixel (on an hour, every few seconds), not on every frame. */
  setPlayhead(t: number | null) {
    const px = (x: number | null) => (x == null || !this.w ? null : Math.round((x * this.w) / (this.span() || 1)));
    const moved = px(t) !== px(this.playhead);
    this.playhead = t;
    if (moved) this.draw();
  }
  /** The part of the transcript in view: [t0, t1] or null. */
  setView(v: [number, number] | null) {
    if (v && this.view && Math.abs(v[0] - this.view[0]) < 0.05 && Math.abs(v[1] - this.view[1]) < 0.05) return;
    this.view = v; this.draw();
  }

  draw() {
    const g = this.g, W = this.w, H = this.h;
    if (!W) return;
    g.clearRect(0, 0, W, H);
    const D = this.L.duration;
    if (!this.active || !D) return;
    const cs = getComputedStyle(this.c), v = (n: string) => cs.getPropertyValue(n).trim();
    const C = { tape: v("--tape"), muted: v("--graphite"), rule: v("--rule"), ink: v("--ink"), signal: v("--signal"), soft: v("--tape-soft") };
    const S = this.span(), sec = W / S, LABEL_H = 13, mid = (H - LABEL_H) / 2 + 1, half = mid - 3;
    // the part in view
    if (this.view) {
      const x0 = Math.max(0, this.view[0] * sec), x1 = Math.min(W, Math.max(x0 + 3, this.view[1] * sec));
      g.fillStyle = C.soft;
      g.fillRect(x0, 0, x1 - x0, H - LABEL_H);
    }
    g.fillStyle = C.rule;
    g.fillRect(0, mid - 0.5, Math.min(W, D * sec), 1);
    // one bar per pixel: the loudest moment in it, coloured by what the transcript says about it
    const spans = this.spans;
    let k = 0;
    for (let x = 0; x < Math.min(W, D * sec); x++) {
      const t0 = x / sec, t1 = (x + 1) / sec;
      let a = 0;
      for (let t = t0; t < t1; t += Math.max(0.01, (t1 - t0) / 8)) a = Math.max(a, this.L.amp(t));
      const t = (t0 + t1) / 2;
      while (k < spans.length && spans[k][1] < t) k++;
      const sp = spans[k] && spans[k][0] <= t ? spans[k] : null;
      g.fillStyle = sp ? sp[2] || C.tape : C.muted;
      g.globalAlpha = sp ? (sp[3] ? 0.45 : 0.9) : this.done && !this.done.some(([a, b]) => t >= a && t < b) ? 0.18 : 0.35;
      if (this.playhead != null && t > this.playhead && sp) g.globalAlpha *= 0.55;
      const h = Math.max(0.5, a * half);
      g.fillRect(x, mid - h, 1, h * 2);
    }
    g.globalAlpha = 1;
    // the pauses that Skip pauses shortens, as marks along the foot (at least a pixel each)
    g.fillStyle = C.muted; g.globalAlpha = 0.75;
    for (const [a, b] of this.pauses) g.fillRect(Math.floor(a * sec), H - LABEL_H - 3, Math.max(1, (b - a) * sec), 2);
    g.globalAlpha = 1;
    if (this.view) { // the outline of the part in view
      const x0 = Math.max(0, this.view[0] * sec), x1 = Math.min(W, Math.max(x0 + 3, this.view[1] * sec));
      g.strokeStyle = C.tape; g.lineWidth = 1;
      g.strokeRect(Math.round(x0) + 0.5, 0.5, Math.max(2, Math.round(x1 - x0) - 1), H - LABEL_H - 1);
    }
    // minutes (or 10 s marks for short recordings) along the bottom
    g.fillStyle = C.muted;
    g.font = `10px ${cs.fontFamily}`;
    // the smallest round step whose labels have room (the widest label and a gap) at this width
    const room = g.measureText(clock(S)).width + 14;
    const every = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200].find((e) => e * sec >= room) ?? 7200;
    for (let s = 0; s <= S; s += every) {
      const x = s * sec, label = clock(s), lw = g.measureText(label).width;
      if (x + lw > W - 2) break;
      g.fillRect(Math.round(x), H - LABEL_H, 1, 3);
      g.fillText(label, Math.round(x) + (s ? -lw / 2 : 0), H - 2);
    }
    if (this.playhead != null) { g.fillStyle = C.ink; g.fillRect(Math.round(this.playhead * sec) - 1, 0, 2, H - LABEL_H); }
    if (this.liveMode) {
      g.fillStyle = C.signal;
      g.beginPath(); g.arc(Math.min(W - 4, D * sec + 3), mid, 3.5, 0, Math.PI * 2); g.fill();
    }
  }
}

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
