// The audio strip under the controls. Live: the last 20 s scroll past with "now" at the right edge, speech the
// recognizer is still revising shows as a hatched band, committed speech as a solid band with its words laid
// along the bottom at their timestamps, and each tentative update as a tick along the top. A clip: the whole
// waveform with the same bands and words, a playhead, and click (or arrow keys) to seek.

const WINDOW_S = 20;
const FRAME_S = 0.03;
const WORDS_H = 22; // the lane under the waveform for words and times

export class Tape {
  constructor(canvas, { onSeek } = {}) {
    this.c = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSeek = onSeek;
    this.mode = "empty";
    new ResizeObserver(() => this.resize()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
    const seekAt = (x) => {
      if (this.mode !== "clip" || !this.duration) return;
      const r = this.c.getBoundingClientRect();
      this.onSeek?.(Math.max(0, Math.min(1, (x - r.left) / r.width)) * this.duration);
    };
    canvas.addEventListener("pointerdown", (e) => seekAt(e.clientX));
    canvas.addEventListener("keydown", (e) => {
      if (this.mode !== "clip" || !this.duration) return;
      const step = { ArrowLeft: -5, ArrowRight: 5 }[e.key];
      if (step) { e.preventDefault(); this.onSeek?.(Math.max(0, Math.min(this.duration, (this.playhead || 0) + step))); }
    });
  }

  resize() {
    const dpr = devicePixelRatio || 1, r = this.c.getBoundingClientRect();
    this.w = r.width; this.h = r.height;
    this.c.width = Math.round(r.width * dpr); this.c.height = Math.round(r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.peaks = null;
    this.draw();
  }

  /** Follow a LiveSession: call frame() from its onFrame and tick() on each tentative update. */
  live(session) {
    Object.assign(this, { mode: "live", session, frames: [], f0: 0, ticks: [], now: 0 });
    const loop = () => { if (this.mode === "live" && this.session === session) { this.draw(); requestAnimationFrame(loop); } };
    requestAnimationFrame(loop);
  }
  frame(t, rms) {
    if (!this.frames.length) this.f0 = Math.round(t / FRAME_S);
    this.frames.push(rms);
    const keep = Math.ceil((WINDOW_S * 1.2) / FRAME_S);
    if (this.frames.length > keep) { this.frames.splice(0, this.frames.length - keep); this.f0 = Math.round(t / FRAME_S) - keep + 1; }
    this.now = t + FRAME_S;
  }
  tick() { this.ticks.push(this.now); }

  /** Show a whole clip; segments [{start, end, words}] and transcribedTo (s) can follow with setSegments. */
  clip(audio, sampleRate) {
    Object.assign(this, { mode: "clip", audio, rate: sampleRate, duration: audio.length / sampleRate, segments: [], done: 0, playhead: null, peaks: null });
    this.c.tabIndex = 0;
    this.draw();
  }
  setSegments(segments, transcribedTo = this.duration) { this.segments = segments; this.done = transcribedTo; this.draw(); }
  setPlayhead(t) { this.playhead = t; this.draw(); }
  clear() { this.mode = "empty"; this.c.tabIndex = -1; this.draw(); }

  colors() {
    const cs = getComputedStyle(this.c), v = (n) => cs.getPropertyValue(n).trim();
    return { ink: v("--ink"), muted: v("--graphite"), rule: v("--rule"), tape: v("--tape"), signal: v("--signal"), card: v("--card") };
  }

  draw() {
    const { ctx, w, h } = this;
    if (!w) return;
    ctx.clearRect(0, 0, w, h);
    if (this.mode === "live") this.drawLive();
    else if (this.mode === "clip") this.drawClip();
  }

  // shared pieces --------------------------------------------------------------------------------------------
  hatch(col) {
    if (this._hatch?.col === col) return this._hatch.pat;
    const p = document.createElement("canvas");
    p.width = p.height = 8;
    const g = p.getContext("2d");
    g.strokeStyle = col; g.globalAlpha = 0.35; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(0, 8); g.lineTo(8, 0); g.stroke();
    const pat = this.ctx.createPattern(p, "repeat");
    this._hatch = { col, pat };
    return pat;
  }
  // `origin` is where t = 0 falls, so the hatching moves with the audio instead of sliding under it.
  band(x0, x1, committed, C, origin = 0) {
    const { ctx } = this, top = 4, bot = this.h - WORDS_H;
    if (x1 < 0 || x0 > this.w) return;
    ctx.save();
    if (committed) { ctx.fillStyle = C.tape; ctx.globalAlpha = 0.1; ctx.fillRect(x0, top, x1 - x0, bot - top); }
    else {
      const pat = this.hatch(C.tape);
      pat.setTransform(new DOMMatrix([1, 0, 0, 1, origin, 0]));
      ctx.fillStyle = pat; ctx.fillRect(x0, top, x1 - x0, bot - top); }
    ctx.globalAlpha = committed ? 0.9 : 0.5;
    ctx.fillStyle = C.tape;
    ctx.fillRect(x0, bot - 2, Math.max(1, x1 - x0), 2); // a baseline under the band
    ctx.restore();
  }
  words(segs, xOf, C) {
    const { ctx } = this, y = this.h - 7;
    ctx.save();
    ctx.font = `12px ${getComputedStyle(this.c).fontFamily}`;
    ctx.fillStyle = C.ink;
    ctx.textBaseline = "alphabetic";
    let lastEnd = -Infinity;
    for (const s of segs) for (const wd of s.words || []) {
      const x = xOf(wd.start);
      if (x < -40 || x > this.w) continue;
      const tw = ctx.measureText(wd.text).width;
      if (x < lastEnd + 6) continue; // no room: skip rather than overlap
      ctx.fillRect(x, this.h - WORDS_H + 1, 1, 4);
      ctx.fillText(wd.text, x + 3, y);
      lastEnd = x + 3 + tw;
    }
    ctx.restore();
  }
  bars(n, xOf, ampOf, colOf) {
    const { ctx } = this, mid = (this.h - WORDS_H) / 2 + 2, half = mid - 6;
    for (let i = 0; i < n; i++) {
      const x = xOf(i), a = ampOf(i);
      if (x < -2 || x > this.w + 2 || !a) continue;
      ctx.fillStyle = colOf(i);
      const hh = Math.max(1, a * half);
      ctx.fillRect(x, mid - hh, 1.5, hh * 2);
    }
  }

  // live -----------------------------------------------------------------------------------------------------
  drawLive() {
    const C = this.colors(), { ctx, w } = this, s = this.session;
    const right = w - 14, scale = (right - 4) / WINDOW_S;
    const xOf = (t) => right - (this.now - t) * scale;
    const spans = [];
    for (const f of s.finals) { spans.push([f.start, f.end, true]); }
    for (const q of s.queue) spans.push([q.start / 16000, q.start / 16000 + q.audio.length / 16000, false]);
    if (s.seg) spans.push([s.seg.start / 16000, this.now, false]);
    for (const [a, b, done] of spans) this.band(xOf(a), xOf(b), done, C, xOf(0));
    const inSpeech = (t) => spans.some(([a, b]) => t >= a && t <= b);
    this.bars(this.frames.length, (i) => xOf((this.f0 + i) * FRAME_S), (i) => Math.min(1, Math.sqrt(this.frames[i]) * 3.2),
      (i) => (inSpeech((this.f0 + i) * FRAME_S) ? C.tape : C.muted));
    // tentative updates along the top
    ctx.fillStyle = C.tape;
    for (const t of this.ticks) { const x = xOf(t); if (x > 0) ctx.fillRect(x, 0, 1, 5); }
    this.words(s.finals, xOf, C);
    this.times(xOf, Math.max(0, this.now - WINDOW_S), this.now, C);
    // "now": the recording light
    ctx.fillStyle = C.signal;
    ctx.beginPath(); ctx.arc(right + 6, (this.h - WORDS_H) / 2 + 2, 4, 0, Math.PI * 2); ctx.fill();
  }

  times(xOf, from, to, C) {
    const { ctx } = this, step = to - from > 40 ? 10 : 5;
    ctx.save();
    ctx.font = `11px ${getComputedStyle(this.c).fontFamily}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = "right";
    for (let t = Math.ceil(from / step) * step; t <= to; t += step) {
      if (t === 0) continue;
      const x = xOf(t);
      ctx.fillRect(x, 0, 1, 3);
      ctx.fillText(`${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`, x - 3, 11);
    }
    ctx.restore();
  }

  // clip -----------------------------------------------------------------------------------------------------
  drawClip() {
    const C = this.colors(), { ctx, w } = this;
    const n = Math.max(1, Math.floor(w / 2.5));
    if (!this.peaks || this.peaks.length !== n) {
      const per = this.audio.length / n;
      this.peaks = Float32Array.from({ length: n }, (_, i) => {
        let m = 0;
        for (let j = Math.floor(i * per), e = Math.floor((i + 1) * per); j < e; j += 4) m = Math.max(m, Math.abs(this.audio[j]));
        return m;
      });
    }
    const xOf = (t) => (t / this.duration) * w;
    for (const s of this.segments) this.band(xOf(s.start), xOf(s.end), true, C);
    const t2 = (i) => ((i + 0.5) / n) * this.duration;
    this.bars(n, (i) => (i * w) / n, (i) => Math.min(1, Math.sqrt(this.peaks[i]) * 1.15),
      (i) => (this.segments.some((s) => t2(i) >= s.start && t2(i) <= s.end) ? C.tape : C.muted));
    if (this.done < this.duration) { // not transcribed yet
      ctx.save(); ctx.fillStyle = C.card; ctx.globalAlpha = 0.55;
      ctx.fillRect(xOf(this.done), 0, w - xOf(this.done), this.h); ctx.restore();
    }
    this.words(this.segments, xOf, C);
    this.times(xOf, 0, this.duration, C);
    if (this.playhead != null) {
      ctx.fillStyle = C.ink;
      ctx.fillRect(Math.round(xOf(this.playhead)), 0, 2, this.h - WORDS_H + 2);
    }
  }
}
