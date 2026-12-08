// The transcript on a fixed time scale: the waveform wraps into rows of equal duration, like lines of text,
// and each word sits at its start time, on a second or third line where words would collide. Nothing about
// the audio moves as the recognizer revises; the words do. In live mode a tentative word glides to where it
// lands once committed. Rows with no words are folded into a single "no speech" line.

import { labelled, spread } from "./score.js";

const STRIP_H = 36, RULER_H = 11, LINE_H = 21, ROW_GAP = 12, GAP_H = 22, MAX_LANES = 3, SPK_H = 24;

export class Timeline {
  constructor(el, { onSeek, loudness } = {}) {
    Object.assign(this, { el, onSeek, L: loudness, segments: [], pending: [], words: new Map(), rows: [],
      canvases: new Map(), playhead: null, hover: null, liveMode: false, painted: 0 });
    el.classList.add("timeline");
    this.measure = document.createElement("canvas").getContext("2d");
    this.widths = new Map();
    new ResizeObserver(() => { if (this.el.clientWidth !== this.W) this.layout(); }).observe(el);
    document.fonts?.addEventListener("loadingdone", () => { this.widths.clear(); this.layout(); });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.paintAll());
  }

  /** Squeeze words onto one line per row instead of stacking them where they collide. */
  setFit(on) { this.fit = on; this.layout(); }

  clear() {
    this.el.textContent = "";
    Object.assign(this, { segments: [], pending: [], rows: [], hover: null, playhead: null });
    this.words.clear(); this.canvases.clear(); this.spkSig = null;
    this.el.style.height = "";
  }
  live(on) {
    this.liveMode = on;
    if (!on) return;
    const loop = () => {
      if (!this.liveMode) return;
      const d = this.L.duration;
      if (d !== this.painted) { // the audio grew: extend the rows, repaint the one being written
        if (Math.floor(d / this.rowDur) !== Math.floor(this.painted / this.rowDur)) this.layout();
        else this.paintAt(d);
        this.painted = d;
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  /** segments: [{start, end, text, words}]; pending: the same, still being revised (drawn faint; one without
   * words gets them spread over its span). */
  update(segments, pending = []) {
    this.segments = segments;
    this.pending = pending.filter((p) => p?.text?.trim());
    this.layout();
  }

  // ---- layout -----------------------------------------------------------------------------------------------
  width(text) {
    let w = this.widths.get(text);
    if (w == null) {
      const cs = getComputedStyle(this.el);
      this.measure.font = `${cs.getPropertyValue("--tl-font-size") || "15px"} ${cs.fontFamily}`;
      w = this.measure.measureText(text).width;
      this.widths.set(text, w);
    }
    return w;
  }

  layout() {
    const W = (this.W = this.el.clientWidth);
    if (!W) return;
    // stacked: ~7 s a row on a laptop, ~5 s on a phone. squeezed: one line of words, so a larger scale
    this.pps = this.fit ? Math.min(170, Math.max(80, W / 5)) : Math.min(120, Math.max(55, W / 7));
    // squeezed rows keep a margin each side, so a word near the end of a row can run on rather than be crushed
    this.G = this.fit ? Math.round(Math.min(64, Math.max(32, W * 0.06))) : 0;
    this.rowDur = (W - 2 * this.G) / this.pps;
    const list = [];
    this.segments.forEach((s, i) => {
      const ws = s.words?.length ? labelled(s) : spread(s).map((w) => ({ ...w, label: w.text, tent: true }));
      ws.forEach((w, k) => list.push({ key: `${i}:${k}:${w.label}`, label: w.label, start: w.start, end: w.end, tent: !!w.tent, speaker: w.speaker }));
    });
    this.pending.forEach((p, i) => {
      const ws = p.words?.length ? labelled(p) : spread(p).map((w) => ({ ...w, label: w.text }));
      ws.forEach((w, k) => list.push({ key: `p${i}:${k}:${w.label}`, label: w.label, start: w.start, end: w.end, tent: true, speaker: w.speaker, guess: !!w.guess }));
    });
    list.sort((a, b) => a.start - b.start);
    list.forEach((w, i) => (w.until = list[i + 1]?.start ?? w.end + 0.3));
    // speakers: turns of consecutive committed words by one speaker, drawn on a lane above each row's waveform
    const spkOn = !!this.spk?.active();
    this.spkSpans = [];
    this.turns = [];
    for (const w of list) {
      if (!spkOn || w.speaker == null || (w.tent && !w.guess)) continue;
      if (!w.tent) this.spkSpans.push([w.start, w.until, this.spk.color(this.el, w.speaker)]);
      const last = this.turns.at(-1);
      if (last?.speaker === w.speaker) last.end = w.end;
      else this.turns.push({ speaker: w.speaker, start: w.start, end: w.end, guess: w.guess });
    }
    this.list = list;
    const extent = Math.max(this.L.duration, list.at(-1)?.end || 0, 0.1);
    const nRows = Math.ceil(extent / this.rowDur);

    // place words in rows and lanes
    const byRow = Array.from({ length: nRows }, () => []);
    for (const w of list) byRow[Math.min(nRows - 1, Math.floor(w.start / this.rowDur))].push(w);
    const rows = [];
    let y = 0, emptyFrom = null;
    const closeGap = (to) => {
      if (emptyFrom == null) return;
      rows.push({ gap: true, from: emptyFrom * this.rowDur, to: to * this.rowDur, y });
      y += GAP_H; emptyFrom = null;
    };
    for (let r = 0; r < nRows; r++) {
      const ws = byRow[r], last = r === nRows - 1;
      if (!ws.length && !last) { if (emptyFrom == null) emptyFrom = r; continue; }
      closeGap(r);
      const t0 = r * this.rowDur, ends = [], top = y;
      if (spkOn) y += SPK_H;
      for (const w of ws) {
        const width = this.width(w.label);
        let x = Math.max(0, this.G + (w.start - t0) * this.pps);
        if (this.fit) { // one line: squeeze a word into the time before the next one starts (or the margin ends)
          const room = Math.min((w.until - w.start) * this.pps, W - x) - 5;
          const scale = width > room ? Math.max(0.45, room / width) : 1;
          if (x + width * scale > W) x = Math.max(0, W - width * scale);
          ends[0] = x + width * scale;
          Object.assign(w, { x, y: y + STRIP_H + 3, row: r, lane: 0, scale, sound: (w.end - w.start) * this.pps });
          continue;
        }
        if (x + width > W) x = Math.max(0, W - width);
        let lane = ends.findIndex((e) => e + 6 <= x);
        if (lane < 0 && ends.length < MAX_LANES) lane = ends.length;
        if (lane < 0) { // all lanes busy: the one that frees up first, pushed right
          lane = ends.indexOf(Math.min(...ends));
          x = Math.min(ends[lane] + 6, Math.max(0, W - width));
        }
        ends[lane] = x + width;
        Object.assign(w, { x, y: y + STRIP_H + 3 + lane * LINE_H, row: r, lane, scale: 1, sound: 0 });
      }
      rows.push({ r, t0, y, top, lanes: ends.length, words: ws });
      y += STRIP_H + 3 + Math.max(1, ends.length) * LINE_H + ROW_GAP;
    }
    this.rows = rows;
    this.el.style.height = `${y}px`;
    this.place(list);
    this.paintAll();
  }

  /** Move word elements to their places, reusing an element of the same text where the key changed (a
   * tentative word that has just been committed glides instead of popping). */
  place(list) {
    const old = this.words, next = new Map(), spare = [];
    for (const [k, el] of old) if (!list.some((w) => w.key === k)) spare.push(el);
    for (const w of list) {
      let el = old.get(w.key);
      if (!el) {
        const i = spare.findIndex((e) => e._label === w.label);
        if (i >= 0) [el] = spare.splice(i, 1);
      }
      if (!el) {
        el = document.createElement("span");
        el.className = "tl-w enter";
        el._label = null;
        el.style.transform = `translate(${w.x}px, ${w.y + 6}px)`;
        this.el.append(el);
        requestAnimationFrame(() => el.classList.remove("enter"));
      }
      if (el._label !== w.label) { el.textContent = w.label; el._label = w.label; }
      el.classList.toggle("tent", w.tent);
      el.style.setProperty("--lane", w.lane);
      el.style.transform = `translate(${w.x}px, ${w.y}px) scaleX(${w.scale})`;
      el.style.setProperty("--sound", `${w.sound / w.scale}px`);
      el.onclick = w.tent ? null : () => this.onSeek?.(w.start);
      el.onmouseenter = () => { this.hover = [w.start, w.end]; this.paintAt(w.start); };
      el.onmouseleave = () => { this.hover = null; this.paintAt(w.start); };
      el.title = w.tent ? "" : `${w.start.toFixed(2)}–${w.end.toFixed(2)} s`;
      el._w = w;
      next.set(w.key, el);
    }
    for (const el of spare) el.remove();
    this.words = next;
    this.placeSpeakers();
    // gap labels
    this.el.querySelectorAll(".tl-gap").forEach((e) => e.remove());
    for (const g of this.rows.filter((r) => r.gap)) {
      const e = document.createElement("div");
      e.className = "tl-gap";
      e.style.top = `${g.y}px`;
      e.textContent = `${clock(g.from)}–${clock(g.to)}, no words`;
      this.el.append(e);
    }
  }

  /** The speaker lane above each row: a chip where a turn starts (a faded one at the left when a row opens
   * mid-turn) and a bar in the speaker's colour for as long as they talk. Rebuilt only when it changes, so a
   * chip being renamed survives live updates. */
  placeSpeakers() {
    const items = [];
    if (this.spk?.active()) {
      const G = this.G, pps = this.pps, W = this.W;
      for (const row of this.rows) {
        if (row.gap) continue;
        const t1 = row.t0 + this.rowDur, xOf = (t) => G + (t - row.t0) * pps;
        let chipEnd = -Infinity;
        for (const tn of this.turns) {
          if (tn.end <= row.t0 || tn.start >= t1) continue;
          const x0 = xOf(Math.max(tn.start, row.t0)), x1 = Math.min(W, xOf(Math.min(tn.end, t1)));
          items.push({ bar: true, x: x0, w: Math.max(2, x1 - x0), y: row.top + 9, id: tn.speaker, guess: tn.guess });
          const cont = tn.start < row.t0;
          const name = this.spk.name(tn.speaker), cw = this.width(name) * 0.8 + 18;
          let x = Math.min(x0, W - cw);
          if (x < chipEnd + 4) { if (cont) continue; x = chipEnd + 4; } // a continuation chip gives way
          chipEnd = x + cw;
          items.push({ chip: true, cont, x, y: row.top, id: tn.speaker, guess: tn.guess });
        }
      }
    }
    const sig = `${this.spk?.version?.() ?? 0}|${this.W}|` + items.map((i) => `${i.bar ? "b" : i.cont ? "c" : "s"}${i.guess ? "?" : ""}${i.id}@${i.x | 0},${i.y}${i.bar ? `+${i.w | 0}` : ""}`).join(";");
    if (sig === this.spkSig) return;
    this.spkSig = sig;
    this.el.querySelectorAll(".tl-turn, .tl-spk").forEach((e) => e.remove());
    for (const i of items) {
      let e;
      if (i.bar) {
        e = document.createElement("div");
        e.className = i.guess ? "tl-turn guess" : "tl-turn";
        e.style.width = `${i.w}px`;
        e.style.setProperty("--c", `var(--spk${i.id % 6})`);
      } else {
        e = this.spk.chip(i.id);
        e.classList.add("tl-spk");
        if (i.guess) { e.classList.add("guess"); e.title = `Early guess, checked when the sentence is done. ${e.title}`; }
        if (i.cont) { e.classList.add("cont"); e.title = `${this.spk.name(i.id)}, continued. ${e.title}`; }
      }
      e.style.transform = `translate(${i.x}px, ${i.y}px)`;
      this.el.append(e);
    }
  }

  // ---- painting ---------------------------------------------------------------------------------------------
  colors() {
    const cs = getComputedStyle(this.el), v = (n) => cs.getPropertyValue(n).trim();
    return { tape: v("--tape"), soft: v("--tape-soft"), muted: v("--graphite"), rule: v("--rule"), ink: v("--ink"), signal: v("--signal") };
  }
  paintAll() {
    const C = this.colors(), live = new Set();
    for (const row of this.rows) if (!row.gap) { this.paint(row, C); live.add(row.r); }
    for (const [r, c] of this.canvases) if (!live.has(r)) { c.remove(); this.canvases.delete(r); }
  }
  paintAt(t) {
    const m = (this.G || 0) / this.pps;
    const hit = this.rows.filter((x) => !x.gap && t >= x.t0 - m && t < x.t0 + this.rowDur + m);
    if (!hit.length && this.rows.at(-1) && !this.rows.at(-1).gap) hit.push(this.rows.at(-1));
    for (const row of hit) this.paint(row);
  }

  paint(row, C = this.colors()) {
    let c = this.canvases.get(row.r);
    if (!c) {
      c = document.createElement("canvas");
      c.className = "tl-strip";
      c.onpointerdown = (e) => this.onSeek?.(Math.max(0, row.t0 + (e.offsetX - this.G) / this.pps));
      this.el.prepend(c);
      this.canvases.set(row.r, c);
    }
    const dpr = devicePixelRatio || 1, W = this.W;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(STRIP_H * dpr); }
    c.style.transform = `translateY(${row.y}px)`;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, STRIP_H);
    const half = (STRIP_H - RULER_H - 6) / 2, mid = RULER_H + 1 + half, t0 = row.t0, t1 = t0 + this.rowDur;
    const pps = this.pps, G = this.G, xOf = (t) => G + (t - t0) * pps;
    // the row's own time is drawn between the margins; the margins repeat the neighbouring rows' audio, faint
    const from = Math.max(0, t0 - G / pps), to = Math.min(this.L.duration, t1 + G / pps);
    const spans = this.segments.map((s) => [s.start, s.end, s.words?.length ? 0 : 1]);
    for (const p of this.pending) spans.push([p.start, p.end, 1]);
    if (this.hover && this.hover[1] > from && this.hover[0] < to) {
      g.fillStyle = C.soft;
      g.fillRect(xOf(this.hover[0]), RULER_H, (this.hover[1] - this.hover[0]) * pps, STRIP_H - RULER_H);
    }
    g.fillStyle = C.rule;
    g.fillRect(xOf(from), mid - 0.5, Math.max(0, xOf(to) - xOf(from)), 1);
    const ph = this.playhead == null ? Infinity : xOf(this.playhead);
    for (let x = Math.floor(xOf(from)); x < xOf(to); x++) {
      const t = t0 + (x + 0.5 - G) / pps;
      const sp = spans.find((s) => t >= s[0] && t <= s[1]);
      const a = Math.max(0.5, this.L.amp(t) * half);
      const margin = t < t0 || t >= t1;
      const who = sp && !sp[2] ? this.spkSpans?.find((x) => t >= x[0] && t < x[1]) : null;
      g.fillStyle = !sp ? C.muted : sp[2] ? C.muted : who ? who[2] : C.tape;
      g.globalAlpha = (!sp ? 0.35 : sp[2] ? 0.55 : 0.9) * (margin ? 0.3 : x > ph ? 0.4 : 1);
      g.fillRect(x, mid - a, 1, a * 2);
    }
    g.globalAlpha = 1;
    // a tick where each word starts, the words hang from these
    for (const w of row.words) {
      g.fillStyle = w.tent ? C.muted : C.ink;
      g.fillRect(Math.round(xOf(w.start)), STRIP_H - 5, 1, 5);
    }
    // seconds along the top, the row's start time at its left
    g.fillStyle = C.muted;
    g.font = `10px ${getComputedStyle(this.el).fontFamily}`;
    const label = clock(t0), lw = g.measureText(label).width + 6;
    g.fillText(label, 0, 8);
    for (let s = Math.ceil(t0); s < t1; s++) if (xOf(s) > lw) g.fillRect(xOf(s), s % 5 ? 6 : 3, 1, s % 5 ? 3 : 6);
    if (this.playhead != null && this.playhead >= t0 && this.playhead < t1) { g.fillStyle = C.ink; g.fillRect(Math.round(ph) - 1, RULER_H, 2, STRIP_H - RULER_H); }
    if (this.liveMode && this.L.duration >= t0 && this.L.duration < t1) {
      g.fillStyle = C.signal;
      g.beginPath(); g.arc(Math.min(W - 4, xOf(this.L.duration) + 4), mid, 3.5, 0, Math.PI * 2); g.fill();
    }
  }

  setPlayhead(t) {
    const prev = this.playhead;
    this.playhead = t;
    if (prev != null) this.paintAt(prev);
    if (t != null) this.paintAt(t);
    for (const el of this.words.values()) el.classList.toggle("now", t != null && !el._w.tent && t >= el._w.start && t < el._w.end);
  }
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
