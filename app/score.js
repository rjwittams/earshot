// The transcript as a score: every word sits under its own stretch of waveform, so it is plain which sound is
// which word. A word's strip runs from its start to the next word's start and is stretched to the word's
// width; strips of neighbouring words join up, so each line of text reads as one continuous line of audio.
// Pauses longer than REST_S are squeezed to a fixed width and marked with a break (//).
// Live: committed sentences have aligned words. The sentence still being revised has none yet, so its words
// share the uncommitted audio in proportion to their length, drawn faint until they are committed.

const PX_PER_S = 90; // the narrowest a word's audio is drawn; longer words stretch further
const REST_S = 0.6; // pauses longer than this are drawn squeezed
const STRIP_H = 22;

export class Score {
  /** loudness: a Loudness (loudness.js), shared with the other views. */
  constructor(el, { onSeek, loudness } = {}) {
    Object.assign(this, { el, onSeek, L: loudness, systems: new Map(), tails: [], playhead: null, active: null });
    el.classList.add("score");
    document.fonts?.addEventListener("loadingdone", () => this.redrawAll());
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.redrawAll());
  }

  // ---- the words --------------------------------------------------------------------------------------------
  clear() {
    this.el.textContent = "";
    this.systems.clear();
    for (const t of this.tails || []) t.el.remove();
    this.tails = []; this.active = null;
  }

  /**
   * segments: [{start, end, text, words?}], drawn exactly. pending: [{start, end, text, words?}], what live mode
   * is still revising, drawn faint; one without words gets its words spread over [start, end].
   */
  update(segments, pending = []) {
    pending = pending.filter((p) => p?.text?.trim());
    const keep = new Set();
    let prev = null, lastSpk = null;
    for (const s of segments) {
      const spk = this.spk?.active() ? `${this.spk.version()}:${(s.words || []).map((w) => w.speaker ?? "").join(",")}` : "";
      const key = `${s.start}|${s.end}|${s.text}|${s.words?.length || 0}|${spk}`;
      keep.add(key);
      let sys = this.systems.get(key);
      if (!sys) { sys = this.system(s, segments.length > 1 || pending.length > 0); this.systems.set(key, sys); }
      if (sys.el.previousElementSibling !== prev || (!prev && this.el.firstElementChild !== sys.el)) {
        prev ? prev.after(sys.el) : this.el.prepend(sys.el);
      }
      prev = sys.el;
      // a sentence that carries on with the same speaker as the one before doesn't repeat their label
      if (sys.firstChip) sys.firstChip.hidden = sys.firstSpk === lastSpk;
      lastSpk = sys.lastSpk ?? lastSpk;
    }
    for (const [key, sys] of this.systems) if (!keep.has(key)) { sys.el.remove(); this.systems.delete(key); }
    for (const t of this.tails) t.el.remove();
    this.tails = pending.map((p) => this.system(p.words?.length ? p : { ...p, words: spread(p) }, true, true));
    for (const t of this.tails) { prev ? prev.after(t.el) : this.el.prepend(t.el); prev = t.el; }
    this.draw([...this.systems.values(), ...this.tails].filter((s) => !s.drawn));
  }

  system(s, stamp, tentative = false) {
    const el = document.createElement("div");
    el.className = "sys" + (tentative ? " tent" : "");
    if (stamp) {
      const t = document.createElement("span");
      t.className = "ts";
      t.textContent = clock(s.start);
      t.onclick = () => this.onSeek?.(s.start);
      el.append(t);
    }
    const cells = [];
    const text = (s.text || "").normalize("NFKC").trim();
    const words = s.words?.length ? s.words : null;
    if (!words) { // no timings at all: plain text
      const p = document.createElement("span");
      p.className = "plain";
      p.textContent = text;
      el.append(p);
      return { el, cells, drawn: true };
    }
    // Each cell is a word plus whatever follows it up to the next word (punctuation), and the audio from its
    // start to the next word's start.
    // with speakers on, a label where the speaker changes (and at the start of each sentence)
    const showSpk = !tentative && this.spk?.active();
    let prev = null, firstChip = null, firstSpk = null;
    for (const w of labelled(s)) {
      if (showSpk && w.speaker != null && w.speaker !== prev) {
        const chip = this.spk.chip(w.speaker);
        if (!firstChip) { firstChip = chip; firstSpk = w.speaker; }
        el.append(chip);
        prev = w.speaker;
      }
      const cell = this.cell(w, w.label, w.until, tentative);
      if (showSpk && w.speaker != null) cell.speaker = w.speaker;
      cells.push(cell);
      el.append(cell.el);
    }
    return { el, cells, drawn: false, firstChip, firstSpk, lastSpk: prev };
  }

  cell(w, label, until, tentative) {
    const speech = Math.max(0.05, w.end - w.start), pause = Math.max(0, until - w.end);
    const rest = pause > REST_S;
    const el = document.createElement("span");
    el.className = "cell";
    const c = document.createElement("canvas");
    c.setAttribute("aria-hidden", "true");
    const t = document.createElement("span");
    t.className = "t";
    t.textContent = label;
    el.append(c, t);
    el.style.minWidth = `${Math.round((speech + Math.min(pause, REST_S)) * PX_PER_S)}px`;
    if (!tentative) {
      el.title = `${w.start.toFixed(2)}–${w.end.toFixed(2)} s` + (rest ? `, then ${pause.toFixed(1)} s pause` : "");
      el.onclick = () => this.onSeek?.(w.start);
    }
    return { el, c, start: w.start, end: w.end, until, speech, pause, rest, tentative };
  }

  // ---- drawing ----------------------------------------------------------------------------------------------
  colors() {
    const cs = getComputedStyle(this.el), v = (n) => cs.getPropertyValue(n).trim();
    return { tape: v("--tape"), muted: v("--graphite"), rule: v("--rule"), ink: v("--ink") };
  }
  redrawAll() { this.draw([...this.systems.values(), ...this.tails]); }

  draw(systems) {
    if (!systems.length) return;
    const cells = systems.flatMap((s) => s.cells);
    const widths = cells.map((c) => c.el.clientWidth); // one layout pass for all of them
    const C = this.colors(), dpr = devicePixelRatio || 1;
    cells.forEach((cell, i) => {
      cell.w = widths[i];
      cell.c.width = Math.round(cell.w * dpr); cell.c.height = Math.round(STRIP_H * dpr);
      this.paint(cell, C);
    });
    for (const s of systems) s.drawn = true;
  }

  /** t → x inside a cell: speech fills its share, the pause after it is squeezed past REST_S. */
  xMap(cell) {
    const shown = cell.speech + Math.min(cell.pause, REST_S), k = cell.w / shown;
    const sp = cell.speech * k;
    return {
      tOf: (x) => (x <= sp ? cell.start + x / k : cell.end + ((x - sp) / (cell.w - sp || 1)) * cell.pause),
      xOf: (t) => (t <= cell.end ? (t - cell.start) * k : sp + ((t - cell.end) / (cell.pause || 1)) * (cell.w - sp)),
      sp,
    };
  }

  paint(cell, C = this.colors()) {
    const g = cell.c.getContext("2d"), dpr = devicePixelRatio || 1, w = cell.w, mid = STRIP_H / 2, half = mid - 2;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, STRIP_H);
    g.fillStyle = C.rule;
    g.fillRect(0, mid - 0.5, w, 1); // the staff line
    const { tOf, xOf, sp } = this.xMap(cell);
    const top = [];
    for (let x = 0; x <= w; x += 1) top.push(Math.max(0.6, this.L.amp(tOf(x)) * half));
    const shape = () => {
      g.beginPath();
      g.moveTo(0, mid - top[0]);
      top.forEach((a, x) => g.lineTo(x, mid - a));
      for (let x = top.length - 1; x >= 0; x--) g.lineTo(x, mid + top[x]);
      g.closePath();
    };
    const ph = this.playhead;
    const split = ph == null ? w : ph <= cell.start ? 0 : ph >= cell.until ? w : xOf(ph);
    g.save();
    shape();
    g.clip();
    g.fillStyle = cell.tentative ? C.muted : cell.speaker != null ? this.spk.color(this.el, cell.speaker) : C.tape;
    g.globalAlpha = cell.tentative ? 0.45 : 0.9;
    g.fillRect(0, 0, split, STRIP_H);
    g.globalAlpha = 0.3;
    g.fillRect(split, 0, w - split, STRIP_H);
    g.restore();
    g.clearRect(0, 0, 1.5, STRIP_H); // a hairline where the word starts
    if (cell.rest) { // a break mark where the pause was squeezed
      const x = sp + (w - sp) / 2;
      g.strokeStyle = C.muted; g.lineWidth = 1.2;
      g.beginPath();
      for (const dx of [-2.5, 2.5]) { g.moveTo(x + dx - 2, mid + 6); g.lineTo(x + dx + 2, mid - 6); }
      g.stroke();
    }
    if (ph != null && split > 0 && split < w) { g.fillStyle = C.ink; g.fillRect(Math.round(split) - 1, 0, 2, STRIP_H); }
  }

  /** Playback position: repaints only the cells whose state changed. */
  setPlayhead(t) {
    const prev = this.playhead;
    this.playhead = t;
    const C = this.colors();
    let now = null;
    for (const sys of this.systems.values()) for (const cell of sys.cells) {
      const was = prev == null ? -1 : prev < cell.start ? 0 : prev >= cell.until ? 2 : 1;
      const is = t == null ? -1 : t < cell.start ? 0 : t >= cell.until ? 2 : 1;
      if (is === 1) now = cell;
      if (was !== is || is === 1) this.paint(cell, C);
    }
    if (now !== this.active) { this.active?.el.classList.remove("now"); now?.el.classList.add("now"); this.active = now; }
  }
}

/** A segment's timed words with their labels: the word plus any punctuation up to the next word (the first
 * also takes any text before it), and `until`, the next word's start. Words not found in the text are dropped. */
export function labelled(s) {
  const text = (s.text || "").normalize("NFKC").trim(), words = s.words || [];
  let at = 0;
  const found = words.map((w) => { const i = text.indexOf(w.text, at); if (i >= 0) at = i + w.text.length; return i; });
  const first = found.findIndex((i) => i >= 0), out = [];
  for (let k = 0; k < words.length; k++) {
    if (found[k] < 0) continue;
    let next = k + 1;
    while (next < words.length && found[next] < 0) next++;
    const w = words[k];
    out.push({ ...w, label: text.slice(k === first ? 0 : found[k], next < words.length ? found[next] : text.length).trim(),
      until: next < words.length ? words[next].start : Math.max(w.end, s.end ?? w.end) });
  }
  return out;
}

/** Words for a sentence with no timings yet: they share its audio in proportion to their length. */
export function spread(s) {
  const words = (s.text || "").normalize("NFKC").trim().split(/\s+/).filter(Boolean);
  const total = words.reduce((a, w) => a + w.length + 1, 0), span = Math.max(0.1, s.end - s.start);
  let t = s.start;
  return words.map((w) => {
    const d = ((w.length + 1) / total) * span;
    const out = { text: w, start: t, end: t + d * 0.85 };
    t += d;
    return out;
  });
}

const clock = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
