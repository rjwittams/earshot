// A map of the voices in a recording (docs/mockups/speakers-next.html): every phrase that has a voice print is a
// dot, placed so that voices that sound alike sit close together and coloured by who it's labelled as; saved voices
// are stars. One person split in two shows as two colours side by side; a stray phrase is a dot in someone else's
// blob. Point at a dot to see its words, click to play it, drag a loop round some dots to say who said them.
// The placing is a projection of the 256-number prints onto the plane that spreads them most (the first two
// principal components), worked out here: a few thousand points need no GPU.

import { cosine, SUGGEST, Speakers } from "./speakers.ts";
import type { Segment, Word } from "./types.ts";

const DIM = 256;

/** The first two principal components of n rows of dim numbers (each scaled to unit length first): the mean and
 * two axes, so any print can be placed on the same plane. Power iteration, deterministic. */
export function principalPlane(data: Float32Array, n: number, dim = DIM) {
  const rows: Float64Array[] = [];
  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const r = new Float64Array(dim);
    let s = 0;
    for (let j = 0; j < dim; j++) { r[j] = data[i * dim + j]; s += r[j] * r[j]; }
    s = Math.sqrt(s) || 1;
    for (let j = 0; j < dim; j++) { r[j] /= s; mean[j] += r[j] / n; }
    rows.push(r);
  }
  for (const r of rows) for (let j = 0; j < dim; j++) r[j] -= mean[j];
  const axes: Float64Array[] = [];
  for (let a = 0; a < 2; a++) {
    let v = new Float64Array(dim);
    for (let j = 0; j < dim; j++) v[j] = Math.sin(1 + j * (a + 1.618)); // any start not orthogonal to the answer
    for (let it = 0; it < 100; it++) {
      const w = new Float64Array(dim);
      for (const r of rows) {
        let d = 0;
        for (let j = 0; j < dim; j++) d += r[j] * v[j];
        for (let j = 0; j < dim; j++) w[j] += d * r[j];
      }
      for (const u of axes) { let d = 0; for (let j = 0; j < dim; j++) d += w[j] * u[j]; for (let j = 0; j < dim; j++) w[j] -= d * u[j]; }
      let s = 0;
      for (let j = 0; j < dim; j++) s += w[j] * w[j];
      s = Math.sqrt(s);
      if (!s) break;
      let moved = 0;
      for (let j = 0; j < dim; j++) { w[j] /= s; moved += Math.abs(w[j] - v[j]); }
      v = w;
      if (moved < 1e-7) break;
    }
    axes.push(v);
  }
  /** Where a print sits on the plane. */
  const place = (p: ArrayLike<number>): [number, number] => {
    let s = 0;
    for (let j = 0; j < dim; j++) s += p[j] * p[j];
    s = Math.sqrt(s) || 1;
    const out: [number, number] = [0, 0];
    for (let a = 0; a < 2; a++) { let d = 0; for (let j = 0; j < dim; j++) d += (p[j] / s - mean[j]) * axes[a][j]; out[a] = d; }
    return out;
  };
  return { place };
}

export interface VoiceMapHost {
  speakers(): Speakers;
  segments(): readonly Segment[];
  /** a speaker's colour slot (0-5) */
  hue(id: number): number;
  canPlay(): boolean;
  play(t0: number, t1: number): boolean;
  stop(): void;
  /** Who is who changed (words moved to someone else). */
  changed(): void;
}

interface Dot { t0: number; t1: number; x: number; y: number; speaker: number | null; words: Word[] }
interface Star { name: string; x: number; y: number; id: number | null }

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const inside = ([x, y]: [number, number], poly: [number, number][]) => {
  let o = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) o = !o;
  }
  return o;
};

export class VoiceMap {
  host: VoiceMapHost;
  el: HTMLElement;
  cv!: HTMLCanvasElement;
  dots: Dot[] = [];
  stars: Star[] = [];
  hover = -1;
  lasso: [number, number][] | null = null;
  picked: number[] = [];
  playing = -1;
  down: [number, number] | null = null;
  ro: ResizeObserver | null = null;

  constructor(host: VoiceMapHost, el: HTMLElement) {
    this.host = host;
    this.el = el;
  }

  /** Builds the map in its element (again: after a change elsewhere). */
  mount() {
    this.ro?.disconnect();
    this.build();
    const n = this.dots.length;
    this.el.innerHTML = n < 3
      ? `<p class="vm-none">The map needs a few phrases with voice prints. Transcripts made before December 2026 don't keep them: transcribe the recording again with speakers on.</p>`
      : `<div class="vm-wrap"><div><canvas class="vm-map" aria-label="A map of every phrase's voice: ${n} phrases"></canvas>
          <div class="vm-hover">Point at a dot to see what was said. Drag a loop round some to say who said them.</div>
          <div class="vm-ask" hidden></div></div>
        <div class="vm-legend"></div></div>`;
    if (n < 3) return;
    this.cv = this.el.querySelector("canvas")!;
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(this.cv);
    this.cv.addEventListener("pointerdown", (e) => this.pointerDown(e));
    this.cv.addEventListener("pointermove", (e) => this.pointerMove(e));
    this.cv.addEventListener("pointerup", () => this.pointerUp());
    this.cv.addEventListener("pointerleave", () => { if (!this.lasso && this.hover >= 0) { this.hover = -1; this.draw(); this.say(null); } });
    this.el.querySelector(".vm-ask")!.addEventListener("click", (e) => this.answer(e));
    this.legend();
  }
  unmount() { this.ro?.disconnect(); this.ro = null; this.stopClip(); }

  /** The dots (each kept phrase print, with whoever its words are labelled as now) and the stars. */
  build() {
    const sp = this.host.speakers(), spans = sp.phraseSpans, n = spans.length / 2;
    const plane = principalPlane(sp.phraseData, n);
    const words: Word[] = [];
    for (const s of this.host.segments()) for (const w of s.words || []) if (!w.tent) words.push(w);
    words.sort((a, b) => a.start - b.start);
    const first = (t: number) => { let lo = 0, hi = words.length; while (lo < hi) { const m = (lo + hi) >> 1; if (words[m].start < t) lo = m + 1; else hi = m; } return lo; };
    const dots: Dot[] = [];
    for (let i = 0; i < n; i++) {
      const t0 = spans[2 * i], t1 = spans[2 * i + 1], ws: Word[] = [];
      for (let k = first(t0 - 0.06); k < words.length && words[k].start < t1; k++) ws.push(words[k]);
      if (!ws.length) continue; // words since redone or deleted
      const count = new Map<number, number>();
      for (const w of ws) if (w.speaker != null) count.set(w.speaker, (count.get(w.speaker) || 0) + 1);
      const speaker = [...count].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
      const [x, y] = plane.place(sp.phraseData.subarray(i * DIM, (i + 1) * DIM));
      dots.push({ t0, t1, x, y, speaker, words: ws });
    }
    // saved voices that sound like someone here (the rest would only crowd the edges)
    const stars: Star[] = [];
    const here = new Map(sp.clusters.flatMap((c, i) => (c.name && c.merged == null && c.under == null ? [[c.name, i] as const] : [])));
    for (const v of n ? Speakers.saved() : []) {
      for (const p of v.prints) {
        const near = sp.clusters.some((c) => c.merged == null && c.n > 0 && cosine(p.print, unitOf(c.sum)) >= SUGGEST);
        if (!near && !here.has(v.name)) continue;
        const [x, y] = plane.place(p.print);
        stars.push({ name: v.name, x, y, id: here.get(v.name) ?? null });
      }
    }
    // to 0-1 with a margin, the same scale both ways so distances mean the same across and down
    const all = [...dots, ...stars];
    const xs = all.map((d) => d.x), ys = all.map((d) => d.y);
    const x0 = Math.min(...xs), y0 = Math.min(...ys), span = Math.max(Math.max(...xs) - x0, Math.max(...ys) - y0) || 1;
    const cx = (Math.max(...xs) + x0) / 2, cy = (Math.max(...ys) + y0) / 2;
    for (const d of all) { d.x = 0.5 + (0.9 * (d.x - cx)) / span; d.y = 0.5 + (0.9 * (d.y - cy)) / span; }
    this.dots = dots;
    this.stars = stars;
    this.hover = -1;
    this.picked = [];
  }

  /** canvas pixels of a 0-1 point: the plane fills the shorter side, centred */
  px(x: number, y: number): [number, number] {
    const W = this.cv.width, H = this.cv.height, s = Math.min(W, H);
    return [(W - s) / 2 + x * s, (H - s) / 2 + y * s];
  }
  colour(id: number | null) {
    const cs = getComputedStyle(this.el);
    return cs.getPropertyValue(id == null ? "--graphite" : `--spk${this.host.hue(id)}`).trim();
  }
  draw() {
    const cv = this.cv;
    if (!cv?.isConnected) return;
    const dpr = devicePixelRatio || 1, r = cv.getBoundingClientRect();
    if (cv.width !== Math.round(r.width * dpr) || cv.height !== Math.round(r.height * dpr)) { cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr); }
    const g = cv.getContext("2d")!, cs = getComputedStyle(this.el), v = (n: string) => cs.getPropertyValue(n).trim();
    g.clearRect(0, 0, cv.width, cv.height);
    const rad = Math.max(2.5, Math.min(4.5, 900 / Math.sqrt(this.dots.length + 1) / 10)) * dpr;
    const colours = new Map<number | null, string>();
    const col = (id: number | null) => { if (!colours.has(id)) colours.set(id, this.colour(id)); return colours.get(id)!; };
    // the most talked first, so a stray phrase shows on top of the blob it sits in
    const count = new Map<number | null, number>();
    for (const d of this.dots) count.set(d.speaker, (count.get(d.speaker) || 0) + 1);
    const order = this.dots.map((_, i) => i).sort((a, b) => (count.get(this.dots[b].speaker) || 0) - (count.get(this.dots[a].speaker) || 0));
    for (const i of order) {
      const d = this.dots[i], [x, y] = this.px(d.x, d.y);
      g.globalAlpha = this.picked.length && !this.picked.includes(i) ? 0.2 : 0.75;
      g.fillStyle = col(d.speaker == null ? null : this.host.speakers().personOf(d.speaker));
      g.beginPath(); g.arc(x, y, i === this.hover || i === this.playing ? rad * 1.7 : rad, 0, 7); g.fill();
      if (this.picked.includes(i) || i === this.playing) { g.globalAlpha = 1; g.strokeStyle = v("--ink"); g.lineWidth = 1.5 * dpr; g.stroke(); }
    }
    g.globalAlpha = 1;
    g.font = `600 ${12 * dpr}px ${cs.fontFamily}`;
    for (const s of this.stars) {
      const [x, y] = this.px(s.x, s.y);
      g.fillStyle = col(s.id == null ? null : this.host.speakers().personOf(s.id)); g.strokeStyle = v("--card"); g.lineWidth = 2.5 * dpr;
      g.beginPath();
      for (let k = 0; k < 10; k++) { const rr = (k % 2 ? 4 : 10) * dpr, a = -Math.PI / 2 + (k * Math.PI) / 5; g.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
      g.closePath(); g.stroke(); g.fill();
      g.lineWidth = 4 * dpr; g.strokeText(s.name, x + 12 * dpr, y - 6 * dpr);
      g.fillStyle = v("--ink"); g.fillText(s.name, x + 12 * dpr, y - 6 * dpr);
    }
    if (this.lasso) {
      g.strokeStyle = v("--tape"); g.setLineDash([6 * dpr, 5 * dpr]); g.lineWidth = 2 * dpr;
      g.beginPath(); for (const [x, y] of this.lasso) g.lineTo(x, y); g.stroke(); g.setLineDash([]);
    }
  }
  at(e: PointerEvent): [number, number] {
    const r = this.cv.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * this.cv.width, ((e.clientY - r.top) / r.height) * this.cv.height];
  }
  nearest(q: [number, number]) {
    let best = -1, bd = (12 * (devicePixelRatio || 1)) ** 2;
    this.dots.forEach((d, i) => { const [x, y] = this.px(d.x, d.y), dd = (x - q[0]) ** 2 + (y - q[1]) ** 2; if (dd < bd) { bd = dd; best = i; } });
    return best;
  }
  pointerDown(e: PointerEvent) {
    if (e.button !== 0) return;
    this.down = this.at(e);
    this.lasso = [this.down];
    this.cv.setPointerCapture(e.pointerId);
  }
  pointerMove(e: PointerEvent) {
    const q = this.at(e);
    if (this.lasso) {
      if (this.lasso.length === 1 && this.down && Math.hypot(q[0] - this.down[0], q[1] - this.down[1]) < 6) return; // a click, so far
      if (this.lasso.length === 1) { this.picked = []; this.ask(); }
      this.lasso.push(q);
      this.draw();
      return;
    }
    const best = this.nearest(q);
    if (best === this.hover) return;
    this.hover = best;
    this.cv.style.cursor = best >= 0 && this.host.canPlay() ? "pointer" : "crosshair";
    this.draw();
    this.say(best);
  }
  pointerUp() {
    const lasso = this.lasso;
    this.lasso = null;
    if (!lasso) return;
    if (lasso.length < 5) { // a click: play the dot under it
      const i = this.down ? this.nearest(this.down) : -1;
      this.down = null;
      if (i >= 0) this.play(i);
      this.draw();
      return;
    }
    this.down = null;
    this.picked = this.dots.flatMap((d, i) => (inside(this.px(d.x, d.y), lasso) ? [i] : []));
    this.draw();
    this.ask();
  }
  say(i: number | null) {
    const el = this.el.querySelector<HTMLElement>(".vm-hover");
    if (!el) return;
    if (i == null || i < 0) { el.textContent = "Point at a dot to see what was said. Drag a loop round some to say who said them."; return; }
    const d = this.dots[i], sp = this.host.speakers();
    el.innerHTML = `<b style="color:${this.colour(d.speaker == null ? null : sp.personOf(d.speaker))}">${esc(d.speaker == null ? "No one yet" : sp.partName(d.speaker))}</b>, ${clock(d.t0)}: <q>${esc(d.words.map((w) => w.text.trim()).join(" "))}</q>${this.host.canPlay() ? " · click to play" : ""}`;
  }
  play(i: number) {
    const was = this.playing;
    this.stopClip();
    if (was === i || !this.host.canPlay()) return;
    const d = this.dots[i];
    if (!this.host.play(Math.max(0, d.t0 - 0.1), d.t1 + 0.2)) return;
    this.playing = i;
    this.draw();
  }
  stopClip() {
    if (this.playing < 0) return;
    this.playing = -1;
    this.host.stop();
    if (this.cv) this.draw();
  }
  /** Who said the phrases in the loop: everyone here, the people first. */
  ask() {
    const box = this.el.querySelector<HTMLElement>(".vm-ask")!;
    if (!this.picked.length) { box.hidden = true; return; }
    const sp = this.host.speakers(), ids = this.order().map((r) => r.id);
    box.hidden = false;
    box.innerHTML = `<span>${this.picked.length} ${this.picked.length === 1 ? "phrase" : "phrases"}: who said ${this.picked.length === 1 ? "it" : "them"}?</span>`
      + ids.map((i) => `<button type="button" class="wk-opt" data-to="${i}" style="border-color:var(--spk${this.host.hue(i)})">${esc(sp.partName(i))}</button>`).join("")
      + `<button type="button" class="btn quiet small" data-x>Cancel</button>`;
  }
  answer(e: Event) {
    const b = (e.target as Element).closest<HTMLButtonElement>("button");
    if (!b) return;
    if (b.dataset.to != null) {
      const to = +b.dataset.to;
      for (const i of this.picked) { for (const w of this.dots[i].words) w.speaker = to; this.dots[i].speaker = to; }
      this.host.changed();
      this.legend();
    }
    this.picked = [];
    this.ask();
    this.draw();
  }
  /** Everyone with dots, each unnamed speaker straight after whoever they sound most like (likely splits sit
   * together), parts under their person. */
  order() {
    const sp = this.host.speakers(), count = new Map<number, number>();
    for (const d of this.dots) if (d.speaker != null) count.set(d.speaker, (count.get(d.speaker) || 0) + 1);
    const ids = sp.clusters.flatMap((c, i) => (c.merged == null && (count.has(i) || sp.kids(i).length) ? [i] : []));
    const near = new Map<number, number>(); // speaker -> the one they sound most like, for the unnamed
    for (const i of ids) {
      const c = sp.clusters[i];
      if (c.under != null || sp.named(i) || sp.kids(i).length) continue;
      const g = sp.bestGuess(i);
      if (g?.clear && g.top.id != null && ids.includes(g.top.id) && near.get(g.top.id) !== i) near.set(i, g.top.id);
    }
    const tops = ids.filter((i) => sp.clusters[i].under == null && !near.has(i)).sort((a, b) => (count.get(b) || 0) - (count.get(a) || 0));
    const rows: { id: number; depth: number; like: number | null }[] = [];
    const add = (i: number, depth: number) => {
      rows.push({ id: i, depth, like: near.get(i) ?? null });
      for (const k of sp.kids(i)) if (ids.includes(k)) add(k, depth + 1);
      for (const [k, to] of near) if (to === i) add(k, depth + 1);
    };
    for (const i of tops) add(i, 0);
    for (const i of ids) if (!rows.some((r) => r.id === i)) add(i, 0); // anything left (a loop of likenesses)
    return rows.map((r) => ({ ...r, n: count.get(r.id) || 0 }));
  }
  legend() {
    const sp = this.host.speakers(), el = this.el.querySelector<HTMLElement>(".vm-legend");
    if (!el) return;
    el.innerHTML = `<h5>Most alike, together</h5>` + this.order().map((r) => {
      const c = sp.clusters[r.id], what = c.under != null ? (c.as === "voice" ? "doing a voice" : "same person") : r.like != null ? `sounds like ${sp.nameOf(r.like)}` : "";
      return `<div class="vm-li" style="--d:${r.depth}"><i style="background:var(--spk${this.host.hue(r.id)})"></i><span>${esc(sp.partName(r.id))}${what ? ` <small>${esc(what)}</small>` : ""}</span><small>${r.n}</small></div>`;
    }).join("");
  }
}

function unitOf(v: Float32Array) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  return Array.from(v, (x) => x / s);
}
