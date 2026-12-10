// Who's who: one card that steps through the speakers of a recording, biggest first (docs/mockups/voices.html).
// Each step shows where the speaker talks across the recording and a few short clips of them to play, then asks who
// they are: confirm the name a saved voice gave them, type one, pick a suggestion (a saved voice, or another
// speaker here who sounds close: the same person), or say they're someone doing a voice. Speakers can also be
// dragged onto each other, which asks which of the two it is. A clip that's someone else's moves to whoever said it.
// Everything applies at once and can be undone (× in the tree); the card only reads and writes through Speakers.

import { Speakers, type Suggestion } from "./speakers.ts";
import { VoiceMap } from "./voicemap.ts";
import type { Segment, Word } from "./types.ts";

export interface WalkHost {
  speakers(): Speakers | null;
  segments(): readonly Segment[];
  duration(): number;
  /** whether clips can be played now */
  canPlay(): boolean;
  /** Plays t0-t1 of the recording; false if there's nothing to play. */
  play(t0: number, t1: number): boolean;
  stop(): void;
  /** where playback is (s), or null when stopped */
  playing(): number | null;
  /** Who is who changed: redraw and keep. */
  changed(): void;
  /** Words said by speaker `from` are now `to`'s (two speakers given one name). */
  relabel(from: number, to: number): void;
}

/** A run of words by one speaker. */
interface Turn { id: number; start: number; end: number; words: Word[] }

const PLAY = '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M3 1.5v11l9-5.5z" fill="currentColor"/></svg>';
const STOP = '<svg viewBox="0 0 14 14" aria-hidden="true"><rect x="3" y="3" width="8" height="8" fill="currentColor"/></svg>';
const CLIP_S = 10, CLIPS = 3;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export class Walk {
  dlg: HTMLDialogElement;
  host: WalkHost;
  at = 0;
  /** the turns behind each clip shown, per speaker */
  shown = new Map<number, Turn[]>();
  /** a drop (or Doing a voice…) waiting for which of the two it is */
  asking: { from: number; to: number } | null = null;
  /** what the step's lower half shows instead of naming */
  mode: "name" | "voiceof" | "rejected" | null = null;
  /** the clip whose owner is being picked (Not them) */
  moving: number | null = null;
  playingClip: number | null = null;
  dragging: number | null = null;
  note = "";
  raf = 0;
  /** stepping through the speakers, or the map of every phrase's voice (voicemap.ts) */
  view: "steps" | "map" = "steps";
  map: VoiceMap | null = null;

  constructor(host: WalkHost) {
    this.host = host;
    this.dlg = document.createElement("dialog");
    this.dlg.className = "walk";
    this.dlg.setAttribute("aria-label", "Who's who");
    document.body.append(this.dlg);
    this.dlg.addEventListener("click", (e) => this.click(e));
    this.dlg.addEventListener("keydown", (e) => this.key(e));
    this.dlg.addEventListener("close", () => { this.stop(); this.map?.unmount(); });
    this.dlg.addEventListener("change", (e) => { // a part's note
      const el = e.target as HTMLInputElement;
      if (el.dataset.note == null) return;
      this.sp.setNote(+el.dataset.note, el.value);
      this.host.changed();
    });
    this.dlg.addEventListener("dragstart", (e) => {
      const c = (e.target as Element).closest<HTMLElement>("[data-drag]");
      if (!c) return;
      this.dragging = +c.dataset.drag!;
      e.dataTransfer!.setData("text/plain", c.textContent || "");
      e.dataTransfer!.effectAllowed = "move";
    });
    this.dlg.addEventListener("dragover", (e) => {
      const g = (e.target as Element).closest<HTMLElement>("[data-drop]");
      if (!g || this.dragging == null || +g.dataset.drop! === this.dragging) return;
      e.preventDefault();
      for (const x of this.dlg.querySelectorAll(".wk-grp.over")) if (x !== g) x.classList.remove("over");
      g.classList.add("over");
    });
    this.dlg.addEventListener("dragleave", (e) => {
      const g = (e.target as Element).closest<HTMLElement>("[data-drop]");
      if (g && !g.contains(e.relatedTarget as Node)) g.classList.remove("over");
    });
    this.dlg.addEventListener("drop", (e) => {
      const g = (e.target as Element).closest<HTMLElement>("[data-drop]");
      if (!g || this.dragging == null) return;
      e.preventDefault();
      const to = +g.dataset.drop!;
      if (to !== this.dragging) { this.asking = { from: this.dragging, to }; this.at = this.dragging; this.render(); this.dlg.querySelector<HTMLInputElement>("#wkChr")?.focus(); }
      this.dragging = null;
    });
    this.dlg.addEventListener("dragend", () => { this.dragging = null; for (const x of this.dlg.querySelectorAll(".wk-grp.over")) x.classList.remove("over"); });
  }

  get sp() { return this.host.speakers()!; }

  /** Opens the card, at speaker `id` (else the first not yet decided). */
  open(id?: number) {
    if (!this.host.speakers()) return;
    const steps = this.steps();
    if (!steps.length) return;
    this.at = id != null && steps.includes(id) ? id : steps.find((i) => !this.decided(i)) ?? steps[0];
    this.reset();
    this.note = "";
    this.render();
    if (!this.dlg.open) this.dlg.showModal();
    this.dlg.querySelector<HTMLElement>(".wk-chip[aria-current]")?.focus();
  }
  reset() { this.asking = null; this.mode = null; this.moving = null; this.stop(); }

  /** Every turn, in order. */
  turns(): Turn[] {
    const out: Turn[] = [];
    for (const s of this.host.segments()) for (const w of s.words || []) {
      if (w.speaker == null || w.tent) continue;
      const last = out.at(-1);
      if (last && last.id === w.speaker && w.start - last.end < 2) { last.end = w.end; last.words.push(w); }
      else out.push({ id: w.speaker, start: w.start, end: w.end, words: [w] });
    }
    return out;
  }
  /** The speakers to step through: anyone with words (or with someone under them), most talk first. */
  steps() {
    const talk = new Map<number, number>();
    for (const t of this.turns()) talk.set(t.id, (talk.get(t.id) || 0) + t.end - t.start);
    const sp = this.sp;
    return sp.clusters.flatMap((c, i) => (c.merged == null && (talk.has(i) || sp.kids(i).length) ? [i] : []))
      .sort((a, b) => (talk.get(b) || 0) - (talk.get(a) || 0));
  }
  /** Whether someone said who a speaker is (a name recognised from a saved voice still wants confirming). */
  decided(i: number) { const c = this.sp.clusters[i]; return !!c && !c.auto && (!!c.name || c.under != null || !!c.seeded); }
  hue(i: number) { return this.sp.personOf(i) % 6; }

  /** The clips for a speaker: their longest turn, their first, then others at random (Another clip). */
  clips(id: number, all: Turn[]) {
    const mine = all.filter((t) => t.id === id);
    let shown = (this.shown.get(id) || []).filter((t) => mine.some((m) => m.start === t.start));
    if (!shown.length && mine.length) {
      const longest = mine.reduce((a, b) => (b.end - b.start > a.end - a.start ? b : a));
      shown = [longest];
      if (mine[0] !== longest) shown.push(mine[0]);
    }
    while (shown.length < CLIPS && shown.length < mine.length) {
      const left = mine.filter((t) => !shown.some((s) => s.start === t.start));
      shown.push(left[Math.floor(Math.random() * left.length)]);
    }
    // fresh copies (the words may have moved since)
    shown = shown.map((t) => mine.find((m) => m.start === t.start)!).filter(Boolean);
    this.shown.set(id, shown);
    return shown;
  }
  another() {
    const id = this.at, mine = this.turns().filter((t) => t.id === id), shown = this.shown.get(id) || [];
    const left = mine.filter((t) => !shown.some((s) => s.start === t.start));
    if (!left.length) { this.say("That's every turn they have."); return; }
    shown.push(left[Math.floor(Math.random() * left.length)]);
    if (shown.length > CLIPS) shown.shift();
    this.render();
  }

  chip(i: number, label: string) {
    return `<button type="button" class="wk-chip${this.decided(i) ? " done" : ""}" style="--c:var(--spk${this.hue(i)})"${i === this.at ? ' aria-current="step"' : ""} data-go="${i}" draggable="true" data-drag="${i}"><i></i>${esc(label)}</button>`;
  }
  tree(steps: number[]) {
    const sp = this.sp;
    const kidLabel = (k: number) => { const c = sp.clusters[k]; return c.as === "voice" ? `as ${c.character || "a voice"}` : sp.partName(k); };
    const note = (k: number) => sp.clusters[k].as === "same" ? `<input class="wk-note" data-note="${k}" value="${esc(sp.clusters[k].note || "")}" placeholder="how it differs" autocomplete="off" aria-label="Note for ${esc(sp.partName(k))}, such as on the phone">` : "";
    const kids = (g: number): string => sp.kids(g).filter((k) => steps.includes(k) || sp.kids(k).length).map((k) =>
      `<span class="wk-kid ${sp.clusters[k].as}">${this.chip(k, kidLabel(k))}${note(k)}<button type="button" class="wk-x" data-own="${k}" title="On their own again" aria-label="Undo: ${esc(kidLabel(k))} on their own again">×</button></span>${kids(k)}`).join("");
    return steps.filter((i) => sp.clusters[i].under == null).map((g) => `<div class="wk-grp" data-drop="${g}">${this.chip(g, sp.nameOf(g))}${kids(g)}</div>`).join("");
  }
  dropAsk() {
    if (!this.asking) return "";
    const sp = this.sp, { from, to } = this.asking, a = esc(sp.nameOf(from)), b = esc(sp.nameOf(sp.who(to)));
    return `<div class="wk-ask" role="group" aria-label="${a}, under ${b}"><h4>${a}, under ${b}:</h4><div class="wk-two">
      <div class="wk-pick"><button type="button" class="btn small" data-rel="same">Same person</button><p>One voice split in two. Recognised as ${b} from now on; the print joins ${b}'s voice.</p></div>
      <div class="wk-pick"><label>${b} doing a voice, as <input id="wkChr" placeholder="who or what (optional)" autocomplete="off"></label><button type="button" class="btn small" data-rel="voice">Doing a voice</button><p>Words go to ${b}, marked as a voice. The print is kept apart, never mixed into ${b}'s own.</p></div>
    </div><div class="wk-foot"><button type="button" class="btn quiet small" data-cancel>Cancel</button></div></div>`;
  }

  render() {
    this.stop();
    this.map?.unmount();
    this.dlg.classList.toggle("wide", this.view === "map");
    if (this.view === "map") return this.renderMap();
    const sp = this.sp, steps = this.steps();
    if (!steps.includes(this.at)) this.at = steps[0] ?? 0;
    const id = this.at, c = sp.clusters[id], all = this.turns(), dur = this.host.duration() || Math.max(1, ...all.map((t) => t.end));
    const mine = all.filter((t) => t.id === id), talk = mine.reduce((s, t) => s + t.end - t.start, 0);
    const clips = this.clips(id, all);
    const lane = (t: Turn, other: boolean) => `<b class="${other ? "other" : ""}" style="left:${(100 * t.start) / dur}%;width:${Math.max(0.3, (100 * (t.end - t.start)) / dur)}%"></b>`;
    const clipText = (t: Turn) => { const ws = t.words.filter((w) => w.start < t.start + CLIP_S); return ws.map((w) => w.text.trim()).join(" ") + (ws.length < t.words.length ? "…" : ""); };
    const others = steps.filter((i) => i !== id);
    let lower: string;
    if (this.moving != null) {
      lower = `<div class="wk-sug"><p class="wk-q">Whose is that clip?</p><div class="wk-opts">${others.filter((i) => sp.who(i) !== sp.who(id)).map((i) => `<button type="button" class="wk-opt" data-moveto="${i}" style="border-color:var(--spk${this.hue(i)})">${esc(sp.nameOf(i))}</button>`).join("")}
        <button type="button" class="btn quiet small" data-cancel>Cancel</button></div></div>`;
    } else if (c.auto && c.name && c.under == null && this.mode !== "rejected") {
      const sim = sp.likeness(id);
      lower = `<div class="wk-recog">Recognised as <b>${esc(c.name)}</b> from a saved voice${sim != null ? ` (${sim.toFixed(2)} similar)` : ""}.</div>
        <div class="wk-foot"><button type="button" class="btn primary" data-confirm>That's ${esc(c.name)}</button><button type="button" class="btn" data-reject>It's someone else</button>
        <span class="wk-keys"><span><kbd>Enter</kbd> yes</span><span><kbd>→</kbd> skip</span></span></div>`;
    } else if (c.under != null && this.mode !== "rejected") {
      const p = esc(sp.nameOf(sp.personOf(id)));
      lower = `<div class="wk-recog">${c.as === "voice" ? `<b>${p}</b> doing a voice${c.character ? `, as ${esc(c.character)}` : ""}` : `The same person as <b>${p}</b>`}${c.auto ? ", recognised from a saved voice" : ""}.</div>
        <div class="wk-foot">${c.auto ? `<button type="button" class="btn primary" data-keep>That's right</button>` : ""}<button type="button" class="btn" data-own="${id}">On their own again</button>
        <button type="button" class="btn quiet" data-skip>Next</button></div>`;
    } else if (this.mode === "voiceof") {
      lower = `<div class="wk-sug"><p class="wk-q">Whose voice is it?</p><div class="wk-opts">${others.filter((i) => sp.clusters[i].under == null && sp.personOf(i) !== id).map((i) => `<button type="button" class="wk-opt" data-voiceof="${i}" style="border-color:var(--spk${this.hue(i)})">${esc(sp.nameOf(i))}</button>`).join("")}
        <button type="button" class="btn quiet small" data-cancel>Cancel</button></div></div>`;
    } else {
      const sug = sp.suggest(id).slice(0, 4);
      lower = `<div class="wk-sug"><label for="wkName">Who is this?</label>
        <div class="wk-namebox"><input id="wkName" autocomplete="off" placeholder="A name" value="${c.name && !c.auto ? esc(c.name) : ""}" list="voiceNames"><button type="button" class="btn primary" data-save>Name</button></div>
        <div class="wk-opts">${sug.map((s, k) => `<button type="button" class="wk-opt" data-sug="${k}">${s.id != null ? `Same as ${esc(sp.nameOf(s.id))}` : esc(s.name!)}<small>${s.sim.toFixed(2)}, ${s.id != null ? "this recording" : "saved voice"}</small><kbd>${k + 1}</kbd></button>`).join("")}
          <button type="button" class="wk-opt voice" data-voice>Doing a voice…</button></div></div>
        <div class="wk-foot"><button type="button" class="btn quiet" data-skip>Skip</button><span class="wk-keys"><span><kbd>Space</kbd> play</span>${sug.length ? `<span><kbd>1</kbd>–<kbd>${sug.length}</kbd> pick</span>` : ""}<span><kbd>→</kbd> skip</span></span></div>`;
      this.sugs = sug;
    }
    const playable = this.host.canPlay();
    this.dlg.style.setProperty("--c", `var(--spk${this.hue(id)})`);
    this.dlg.innerHTML = `
      ${this.header()}
      <nav class="wk-steps" aria-label="Speakers">${this.tree(steps)}</nav>
      <p class="wk-hint">Drag a speaker onto another for the same person, or someone doing a voice.</p>
      ${this.guesses(steps)}
      ${this.dropAsk()}
      <div class="wk-who"><h4>${esc(sp.partName(id))}${c.note ? ` <small>${esc(c.note)}</small>` : ""}</h4><span class="wk-stat">${talk < 60 ? "under a minute" : `${Math.round(talk / 60)} min`}, ${mine.length} ${mine.length === 1 ? "turn" : "turns"}</span></div>
      <div class="wk-lane" role="img" aria-label="Where ${esc(sp.nameOf(id))} talks in the recording">${all.filter((t) => t.id !== id).map((t) => lane(t, true)).join("")}${mine.map((t) => lane(t, false)).join("")}<span class="wk-ph"></span></div>
      <div class="wk-lanecap"><span>0:00</span><span>${clock(dur)}</span></div>
      ${playable ? "" : `<p class="wk-hint">Clips play once the transcription stops.</p>`}
      <ul class="wk-clips">${clips.map((t, k) => `<li class="wk-clip${this.moving === k ? " moving" : ""}">${playable ? `<button type="button" class="wk-play" aria-label="Play the clip at ${clock(t.start)}" data-play="${k}">${PLAY}</button>` : "<span></span>"}<span><q>${esc(clipText(t))}</q><span class="wk-t">${clock(t.start)}</span></span><button type="button" class="btn quiet small" data-move="${k}" title="Someone else said this: move it to them">Not them</button></li>`).join("")}</ul>
      ${mine.length > clips.length ? `<div class="wk-foot"><button type="button" class="btn small" data-another>Another clip</button></div>` : ""}
      ${lower}
      ${steps.every((i) => this.decided(i)) ? this.summary(steps) : ""}
      <p class="wk-toast" role="status">${esc(this.note)}</p>`;
  }
  sugs: ReturnType<Speakers["suggest"]> = [];

  summary(steps: number[]) {
    const sp = this.sp;
    const rows = steps.map((i) => {
      const c = sp.clusters[i];
      const what = c.under != null ? (c.as === "voice" ? `${esc(sp.nameOf(sp.personOf(i)))} doing a voice: its own print, kept apart` : `${esc(sp.nameOf(sp.who(i)))} too${c.note ? `, ${esc(c.note)}` : ""}: one more print of their voice`) : c.seeded ? "known from the start" : "named";
      return `<dt><span class="wk-tag" style="--c:var(--spk${this.hue(i)})">${esc(sp.partName(i))}</span></dt><dd>${what}</dd>`;
    }).join("");
    const voices = Speakers.saved().length, acts = Speakers.acts().length;
    return `<div class="wk-sum"><h4>Everyone's sorted</h4><dl>${rows}</dl>
      <p>Saved on this device: ${voices} named ${voices === 1 ? "voice" : "voices"}${acts ? ` and ${acts} ${acts === 1 ? "voice someone does" : "voices people do"}, kept apart from their own` : ""}. Change or forget them in Options, under Voices.</p></div>`;
  }

  say(note: string) { this.note = note; const t = this.dlg.querySelector(".wk-toast"); if (t) t.textContent = note; }
  /** After a decision: saved, redrawn, and on to the next speaker not decided yet. */
  next(note: string) {
    this.host.changed();
    this.reset();
    const steps = this.steps(), from = Math.max(0, steps.indexOf(this.at));
    const order = [...steps.slice(from + 1), ...steps.slice(0, from + 1)];
    this.at = order.find((i) => !this.decided(i)) ?? this.at;
    this.note = steps.every((i) => this.decided(i)) ? `${note} That's everyone.` : note;
    this.render();
    (this.dlg.querySelector<HTMLElement>("#wkName") || this.dlg.querySelector<HTMLElement>("[data-confirm]") || this.dlg.querySelector<HTMLElement>(".wk-chip[aria-current]"))?.focus();
  }
  name(n: string) {
    n = n.trim();
    if (!n) { this.dlg.querySelector<HTMLInputElement>("#wkName")?.focus(); return; }
    this.next(this.naming(this.at, n));
  }
  /** Names speaker `id` (merging into whoever has that name here already); what happened, to say. */
  naming(id: number, n: string) {
    const sp = this.sp, fresh = !Speakers.saved().some((v) => v.name === n);
    const to = sp.rename(id, n);
    if (to !== id) { this.host.relabel(id, to); if (this.at === id) this.at = to; }
    return to !== id ? `${n} again: merged with the ${n} already here.` : fresh ? `${n} saved as a new voice on this device.` : `${n}: this recording's print added to their saved voice.`;
  }
  under(from: number, to: number, as: "same" | "voice", character = "") {
    const said = this.putting(from, to, as, character);
    if (said == null) { this.say("They can't go under a voice of their own."); return; }
    this.next(said);
  }
  /** Puts one speaker under another (see Speakers.putUnder); what happened, or null if it couldn't be done. */
  putting(from: number, to: number, as: "same" | "voice", character = ""): string | null {
    const sp = this.sp;
    if (as === "same") { // one person: the one with a name stays on top, else the one who talks more
      const a = sp.clusters[from], b = sp.clusters[sp.who(to)];
      const named = (c: typeof a) => !!c.name && c.under == null;
      if (named(a) !== named(b) ? named(a) : a.n > b.n) [from, to] = [sp.who(to), from];
    }
    const was = sp.nameOf(from);
    sp.putUnder(from, to, as, character);
    if (sp.clusters[from].under == null) return null;
    this.at = from;
    const p = sp.nameOf(sp.personOf(from));
    return as === "same" ? `${was} is ${p} too: ${sp.partName(from)}.` : `${was} is ${p} doing a voice${character.trim() ? `, as ${character.trim()}` : ""}. Kept apart from ${p}'s own voice.`;
  }

  /** The best guess for each speaker not decided yet, and how clear it is (Speakers.bestGuess). */
  guessRows(steps: number[]) {
    const sp = this.sp;
    return steps.filter((i) => sp.clusters[i].under == null && !this.decided(i))
      .flatMap((i) => { const g = sp.bestGuess(i); return g ? [{ i, g }] : []; });
  }
  guessName(s: Suggestion) { return s.id != null ? `Same as ${this.sp.nameOf(s.id)}` : s.name; }
  guesses(steps: number[]) {
    const rows = this.guessRows(steps);
    if (!rows.length) return "";
    const n = rows.filter((r) => r.g.clear).length, pct = (x: number) => Math.round(100 * Math.max(0, Math.min(1, x)));
    return `<section class="wk-guess" aria-label="Best guesses"><div class="wk-ghead"><h4>Best guesses</h4>${n
      ? `<button type="button" class="btn primary small" data-takeclear>Take the ${n === 1 ? "clear one" : `${n} clear ones`}</button>`
      : `<span>None clear yet: go through them one at a time.</span>`}</div>
      <div class="wk-acc">${rows.map(({ i, g }) => {
        const next = g.next?.sim ?? 0, nm = this.guessName(g.top);
        return `<button type="button" class="wk-r${g.clear ? "" : " doubt"}" data-go="${i}" style="--c:var(--spk${this.hue(g.top.id ?? i)})">
          <span class="wk-rw"><b>${esc(this.sp.clusters[i].auto ? `Speaker ${i + 1}` : this.sp.partName(i))}</b><span aria-hidden="true">→</span><span>${esc(nm)}</span></span>
          <span class="wk-bar" title="${esc(nm)} ${g.top.sim.toFixed(2)}; next ${esc(g.next ? this.guessName(g.next) : "anyone")} ${next.toFixed(2)}"><b style="width:${pct(g.top.sim)}%"></b><s style="left:${pct(next)}%"></s></span>
          <span class="wk-why">${g.clear ? `+${(g.top.sim - Math.max(0, next)).toFixed(2)}` : `vs ${esc(g.next ? (g.next.id != null ? this.sp.nameOf(g.next.id) : g.next.name) : "")}`}</span></button>`;
      }).join("")}</div></section>`;
  }
  /** Takes every clear best guess: named, or put under the speaker they sound the same as. */
  takeClear() {
    const sp = this.sp, took: string[] = [];
    for (const i of this.steps()) {
      const c = sp.clusters[i];
      if (!c || c.merged != null || c.under != null || this.decided(i)) continue;
      const g = sp.bestGuess(i); // asked again: taking one can change the next
      if (!g?.clear) continue;
      const was = c.auto ? `Speaker ${i + 1}` : sp.partName(i);
      if (g.top.id != null) { if (this.putting(i, g.top.id, "same") != null) took.push(`${was} is ${sp.nameOf(sp.who(i))}`); }
      else { this.naming(i, g.top.name); took.push(`${was} is ${g.top.name}`); }
    }
    const steps = this.steps(), left = steps.filter((i) => !this.decided(i)).length;
    this.next(`Took ${took.length}: ${took.join("; ")}.${left ? ` ${left} left to go through.` : ""}`);
  }

  header() {
    const map = this.view === "map";
    return `<header><h3>Who's who</h3><button type="button" class="btn small" data-view aria-pressed="${map}" title="${map ? "Go through the speakers one at a time" : "Every phrase as a dot, placed by how its voice sounds"}">${map ? "One at a time" : "Map"}</button><button type="button" class="btn quiet small" data-close>Done for now</button></header>`;
  }
  renderMap() {
    this.dlg.innerHTML = `${this.header()}<div class="vm"></div>`;
    this.map = new VoiceMap({
      speakers: () => this.sp,
      segments: () => this.host.segments(),
      hue: (i) => this.hue(i),
      canPlay: () => this.host.canPlay(),
      play: (t0, t1) => this.host.play(t0, t1),
      stop: () => this.host.stop(),
      changed: () => this.host.changed(),
    }, this.dlg.querySelector(".vm")!);
    this.map.mount();
  }

  click(e: MouseEvent) {
    const t = (e.target as Element).closest<HTMLElement>("button");
    if (!t) return;
    const d = t.dataset, sp = this.sp;
    if ("view" in d) { this.view = this.view === "map" ? "steps" : "map"; this.reset(); this.note = ""; this.render(); this.dlg.querySelector<HTMLElement>("[data-view]")?.focus(); return; }
    if (d.go) { this.at = +d.go; this.reset(); this.note = ""; this.render(); this.dlg.querySelector<HTMLElement>(".wk-chip[aria-current]")?.focus(); }
    else if (d.play) this.play(+d.play);
    else if (d.move) { this.moving = +d.move; this.render(); }
    else if (d.moveto) {
      const turn = this.shown.get(this.at)?.[this.moving!], to = +d.moveto;
      if (turn) for (const w of turn.words) w.speaker = to;
      this.moving = null;
      this.host.changed();
      this.say(`Moved to ${sp.nameOf(to)}.`);
      this.render();
    }
    else if ("another" in d) this.another();
    else if ("takeclear" in d) this.takeClear();
    else if ("confirm" in d) this.name(sp.clusters[this.at].name || "");
    else if ("keep" in d) { const c = sp.clusters[this.at]; c.auto = false; sp.version++; this.next(`${sp.nameOf(this.at)}: kept.`); }
    else if ("reject" in d) { this.mode = "rejected"; this.render(); this.dlg.querySelector<HTMLInputElement>("#wkName")?.focus(); }
    else if ("save" in d) this.name(this.dlg.querySelector<HTMLInputElement>("#wkName")!.value);
    else if (d.sug) {
      const s = this.sugs[+d.sug];
      if (s?.id != null) this.under(this.at, s.id, "same");
      else if (s) this.name(s.name);
    }
    else if ("voice" in d) { this.mode = "voiceof"; this.render(); }
    else if (d.voiceof) { this.asking = { from: this.at, to: +d.voiceof }; this.mode = null; this.render(); this.dlg.querySelector<HTMLInputElement>("#wkChr")?.focus(); }
    else if (d.rel && this.asking) {
      const { from, to } = this.asking, chr = this.dlg.querySelector<HTMLInputElement>("#wkChr")?.value || "";
      this.asking = null;
      this.under(from, to, d.rel as "same" | "voice", d.rel === "voice" ? chr : "");
    }
    else if ("cancel" in d) { this.reset(); this.render(); }
    else if (d.own) { const k = +d.own; sp.ownSpeaker(k); this.host.changed(); this.at = k; this.reset(); this.note = `Speaker ${k + 1} is on their own again.`; this.render(); }
    else if ("skip" in d) { const steps = this.steps(); this.at = steps[(steps.indexOf(this.at) + 1) % steps.length]; this.reset(); this.note = ""; this.render(); }
    else if ("close" in d) this.dlg.close();
  }
  key(e: KeyboardEvent) {
    const el = e.target as HTMLElement;
    if (el.matches("input")) {
      if (e.key === "Enter") { e.preventDefault(); if (el.dataset.note != null) el.blur(); else if (el.id === "wkChr") this.dlg.querySelector<HTMLElement>('[data-rel="voice"]')?.click(); else this.name((el as HTMLInputElement).value); }
      return;
    }
    if (e.key === " " && !el.matches("button")) { e.preventDefault(); this.play(this.playingClip == null ? 0 : (this.playingClip + 1) % (this.shown.get(this.at)?.length || 1)); }
    else if (e.key === "ArrowRight") { e.preventDefault(); this.dlg.querySelector<HTMLElement>("[data-skip]")?.click(); this.dlg.querySelector<HTMLElement>(".wk-chip[aria-current]")?.focus(); }
    else if (e.key === "Enter" && this.dlg.querySelector("[data-confirm]") && !el.matches("button")) { e.preventDefault(); this.dlg.querySelector<HTMLElement>("[data-confirm]")!.click(); }
    else if (/^[1-4]$/.test(e.key)) this.dlg.querySelector<HTMLElement>(`[data-sug="${+e.key - 1}"]`)?.click();
  }

  play(k: number) {
    const was = this.playingClip;
    this.stop();
    if (was === k) return;
    const t = this.shown.get(this.at)?.[k];
    if (!t || !this.host.play(Math.max(0, t.start - 0.15), Math.min(t.end, t.start + CLIP_S) + 0.25)) return;
    this.playingClip = k;
    const b = this.dlg.querySelector(`[data-play="${k}"]`);
    if (b) { b.classList.add("on"); b.innerHTML = STOP; }
    const ph = this.dlg.querySelector<HTMLElement>(".wk-ph"), dur = this.host.duration() || 1;
    const tick = () => {
      const now = this.host.playing();
      if (now == null) { this.stop(); return; }
      if (ph) { ph.style.display = "block"; ph.style.left = `${(100 * now) / dur}%`; }
      this.raf = requestAnimationFrame(tick);
    };
    tick();
  }
  stop() {
    cancelAnimationFrame(this.raf);
    if (this.playingClip != null) this.host.stop();
    this.playingClip = null;
    for (const p of this.dlg.querySelectorAll(".wk-play.on")) { p.classList.remove("on"); p.innerHTML = PLAY; }
    const ph = this.dlg.querySelector<HTMLElement>(".wk-ph");
    if (ph) ph.style.display = "none";
  }
}
