// Who's who: a board with a column per person (docs/mockups/board.html, laid out by board.ts). Known people on
// top: named here, or a saved voice someone sounds like. Under each, the speakers that are them for sure, then the
// ones that only sound like them (dashed, with how close), to play and confirm or reject. Not known yet below:
// speakers that sound alike start in one column. Drag a speaker to the column it belongs in, or a column's name
// onto another to make them one person; type a name on an unknown column to move it up. Everything applies at once
// and reads and writes through Speakers; the Map view (voicemap.ts) shows every phrase's voice instead.
// The columns are in bands by role (docs/mockups/categories.html): hosts, guests, ad readers, then not sorted yet.
// Set a role with the buttons on a column, by dragging its name into a band, or with H, G, A.

import { Speakers, type Role } from "./speakers.ts";
import { place, type Card, type Column } from "./board.ts";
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
  /** Asks who said `words` (a clip's, from where the voice changes) over `at`, and gives them to them; done says
   * whether they were given to anyone. */
  askWho(words: Word[], at: DOMRect, title: string, done: (given: boolean) => void): void;
}

/** A run of words by one speaker. */
interface Turn { id: number; start: number; end: number; words: Word[] }

const PLAY = '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M3 1.5v11l9-5.5z" fill="currentColor"/></svg>';
const STOP = '<svg viewBox="0 0 14 14" aria-hidden="true"><rect x="3" y="3" width="8" height="8" fill="currentColor"/></svg>';
const CLIP_S = 10, CLIPS = 3;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
/** The words a clip plays (the start of a turn). */
const clipWords = (t: Turn) => t.words.filter((w) => w.start < t.start + CLIP_S);
const BANDS: [Role | null, string][] = [["host", "Hosts"], ["guest", "Guests"], ["ad", "Ad readers"], [null, "Not sorted yet"]];
const ROLE_NAME: Record<Role, string> = { host: "Host", guest: "Guest", ad: "Ad" };
const band = (r: Role | null) => BANDS.findIndex(([b]) => b === r);
const span = (s: number) => (s < 60 ? `${Math.max(1, Math.round(s))} s` : `${Math.round(s / 60)} min`);

export class Walk {
  dlg: HTMLDialogElement;
  host: WalkHost;
  /** the speaker selected (keys act on it) */
  sel: number | null = null;
  /** the board as last drawn */
  cols: Column[] = [];
  /** the turns behind each speaker's clips */
  shown = new Map<number, Turn[]>();
  playingId: number | null = null;
  playingClip = 0;
  dragging: { card: number } | { col: string } | null = null;
  note = "";
  raf = 0;
  /** the board, or the map of every phrase's voice (voicemap.ts) */
  view: "board" | "map" = "board";
  map: VoiceMap | null = null;

  constructor(host: WalkHost) {
    this.host = host;
    this.dlg = document.createElement("dialog");
    this.dlg.className = "walk wide";
    this.dlg.setAttribute("aria-label", "Who's who");
    document.body.append(this.dlg);
    this.dlg.addEventListener("click", (e) => this.click(e));
    this.dlg.addEventListener("keydown", (e) => this.key(e));
    this.dlg.addEventListener("close", () => { this.stop(); this.map?.unmount(); });
    this.dlg.addEventListener("change", (e) => this.change(e.target as HTMLInputElement));
    // a field inside something draggable can't be clicked into or selected in (Safari, Firefox): not draggable meanwhile
    this.dlg.addEventListener("pointerdown", (e) => {
      const i = (e.target as Element).closest("input"), d = i?.closest<HTMLElement>("[draggable]");
      if (d) { d.draggable = false; i!.addEventListener("blur", () => (d.draggable = true), { once: true }); }
    });
    this.dlg.addEventListener("dragstart", (e) => {
      const el = e.target as Element, h = el.closest?.<HTMLElement>("[data-head]"), c = el.closest?.<HTMLElement>("[data-card]");
      this.dragging = h ? { col: h.dataset.head! } : c ? { card: +c.dataset.card! } : null;
      if (!this.dragging) return;
      (h ?? c)!.classList.add("dragging");
      e.dataTransfer!.setData("text/plain", (h ?? c)!.textContent?.trim() || "");
      e.dataTransfer!.effectAllowed = "move";
    });
    this.dlg.addEventListener("dragover", (e) => {
      const col = (e.target as Element).closest<HTMLElement>("[data-col]"), bd = (e.target as Element).closest<HTMLElement>("[data-band]");
      if (!col && bd && this.dragging && "col" in this.dragging) { // a name into a band: that role
        e.preventDefault();
        for (const x of this.dlg.querySelectorAll(".over")) if (x !== bd) x.classList.remove("over");
        bd.classList.add("over");
        return;
      }
      if (!col || !this.dragging) return;
      e.preventDefault();
      const at = "col" in this.dragging ? col.querySelector(".wb-head") ?? col : col;
      for (const x of this.dlg.querySelectorAll(".over")) if (x !== at) x.classList.remove("over");
      at.classList.add("over");
    });
    this.dlg.addEventListener("dragleave", (e) => {
      const col = (e.target as Element).closest<HTMLElement>("[data-col]");
      if (col && !col.contains(e.relatedTarget as Node)) for (const x of col.querySelectorAll(".over")) x.classList.remove("over"), col.classList.remove("over");
      const bd = (e.target as Element).closest<HTMLElement>("[data-band]");
      if (bd && !bd.contains(e.relatedTarget as Node)) bd.classList.remove("over");
    });
    this.dlg.addEventListener("drop", (e) => {
      const el = (e.target as Element).closest<HTMLElement>("[data-col]"), d = this.dragging;
      const bd = (e.target as Element).closest<HTMLElement>("[data-band]");
      if (!el && bd && d && "col" in d) { e.preventDefault(); this.dragging = null; this.giveRole(d.col, (bd.dataset.band || null) as Role | null); return; }
      if (!el || !d) return;
      e.preventDefault();
      this.dragging = null;
      const to = el.dataset.col!;
      if ("card" in d) this.moveTo(d.card, to);
      else this.merge(d.col, to);
    });
    this.dlg.addEventListener("dragend", () => { this.dragging = null; for (const x of this.dlg.querySelectorAll(".over, .dragging")) x.classList.remove("over", "dragging"); });
  }

  get sp() { return this.host.speakers()!; }

  /** Opens the card, with speaker `id` selected (else the first guess to check). */
  open(id?: number) {
    if (!this.host.speakers()) return false;
    this.layout();
    const cards = this.cols.flatMap((c) => c.cards);
    if (!cards.length) return false;
    this.sel = id != null && cards.some((k) => k.id === id) ? id : (cards.find((k) => k.guess) ?? cards[0]).id;
    this.note = "";
    this.render();
    if (!this.dlg.open) this.dlg.showModal();
    this.focusSel();
    return true;
  }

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
  /** The clips for a speaker: their longest turn, their first, then one at random. */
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
    shown = shown.map((t) => mine.find((m) => m.start === t.start)!).filter(Boolean); // fresh copies (words move)
    this.shown.set(id, shown);
    return shown;
  }

  layout() {
    const talk = new Map<number, number>(), turns = new Map<number, number>(), all = this.turns();
    for (const t of all) { talk.set(t.id, (talk.get(t.id) || 0) + t.end - t.start); turns.set(t.id, (turns.get(t.id) || 0) + 1); }
    this.cols = place(this.sp, talk).sort((a, b) => band(a.role) - band(b.role)); // in the order they're shown
    return { talk, turns, all };
  }
  colName(c: Column) {
    if (c.name) return c.name;
    const k = this.cols.filter((x) => !x.known).indexOf(c);
    return `Unknown ${k < 26 ? String.fromCharCode(65 + k) : k + 1}`;
  }
  colOf(id: number) { return this.cols.find((c) => c.cards.some((k) => k.id === id)); }
  cardOf(id: number) { return this.colOf(id)?.cards.find((k) => k.id === id); }

  card(k: Card, col: Column, info: { talk: Map<number, number>; turns: Map<number, number>; all: Turn[] }, playable: boolean) {
    const sp = this.sp, c = sp.clusters[k.id], who = this.colName(col);
    const first = this.clips(k.id, info.all)[0];
    const quote = first ? first.words.filter((w) => w.start < first.start + CLIP_S).map((w) => w.text.trim()).join(" ") : "";
    const doubt = k.guess && k.sim != null && !k.clear;
    const on = this.playingId === k.id;
    let tag = "";
    if (c.under != null) {
      tag = c.as === "voice"
        ? `<input data-chr="${k.id}" value="${esc(c.character || "")}" placeholder="${esc(who)} doing a voice: who?" aria-label="Who ${esc(who)} is doing" title="${esc(who)} doing a voice, kept apart from their own">`
        : `<input data-note="${k.id}" value="${esc(c.note || "")}" placeholder="How it differs (on the phone)" aria-label="How Speaker ${k.id + 1} differs, such as on the phone">`;
      if (!k.guess) tag += `<button type="button" class="wb-swap" data-as="${k.id}" title="${c.as === "voice" ? `Their own voice, another way (phone, mic)` : `${esc(who)} doing someone else's voice: kept apart from their own`}">${c.as === "voice" ? "own voice" : "a voice?"}</button>`;
    }
    const acts = k.guess
      ? `<button type="button" class="yes" data-yes="${k.id}" title="Yes, it's ${esc(who)} (Enter)" aria-label="Yes, Speaker ${k.id + 1} is ${esc(who)}">✓</button><button type="button" class="no" data-no="${k.id}" title="Not ${esc(who)} (Backspace)" aria-label="No, Speaker ${k.id + 1} isn't ${esc(who)}">✕</button>`
      : "";
    const sim = k.guess && k.sim != null
      ? `<span class="wb-sim" title="${k.sim.toFixed(2)} like ${esc(who)}${k.nextName ? `; next, ${esc(k.nextName)} ${(k.next ?? 0).toFixed(2)}` : ""}"><span class="wb-bar"><b style="width:${Math.round(100 * Math.max(0, Math.min(1, k.sim)))}%"></b></span>${k.sim.toFixed(2)}${doubt && k.nextName ? `, ${esc(k.nextName)} ${(k.next ?? 0).toFixed(2)}` : ""}</span>`
      : "";
    const turns = info.turns.get(k.id) || 0;
    return `<div class="wb-card${k.guess ? " guess" : ""}${doubt ? " doubt" : ""}${k.id === this.sel ? " sel" : ""}" draggable="true" data-card="${k.id}" tabindex="${k.id === this.sel ? 0 : -1}" aria-label="Speaker ${k.id + 1}${k.guess ? `, sounds like ${esc(who)}` : ""}">
      ${playable ? `<button type="button" class="wb-play${on ? " on" : ""}" data-play="${k.id}" aria-label="${on ? "Stop" : `Play Speaker ${k.id + 1}`}">${on ? STOP : PLAY}</button>` : "<span></span>"}
      <span class="wb-nm">Speaker ${k.id + 1}</span><span class="wb-acts">${acts}</span>
      <span class="wb-meta">${span(info.talk.get(k.id) || 0)}, ${turns} ${turns === 1 ? "turn" : "turns"}</span>
      ${tag ? `<span class="wb-tag">${tag}</span>` : ""}${sim}
      ${k.id === this.sel ? this.more(k.id, info.all) : quote ? `<q>${esc(quote)}</q>` : ""}</div>`;
  }
  /** The selected speaker, opened out: where they talk in the recording, and a few clips to play. */
  more(id: number, all: Turn[]) {
    const dur = this.host.duration() || Math.max(1, ...all.map((t) => t.end)), playable = this.host.canPlay();
    const mine = all.filter((t) => t.id === id), clips = this.clips(id, all);
    const bar = (t: Turn, other: boolean) => `<b${other ? ' class="other"' : ""} style="left:${(100 * t.start) / dur}%;width:${Math.max(0.4, (100 * (t.end - t.start)) / dur)}%"></b>`;
    // each word a button: clicking one says the voice changes there (who.ts asks who from)
    const text = (t: Turn, k: number) => { const ws = clipWords(t); return ws.map((w, i) => `<button type="button" class="wb-w" data-cw="${k}:${i}" title="From here, it's someone else">${esc(w.text.trim())}</button>`).join(" ") + (ws.length < t.words.length ? "…" : ""); };
    return `<div class="wb-more">
      <div class="wb-lane" role="img" aria-label="Where Speaker ${id + 1} talks in the recording">${all.filter((t) => t.id !== id).map((t) => bar(t, true)).join("")}${mine.map((t) => bar(t, false)).join("")}<span class="wb-ph"></span></div>
      <ul class="wb-clips">${clips.map((t, k) => `<li>${playable ? `<button type="button" class="wb-cplay${this.playingId === id && this.playingClip === k ? " on" : ""}" data-clip="${k}" aria-label="Play the clip at ${clock(t.start)}">${PLAY}</button>` : ""}<q>${text(t, k)}</q><small>${clock(t.start)}</small></li>`).join("")}</ul>
      ${mine.length > clips.length ? `<button type="button" class="wb-another" data-another>Another clip</button>` : ""}
      <p class="wb-tip">Two voices in a clip? Click the word where the voice changes.</p>
    </div>`;
  }
  /** A clip has two voices: from word button `b` on (to the end of the clip) it's someone else. Asks who. */
  split(id: number, b: HTMLElement) {
    const [k, i] = b.dataset.cw!.split(":").map(Number), t = (this.shown.get(id) || this.clips(id, this.turns()))[k];
    const words = t && clipWords(t).slice(i);
    if (!words?.length) return;
    const q = b.closest("q")!, after = [...q.querySelectorAll<HTMLElement>(".wb-w")].slice(i);
    for (const w of after) w.classList.add("after");
    b.classList.add("cut");
    const at = after.map((w) => w.getBoundingClientRect()), r = at[0];
    this.host.askWho(words, new DOMRect(r.left, Math.min(...at.map((x) => x.top)), r.width, Math.max(...at.map((x) => x.bottom)) - Math.min(...at.map((x) => x.top))),
      i ? `From “${words[0].text.trim()}” on, who's speaking?` : "Who's speaking in this clip?",
      (given) => { if (!given) { for (const w of after) w.classList.remove("after"); b.classList.remove("cut"); } });
  }
  another() {
    const id = this.sel;
    if (id == null) return;
    const mine = this.turns().filter((t) => t.id === id), shown = this.shown.get(id) || [];
    const left = mine.filter((t) => !shown.some((x) => x.start === t.start));
    if (!left.length) return;
    shown.push(left[Math.floor(Math.random() * left.length)]);
    if (shown.length > CLIPS) shown.shift();
    this.render();
    this.play(id, shown.length - 1);
  }
  column(col: Column, n: number, info: Parameters<Walk["card"]>[2], playable: boolean) {
    const name = this.colName(col), sure = col.cards.filter((k) => !k.guess), guesses = col.cards.filter((k) => k.guess);
    const nameEl = !col.known
      ? `<input class="wb-name" data-name="${col.key}" placeholder="${esc(name)}: who is it?" aria-label="Name ${esc(name)}" list="voiceNames" autocomplete="off">`
      : col.head != null
        ? `<input class="wb-name known" data-name="${col.key}" value="${esc(name)}" aria-label="Rename ${esc(name)}" autocomplete="off">`
        : `<b>${esc(name)}</b>`;
    const why = [col.why, col.talk ? span(col.talk) : ""].filter(Boolean).join(", ");
    return `<section class="wb-col" data-col="${col.key}" style="--c:var(--spk${col.hue})" aria-label="${esc(name)}">
      <div class="wb-head" draggable="true" data-head="${col.key}" title="Drag onto another column: they're the same person">
        ${nameEl}${n < 9 ? `<kbd title="Press ${n + 1} to move the selected speaker here">${n + 1}</kbd>` : ""}
        ${why ? `<small>${esc(why)}</small>` : ""}
        <span class="wb-role" role="group" aria-label="Role of ${esc(name)}">${(["host", "guest", "ad"] as Role[]).map((r) => `<button type="button" data-role="${r}" data-of="${col.key}" aria-pressed="${col.role === r}" title="${esc(this.roleTip(r))}">${ROLE_NAME[r]}</button>`).join("")}</span></div>
      ${sure.map((k) => this.card(k, col, info, playable)).join("")}
      ${guesses.length ? `<p class="wb-sub">Sounds like ${esc(name)}</p>${guesses.map((k) => this.card(k, col, info, playable)).join("")}` : ""}
    </section>`;
  }

  render() {
    this.stop();
    this.map?.unmount();
    if (this.view === "map") return this.renderMap();
    const info = this.layout(), playable = this.host.canPlay(), cols = this.cols;
    const cards = cols.flatMap((c) => c.cards);
    if (this.sel == null || !cards.some((k) => k.id === this.sel)) this.sel = cards[0]?.id ?? null;
    const known = cols.filter((c) => c.known), unknown = cols.filter((c) => !c.known), show = Speakers.show;
    const toCheck = cards.filter((k) => k.guess).length, clear = cards.filter((k) => k.guess && k.clear).length;
    const keyOf = (c: Column) => cols.indexOf(c);
    const voices = Speakers.saved().length;
    const names = new Set([...Speakers.saved().map((v) => v.name), ...this.sp.clusters.map((c) => (c.merged == null && c.under == null ? c.name : null))].filter((n): n is string => !!n));
    document.getElementById("voiceNames")?.replaceChildren(...[...names].map((n) => new Option(n)));
    this.dlg.innerHTML = `
      ${this.header(`${known.length} known, ${unknown.length} not yet${toCheck ? `, ${toCheck} ${toCheck === 1 ? "guess" : "guesses"} to check` : ""}`,
        clear ? `<button type="button" class="btn primary small" data-clear>Confirm the ${clear === 1 ? "clear one" : `${clear} clear ones`}</button>` : "")}
      <p class="wb-say" role="status">${esc(this.note)}</p>
      ${playable ? "" : '<p class="wk-hint">Clips play once the transcription stops.</p>'}
      ${BANDS.map(([r, title]) => {
        const here = cols.filter((c) => c.role === r);
        const sub = r === "host" ? (show ? `kept with ${show}` : "this recording only: not a show") : r === "guest" ? "this recording" : r === "ad" ? "kept across shows" : "";
        if (r && !here.length) return `<div class="wb-band empty" data-band="${r}"><h4><b>${title}</b> <small>${sub}. None yet: drag a column's name here, or press ${ROLE_NAME[r][0]}.</small></h4></div>`;
        return `<div class="wb-band" data-band="${r ?? ""}"><h4><b>${title}</b>${sub ? ` <small>${sub}</small>` : ""}</h4><div class="wb-cols">${here.map((c) => this.column(c, keyOf(c), info, playable)).join("")}${r ? "" : '<section class="wb-col wb-new" data-col="new">Drop a speaker here for someone else</section>'}</div></div>`;
      }).join("")}
      <div class="wb-keys"><span><kbd>←</kbd><kbd>→</kbd><kbd>↑</kbd><kbd>↓</kbd> choose</span><span><kbd>Space</kbd> play</span><span><kbd>Enter</kbd> confirm</span><span><kbd>⌫</kbd> not them</span><span><kbd>1</kbd>–<kbd>9</kbd> move to that column</span><span><kbd>H</kbd><kbd>G</kbd><kbd>A</kbd> host, guest, ad reader</span></div>
      <p class="wb-foot">Names are kept on this device as voices (${voices} so far), so they're recognised next time. Forget them in Options, under Voices.</p>`;
  }

  header(sum = "", extra = "") {
    const map = this.view === "map";
    return `<header><h3>Who's who</h3>${sum ? `<span class="wb-sum">${esc(sum)}</span>` : '<span class="wb-sum"></span>'}${extra}<button type="button" class="btn small" data-view aria-pressed="${map}" title="${map ? "Back to a column per person" : "Every phrase as a dot, placed by how its voice sounds"}">${map ? "Board" : "Map"}</button><button type="button" class="btn quiet small" data-close>Done for now</button></header>`;
  }
  renderMap() {
    this.dlg.innerHTML = `${this.header()}<div class="vm"></div>`;
    this.map = new VoiceMap({
      speakers: () => this.sp,
      segments: () => this.host.segments(),
      hue: (i) => this.sp.personOf(i) % 6,
      canPlay: () => this.host.canPlay(),
      play: (t0, t1) => this.host.play(t0, t1),
      stop: () => this.host.stop(),
      changed: () => this.host.changed(),
    }, this.dlg.querySelector(".vm")!);
    this.map.mount();
  }

  /** After a decision: kept, redrawn, said. */
  done(note: string) {
    this.host.changed();
    this.note = note;
    const focus = this.dlg.contains(document.activeElement) && (document.activeElement as HTMLElement).matches(".wb-card, .wb-card button");
    this.render();
    if (focus) this.focusSel();
  }
  focusSel() { this.dlg.querySelector<HTMLElement>(".wb-card.sel")?.focus(); }

  /** Names speaker `id` (merging into whoever has that name here already); what happened, to say. */
  naming(id: number, n: string) {
    const sp = this.sp, fresh = !Speakers.saved().some((v) => v.name === n);
    const to = sp.rename(id, n);
    if (to !== id) { this.host.relabel(id, to); if (this.sel === id) this.sel = to; }
    return to !== id ? `${n} again: merged with the ${n} already here.` : fresh ? `${n} saved as a new voice on this device.` : `${n}: this recording's print added to their saved voice.`;
  }
  /** Puts one speaker under another as the same person (the one with a name stays on top, else the one who talks
   * more); whether it could be done. */
  putting(from: number, to: number) {
    const sp = this.sp, a = sp.clusters[from], b = sp.clusters[sp.who(to)];
    const named = (c: typeof a) => !!c.name && !c.auto && c.under == null;
    if (b && (named(a) !== named(b) ? named(a) : a.n > b.n && !named(b))) [from, to] = [sp.who(to), from];
    sp.putUnder(from, to, "same");
    return sp.clusters[from].under != null;
  }
  label(id: number) { return `Speaker ${id + 1}`; }

  confirm(id: number) {
    const k = this.cardOf(id), col = this.colOf(id), sp = this.sp;
    if (!k?.guess || !col) return null;
    const c = sp.clusters[id], who = this.colName(col);
    if (c.under != null) { c.auto = false; sp.version++; return `${this.label(id)} is ${who}.`; }
    if (k.to?.name && col.head == null) { const said = this.naming(id, k.to.name); return `${this.label(id)} is ${k.to.name}. ${said}`; }
    if (col.head != null && this.putting(id, col.head)) return `${this.label(id)} is ${who}.`;
    return null;
  }
  reject(id: number) {
    const k = this.cardOf(id), col = this.colOf(id), sp = this.sp;
    if (!k?.guess || !col) return;
    const who = this.colName(col);
    if (sp.clusters[id].under != null) { const p = sp.personOf(id); sp.ownSpeaker(id); sp.reject(id, { id: p }); }
    else sp.reject(id, k.to ?? {});
    this.layout();
    const now = this.colOf(id), card = this.cardOf(id);
    this.done(`${this.label(id)} isn't ${who}.${now && card?.guess ? ` Next closest: ${this.colName(now)}.` : " On their own for now."}`);
  }
  /** Speaker `id` is whoever column `key` is ("new": someone else, on their own). */
  moveTo(id: number, key: string) {
    const sp = this.sp, from = this.colOf(id);
    this.sel = id;
    if (key === "new") { sp.alone(id); return this.done(`${this.label(id)} is on their own.`); }
    const col = this.cols.find((c) => c.key === key);
    if (!col) return;
    if (from === col) { const k = this.cardOf(id); if (k?.guess) this.done(this.confirm(id) ?? ""); return; }
    if (col.head == null) { const said = this.naming(id, col.name!); return this.done(`${this.label(id)} is ${col.name}. ${said}`); }
    if (col.head === id) return;
    if (sp.clusters[id].under != null) sp.ownSpeaker(id);
    this.done(this.putting(id, col.head) ? `${this.label(id)} is ${this.colName(col)}.` : "They can't go under a voice of their own.");
  }
  roleTip(r: Role) {
    const show = Speakers.show;
    return r === "host" ? (show ? `A host of ${show}: remembered with the show` : "A host of this recording") : r === "guest" ? "A guest on this recording" : "Reads ads: remembered on every show";
  }
  /** Column `key`'s person is `role` here (toggle: the role they have already comes off). */
  giveRole(key: string, role: Role | null, toggle = false) {
    const col = this.cols.find((c) => c.key === key);
    if (!col) return;
    const next = toggle && col.role === role ? null : role, was = this.colName(col), show = Speakers.show;
    if (next === col.role) return;
    let name = col.name;
    if (col.head != null) { const p = this.sp.setRole(col.head, next); name = this.sp.clusters[p].name ?? null; }
    else this.sp.setRoleOfName(col.name!, next);
    const saved = !!name && Speakers.savedRole(name) === next; // (only names with a saved voice are remembered)
    const kept = !saved ? "" : next === "host" ? ` Remembered with ${show}.` : " Remembered on every show.";
    const said = !next ? `${was} has no role now.`
      : next === "ad" ? `${was} reads ads.${name && !col.name ? ` Saved as ${name}, so they're recognised on other shows.` : kept}`
      : `${was} is a ${next}.${kept || (next === "host" && show && !name ? " Name them to remember it with the show." : "")}`;
    this.done(said);
  }
  /** Columns `a` and `b` are one person. */
  merge(a: string, b: string) {
    if (a === b || b === "new") return;
    const A = this.cols.find((c) => c.key === a), B = this.cols.find((c) => c.key === b);
    if (!A || !B) return;
    const an = this.colName(A), bn = this.colName(B);
    if (A.head != null && B.head != null) return this.done(this.putting(A.head, B.head) ? `${an} and ${bn} are one person.` : "");
    const named = A.head == null ? A : B, other = named === A ? B : A;
    if (other.head == null || this.sp.named(other.head)) return this.done(`Both have names already: drag the speakers across one at a time.`);
    const said = this.naming(other.head, named.name!);
    this.done(`${this.colName(other)} is ${named.name}. ${said}`);
  }
  confirmClear() {
    const took: string[] = [];
    for (let guard = 0; guard < 200; guard++) { // one at a time, laid out again after each: taking one can change the next
      this.layout();
      const k = this.cols.flatMap((c) => c.cards).find((x) => x.guess && x.clear);
      if (!k) break;
      const who = this.colName(this.colOf(k.id)!);
      if (this.confirm(k.id) == null) break;
      took.push(`${this.label(k.id)} as ${who}`);
    }
    this.done(took.length ? `Confirmed ${took.join(", ")}.` : "");
  }

  change(el: HTMLInputElement) {
    const sp = this.sp, d = el.dataset;
    if (d.note != null) { sp.setNote(+d.note, el.value); this.host.changed(); return; }
    if (d.chr != null) { const c = sp.clusters[+d.chr]; if (c?.under != null) { sp.putUnder(+d.chr, c.under, "voice", el.value); this.host.changed(); } return; }
    if (d.name != null) {
      const col = this.cols.find((c) => c.key === d.name), n = el.value.trim();
      if (!col || col.head == null || !n || n === col.name) return;
      const was = this.colName(col), said = this.naming(col.head, n);
      this.done(col.known ? `${was} is ${n} now. ${said}` : `${was} is ${n}. ${said}`);
    }
  }
  click(e: MouseEvent) {
    const t = (e.target as Element).closest<HTMLElement>("button");
    if (!t) {
      const c = (e.target as Element).closest<HTMLElement>(".wb-card");
      if (c && !(e.target as Element).closest("input")) { this.select(+c.dataset.card!); }
      return;
    }
    const d = t.dataset, sp = this.sp;
    if ("view" in d) { this.view = this.view === "map" ? "board" : "map"; this.note = ""; this.render(); this.dlg.querySelector<HTMLElement>("[data-view]")?.focus(); }
    else if (d.play) { const id = +d.play; if (this.sel !== id) { this.sel = id; this.render(); } this.play(id, 0, true); }
    else if (d.clip && this.sel != null) this.play(this.sel, +d.clip, true, +d.clip);
    else if ("another" in d) this.another();
    else if (d.cw && this.sel != null) this.split(this.sel, t);
    else if (d.yes) { const said = this.confirm(+d.yes); this.nextGuess(+d.yes); this.done(said ?? ""); }
    else if (d.no) { this.sel = +d.no; this.reject(+d.no); }
    else if (d.as) {
      const id = +d.as, c = sp.clusters[id];
      if (c?.under == null) return;
      sp.putUnder(id, sp.personOf(id), c.as === "voice" ? "same" : "voice");
      this.done(c.as === "voice" ? `${this.label(id)} is ${sp.nameOf(id)} doing a voice. Kept apart from their own.` : `${this.label(id)} is ${sp.nameOf(id)}'s own voice.`);
    }
    else if (d.role && d.of) this.giveRole(d.of, d.role as Role, true);
    else if ("clear" in d) this.confirmClear();
    else if ("close" in d) this.dlg.close();
  }
  /** After confirming `id`: select the next guess on the board (in reading order), else stay. */
  nextGuess(id: number) {
    const before = this.cols.flatMap((c) => c.cards.map((k) => ({ id: k.id, guess: k.guess })));
    this.layout();
    const guesses = new Set(this.cols.flatMap((c) => c.cards.filter((k) => k.guess).map((k) => k.id)));
    const from = before.findIndex((k) => k.id === id);
    const next = [...before.slice(from + 1), ...before.slice(0, from)].find((k) => guesses.has(k.id));
    this.sel = next?.id ?? id;
  }
  select(id: number) { if (this.sel === id) return; this.sel = id; this.render(); this.focusSel(); }
  markSel() { for (const c of this.dlg.querySelectorAll<HTMLElement>(".wb-card")) { const on = +c.dataset.card! === this.sel; c.classList.toggle("sel", on); c.tabIndex = on ? 0 : -1; } }
  key(e: KeyboardEvent) {
    const el = e.target as HTMLElement;
    if (el.matches("input")) { if (e.key === "Enter") { e.preventDefault(); el.blur(); } return; }
    if (this.view !== "board" || this.sel == null || e.metaKey || e.ctrlKey || e.altKey) return;
    const id = this.sel, col = this.colOf(id);
    if (!col) return;
    const ci = this.cols.indexOf(col), ri = col.cards.findIndex((k) => k.id === id);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { const k = col.cards[ri + (e.key === "ArrowDown" ? 1 : -1)]; if (k) this.select(k.id); }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const step = e.key === "ArrowRight" ? 1 : -1;
      for (let c = ci + step; c >= 0 && c < this.cols.length; c += step) { const k = this.cols[c].cards[Math.min(ri, this.cols[c].cards.length - 1)]; if (k) { this.select(k.id); break; } }
    }
    else if (e.key === " ") this.play(id, this.playingId === id ? this.playingClip + 1 : 0);
    else if (e.key === "Enter") { if (this.cardOf(id)?.guess) { const said = this.confirm(id); this.nextGuess(id); this.done(said ?? ""); } }
    else if (e.key === "Backspace" || e.key === "Delete") this.reject(id);
    else if (/^[1-9]$/.test(e.key)) { const to = this.cols[+e.key - 1]; if (to) this.moveTo(id, to.key); }
    else if (/^[hga]$/i.test(e.key)) this.giveRole(col.key, ({ h: "host", g: "guest", a: "ad" } as const)[e.key.toLowerCase() as "h" | "g" | "a"], true);
    else return;
    e.preventDefault();
    if (!this.dlg.contains(document.activeElement) || document.activeElement === this.dlg || (document.activeElement as HTMLElement).matches(".wb-card, .wb-card button")) this.focusSel();
  }

  /** Plays clip `k` of speaker `id` (the button toggles: stop if it's playing). */
  play(id: number, k: number, toggle = false, clip?: number) {
    const was = this.playingId, wasClip = this.playingClip;
    this.stop();
    if (toggle && was === id && (clip == null || wasClip === clip)) return;
    const clips = this.shown.get(id) || this.clips(id, this.turns());
    if (!clips.length) return;
    k %= clips.length;
    const t = clips[k];
    if (!this.host.play(Math.max(0, t.start - 0.15), Math.min(t.end, t.start + CLIP_S) + 0.25)) return;
    this.playingId = id;
    this.playingClip = k;
    const b = this.dlg.querySelector(`[data-play="${id}"]`);
    if (b) { b.classList.add("on"); b.innerHTML = STOP; }
    const cb = this.dlg.querySelector(`[data-card="${id}"] [data-clip="${k}"]`);
    if (cb) { cb.classList.add("on"); cb.innerHTML = STOP; }
    const ph = this.dlg.querySelector<HTMLElement>(`[data-card="${id}"] .wb-ph`), dur = this.host.duration() || 1;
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
    if (this.playingId != null) this.host.stop();
    this.playingId = null;
    for (const p of this.dlg.querySelectorAll(".wb-play.on, .wb-cplay.on")) { p.classList.remove("on"); p.innerHTML = PLAY; }
    for (const p of this.dlg.querySelectorAll<HTMLElement>(".wb-ph")) p.style.display = "none";
  }
}
