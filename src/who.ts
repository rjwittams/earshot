// Who said these words (docs/mockups/speakers-next.html): a small box over a stretch of words asking who said them.
// The transcript asks it for words selected by dragging across them; Who's who asks it for a clip's words from the
// one clicked on (the voice changes there). Either way the answer goes to Speakers.give, which moves the words'
// prints with them.
// Below, "What is this?" marks the same words as talk, an ad, the theme or a clip instead (marks.ts).

import type { AudioOf, Speakers } from "./speakers.ts";
import { MARK_NAME, type MarkKind } from "./marks.ts";
import type { Segment, Word } from "./types.ts";

export interface WhoOption {
  /** null: someone new */
  id: number | null;
  label: string;
  /** colour slot */
  hue?: number;
  /** who the words are labelled as now */
  now?: boolean;
  /** how alike the words' voice and theirs are */
  sim?: number;
}
export interface WhoAsk {
  title: string;
  options: WhoOption[];
  note?: string;
  /** the answer: a speaker, or null for someone new */
  pick(id: number | null): void;
  /** closed without an answer */
  cancel?(): void;
  /** what the words are marked as now, and marking them (instead of saying who said them) */
  marks?: { now: MarkKind | null; pick(kind: MarkKind): void };
}

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
let open: (() => void) | null = null;

/** Opens the box in `host` (the page, or a dialog: anything outside a modal dialog can't be clicked), above `at`
 * (the words, in viewport coordinates), or below them if there's no room. Keys: 1-9 pick, N someone new, Esc
 * cancels. Returns a function that closes it. */
export function askWho(host: HTMLElement, at: DOMRect, ask: WhoAsk) {
  open?.();
  const box = document.createElement("div");
  box.className = "who-ask";
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-label", ask.title);
  const people = ask.options.filter((o) => o.id != null);
  box.innerHTML = `<h4>${esc(ask.title)}</h4><div class="who-opts">${people.map((o, k) => `<button type="button" data-k="${k}"${o.hue != null ? ` style="--c:var(--spk${o.hue % 6})"` : ""}><i></i>${esc(o.label)}${o.now ? " <small>(now)</small>" : o.sim != null ? ` <small>${o.sim.toFixed(2)}</small>` : ""}${k < 9 ? `<kbd>${k + 1}</kbd>` : ""}</button>`).join("")}<button type="button" data-new>Someone new<kbd>N</kbd></button></div>${ask.note ? `<p>${esc(ask.note)}</p>` : ""}${ask.marks ? `<div class="who-marks" role="group" aria-label="What is this?">What is this?${(["talk", "ad", "theme", "clip"] as MarkKind[]).map((k) => `<button type="button" data-mark="${k}" aria-pressed="${(ask.marks!.now ?? "talk") === k}">${MARK_NAME[k]}</button>`).join("")}</div>` : ""}`;
  box.style.visibility = "hidden";
  host.append(box);
  const h = box.offsetHeight, w = box.offsetWidth, vw = document.documentElement.clientWidth;
  box.style.left = `${Math.max(8, Math.min(at.left, vw - w - 8))}px`;
  box.style.top = `${at.top - h - 8 >= 8 ? at.top - h - 8 : at.bottom + 6}px`;
  box.style.visibility = "";
  let done = false;
  const back = document.activeElement as HTMLElement | null;
  const close = (answer?: number | null) => {
    if (done) return;
    done = true;
    open = null;
    box.remove();
    if (back?.isConnected) back.focus({ preventScroll: true });
    removeEventListener("keydown", key, true);
    removeEventListener("pointerdown", outside, true);
    if (answer === undefined) ask.cancel?.(); else ask.pick(answer);
  };
  const key = (e: KeyboardEvent) => {
    if ((e.target as Element)?.closest?.("input, textarea")) return;
    const k = /^[1-9]$/.test(e.key) ? people[+e.key - 1] : null;
    if (e.key === "Escape") close();
    else if (k) close(k.id);
    else if (e.key.toLowerCase() === "n") close(null);
    else return;
    e.preventDefault(); // (Escape would close the dialog it's in, too)
    e.stopPropagation();
  };
  const outside = (e: PointerEvent) => { if (!box.contains(e.target as Node)) close(); };
  box.addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLButtonElement>("button");
    if (b?.dataset.mark) { close(); ask.marks?.pick(b.dataset.mark as MarkKind); }
    else if (b) close(b.dataset.k != null ? people[+b.dataset.k].id : null);
  });
  addEventListener("keydown", key, true);
  setTimeout(() => addEventListener("pointerdown", outside, true)); // not the click that opened it
  open = () => close();
  box.querySelector<HTMLButtonElement>("button")?.focus({ preventScroll: true });
  return () => close();
}

/** The people to offer for `words` (one stretch, in order): everyone labelled in `segments`, closest in voice first
 * when the words are long enough for a print (and the voice model is loaded), else closest in time; whoever they're
 * labelled as now last. */
export async function whoFor(sp: Speakers, words: readonly Word[], segments: readonly Pick<Segment, "words">[], audioOf?: AudioOf): Promise<WhoOption[]> {
  const t0 = words[0].start, t1 = words[words.length - 1].end, now = words[0].speaker;
  const near = new Map<number, number>(), given = new Set(words); // speaker -> how far from the words they talk (s)
  for (const s of segments) for (const w of s.words || []) {
    if (w.speaker == null || w.tent || given.has(w) || sp.clusters[w.speaker]?.merged != null) continue;
    const d = w.end < t0 ? t0 - w.end : w.start > t1 ? w.start - t1 : 0;
    near.set(w.speaker, Math.min(near.get(w.speaker) ?? Infinity, d));
  }
  if (now != null) near.set(now, near.get(now) ?? Infinity);
  const sims = audioOf && sp.model && t1 - t0 >= 1 ? sp.sims(await sp.model.embed(audioOf(Math.max(0, t0 - 0.05), t1 + 0.05))) : null;
  return [...near.keys()]
    .map((id) => ({ id, label: sp.partName(id), hue: sp.personOf(id), now: id === now, sim: sims?.get(id) }))
    .sort((a, b) => +a.now - +b.now || (sims ? (b.sim ?? -2) - (a.sim ?? -2) : near.get(a.id)! - near.get(b.id)!));
}
