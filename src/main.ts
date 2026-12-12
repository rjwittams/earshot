// The demo page. meters.js must load first: it counts GPU and WebAssembly memory as they are created.
import { snapshot, countModelsWith } from "./meters.ts";
import { openModels, Speech, Voice } from "./engine.ts";
import type { Models, Where } from "./engine.ts";
import { keepInView } from "./popup.ts";
import { LANGUAGES, storedModels, deleteStoredModel, modelDownload, modelSize, fetchModel, fetchCached, VOICE_KEY } from "./modelstore.ts";
import { ask, askFirst, track, progressLine, StorePanel, fmtBytes, onStoreChange, storeChanged, type Group, type Item, type Need } from "./downloads.ts";
import { loadRegistry, pickEntry, entryBytes, directionDir, fileUrl, fileKey, REGISTRY, RUNTIME_WASM, RUNTIME_HASH, RUNTIME_BYTES, type Registry } from "./mt.ts";
import type { ChunkTiming, DecoderDevice, Device, Manifest } from "./asr.ts";
import { SAMPLE_RATE } from "./features.ts";
import { decodeAudio } from "./decode.ts";
import { fingerprint, transcriptKey, loadTranscript, transcriptSaver, transcriptsSize, forgetAllTranscripts, saveSpeakers } from "./store.ts";
import type { SavedSpeakers, SavedTranscript } from "./store.ts";
import { Translations } from "./translation.ts";
import { searchPodcasts, episodesOf, readFeed, fetchAudio, isAudioUrl, Blocked } from "./podcasts.ts";
import type { Podcast, Episode } from "./podcasts.ts";
import { LiveSession, wavBlob } from "./live.ts";
import { runBenchmark, formatResults, deviceInfo } from "./benchmark.ts";
import { Overview } from "./overview.ts";
import { Picker } from "./picker.ts";
import type { PickerGroup } from "./picker.ts";
import { TranscriptView } from "./transcript.ts";
import type { ColumnWidths } from "./transcript.ts";
import { Loudness } from "./loudness.ts";
import { findPauses, PauseSkipper, skipStretches, timeSaved } from "./silence.ts";
import { Speakers } from "./speakers.ts";
import { openVoices, voicesBytes } from "./voicestore.ts";
import { Walk } from "./walk.ts";
import { askWho, whoFor } from "./who.ts";
import type { MarkKind } from "./marks.ts";
import type { AudioOf, SeedVoice, SpeakerSegment } from "./speakers.ts";
import { labelled } from "./words.ts";
import type { Segment, Word } from "./types.ts";

declare global {
  interface Window {
    /** for the console and tests */
    app: {
      readonly asr: Speech | null;
      readonly segments: Segment[];
      readonly view: TranscriptView;
      readonly speakers: Speakers | null;
      snapshot: typeof snapshot;
    };
  }
}

type Source = "mic" | "tab" | "media";
type Pace = "live" | "ahead";
type Preset = "script" | "timeline";
type MediaKind = "example" | "file" | "recording" | "podcast";
/** A demo clip's sidecar JSON: its title, where it comes from, and voice prints of the people in it. */
interface MediaMeta { title: string; source: string; url: string; voices?: SeedVoice[] }
interface LoadedMedia { blob: Blob; audio: Float32Array; meta: MediaMeta | null; print: string | null } // print: null for a recording, which isn't kept
interface MediaItem {
  id: string;
  label: string;
  url?: string;
  meta?: string;
  kind?: MediaKind;
  name?: string;
  blob?: Blob;
  loaded?: LoadedMedia;
  /** a podcast episode: where its audio came from, for links */
  episode?: Episode;
}
type StageKey = "features" | "encoder" | "decoder" | "align";
interface RunStats { audioS: number; totalS: number; features: number; encoder: number; decoder: number; align: number; tokens: number }
/** What the transcript shows now: a finished (or running ahead) transcript, or a live one. */
type Shown =
  | { live?: false; done: Segment[]; partial?: Segment; finals?: undefined; pending?: undefined }
  | { live: true; finals: Segment[]; tentative: string; session: LiveSession; pending?: Segment[]; done?: undefined; partial?: undefined };

// every id asked for is on the page, as the element type asked for
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
/** Whatever was thrown, read as an Error (its message and name), as the page always has. */
const asError = (e: unknown) => e as Error;
const params = new URLSearchParams(location.search);
// A link can recreate a view (Copy link writes one): its settings override the remembered ones and are remembered.
// source mic|tab|media, media (an example's id), pace live|ahead, view script|timeline, wave 0|1, line 0|1,
// speakers 0|1, speed; and, read later: lang, style, run (transcribe the example on load), t (then play from), full.
const LINKED: [param: string, key: string, ok: (v: string) => boolean][] = [
  ["source", "source", (v) => ["mic", "tab", "media"].includes(v)],
  ["media", "media", (v) => ["reading", "kennedy", "britt"].includes(v)],
  ["pace", "pace", (v) => v === "live" || v === "ahead"],
  ["view", "view", (v) => v === "script" || v === "timeline"],
  ["wave", "wave", (v) => v === "0" || v === "1"],
  ["line", "tlFit", (v) => v === "0" || v === "1"],
  ["speakers", "speakers", (v) => v === "0" || v === "1"],
  ["speed", "speed", (v) => ["0.75", "1", "1.25", "1.5", "2", "3"].includes(v)],
];
for (const [param, key, ok] of LINKED) { const v = params.get(param); if (v != null && ok(v)) localStorage.setItem(key, v); }
const MODELS = [
  { id: "q4", name: "Nano", why: "Fast on phones and laptops alike." },
  { id: "large-q4", name: "Transcribe 2.0", why: "The full-size model: about four times slower, slightly more accurate." },
];
const names = new Intl.DisplayNames(["en"], { type: "language" });
for (const l of LANGUAGES) $("lang").append(new Option(names.of(l), l));
if (LANGUAGES.includes(params.get("lang") || "")) $<HTMLSelectElement>("lang").value = params.get("lang")!;
if (params.get("style") === "clean") $<HTMLSelectElement>("mode").value = "clean";

// the model: being checked for on this device, waiting for a click to download, or loading (see loadModel)
let modelWait: "check" | "click" | "loading" = "check";
let afterLoad: (() => void) | null = null;
let asr: Speech | null = null, audio: Float32Array | null = null, audioName = "audio", segments: Segment[] = [], busy = false,
  live: LiveSession | null = null, lastRun: RunStats | null = null, lastLive: { latencyMs: number } | null = null;
window.app = { get asr() { return asr; }, get segments() { return segments; }, get view() { return tview; }, get speakers() { return speakers; }, snapshot }; // for the console and tests

const mb = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${Math.round(b / 1e6)} MB`);
const ms = (x: number) => `${Math.round(x)} ms`;

// ---- overview + player ------------------------------------------------------------------------------------
const loudness = new Loudness();
// a click or drag on the overview brings that part of the transcript into view, and moves playback there
const overview = new Overview($<HTMLCanvasElement>("tape"), { loudness, onSeek: (t, { dragging } = {}) => { scrollToTime(t, dragging); seek(t); } });
const player = $<HTMLAudioElement>("player");
let doneRanges: [number, number][] | null = null; // run ahead: the stretches transcribed so far (null: all)
let wantFrom = 0; // run ahead goes on from here: where playback was last put
function seek(t: number) {
  wantFrom = t;
  if (!player.src || live) return;
  player.currentTime = t;
  overview.setPlayhead(t);
  highlight();
}
$("play").onclick = () => (player.paused ? player.play() : player.pause());
// playback speed: the player's rate, and when media plays along, how fast it is fed to the model
let rate = [0.75, 1, 1.25, 1.5, 2, 3].includes(Number(localStorage.getItem("speed"))) ? Number(localStorage.getItem("speed")) : 1;
$<HTMLSelectElement>("speed").value = String(rate);
player.preservesPitch = true;
player.playbackRate = rate;
$("speed").onchange = () => {
  rate = +$<HTMLSelectElement>("speed").value;
  localStorage.setItem("speed", String(rate));
  player.playbackRate = rate;
  if (live?.media) live.setRate(rate);
};
player.addEventListener("loadedmetadata", () => (player.playbackRate = rate)); // a new source resets it
// skipping pauses: the long silences in a recording are shortened as it plays
const skipper = new PauseSkipper(player, () => rate, (from, to) =>
  segments.filter((s) => s.end >= from && s.start <= to).flatMap((s) => s.words || []).filter((w) => w.end >= from && w.start <= to));
skipper.setEnabled(localStorage.getItem("skipPauses") === "1");
$<HTMLInputElement>("skipPauses").checked = skipper.enabled;
$<HTMLInputElement>("skipPauses").onchange = () => {
  skipper.setEnabled($<HTMLInputElement>("skipPauses").checked);
  localStorage.setItem("skipPauses", skipper.enabled ? "1" : "0");
};
// skipping marked stretches (marks.ts): ads (marked, or said by an ad reader) and the theme, jumped over whole
const skipKinds = new Set(["ads", "theme"].filter((k) => localStorage.getItem(`skip-${k}`) === "1"));
let jumpCache: { key: string; ads: [number, number][]; theme: [number, number][] } | null = null;
/** The stretches marked as ads and as theme in the transcript now (worked out again only when something changed). */
function markedStretches() {
  const sp = speakers, key = `${sp ? sp.version : -1}|${segments.length}|${segments.at(-1)?.end ?? 0}|${Speakers.show}`;
  if (jumpCache?.key === key) return jumpCache;
  const words = sp ? segments.flatMap((s) => (s.words || []).filter((w) => !w.tent)) : [];
  const kinds = words.map((w) => sp!.markOf(w.start, w.speaker)?.kind);
  const end = player.duration || Infinity;
  return (jumpCache = { key, ads: skipStretches(words, (i) => kinds[i] === "ad", end), theme: skipStretches(words, (i) => kinds[i] === "theme", end) });
}
skipper.setJumps(() => {
  if (!skipKinds.size || !speakers) return [];
  const m = markedStretches();
  return [...(skipKinds.has("ads") ? m.ads : []), ...(skipKinds.has("theme") ? m.theme : [])].sort((a, b) => a[0] - b[0]);
});
/** Show the ads and theme to skip, if the recording has any, with how long they are. */
function skipsReadout() {
  const m = speakers && !live ? markedStretches() : { ads: [], theme: [] };
  const show = (kind: "ads" | "theme", list: [number, number][], what: string) => {
    const secs = list.reduce((s, [a, b]) => s + b - a, 0), mins = Math.round(secs / 60);
    $(kind === "ads" ? "skipAdsOpt" : "skipThemeOpt").hidden = !list.length;
    const el = $(kind === "ads" ? "adsSaved" : "themeSaved");
    el.textContent = list.length ? `(${mins >= 1 ? `${mins} min` : `${Math.round(secs)} s`})` : "";
    el.title = `${list.length} ${what}`;
  };
  show("ads", m.ads, m.ads.length === 1 ? "ad" : "ads");
  show("theme", m.theme, m.theme.length === 1 ? "stretch of theme" : "stretches of theme");
  skipper.refresh();
}
for (const [id, kind] of [["skipAds", "ads"], ["skipTheme", "theme"]] as const) {
  const box = $<HTMLInputElement>(id);
  box.checked = skipKinds.has(kind);
  box.onchange = () => {
    if (box.checked) skipKinds.add(kind); else skipKinds.delete(kind);
    localStorage.setItem(`skip-${kind}`, box.checked ? "1" : "0");
    skipsReadout();
  };
}
/** Measure a recording's loudness, and find its pauses from that. */
function measure(a: Float32Array | null) {
  if (!a) { skipper.setCuts([]); overview.setPauses([]); tview.setPauses([]); $("pausesSaved").textContent = ""; return; }
  loudness.fromAudio(a, SAMPLE_RATE);
  const { cuts } = findPauses(loudness.env, loudness.step);
  skipper.setCuts(cuts);
  overview.setPauses(cuts);
  tview.setPauses(cuts);
  const saved = timeSaved(cuts), m = Math.round(saved / 60);
  $("pausesSaved").textContent = saved < 1 ? "" : `(${m >= 1 ? `${m} min` : `${Math.round(saved)} s`})`;
  $("pausesSaved").title = `${cuts.length} pauses shortened, ${Math.round((100 * saved) / (a.length / SAMPLE_RATE))}% of the recording`;
}
player.addEventListener("play", () => { $("play").textContent = "Pause"; pinned = false; $("latest").hidden = true; requestAnimationFrame(follow); });
player.addEventListener("pause", () => ($("play").textContent = "Play"));
player.addEventListener("ended", () => ($("play").textContent = "Play"));
const playFrom = (t: number) => { seek(t); player.play(); };
const tview = new TranscriptView($("tview"), { onSeek: playFrom, loudness });
// Two presets of one view: Script (words flow like text) and Timeline (words placed by time). The waveform is an
// option for Script (Timeline always has it); squeezing words onto one line is an option for Timeline.
let preset: Preset = localStorage.getItem("view") === "timeline" ? "timeline" : "script", shown: Shown = { done: [] };
$<HTMLInputElement>("wave").checked = localStorage.getItem("wave") != null ? localStorage.getItem("wave") === "1" : localStorage.getItem("view") === "score";
$<HTMLInputElement>("tlFit").checked = localStorage.getItem("tlFit") === "1";
function applyView() {
  for (const r of document.querySelectorAll<HTMLInputElement>("input[name=view]")) r.checked = r.value === preset;
  $("waveOpt").hidden = preset === "timeline";
  $("tlOpt").hidden = preset !== "timeline";
  tview.set({ pace: preset === "timeline" ? "time" : "text", wave: $<HTMLInputElement>("wave").checked, fit: $<HTMLInputElement>("tlFit").checked });
}
// the radios' values are the presets
for (const r of document.querySelectorAll<HTMLInputElement>("input[name=view]")) r.onchange = () => { preset = r.value as Preset; localStorage.setItem("view", preset); applyView(); trStatus(); };
$("wave").onchange = () => { localStorage.setItem("wave", $<HTMLInputElement>("wave").checked ? "1" : "0"); applyView(); };
$("tlFit").onchange = () => { localStorage.setItem("tlFit", $<HTMLInputElement>("tlFit").checked ? "1" : "0"); applyView(); };
// ---- translation: each sentence, as it comes, set under its paragraph -----------------------------------
const trSel = $<HTMLSelectElement>("trTo");
for (const l of LANGUAGES) trSel.append(new Option(names.of(l), l));
let trSaid = "";
function trStatus(text = trSaid) {
  trSaid = text;
  $("trStatus").textContent = text || (trSel.value && preset === "timeline" ? "Translations show in Script" : "");
}
const translations = new Translations({ onLines: (lines, lang) => tview.setTranslations(lines, lang), onStatus: trStatus, track, onNeed: askTranslation });
/** Before translating from→to: what it needs that isn't stored, and whether to download it (asked, by default). */
async function askTranslation(from: string, to: string): Promise<boolean> {
  const needs = await translationNeeds(from, to).catch(() => []); // if the list can't be read, translating says why
  if (!needs.length) return true;
  const other = from === "en" ? to : to === "en" ? from : null;
  const ok = await ask(trSel, null, `Download the ${names.of(to)} translation?`,
    other ? `Translating between ${names.of(other)} and English needs these models, from Hugging Face.`
      : `Translating ${names.of(from)} to ${names.of(to)} goes through English and needs these models, from Hugging Face.`, needs);
  if (!ok && trSel.value === to) { trSel.value = ""; localStorage.setItem("translateTo", ""); translations.setTarget(null); trStatus(""); }
  return ok;
}
let registry: Promise<Registry> | null = null;
const translationRegistry = () => (registry ??= loadRegistry().catch((e) => { registry = null; throw e; }));
const routeOf = (from: string, to: string): [string, string][] => (from === "en" || to === "en" ? [[from, to]] : [[from, "en"], ["en", to]]);
async function translationNeeds(from: string, to: string): Promise<Need[]> {
  const reg = await translationRegistry(), route = routeOf(from, to);
  const have = await storedModels({ ...Object.fromEntries(route.map(([a, z]) => [`${a}-${z}`, directionDir(reg, a, z)])), rt: RUNTIME_WASM });
  const needs: Need[] = [];
  for (const [a, z] of route) {
    const e = pickEntry(reg, a, z);
    if (e && !have[`${a}-${z}`]) needs.push({ name: `${names.of(a)} to ${names.of(z)}`, bytes: entryBytes(e) });
  }
  if (!have.rt) needs.push({ name: "Translation runtime (once, for every language)", bytes: RUNTIME_BYTES });
  return needs;
}
/** The language the model heard most of (chunk by chunk), when it was left to work it out. */
function heardLanguage(segs: Segment[]): string | null {
  const n = new Map<string, number>();
  for (const s of segs) if (s.language) n.set(s.language, (n.get(s.language) || 0) + s.end - s.start);
  return [...n].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
}
let heard: string | null = null;
const syncTranslations = (segs: Segment[]) => {
  const h = $<HTMLSelectElement>("lang").value ? null : heardLanguage(segs);
  if (h !== heard) { heard = h; optsSummary(); }
  // the language picked, else the one heard; transcripts saved before the model said which are guessed from the words
  if (trSel.value) translations.sync(segs, $<HTMLSelectElement>("lang").value || heard);
};
trSel.value = localStorage.getItem("translateTo") || "";
translations.setTarget(trSel.value || null);
trSel.onchange = () => {
  localStorage.setItem("translateTo", trSel.value);
  translations.setTarget(trSel.value || null);
  syncTranslations(shown.live ? shown.finals : shown.done);
  trStatus();
};
// column widths chosen by dragging a divider, per preset
try { const c = JSON.parse(localStorage.getItem("colEm") || "null") as ColumnWidths | null; if (c) tview.opts.colEm = { text: c.text ?? null, time: c.time ?? null }; } catch { /* a bad value: the defaults */ }
tview.onColumns = (c) => localStorage.setItem("colEm", JSON.stringify(c));
applyView();
function rerender() {
  shown.live ? renderLive(shown.finals, shown.tentative, shown.session, shown.pending) : shown.done.length || shown.partial ? render(shown.done, shown.partial) : null;
}
// ---- speakers ---------------------------------------------------------------------------------------------
let speakers: Speakers | null = null, voiceModel: Voice | null = null, labelling: Promise<void> = Promise.resolve();
// the views ask for names and chips only while speakers are on
const spkUI = { // what the views need to show speakers
  active: () => !!speakers,
  name: (id: number) => speakers!.nameOf(id),
  chip: (id: number) => chip(id),
  version: () => speakers?.version || 0,
  who: (id: number) => speakers?.who(id) ?? id,
  hue: (id: number) => speakers?.personOf(id) ?? id,
  voice: (id: number) => (speakers?.clusters[id]?.as === "voice" ? speakers.nameOf(id) : null),
  mark: (t: number, speaker: number | null) => speakers?.markOf(t, speaker) ?? null,
};
tview.spk = spkUI;
function chip(id: number) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = speakers!.clusters[id]?.as === "voice" ? "spk voice" : "spk";
  b.style.setProperty("--c", `var(--spk${speakers!.personOf(id) % 6})`);
  b.textContent = speakers!.nameOf(id);
  b.title = speakers!.named(id) ? "Who's this? (rename)" : "Who's this?";
  b.onclick = (e) => { e.stopPropagation(); if (!walk.open(id)) nameChip(b, id); };
  return b;
}
/** Names a speaker in a field laid over their chip. The view rebuilds its chips whenever it lays out (new words,
 * speakers labelled), so the field lives outside them, in the view but not of it, and keeps its focus meanwhile. */
let naming: HTMLInputElement | null = null;
function nameChip(b: HTMLButtonElement, id: number) {
  naming?.blur();
  const host = $("tview"), r = b.getBoundingClientRect(), h = host.getBoundingClientRect();
  const inp = document.createElement("input");
  naming = inp;
  inp.className = "spk spk-edit";
  inp.style.setProperty("--c", `var(--spk${speakers!.personOf(id) % 6})`);
  inp.style.left = `${r.left - h.left}px`;
  inp.style.top = `${r.top - h.top}px`;
  inp.style.minWidth = `${Math.max(r.width, 120)}px`;
  inp.value = speakers!.named(id) ? speakers!.nameOf(id) : "";
  inp.placeholder = speakers!.nameOf(id);
  inp.setAttribute("aria-label", `Name for ${speakers!.nameOf(id)}`);
  // suggest the names already known: picking one says this is that person (merged, if they're in this recording)
  const known = new Set([...Speakers.saved().map((v) => v.name), ...speakers!.clusters.map((c, i) => (i !== id && c.merged == null ? c.name : null))].filter((n): n is string => !!n));
  $("voiceNames").replaceChildren(...[...known].map((n) => new Option(n)));
  inp.setAttribute("list", "voiceNames");
  host.append(inp);
  inp.select(); // typing replaces the name
  let done = false;
  const finish = (save: boolean) => {
    if (done) return;
    done = true;
    naming = null;
    inp.remove();
    if (save && inp.value.trim() && speakers) {
      const to = speakers.rename(id, inp.value);
      if (to !== id) relabel(id, to);
      keepSpeakers();
    }
    tview.refresh();
    voicesReadout();
  };
  inp.onkeydown = (e) => { if (e.key === "Enter") finish(true); else if (e.key === "Escape") finish(false); };
  inp.onblur = () => finish(true);
}
// Who's who: a board with a column per person (walk.ts, board.ts), playing clips of each speaker on the player
let clipEnd = Infinity;
const walk = new Walk({
  speakers: () => speakers,
  segments: () => whoSegments(),
  duration: () => (live ? live.total / 16000 : audio ? audio.length / 16000 : player.duration || 0),
  canPlay: () => !!player.src && !live,
  play: (t0, t1) => {
    if (!player.src || live) return false;
    seek(t0);
    clipEnd = t1;
    player.play();
    return true;
  },
  stop: () => { clipEnd = Infinity; player.pause(); },
  playing: () => {
    if (player.paused || clipEnd === Infinity) return null;
    if (player.currentTime >= clipEnd) { clipEnd = Infinity; player.pause(); return null; }
    return player.currentTime;
  },
  changed: () => { tview.refresh(); keepSpeakers(); voicesReadout(); },
  relabel: (from, to) => relabel(from, to),
  askWho: (words, at, title, done) => askWhoSaid(words, at, walk.dlg, title, done),
});
player.addEventListener("pause", () => (clipEnd = Infinity));
// Who said these words (who.ts): drag across words in the transcript, or click one and shift-click another, and
// say who said them; Who's who does the same for a clip, from the word where the voice changes
/** The recording's audio, for voice prints (live: what's been heard so far). */
const audioNow = (): AudioOf | undefined => (live ? (a, b) => live!.audioRange(a, b) : audio ? audioOfClip(audio) : undefined);
/** `words` are `to`'s now (null: someone new), and their prints go with them: after any labelling under way. */
function giveWords(words: Word[], to: number | null) {
  const sp = speakers;
  if (!sp || !words.length) return labelling;
  labelling = labelling.then(() => sp.give(words, to, audioNow())).then(() => {
    if (sp !== speakers) return;
    tview.refresh(); keepSpeakers(); voicesReadout(); whoReadout();
    if (walk.dlg.open) walk.render();
  }).catch((e) => console.error(e));
  return labelling;
}
/** Asks who said `words` over `at` (in `host`: the page, or the dialog it's asked from), and gives them to them. */
async function askWhoSaid(words: Word[], at: DOMRect, host: HTMLElement, title: string, done?: (given: boolean) => void, markable = false) {
  const sp = speakers;
  if (!sp || !words.length) return done?.(false);
  const options = await whoFor(sp, words, whoSegments(), audioNow());
  const long = !!sp.model && words[words.length - 1].end - words[0].start >= 1;
  askWho(host, at, {
    title, options,
    note: long ? "Their voice print goes with them." : "Too short for a voice print: only the label changes.",
    pick: (id) => { giveWords(words, id); done?.(true); },
    cancel: () => done?.(false),
    // what the words are: the most common mark among them
    marks: markable ? {
      now: (() => { const n = new Map<string, number>(); for (const w of words) { const k = sp.markOf(w.start, w.speaker)?.kind ?? "talk"; n.set(k, (n.get(k) || 0) + 1); } return [...n].sort((a, b) => b[1] - a[1])[0][0] as MarkKind; })(),
      pick: (kind) => { sp.mark(words[0].start, words[words.length - 1].end, kind); tview.refresh(); keepSpeakers(); },
    } : undefined,
  });
}
tview.onPick = (from, to, at) => {
  const words = whoSegments().flatMap((s) => (s.words || []).filter((w) => !w.tent && w.start >= from && w.start <= to));
  askWhoSaid(words, at, document.body, `Who said ${words.length === 1 ? "this word" : `these ${words.length} words`}?`, () => tview.setPick(null), true);
};
$("whoBtn").onclick = () => walk.open();
/** The committed sentences, during a live run too (where clips can't play yet: the player or microphone is busy). */
const whoSegments = () => (live ? live.finals : busy && !shown.live && shown.done.length > segments.length ? shown.done : segments);
/** The Who's who button: there once a transcript has speakers, saying how many are named. */
let whoTimer = 0;
function whoReadout() { // (after the words settle: it visits every word, and renders come often while transcribing)
  clearTimeout(whoTimer);
  whoTimer = window.setTimeout(whoNow, 500);
}
function whoNow() {
  const b = $("whoBtn"), sp = speakers;
  const ids = sp ? new Set(whoSegments().flatMap((s) => (s.words || []).flatMap((w) => (w.speaker != null && !w.tent ? [w.speaker] : [])))) : new Set<number>();
  b.hidden = ids.size === 0;
  if (!sp || b.hidden) return;
  const people = new Set([...ids].map((i) => sp.who(i))), named = [...people].filter((i) => sp.named(i) && !sp.clusters[i].auto).length;
  b.title = `${people.size} ${people.size === 1 ? "speaker" : "speakers"}, ${named} named: sort them into people, hearing a few clips of each`;
}
/** Words said by speaker `from` are now `to` (two speakers named as one person). */
function relabel(from: number, to: number) {
  const arrays = [segments, shown.done, shown.finals, shown.partial ? [shown.partial] : null, shown.pending, live?.finals];
  for (const arr of arrays) for (const s of arr || []) for (const w of s?.words || []) if (w.speaker === from) w.speaker = to;
}
function voicesReadout() {
  const saved = Speakers.saved(), acts = Speakers.acts();
  $("voicesBox").hidden = !speakers && !saved.length && !acts.length;
  const dlEl = $("voices");
  dlEl.textContent = "";
  const actRow = (a: (typeof acts)[number]) => { // a voice someone does, kept apart from their own
    const dt = document.createElement("dt"), dd = document.createElement("dd"), b = document.createElement("button");
    dt.textContent = `${a.of} as ${a.character || "a voice"}`;
    dt.title = `A voice ${a.of} does, kept apart from their own`;
    dt.className = "act";
    b.className = "btn"; b.textContent = "Forget";
    b.onclick = () => { Speakers.forgetAct(a.of, a.character); voicesReadout(); };
    dd.append(b);
    dlEl.append(dt, dd);
  };
  if (!saved.length && !acts.length) { dlEl.innerHTML = '<dt>None named yet</dt><dd></dd>'; return; }
  for (const v of saved) {
    const dt = document.createElement("dt"), dd = document.createElement("dd"), b = document.createElement("button");
    dt.textContent = v.name;
    if (v.prints.length > 1) dt.title = `${v.prints.length} voice prints, from recordings that sounded different`;
    if (v.prints.length > 1) { const n = document.createElement("small"); n.textContent = ` ${v.prints.length} prints`; dt.append(n); }
    b.className = "btn"; b.textContent = "Forget";
    b.onclick = () => { Speakers.forget(v.name); voicesReadout(); };
    const rn = document.createElement("button");
    rn.className = "btn"; rn.textContent = "Rename";
    rn.title = "Rename this voice everywhere it's recognised";
    rn.onclick = () => {
      const inp = document.createElement("input");
      inp.value = v.name;
      inp.setAttribute("aria-label", `New name for ${v.name}`);
      dt.replaceChildren(inp);
      inp.select();
      let done = false;
      const finish = (save: boolean) => {
        if (done) return;
        done = true;
        const to = inp.value.trim();
        if (save && to && to !== v.name) {
          Speakers.renameSaved(v.name, to);
          if (speakers) { for (const c of speakers.clusters) if (c.name === v.name) c.name = to; speakers.version++; tview.refresh(); keepSpeakers(); }
        }
        voicesReadout();
      };
      inp.onkeydown = (e) => { if (e.key === "Enter") finish(true); else if (e.key === "Escape") finish(false); };
      inp.onblur = () => finish(true);
    };
    dd.append(rn, " ", b);
    dlEl.append(dt, dd);
    for (const x of acts) if (x.of === v.name) actRow(x);
  }
  for (const x of acts) if (!saved.some((v) => v.name === x.of)) actRow(x);
}
// Early guesses for the sentence still being spoken, on a budget. A voice print costs ~15-45 ms on a laptop GPU,
// against hundreds for re-reading a long sentence, so the budget is the guesses' own share: at most GUESS_SHARE of
// the last 10 s, never while a committed sentence waits for the model (live mode is falling behind), and not when
// the models are nearly saturated. One voice print per update, so a loaded GPU simply gets fewer guesses.
const GUESS_SHARE = 0.1, GUESS_MAX_BUSY = 0.9;
let guessing = false;
const guessRuns: [at: number, ms: number][] = [];
function guessSpeakers(session: LiveSession, pending: Segment[] | undefined) {
  if (!speakers || guessing || !pending?.length || session.queue.length) return;
  const now = performance.now();
  while (guessRuns.length && guessRuns[0][0] < now - 10000) guessRuns.shift();
  const spent = guessRuns.reduce((a, [, ms]) => a + ms, 0);
  if (spent > GUESS_SHARE * 10000 || snapshot().modelBusy > GUESS_MAX_BUSY) return;
  guessing = true;
  const s = speakers;
  s.guess(pending, (a, b) => session.audioRange(a, b), session.total / SAMPLE_RATE)
    .then((changed) => {
      if (!changed) return;
      guessRuns.push([performance.now(), voiceModel!.lastRunMs || 0]); // speakers on: the voice model is loaded
      if (s === speakers && live === session) { s.annotate(shown.pending || []); rerender(); }
    })
    .catch((e) => console.error(e))
    .finally(() => { guessing = false; });
}
/** Label segments' words with speakers (queued, one batch at a time), then redraw. */
function labelSpeakers(segs: SpeakerSegment[], audioOf: AudioOf) {
  if (!speakers) return labelling;
  labelling = labelling.then(() => speakers?.label(segs, audioOf)).then(() => { tview.refresh(); keepSpeakers(); whoReadout(); }).catch((e) => console.error(e));
  return labelling;
}
/** The kept transcript on screen (its key in store.ts), whose speakers are kept with it as they change. */
let keptKey: string | null = null, keepTimer = 0;
function keepSpeakers() {
  clearTimeout(keepTimer);
  keepTimer = window.setTimeout(() => {
    skipsReadout();
    if (!keptKey || !speakers || live || !segments.length) return;
    const labels: SavedSpeakers["labels"] = segments.map((s) => [s.start, s.speakersDone && s.words ? s.words.map((w) => w.speaker ?? null) : null]);
    saveSpeakers(keptKey, { state: speakers.state(), labels });
  }, 300);
}
/** A transcript's kept speakers onto its segments; whether they covered them all. */
function restoreSpeakers(kept: SavedSpeakers, segs: Segment[]) {
  if (!speakers) return false;
  speakers.restore(kept.state);
  const byStart = new Map(kept.labels);
  let all = true;
  for (const s of segs) {
    const ids = byStart.get(s.start);
    if (ids && s.words && ids.length === s.words.length) { s.words.forEach((w, i) => { w.speaker = ids[i]; }); s.speakersDone = true; }
    else { s.speakersDone = false; all = false; }
  }
  return all;
}
let keptSpeakers: SavedSpeakers | null = null; // what was kept with the transcript on screen, for turning speakers on later
const audioOfClip = (a: Float32Array): AudioOf => (t0, t1) => a.subarray(Math.floor(t0 * SAMPLE_RATE), Math.floor(t1 * SAMPLE_RATE));
/** The saved voices, loaded from IndexedDB (moved there from localStorage the first time). */
const voicesReady = openVoices().then(() => voicesReadout());
$<HTMLInputElement>("spk").checked = localStorage.getItem("speakers") !== "0"; // on unless turned off
/** Speakers is on but its model isn't stored and wasn't asked for yet: it's asked for when transcribing starts
 * (with the speech model, the first time), not as the page opens. */
let voicePending = false;
/** Transcribing is starting: ask for the voice model now if it's waiting to be asked for (without holding up the start). */
function voiceOnStart() { if (voicePending) { voicePending = false; setSpeakers(true); } }
$("spk").onchange = () => { optsSummary(); setSpeakers($<HTMLInputElement>("spk").checked); };
/** how: "user" (the checkbox: ask now), "startup" (as the page opens: ask when transcribing starts), "asked" (agreed to). */
async function setSpeakers(on: boolean, how: "user" | "startup" | "asked" = "user") {
  if (how !== "startup") localStorage.setItem("speakers", on ? "1" : "0");
  voicePending = false;
  if (!on) { speakers = null; tview.refresh(); voicesReadout(); whoReadout(); return; }
  if (!speakers) { // at once, so a kept transcript shows its speakers while the voice model loads (or waits to be asked for)
    speakers = new Speakers(voiceModel);
    if (demoMeta?.voices) speakers.seed(demoMeta.voices);
    if (!live && segments.length) {
      if (keptSpeakers) restoreSpeakers(keptSpeakers, segments);
      else for (const s of segments) s.speakersDone = false;
    }
    tview.refresh();
  }
  await voicesReady; // names are recognised from the saved voices
  if (!voiceModel) {
    const url = new URL(voiceUrl(), location.href).href;
    if (how !== "asked" && askFirst() && !(await storedModels({ v: url })).v) {
      if (how === "startup") { voicePending = true; return; }
      const label = $("spk").closest("label") as HTMLElement, opts = $("opts").querySelector("summary") as HTMLElement;
      const ok = await ask(label, opts, "Download the voice model?", "Telling speakers apart needs a small voice model (WeSpeaker ResNet34), from Hugging Face.",
        [{ name: "Voice model", bytes: VOICE_BYTES }]);
      if (!ok) { $<HTMLInputElement>("spk").checked = false; localStorage.setItem("speakers", "0"); optsSummary(); speakers = null; tview.refresh(); return; }
    }
    const was = $("status").textContent;
    $("status").textContent = "Loading the voice model…";
    try {
      const job = track("the voice model");
      try { await fetchCached(url, VOICE_KEY, job.progress); } finally { job.done(); }
      voiceModel = await Voice.load(await models(), url, { device: choice.device });
    } catch (e) {
      $("status").innerHTML = "";
      const err = document.createElement("span");
      err.className = "err";
      err.textContent = `The voice model could not be loaded (${asError(e).message}).`;
      $("status").append(err);
      $<HTMLInputElement>("spk").checked = false;
      speakers = null; tview.refresh();
      return;
    }
    $("status").textContent = was;
  }
  if (!$<HTMLInputElement>("spk").checked) return; // turned off while it loaded
  if (!speakers) return;
  speakers.model ??= voiceModel; // labels restored meanwhile stay; the rest are labelled now
  voicesReadout();
  tview.refresh();
  if (!live && audio && segments.length && segments.some((s) => !s.speakersDone)) await labelSpeakers(segments, audioOfClip(audio));
}

let glide: { top: number; until: number } | null = null; // the smooth scroll follow() last started
function follow() {
  overview.setPlayhead(player.currentTime);
  highlight();
  // keep the words being played in sight: one smooth scroll per move, not a fresh one each frame until it arrives
  // (restarting a smooth scroll every frame is left to each browser to blend, and they don't all do it smoothly)
  const y = tview.heightAt(player.currentTime), now = performance.now();
  if (y < tbody.scrollTop || y > tbody.scrollTop + tbody.clientHeight - 60) {
    const top = tview.scrollTarget(player.currentTime, tbody.clientHeight);
    if (!glide || now > glide.until || Math.abs(top - glide.top) > tbody.clientHeight / 2) {
      tbody.scrollTo({ top, behavior: "smooth" });
      glide = { top, until: now + 800 };
    }
  }
  if (!player.paused) requestAnimationFrame(follow);
}
function scrollToTime(t: number, instant?: boolean) {
  pinned = !!live && t > loudness.duration - 2;
  tbody.scrollTo({ top: tview.scrollTarget(t, tbody.clientHeight), behavior: instant ? "instant" : "smooth" });
}
function syncOverview() {
  overview.setTranscript(tview.spans(), doneRanges);
  overview.setView($("tview").hidden ? null : tview.timeRange(tbody.scrollTop, tbody.scrollTop + tbody.clientHeight));
}
tview.onLayout = syncOverview;
const showTape = (on: boolean) => ($("tapeHint").hidden = on);

// ---- model loading ----------------------------------------------------------------------------------------
const oneOf = <T extends string>(v: string | null, options: readonly T[]): T | null => (options.includes(v as T) ? (v as T) : null);
const choice: { model: string; device: Device; decoder: DecoderDevice | null; encoder: "fp16" | "fp32" | null } = {
  model: params.get("model") || "q4",
  device: params.get("device") === "wasm" ? "wasm" : "webgpu",
  decoder: oneOf(params.get("decoder"), ["custom", "webgpu", "wasm"] as const),
  encoder: oneOf(params.get("encoder"), ["fp16", "fp32"] as const),
};
// Model files come from Hugging Face; on this machine or the LAN (development) from app/models, a link to onnx/.
// ?models=hub or ?models=local overrides.
const HUB: Record<string, string> = {
  q4: "https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/",
  "large-q4": "https://huggingface.co/rjwittams/cohere-transcribe-2-onnx-q4/resolve/main/",
};
const VOICE_HUB = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx", VOICE_BYTES = 26_530_309;
const voiceUrl = () => (localModels ? "models/wespeaker/voxceleb_resnet34_LM.onnx" : VOICE_HUB);
const devHost = /^(localhost|127\.\d+\.\d+\.\d+|\[::1\]|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|.+\.local)$/.test(location.hostname);
const localModels = params.get("models") ? params.get("models") === "local" : devHost;
const modelDir = (id: string) => (localModels || !HUB[id] ? `models/${id}/` : HUB[id]);
const modelName = (id: string) => MODELS.find((m) => m.id === id)?.name || id;
$("engineName").textContent = modelName(choice.model);

// The model loads at once if it's stored on this device (or was just chosen in the engine dialog). Otherwise the
// page says how much it downloads and waits for something that needs it: Transcribe, Start listening, a dropped file
// or a podcast episode (or "Download now"). Nothing else on the page changes, so nothing moves.
/** Runs then once the model is ready, downloading it first if need be. */
function withModel(then: () => void) {
  if (asr) { voiceOnStart(); return then(); }
  afterLoad = then;
  if (modelWait !== "click") return voiceOnStart(); // loading already, or still checking: then runs once it's ready
  // the first time: one card for the speech model and (with speakers on) the voice model
  const name = modelName(choice.model), voice = voicePending;
  ask($("start"), null, `Download ${name}?`, `Transcribing needs the speech model${voice ? ", and telling speakers apart a small voice model" : ""}. They run on this device, so they download once, from Hugging Face.`,
    [{ name: `${name} speech model`, bytes: modelBytes }, ...(voice ? [{ name: "Voice model (Tell speakers apart)", bytes: VOICE_BYTES }] : [])]).then((ok) => {
    if (!ok) { afterLoad = null; return; }
    if (voice && voicePending) setSpeakers(true, "asked");
    if (modelWait === "click") loadModel();
  });
}
/** Where the models run: a worker, or the page (?models-in=page|worker to choose). Started on first use. */
let modelsP: Promise<Models> | null = null;
function models(): Promise<Models> {
  const want = params.get("models-in");
  return (modelsP ??= openModels(want === "page" || want === "worker" ? (want as Where) : null).then((m) => {
    if (m.where === "worker") countModelsWith(() => m.host.usage());
    return m;
  }));
}
let t0 = 0, modelBytes = -1; // what's left to download (-1: not known)
function loadModel() {
  modelWait = "loading";
  updateButtons();
  // a known download shows on the progress line; otherwise (stored, or not known) this line and the bar say how it goes
  const job = modelBytes > 0 ? track(modelName(choice.model)) : null;
  $("modelStatus").textContent = job ? `Downloading ${modelName(choice.model)}. This happens once; afterwards it loads from this device.` : `Loading ${modelName(choice.model)}…`;
  t0 = performance.now();
  models().then((m) => Speech.load(m, {
  model: choice.model,
  dir: modelDir(choice.model),
  device: choice.device === "wasm" ? "wasm" : "auto",
  decoderDevice: choice.decoder,
  encoder: choice.encoder,
  onProgress: (got, total) => {
    if (job) return job.progress(got, total);
    if (!modelBytes) return; // all stored here: "Loading…" says it
    // not known whether it's stored (just chosen, or development files): neither "downloading" nor not
    $("modelStatus").textContent = `Loading ${modelName(choice.model)}: ${Math.round(got / 1e6)}${total ? ` of ${Math.round(total / 1e6)}` : ""} MB…`;
    if (total) $("modelBar").style.width = `${(100 * got) / total}%`;
  },
})).then((s) => {
  job?.done();
  asr = s;
  const t = s.info;
  $("modelBar").style.width = "100%";
  $("modelBarWrap").classList.add("done");
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  const where = t.device === "webgpu" ? "the GPU" : "the CPU";
  const sources: Record<string, string> = { opfs: "from this device", cache: "from the browser cache", network: "from the network" };
  const from = sources[t.source] || t.source;
  const notes = [];
  if (t.decoderError) notes.push(`the custom decoder failed (${t.decoderError}), so ONNX Runtime's is used`);
  if (t.encoderError) notes.push(`the fp16 encoder failed (${t.encoderError}), so fp32 is used`);
  if (!t.persisted) notes.push("the browser may clear the stored model if space runs low");
  $("modelStatus").textContent = `${modelName(choice.model)} is ready on ${where}${s.where === "page" ? " (on the page's own thread: the page may stutter while it works)" : ""}, loaded ${from} in ${secs} s.` + (notes.length ? ` Note: ${notes.join("; ")}.` : "");
  $("engineName").textContent = `${modelName(choice.model)} on ${t.device === "webgpu" ? "the GPU" : "the CPU"}`;
  $("benchOrtLabel").hidden = !t.customDecoder;
  const ortSize = (t.manifest.files["decoder.onnx"]?.size || 0) + (t.manifest.files["decoder.onnx.data"]?.size || 0);
  if (ortSize) $("benchOrtSize").textContent = `~${Math.round(ortSize / 1e6)} MB`;
  updateButtons();
  readout();
  const then = afterLoad;
  afterLoad = null;
  if (then) then(); else fromLink();
}).catch((e) => {
  job?.done();
  console.error(e);
  $("modelStatus").innerHTML = "";
  const err = document.createElement("span");
  err.className = "err";
  err.textContent = `The model could not load: ${asError(e).message}. Try Change to pick the CPU or a smaller model.`;
  $("modelStatus").append(err);
});
}
(async () => {
  await null; // let the rest of this module run first: loading straight away updates controls declared below
  const chosen = sessionStorage.getItem("loadModel") === "1"; // Load in the engine dialog
  sessionStorage.removeItem("loadModel");
  const opts = { device: choice.device === "wasm" ? "wasm" as const : "auto" as const, decoderDevice: choice.decoder, encoder: choice.encoder };
  // -1: not known (chosen just now, development files, or the check failed: just load, and say why it can't)
  const bytes = chosen || localModels ? -1 : await modelDownload(modelDir(choice.model), opts).catch(() => -1);
  modelBytes = bytes;
  if (bytes <= 0 || afterLoad) return loadModel(); // stored, unknown, or asked for while this was checking
  modelWait = "click";
  updateButtons();
  const st = $("modelStatus"), now = document.createElement("button");
  const size = bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
  st.textContent = `${modelName(choice.model)} (${size}) isn't on this device yet. `;
  now.className = "again";
  now.textContent = "Download now";
  now.onclick = () => { if (modelWait === "click") loadModel(); };
  st.append(now);
})();

function updateButtons() {
  const idle = asr && !busy && !live;
  for (const r of document.querySelectorAll<HTMLInputElement>("input[name=source], input[name=pace]")) r.disabled = !!live || busy;
  mediaPicker.disabled = !!live || busy;
  micPicker.disabled = !!live || busy;
  const st = $<HTMLButtonElement>("start");
  st.disabled = (!asr && modelWait !== "click") || (busy && !live) || (source === "tab" && !canShareTab);
  st.classList.toggle("on", !!live);
  st.textContent = live ? "Stop" : source === "mic" ? "Start listening" : source === "tab" ? "Choose a tab…"
    : pace === "live" ? "Play and transcribe" : busy ? "Transcribing…" : "Transcribe";
  $("play").hidden = !player.src || !!live;
  $("speedOpt").hidden = live ? !live.media : !(player.src || (source === "media" && pace === "live"));
  $("skipOpt").hidden = !player.src || !!live;
  if (!$("skipOpt").hidden) skipsReadout();
  for (const id of ["copy", "srt", "json"]) $<HTMLButtonElement>(id).disabled = !segments.length || busy;
  $<HTMLButtonElement>("benchRun").disabled = !idle;
  $<HTMLSelectElement>("lang").disabled = $<HTMLSelectElement>("mode").disabled = !!live;
  if (!live && !busy) $("latest").hidden = true;
}

// ---- sources ----------------------------------------------------------------------------------------------
// Where the audio comes from: the microphone, another tab (or the screen), or media: an example, a file opened
// here, or an earlier recording. Media can be transcribed as it plays (the same path as live audio) or ahead of
// playback, as fast as the device allows.
let source: Source = oneOf(localStorage.getItem("source"), ["mic", "tab", "media"] as const) ?? "media";
let pace: Pace = localStorage.getItem("pace") === "ahead" ? "ahead" : "live";
// tab audio needs getDisplayMedia with audio: desktop Chrome and Edge (not Safari, not phones)
const canShareTab = !!navigator.mediaDevices?.getDisplayMedia && !/iPhone|iPad|Android|Mobile/.test(navigator.userAgent) &&
  !(navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent)) && !/^((?!chrome|android).)*safari/i.test(navigator.userAgent);

// The examples: the hearing clips are U.S. government works (Senate Banking Committee video) and come with voice
// prints of the people in them, so their speakers are named from the first sentence.
const MEDIA: MediaItem[] = [
  { id: "reading", label: "Reading, 25 s", url: "assets/bench.wav" },
  { id: "kennedy", label: "Senate hearing: Kennedy, 7.7 min", url: "assets/hearing/kennedy.m4a", meta: "assets/hearing/kennedy.json" },
  { id: "britt", label: "Senate hearing: Britt, 6.8 min", url: "assets/hearing/britt.m4a", meta: "assets/hearing/britt.json" },
];
let mediaCount = 0;
const mediaPicker = new Picker($<HTMLButtonElement>("mediaBtn"), {
  label: "Media to transcribe",
  onPick: (id) => { if (!MEDIA.find((m) => m.id === id)?.kind) localStorage.setItem("media", id); },
  onAction: (id) => (id === "podcast" ? openPodcasts() : $("file").click()), // inside the click, so the browser allows the file dialog
});
function mediaOptions(select: string | null) {
  const kinds: [string, MediaKind][] = [["Examples", "example"], ["Podcasts", "podcast"], ["Opened here", "file"], ["Recorded here", "recording"]];
  const groups: PickerGroup[] = kinds.map(([label, kind]) => ({ label, items: MEDIA.filter((m) => (m.kind || "example") === kind) }));
  mediaPicker.set([...groups, { items: [{ id: "open", label: "Open a file…", action: true }, { id: "podcast", label: "Find a podcast…", action: true }] }], select);
}
mediaOptions(localStorage.getItem("media"));
async function loadMedia(m: MediaItem): Promise<LoadedMedia> {
  if (!m.loaded) {
    const blob: Blob = m.blob || (await fetch(m.url!).then((r) => r.blob())); // an item without a blob has a url
    const [a, meta, print] = await Promise.all([decode(blob), m.meta ? fetch(m.meta).then((r): Promise<MediaMeta> => r.json()) : null, fingerprint(blob)]);
    m.loaded = { blob, audio: a, meta, print };
  }
  return m.loaded;
}
const hoursMinutes = (s: number) => (s < 3600 ? `${Math.max(1, Math.round(s / 60))} min` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`);
const minutes = (s: number) => (s < 90 ? `${Math.round(s)} s` : `${(s / 60).toFixed(1)} min`);
function addMedia(item: MediaItem) {
  MEDIA.push(item);
  // keep the last three recordings and two episodes (an hour of podcast is about 300 MB here, audio and all)
  for (const [kind, keep] of [["recording", 3], ["podcast", 2]] as const) {
    const items = MEDIA.filter((m) => m.kind === kind);
    if (items.length > keep) MEDIA.splice(MEDIA.indexOf(items[0]), 1);
  }
  mediaOptions(item.id);
}

// Which microphone. Browsers hide their names until the page may use one, so until then they're numbered.
let mics: MediaDeviceInfo[] = [];
const micPicker = new Picker($<HTMLButtonElement>("micBtn"), {
  label: "Microphone",
  onPick: (id) => {
    localStorage.setItem("mic", id);
    localStorage.setItem("micLabel", mics.find((m) => m.deviceId === id)?.label || "");
  },
  onAction: async () => { // "Show their names": ask to use the microphone, then let it go again
    try { (await navigator.mediaDevices.getUserMedia({ audio: true })).getTracks().forEach((t) => t.stop()); } catch { /* declined */ }
    listMics();
  },
});
async function listMics() {
  let all: MediaDeviceInfo[] = [];
  try { all = (await navigator.mediaDevices?.enumerateDevices?.()) || []; } catch { /* not allowed */ }
  mics = all.filter((d) => d.kind === "audioinput" && d.deviceId !== "communications");
  const named = mics.some((m) => m.label);
  const items = mics.map((m, i) => ({ id: m.deviceId || "default",
    label: m.deviceId === "default" || !m.deviceId ? `Default${m.label ? `: ${m.label.replace(/^Default - /, "")}` : " microphone"}` : m.label || `Microphone ${i + 1}` }));
  // the saved choice: by id, or by name if the browser has since given the device a new id
  const saved = localStorage.getItem("mic"), savedLabel = localStorage.getItem("micLabel");
  const pick = mics.find((m) => m.deviceId === saved) || (savedLabel ? mics.find((m) => m.label === savedLabel) : undefined);
  micPicker.set([{ items }, ...(named ? [] : [{ items: [{ id: "names", label: "Show their names…", note: "asks to use the microphone", action: true }] }])],
    pick?.deviceId || items[0]?.id);
  // before the microphone is allowed, browsers list one nameless input however many there are
  $("micOpts").hidden = source !== "mic" || !mics.length || (named && mics.length < 2);
}
const micId = () => (micPicker.value && micPicker.value !== "default" ? micPicker.value : null);
navigator.mediaDevices?.addEventListener?.("devicechange", listMics);

const SOURCE_NOTES: Record<Exclude<Source, "media"> | Pace, string> = {
  mic: "Transcribes what this device's microphone hears, as you speak.",
  tab: canShareTab
    ? "Choose a tab that's playing something, such as a video, and turn on sharing its audio. Some systems can share a whole screen's sound; a single window's can't be shared."
    : "Sharing a tab's sound needs Chrome or Edge on a computer.",
  live: "Plays it and transcribes as it plays, the same way as live audio.",
  ahead: "Transcribes it as fast as this device can. Play it back afterwards.",
};
function setSource(v: Source) {
  source = v;
  localStorage.setItem("source", v);
  for (const r of document.querySelectorAll<HTMLInputElement>("input[name=source]")) r.checked = r.value === v;
  for (const r of document.querySelectorAll<HTMLInputElement>("input[name=pace]")) r.checked = r.value === pace;
  $("mediaOpts").hidden = v !== "media";
  if (v === "mic") listMics();
  else $("micOpts").hidden = true;
  $("sourceNote").textContent = SOURCE_NOTES[v === "media" ? pace : v];
  updateButtons();
}
// the radios' values are the sources and paces
for (const r of document.querySelectorAll<HTMLInputElement>("input[name=source]")) r.onchange = () => setSource(r.value as Source);
for (const r of document.querySelectorAll<HTMLInputElement>("input[name=pace]")) r.onchange = () => { pace = r.value as Pace; localStorage.setItem("pace", pace); setSource("media"); };

$("start").onclick = () => {
  if (!asr) { // the first use downloads the model; media carries on once it's ready, sources need another click
    if (modelWait !== "click") return;
    return withModel(source !== "media" ? () => { $("modelStatus").append(` Press ${$("start").textContent} to begin.`); }
      : params.get("run") === "1" ? fromLink // a link's example or episode, from its t
      : () => { wantFrom = 0; startMedia(); });
  }
  if (live) return toggleLive();
  voiceOnStart();
  if (source !== "media") Speakers.show = null;
  if (source === "mic") return toggleLive(); // starts the microphone synchronously inside the click (iOS)
  if (source === "tab") return toggleLive(null, { tab: true });
  wantFrom = 0; // a new run starts at the beginning
  startMedia();
};
async function startMedia() {
  const m = MEDIA.find((x) => x.id === mediaPicker.value);
  if (!m || busy) return;
  busy = true; updateButtons();
  $("status").textContent = `Loading ${m.label}…`;
  let got: LoadedMedia;
  try {
    got = await loadMedia(m);
  } catch (e) {
    busy = false; updateButtons();
    return fail(`That could not be read as audio (${asError(e).message}). Try a WAV, MP3, M4A or video file.`);
  }
  busy = false;
  audioName = (m.name || m.label).replace(/\.[^.]+$/, "") || "audio";
  Speakers.show = m.episode?.podcast || null;
  if (pace === "live") return toggleLive(got.audio, { meta: got.meta });
  audio = got.audio;
  audioPrint = got.print;
  if (player.src) URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(got.blob);
  measure(audio);
  overview.start();
  demoMeta = got.meta;
  tview.clear();
  showTape(true);
  return run();
}
function fail(message: string, where = $("status")) {
  where.innerHTML = "";
  const err = document.createElement("span");
  err.className = "err";
  err.textContent = message;
  where.append(err);
}

/** 16 kHz mono, with progress in the status line for anything that takes a while. */
const decode = (blob: Blob) => decodeAudio(blob, (done) => { if (done < 1) $("status").textContent = `Decoding… ${Math.round(done * 100)}%`; });

/** A file opened or dropped here joins the media list and starts at the chosen pace. */
function openFile(f: File) {
  if (live || busy) return;
  addMedia({ id: `file${++mediaCount}`, kind: "file", label: f.name, name: f.name, blob: f });
  setSource("media");
  wantFrom = 0;
  withModel(startMedia);
}
$("file").onchange = (e) => {
  const inp = e.target as HTMLInputElement; // the file input
  if (inp.files![0]) openFile(inp.files![0]);
  inp.value = "";
};
let dragDepth = 0;
addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files") && !live) { dragDepth++; $("drop").hidden = false; } });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drop").hidden = true; } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0; $("drop").hidden = true;
  const f = e.dataTransfer!.files[0]; // a drop event carries its data
  if (f) openFile(f);
});

$("lang").onchange = $("mode").onchange = () => { optsSummary(); if (audio && asr && !busy && !live) run(); };

// ---- options and measurements -----------------------------------------------------------------------------
function optsSummary() {
  const l = $<HTMLSelectElement>("lang").value ? names.of($<HTMLSelectElement>("lang").value) : heard ? `${names.of(heard)}, detected` : "any language";
  $("optsSum").textContent = `${l}${$<HTMLSelectElement>("mode").value === "clean" ? ", clean" : ""}${$<HTMLInputElement>("spk").checked ? ", speakers" : ""}`;
}
const opts = () => $<HTMLDetailsElement>("opts");
opts().addEventListener("toggle", () => { if (opts().open) keepInView(opts().querySelector<HTMLElement>(".pop")!); });
addEventListener("pointerdown", (e) => { if (opts().open && !opts().contains(e.target as Node | null)) opts().open = false; }); // a pointer event's target is a node
addEventListener("keydown", (e) => { if (e.key === "Escape" && opts().open) { opts().open = false; opts().querySelector("summary")!.focus(); } });
function setMeasuring(on: boolean) {
  document.body.classList.toggle("measuring", on);
  $("measureBtn").setAttribute("aria-pressed", String(on));
  localStorage.setItem("measuring", on ? "1" : "0");
}
$("measureBtn").onclick = () => setMeasuring(!document.body.classList.contains("measuring"));
setMeasuring(localStorage.getItem("measuring") === "1");

// ---- full screen: the transcript alone, in the browser's full screen where there is one --------------------
const transcriptBox = () => $("full").closest(".transcript")!; // the button is inside the transcript box
function setFull(on: boolean) {
  transcriptBox().classList.toggle("full", on);
  $("full").setAttribute("aria-pressed", String(on));
  $("full").title = $("full").ariaLabel = on ? "Leave full screen" : "Full screen";
}
$("full").onclick = async () => {
  const t = transcriptBox(), on = !t.classList.contains("full");
  if (on) { setFull(true); await t.requestFullscreen?.().catch(() => {}); }
  else { setFull(false); if (document.fullscreenElement) document.exitFullscreen(); }
};
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) setFull(false); });
if (params.get("full") === "1") setFull(true); // the window, not the screen: that needs a click

// ---- links: Copy link writes the page's state as a URL that recreates it --------------------------------------
/** The example being shown, if the media is one (a file or a recording can't go in a link). */
const exampleShown = () => (source === "media" ? MEDIA.find((m) => m.id === mediaPicker.value && (!m.kind || m.kind === "podcast")) : undefined);
function stateLink() {
  const p = new URLSearchParams();
  for (const k of ["model", "device", "decoder", "encoder", "models"]) { const v = params.get(k); if (v) p.set(k, v); } // the engine
  p.set("source", source);
  const ex = exampleShown();
  if (source === "media") {
    if (ex?.episode) { p.set("episode", ex.episode.url); p.set("title", ex.episode.title); if (ex.episode.podcast) p.set("podcast", ex.episode.podcast); }
    else if (ex) p.set("media", ex.id);
    p.set("pace", pace);
  }
  p.set("view", preset);
  if (preset === "script") p.set("wave", $<HTMLInputElement>("wave").checked ? "1" : "0");
  else p.set("line", $<HTMLInputElement>("tlFit").checked ? "1" : "0");
  p.set("speakers", $<HTMLInputElement>("spk").checked ? "1" : "0");
  if ($<HTMLSelectElement>("lang").value) p.set("lang", $<HTMLSelectElement>("lang").value);
  if ($<HTMLSelectElement>("mode").value === "clean") p.set("style", "clean");
  if (rate !== 1) p.set("speed", String(rate));
  if (ex && pace === "ahead" && audio) {
    p.set("run", "1");
    if (player.currentTime > 0) p.set("t", player.currentTime.toFixed(1));
  }
  if (transcriptBox().classList.contains("full")) p.set("full", "1");
  return `${location.origin}${location.pathname}?${p}`;
}
$("link").onclick = async () => {
  const url = stateLink(), file = source === "media" && !exampleShown();
  history.replaceState(null, "", url); // the address bar shows it too
  const copied = await navigator.clipboard.writeText(url).then(() => true, () => false);
  $("link").textContent = copied ? (file ? "Copied, without your file" : "Link copied") : "Link is in the address bar";
  setTimeout(() => ($("link").textContent = "Copy link"), 2000);
};
/** Once the model is ready: a link with run=1 transcribes its example (run ahead) and plays from t. */
async function fromLink() {
  const ep = params.get("episode");
  if (params.get("run") !== "1" || (!exampleShown() && !ep) || pace !== "ahead" || busy || live) return;
  const t = Number(params.get("t")) || 0;
  if (t > 0) player.addEventListener("loadedmetadata", () => seek(t), { once: true });
  if (ep && /^https?:/.test(ep)) return openEpisode({ url: ep, title: params.get("title") || "Episode", podcast: params.get("podcast") || "" }, t);
  wantFrom = t; // transcribed from here first, earlier audio after
  await startMedia();
}

// ---- podcasts: found in Apple's directory, or by a feed's or episode's address ----------------------------
const podDlg = $<HTMLDialogElement>("pod");
let podResults: Podcast[] = [];
const recentPods = (): Podcast[] => { try { return JSON.parse(localStorage.getItem("podcasts") || "[]"); } catch { return []; } };
function openPodcasts() {
  if (live || busy) return;
  const recent = recentPods();
  showPodcasts(recent, recent.length ? "Opened recently." : "Searches Apple's podcast directory. Episodes download to this device and are transcribed here; nothing is sent anywhere.");
  podDlg.showModal();
  $<HTMLInputElement>("podQuery").select();
}
$("podClose").onclick = () => podDlg.close();
$("podBack").onclick = () => showPodcasts(podResults, "");
function podRow(main: string, meta: string, art?: string) {
  const li = document.createElement("li"), b = document.createElement("button");
  b.type = "button";
  if (art) { const img = document.createElement("img"); img.src = art; img.alt = ""; img.crossOrigin = "anonymous"; img.loading = "lazy"; b.append(img); }
  else b.className = "ep";
  const t = document.createElement("span"), m = document.createElement("span");
  t.className = "t"; t.textContent = main; m.className = "m"; m.textContent = meta;
  b.append(t, m);
  li.append(b);
  $("podList").append(li);
  return b;
}
function showPodcasts(list: Podcast[], note: string) {
  podResults = list;
  $("podNote").textContent = note;
  $("podBack").hidden = true;
  $("podList").innerHTML = "";
  for (const p of list) podRow(p.name, p.author, p.art || "data:,").onclick = () => showEpisodes(p);
}
async function showEpisodes(p: Podcast, eps?: Episode[]) {
  $("podNote").textContent = `Loading ${p.name}…`;
  $("podList").innerHTML = "";
  $("podBack").hidden = !podResults.length;
  try { eps ??= await episodesOf(p); } catch (e) { return podFail(e, "its feed"); }
  localStorage.setItem("podcasts", JSON.stringify([p, ...recentPods().filter((x) => x.feed !== p.feed)].slice(0, 6)));
  $("podNote").textContent = eps.length ? `${p.name}: the latest ${eps.length === 1 ? "episode" : `${eps.length} episodes`}.` : `${p.name} has no episodes to play.`;
  const date = (d?: number) => (d ? new Date(d).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "");
  for (const e of eps) podRow(e.title, [date(e.date), e.duration ? hoursMinutes(e.duration) : ""].filter(Boolean).join(", ")).onclick = () => {
    podDlg.close();
    openEpisode(e);
  };
}
function podFail(e: unknown, what: string) {
  $("podNote").innerHTML = "";
  const err = document.createElement("span");
  err.className = "err";
  err.textContent = e instanceof Blocked ? `That host doesn't let other pages read ${what}.` : `That didn't work (${asError(e).message}).`;
  $("podNote").append(err);
}
$("podForm").onsubmit = async (ev) => {
  ev.preventDefault();
  const q = $<HTMLInputElement>("podQuery").value.trim();
  if (!q) return;
  let url: URL | null = null;
  try { url = /^https?:\/\//i.test(q) ? new URL(q) : null; } catch { /* not an address */ }
  if (url && isAudioUrl(url.href)) {
    podDlg.close();
    return openEpisode({ url: url.href, title: decodeURIComponent(url.pathname.split("/").pop() || "Episode"), podcast: url.host });
  }
  $("podNote").textContent = url ? "Reading the feed…" : "Searching…";
  $("podList").innerHTML = "";
  $("podBack").hidden = true;
  try {
    if (url) { const f = await readFeed(url.href); podResults = []; return showEpisodes(f.podcast, f.episodes); }
    const found = await searchPodcasts(q);
    showPodcasts(found, found.length ? "" : "Nothing found. A feed's address works too.");
  } catch (e) { podFail(e, url ? "its feed" : "the directory"); }
};

/** Downloads an episode and transcribes it at the chosen pace (from `from` first, when running ahead). */
async function openEpisode(e: Episode, from = 0) {
  if (live || busy) return;
  busy = true; updateButtons();
  setSource("media");
  const status = $("status"), ctl = new AbortController();
  const cancel = document.createElement("button");
  cancel.className = "again"; cancel.textContent = "Cancel"; cancel.onclick = () => ctl.abort();
  status.textContent = `Downloading ${e.title}…`;
  let blob: Blob;
  try {
    blob = await fetchAudio(e.url, (got, total) => {
      status.textContent = `Downloading ${e.title}: ${Math.round(got / 1e6)}${total ? ` of ${Math.round(total / 1e6)}` : ""} MB. `;
      status.append(cancel);
    }, ctl.signal);
  } catch (err) {
    busy = false; updateButtons();
    if (ctl.signal.aborted) { status.textContent = ""; return; }
    if (!(err instanceof Blocked)) return fail(`The episode could not be downloaded (${asError(err).message}).`);
    status.innerHTML = "";
    const msg = document.createElement("span"), a = document.createElement("a");
    msg.className = "err";
    msg.textContent = `${new URL(e.url).host} doesn't let other pages read its audio. `;
    a.href = e.url; a.target = "_blank"; a.rel = "noopener"; a.textContent = "Download the episode";
    status.append(msg, a, document.createTextNode(", then drop the file here."));
    return;
  }
  busy = false;
  addMedia({ id: `pod${++mediaCount}`, kind: "podcast", label: e.title, name: e.title, blob, episode: e });
  wantFrom = from;
  withModel(startMedia);
}
addEventListener("keydown", (e) => { if (e.key === "Escape" && transcriptBox().classList.contains("full") && !document.fullscreenElement) setFull(false); });

// ---- the transcript box: follows the newest words while they arrive, unless you scroll up -----------------
let pinned = true;
const tbody = $("tbody");
// while media plays, the words being played keep the view (follow); the newest words wait until it pauses
const playing = () => !live && !player.paused;
const keepLatest = () => { if (pinned && (live || busy) && !playing()) tbody.scrollTop = tbody.scrollHeight; };
let readAt: [number, number] | null = null, setTop = -1; // what render() holds in place: [time, offset]
tbody.addEventListener("scroll", () => {
  if (Math.abs(tbody.scrollTop - Math.max(0, Math.min(setTop, tbody.scrollHeight - tbody.clientHeight))) > 1) readAt = null; // moved by you (or follow), not by render()
  pinned = tbody.scrollHeight - tbody.scrollTop - tbody.clientHeight < 48;
  $("latest").hidden = pinned || !(live || busy) || playing();
  syncOverview();
});
$("latest").onclick = () => { pinned = true; $("latest").hidden = true; tbody.scrollTop = tbody.scrollHeight; };
const grow = new ResizeObserver(keepLatest);
grow.observe($("tview"));

/** A transcript kept from an earlier run of this audio: shown at once, with the speakers kept with it (or labelled again from
 * the audio, for one kept before speakers were). */
async function openSaved(saved: SavedTranscript) {
  const when = saved.savedAt;
  segments = saved.segments.map((s) => ({ ...s, words: s.words?.map((w) => ({ ...w })) }));
  keptSpeakers = saved.speakers || null;
  // its speakers as they were left, at once (before the voice model loads, if it's still loading)
  const restored = !!keptSpeakers && !!speakers && restoreSpeakers(keptSpeakers, segments);
  doneRanges = null;
  renderNow(segments);
  if (wantFrom > 0) scrollToTime(wantFrom, true);
  syncOverview();
  const status = $("status");
  const said = () => {
    status.textContent = `Opened the transcript made on ${new Date(when).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}. `;
    const again = document.createElement("button");
    again.className = "again";
    again.textContent = "Transcribe again";
    again.onclick = () => { if (!busy && audio && asr) run(true); };
    status.append(again);
  };
  if (restored) renderNow(segments);
  else if (speakers?.model) { // kept before speakers were kept, or only partly labelled: labelled again from the audio
    if (!keptSpeakers) { speakers.reset(); if (demoMeta?.voices) speakers.seed(demoMeta.voices); }
    status.textContent = "Telling the voices apart…";
    await labelSpeakers(segments, audioOfClip(audio!));
  }
  said();
  busy = false; updateButtons();
}
let audioPrint: string | null = null; // identifies the audio being run ahead, for the transcripts kept on this device
async function run(again = false) {
  // only called with a clip and a loaded model
  const clip = audio!, model = asr!;
  busy = true; segments = []; updateButtons();
  const dur = clip.length / SAMPLE_RATE;
  const start = performance.now();
  credit(demoMeta);
  const language = $<HTMLSelectElement>("lang").value || null, mode = $<HTMLSelectElement>("mode").value;
  const key = audioPrint ? transcriptKey(audioPrint, choice.model, language, mode) : null;
  const saved = key && !again ? await loadTranscript(key) : undefined;
  keptKey = key; keptSpeakers = null;
  if (saved?.complete) return openSaved(saved);
  const have = saved?.segments || [];
  doneRanges = have.map((s) => [s.start, s.end]);
  // each chunk is saved as it's done (just that chunk), so a run that stops carries on from there next time
  const saver = key ? transcriptSaver({ key, name: audioName, duration: dur }, { fresh: !saved }) : null;
  // speakers are labelled as each chunk is transcribed (their voice prints take turns with the transcription on
  // the GPU), so labels arrive with the words instead of after the whole clip
  const spk = speakers;
  if (spk) { spk.reset(); if (demoMeta?.voices) spk.seed(demoMeta.voices); }
  try {
    const result = await model.transcribe(clip, {
      language, mode, have,
      onToken: (done, partial) => renderSoon(done, partial),
      // the next chunk is the one being played (or where playback was put), then on from there; earlier audio is
      // filled in after
      priority: () => (player.src && !player.paused ? player.currentTime : wantFrom),
      onSegment: (seg, done) => {
        doneRanges?.push([seg.start, seg.end]);
        renderSoon(done);
        saver?.add([seg]);
        const covered = doneRanges ? doneRanges.reduce((a, [x, y]) => a + y - x, 0) : dur;
        $("status").textContent = `Transcribing… ${Math.min(100, (100 * covered) / dur).toFixed(0)}%`;
        if (done.length === 1 && wantFrom > 0) scrollToTime(wantFrom, true);
        if (spk && speakers === spk) return labelSpeakers(done, audioOfClip(clip));
      },
    });
    segments = result;
    saver?.finish(segments);
    renderNow(segments);
    if (speakers) { // the last chunks' labels (or all of them, if speakers were turned on part way)
      if (speakers !== spk) { speakers.reset(); if (demoMeta?.voices) speakers.seed(demoMeta.voices); for (const s of segments) s.speakersDone = false; }
      $("status").textContent = "Telling the voices apart…";
      await labelSpeakers(segments, audioOfClip(clip));
    }
    doneRanges = null;
    syncOverview();
    const secs = (performance.now() - start) / 1000;
    const sum = (k: keyof ChunkTiming) => result.reduce((a, s) => a + (s.timing[k] || 0), 0);
    lastRun = { audioS: dur, totalS: secs, features: sum("features"), encoder: sum("encoder"), decoder: sum("decoder"), align: sum("align"), tokens: sum("tokens") };
    $("status").textContent = `Done. ${dur.toFixed(1)} s of audio${have.length ? `, carried on from a run that stopped part way` : ""}`;
    readout();
  } catch (e) {
    console.error(e);
    $("status").innerHTML = "";
    const err = document.createElement("span");
    err.className = "err";
    err.textContent = `Transcription failed: ${asError(e).message}`;
    $("status").append(err);
  }
  busy = false; updateButtons();
}

// ---- transcript -------------------------------------------------------------------------------------------
const ts = (s: number, sep = ".") => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  const msec = Math.round((sec % 1) * 1000);
  return `${h ? String(h).padStart(2, "0") + ":" : ""}${String(m).padStart(2, "0")}:${String(Math.floor(sec)).padStart(2, "0")}${sep}${String(msec).padStart(3, "0")}`;
};

/** Redraws while running ahead: one for any number of tokens, spaced so that redrawing takes at most a fifth of the
 * time (it costs more as the transcript grows: 15 ms at 3000 words), leaving the rest to the model. */
const redraw = { timer: 0, cost: 0, last: 0, args: null as [Segment[], Segment?] | null };
function renderSoon(done: Segment[], partial?: Segment) {
  redraw.args = [done, partial];
  if (redraw.timer) return;
  redraw.timer = window.setTimeout(() => {
    redraw.timer = 0;
    const t = performance.now();
    render(...redraw.args!);
    redraw.last = performance.now();
    redraw.cost = redraw.last - t;
  }, Math.max(0, redraw.last + redraw.cost * 4 - performance.now()));
}
function renderNow(done: Segment[]) {
  clearTimeout(redraw.timer);
  redraw.timer = 0;
  render(done);
}
function render(done: Segment[], partial?: Segment) {
  shown = { done, partial };
  setEmpty(!done.length && !partial);
  // text arriving above what you're reading (backfill, speaker turns) mustn't push it away: the first word in
  // sight stays where it was, until you scroll
  if (pinned || playing()) readAt = null;
  else if (!readAt) {
    const t = tview.firstWord(tbody.scrollTop, tbody.scrollTop + tbody.clientHeight);
    if (t != null) readAt = [t, tview.heightAt(t) - tbody.scrollTop];
  }
  tview.update(done, partial ? [partial] : [], readAt && !tview.pageH ? readAt[0] : undefined);
  syncTranslations(done);
  whoReadout();
  if (readAt) {
    const [t, off] = readAt;
    tbody.scrollTop = setTop = tview.pageH ? tview.scrollTarget(t, tbody.clientHeight) : tview.heightAt(t) - off;
  }
}
function renderLive(finals: Segment[], tentative: string, session: LiveSession, pending: Segment[] | undefined) {
  shown = { live: true, finals, tentative, session, pending };
  whoReadout();
  const p: Segment[] = pending?.length ? pending : tentative ? [{ text: tentative, ...pendingSpan(session, finals) }] : [];
  setEmpty(!finals.length && !p.length);
  tview.update(finals, p);
  syncTranslations(finals);
}
function setEmpty(on: boolean, message?: string) {
  if (message) $("empty").textContent = message;
  $("empty").hidden = !on;
  $("tview").hidden = on;
}
function highlight() { tview.setPlayhead(player.src ? player.currentTime : null); }

/** The audio the tentative text covers: from the first utterance not yet committed up to now. */
function pendingSpan(s: LiveSession, finals: Segment[]) {
  const starts = [...s.queue.map((q) => q.start), ...(s.seg ? [s.seg.start] : [])].map((x) => x / SAMPLE_RATE);
  const end = s.total / SAMPLE_RATE;
  return { start: starts.length ? Math.min(...starts) : finals.at(-1)?.end ?? 0, end };
}

// ---- live -------------------------------------------------------------------------------------------------
let demoMeta: MediaMeta | null = null; // the playing demo clip's title, source and voices
/** The source line under the transcript for a demo clip that needs one. */
function credit(meta: MediaMeta | null) {
  $("stats").textContent = "";
  if (!meta?.source) return;
  const p = document.createElement("p"), a = document.createElement("a");
  p.className = "credit";
  a.href = meta.url; a.target = "_blank"; a.rel = "noopener"; a.textContent = "hearing page";
  p.append(`Source: ${meta.source} `, a, ".");
  $("stats").append(p);
}
async function toggleLive(demoClip?: Float32Array | null, { tab = false, meta = null }: { tab?: boolean; meta?: MediaMeta | null } = {}) {
  if (live) {
    const session = live;
    $<HTMLButtonElement>("start").disabled = true;
    $("status").textContent = "Finishing the last sentence…";
    const { finals, audio: rec } = await live.stop();
    live = null;
    segments = finals;
    audio = rec;
    if (!session.media) audioName = "recording";
    player.src = URL.createObjectURL(wavBlob(rec));
    measure(rec);
    overview.start();
    if (speakers) await labelSpeakers(segments, audioOfClip(rec));
    tview.live(false);
    tview.clear();
    render(segments);
    if (walk.dlg.open) walk.render(); // its clips can play now
    const wasMedia = session.media;
    if (!wasMedia) {
      const n = MEDIA.filter((m) => m.kind === "recording").length + 1;
      addMedia({ id: `rec${++mediaCount}`, kind: "recording", label: `${session.tab ? "Tab recording" : "Recording"} ${n}, ${minutes(rec.length / SAMPLE_RATE)}`,
        name: "recording", loaded: { blob: wavBlob(rec), audio: rec, meta: null, print: null } });
    }
    $("status").textContent = wasMedia
      ? `Done, ${minutes(rec.length / SAMPLE_RATE)}. Play it back, or choose Run ahead to transcribe it again in one pass.`
      : `Recorded ${minutes(rec.length / SAMPLE_RATE)}. Play it back; it's also under Media, to transcribe again in one pass.`;
    busy = false;
    updateButtons();
    return;
  }
  busy = true;
  segments = [];
  audio = null;
  player.removeAttribute("src");
  measure(null);
  const session = new LiveSession(asr!, { // Start is enabled once the model has loaded
    language: $<HTMLSelectElement>("lang").value || null,
    mode: $<HTMLSelectElement>("mode").value,
    onFrame: (t, rms) => loudness.frame(t, rms),
    onUpdate: ({ finals, tentative, pending, latencyMs, error }) => {
      speakers?.annotate(pending || []);
      renderLive(finals, tentative, session, pending);
      if (speakers && finals.some((f) => !f.speakersDone)) labelSpeakers(finals, (a, b) => session.audioRange(a, b));
      else guessSpeakers(session, pending);
      if (live === session && latencyMs) lastLive = { latencyMs };
      if (error) $("status").innerHTML = `<span class="err">${asError(error).message}</span>`;
    },
  });
  live = session;
  live.media = !!demoClip;
  const ended = () => live === session && toggleLive();
  const starting = demoClip
    ? live.startFromAudio(demoClip, { onEnded: ended, rate })
    : live.start({ tab, onEnded: ended, deviceId: tab ? null : micId() }); // creates the AudioContext synchronously inside the click (iOS)
  live.tab = tab;
  demoMeta = meta;
  showTape(true);
  lastLive = null;
  $("stats").textContent = "";
  loudness.startLive();
  doneRanges = null;
  overview.start({ live: true });
  speakers?.reset();
  if (speakers && meta?.voices) speakers.seed(meta.voices);
  keptKey = null; keptSpeakers = null;
  tview.clear(); tview.live(true);
  shown = { done: [] };
  credit(meta);
  setEmpty(true, demoClip ? "Playing…" : tab ? "Listening to the tab…" : "Listening… start speaking.");
  pinned = true;
  updateButtons();
  const tick = setInterval(() => {
    if (live !== session) return clearInterval(tick);
    const d = session.debug();
    $("status").textContent = `${meta ? meta.title : demoClip ? "Playing" : tab ? "Listening to the tab" : "Listening"}, ${d.heard.toFixed(0)} s heard, ${d.finals} sentence${d.finals === 1 ? "" : "s"} committed` +
      `${d.inSpeech ? ", hearing speech" : ""}${d.queued ? `, ${d.queued} waiting for the model` : ""}` +
      `${session.media && d.partialGapS && d.partialGapS > 0.45 ? `, tentative text every ${d.partialGapS.toFixed(1)} s` : ""}.`;
  }, 250);
  try {
    await starting;
    if (!tab && !demoClip && !mics.some((m) => m.label)) listMics(); // allowed now, so the names are there
  } catch (e) {
    live = null; busy = false;
    overview.clear(); showTape(false); tview.live(false);
    fail(tab
      ? (asError(e).name === "NotAllowedError" ? "Sharing was cancelled." : `The sound could not be shared (${asError(e).message}).`)
      : `The microphone is unavailable (${asError(e).message}). Allow microphone access for this page, or choose Media to try an example.`);
    updateButtons();
  }
}

// ---- export -----------------------------------------------------------------------------------------------
const save = (name: string, text: string, type: string) => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
};
/** The transcript as text; with speakers, one paragraph per turn, each starting with the speaker's name. */
function plain() {
  const sp = speakers;
  if (!sp || !segments.some((s) => s.words?.some((w) => w.speaker != null))) return segments.map((s) => s.text).join(" ");
  const turns: { id: number | null | undefined; words: string[] }[] = [];
  for (const s of segments) for (const w of labelled(s)) {
    if (!turns.length || turns.at(-1)!.id !== (w.speaker == null ? w.speaker : sp.who(w.speaker))) turns.push({ id: w.speaker == null ? w.speaker : sp.who(w.speaker), words: [] });
    turns.at(-1)!.words.push(w.label);
  }
  // (a word not yet labelled is named as before: nameOf(undefined))
  return turns.map((t) => `${sp.nameOf(t.id!)}: ${t.words.join(" ")}`).join("\n\n");
}
$("copy").onclick = async () => {
  await navigator.clipboard.writeText(plain());
  $("copy").textContent = "Copied";
  setTimeout(() => ($("copy").textContent = "Copy text"), 1200);
};
/** Subtitle cues: words grouped up to ~6 s / 84 characters, breaking after sentence ends and long pauses. */
function cues() {
  const out: { start: number; end: number; text: string }[] = [];
  for (const s of segments) {
    const sw = s.words;
    if (!sw?.length) { out.push({ start: s.start, end: s.end, text: s.text }); continue; }
    const noSpace = /[぀-ヿ㐀-鿿]/.test(s.text) && !/ /.test(s.text.trim());
    const join = (ws: Word[]) => ws.map((w) => w.text).join(noSpace ? "" : " ");
    let cur: Word[] = [];
    const flush = () => { if (cur.length) out.push({ start: cur[0].start, end: cur.at(-1)!.end, text: join(cur) }); cur = []; };
    const text = s.text.normalize("NFKC");
    let at = 0;
    const words = sw.map((w, i) => {
      const k = text.indexOf(w.text, at);
      const next = i + 1 < sw.length ? text.indexOf(sw[i + 1].text, k + w.text.length) : text.length;
      at = k + w.text.length;
      return { ...w, text: k < 0 ? w.text : text.slice(k, next < 0 ? at : next).trim() };
    });
    for (const w of words) {
      const prev = cur.at(-1);
      if (prev && (w.end - cur[0].start > 6 || join([...cur, w]).length > 84 || w.start - prev.end > 1)) flush();
      cur.push(w);
      if (/[.!?。！？]["'”’)]*$/.test(w.text) && w.end - cur[0].start > 1.5) flush();
    }
    flush();
  }
  return out;
}
const srtTime = (t: number) => ts(t, ",").padStart(12, "00:");
$("srt").onclick = () => save(`${audioName}.srt`,
  cues().map((c, i) => `${i + 1}\n${srtTime(c.start)} --> ${srtTime(c.end)}\n${c.text}\n`).join("\n"), "application/x-subrip");
$("json").onclick = () => {
  const sp = speakers;
  save(`${audioName}.json`,
    JSON.stringify({ text: plain(), segments: segments.map(({ start, end, text, words }) => ({ start, end, text, words })),
      ...(sp ? { speakers: Object.fromEntries(sp.clusters.flatMap((c, i): [number, string][] => (c.merged == null ? [[i, sp.nameOf(i)]] : []))) } : {}) }, null, 2), "application/json");
};

// ---- readout ----------------------------------------------------------------------------------------------
const STAGES: [StageKey, string, string][] = [["features", "Sound features", "var(--graphite)"], ["encoder", "Encoder", "var(--tape)"],
  ["decoder", "Decoder", "color-mix(in srgb, var(--tape) 55%, var(--paper))"], ["align", "Word timings", "color-mix(in srgb, var(--graphite) 45%, var(--paper))"]];
type Row = [label: string, value: string, key?: string];
function dl(el: HTMLElement, rows: Row[]) {
  el.replaceChildren(...rows.flatMap(([k, v, key]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    if (key) { const i = document.createElement("i"); i.className = "key"; i.style.background = key; dt.append(i); }
    dt.append(k); dd.textContent = v;
    return [dt, dd];
  }));
}
let gpuInfo: { name: string; f16: boolean } | null = null;
navigator.gpu?.requestAdapter?.().then((a) => (gpuInfo = a && { name: [a.info?.vendor, a.info?.architecture].filter(Boolean).join(" ") || "unknown", f16: a.features.has("shader-f16") })).catch(() => {});

function readout() {
  const m = snapshot();
  if (live && lastLive) {
    $("speedBig").innerHTML = `${(lastLive.latencyMs / 1000).toFixed(2)} s<small>per update</small>`;
    const gap = live.debug().partialGapS;
    $("speedNote").textContent = `Live mode re-reads the sentence in progress every 0.3 s of new audio, or less often when that would take over 60% of the model's time${gap ? ` (now every ${gap.toFixed(2)} s)` : ""}. The model was busy ${Math.round(m.modelBusy * 100)}% of the last 10 s.`;
  } else if (lastRun) {
    const lr = lastRun;
    const x = lr.audioS / lr.totalS;
    $("speedBig").innerHTML = `${x >= 10 ? Math.round(x) : x.toFixed(1)}×<small>real time</small>`;
    $("speedNote").textContent = `${lr.audioS.toFixed(1)} s of audio in ${lr.totalS.toFixed(2)} s, ${lr.tokens} tokens at ${(lr.decoder / Math.max(1, lr.tokens)).toFixed(1)} ms each.`;
    const total = STAGES.reduce((a, [k]) => a + lr[k], 0) || 1;
    $("stageBar").hidden = false;
    $("stageBar").replaceChildren(...STAGES.map(([k, , c]) => { const i = document.createElement("i"); i.style.width = `${(100 * lr[k]) / total}%`; i.style.background = c; return i; }));
    dl($("stages"), STAGES.map(([k, label, c]): Row => [label, ms(lr[k]), c]));
  }
  const page = m.pageBytes != null ? mb(m.pageBytes) : m.jsHeapBytes != null ? `${mb(m.jsHeapBytes + (m.wasmBytes || 0))}` : null;
  // the peak and the quota are reported along with the bytes and the usage
  dl($("memory"), [
    ["Model on the GPU", m.gpuBytes != null ? `${mb(m.gpuBytes)} (peak ${mb(m.gpuPeakBytes!)})` : "no WebGPU"],
    ["Page memory", page ?? (m.wasmBytes != null ? `WebAssembly ${mb(m.wasmBytes)}, JS not reported` : "not reported")],
    ["Stored models", m.storageUsed != null ? `${mb(m.storageUsed)} of ${mb(m.storageQuota!)}` : "not reported"],
    ...(m.deviceMemoryGB ? [["Device memory", `${m.deviceMemoryGB} GB or more`] satisfies Row] : []),
  ]);
  dl($("proc"), [
    ["Main thread (5 s)", `${Math.round(m.mainThreadBusy * 100)}%`],
    ["Model busy (10 s)", `${Math.round(m.modelBusy * 100)}%`],
    ...(asr ? [["Models run", asr.where === "worker" ? "in a worker, off the page's thread" : "on the page's thread"] satisfies Row] : []),
    ...(m.cpuPressure ? [["CPU pressure", m.cpuPressure] satisfies Row] : []),
    ...(m.cores ? [["CPU threads", String(m.cores)] satisfies Row] : []),
    ["GPU", gpuInfo ? `${gpuInfo.name}${gpuInfo.f16 ? ", 16-bit shaders" : ""}` : "no WebGPU"],
  ]);
}
setInterval(readout, 1000);
readout();

// ---- downloads: one progress line, the header's total, and On this device -----------------------------------
progressLine($("dl"), $("dlText"), $("dlBar"));
const TR_BASE = REGISTRY.replace(/models\.json$/, ""); // every translation file is under it
const KINDS = { speech: "var(--tape)", voices: "#8a63d2", translation: "#2f9e72", transcripts: "#c98a1b" };
const modelOpts = () => ({ device: choice.device === "wasm" ? "wasm" as const : "auto" as const, decoderDevice: choice.decoder, encoder: choice.encoder });
const fetching = (label: string, f: (p: (got: number, total: number) => void) => Promise<unknown>) => {
  const job = track(label);
  return f(job.progress).finally(job.done);
};
async function storeTotal() {
  const have = await storedModels({ ...Object.fromEntries(MODELS.map((m) => [m.id, modelDir(m.id)])), voice: voiceUrl(), tr: TR_BASE, rt: RUNTIME_WASM });
  const tx = await transcriptsSize().catch(() => ({ bytes: 0 }));
  $("storeTotal").textContent = fmtBytes(Object.values(have).reduce((a, b) => a + b, 0) + tx.bytes);
}
onStoreChange(() => void storeTotal());
storeTotal();
async function storeGroups(): Promise<Group[]> {
  const reg = await translationRegistry().catch(() => null), langs = LANGUAGES.filter((l) => l !== "en");
  const dirs: Record<string, string> = { ...Object.fromEntries(MODELS.map((m) => [m.id, modelDir(m.id)])), voice: voiceUrl(), rt: RUNTIME_WASM };
  if (reg) for (const l of langs) { dirs[`${l}-en`] = directionDir(reg, l, "en"); dirs[`en-${l}`] = directionDir(reg, "en", l); }
  const [have, sizes, tx] = await Promise.all([
    storedModels(dirs),
    Promise.all(MODELS.map((m) => modelSize(modelDir(m.id), modelOpts()).catch(() => 0))),
    transcriptsSize().catch(() => ({ count: 0, bytes: 0 })),
  ]);
  const speech: Item[] = MODELS.map((m, i) => ({
    id: m.id, name: m.name, bytes: have[m.id] || sizes[i], stored: !!have[m.id],
    // (a download that was stopped keeps the files it finished; more than the size is other versions' files)
    sub: have[m.id] && sizes[i] && have[m.id] < sizes[i] * 0.95 ? `Partly downloaded: ${fmtBytes(have[m.id])} of ${fmtBytes(sizes[i])}. ${m.why}` : m.why,
    tag: m.id === choice.model ? (asr ? "In use" : "Chosen") : undefined,
    remove: () => deleteStoredModel(modelDir(m.id)),
    get: () => fetching(m.name, (p) => fetchModel(modelDir(m.id), modelOpts(), p)),
  }));
  const voiceAbs = new URL(voiceUrl(), location.href).href, named = Speakers.saved();
  const voices: Item[] = [{
    id: "voice", name: "Voice model", sub: "Tells speakers apart (WeSpeaker ResNet34)", bytes: have.voice || VOICE_BYTES, stored: !!have.voice,
    remove: () => deleteStoredModel(voiceAbs),
    get: () => fetching("the voice model", (p) => fetchCached(voiceAbs, VOICE_KEY, p)),
  }];
  const acts = Speakers.acts();
  if (named.length || acts.length) voices.push({
    id: "named", name: `${named.length} named ${named.length === 1 ? "voice" : "voices"}${acts.length ? `, ${acts.length} done by them` : ""}`, sub: "Voice prints of people you named: biometric data",
    bytes: voicesBytes() || 1e3, stored: true, verb: "Forget all",
    remove: async () => { Speakers.forgetAll(); voicesReadout(); },
  });
  const translation: Item[] = [{
    id: "rt", name: "Translation runtime", sub: "Used by every language", bytes: have.rt || RUNTIME_BYTES, stored: !!have.rt,
    remove: () => deleteStoredModel(RUNTIME_WASM),
    get: () => fetching("the translation runtime", (p) => fetchCached(RUNTIME_WASM, RUNTIME_HASH, p)),
  }];
  if (reg) {
    const pairs = langs.map((l) => {
      const ways = ([[l, "en"], ["en", l]] as const).map(([a, z]) => ({ a, z, e: pickEntry(reg, a, z) })).filter((w) => w.e);
      const stored = ways.reduce((s, w) => s + (have[`${w.a}-${w.z}`] || 0), 0);
      return {
        id: `tr-${l}`, name: `${names.of(l)} and English`, sub: ways.length < 2 ? "One direction only" : undefined,
        bytes: stored || ways.reduce((s, w) => s + entryBytes(w.e!), 0), stored: stored > 0,
        tag: trSel.value === l ? "In use" : undefined,
        remove: async () => { for (const w of ways) await deleteStoredModel(directionDir(reg, w.a, w.z)); },
        get: () => fetching(`the ${names.of(l)} translation`, async (p) => {
          const files = ways.flatMap((w) => Object.values(w.e!.files));
          const total = files.reduce((s, f) => s + (f!.size || 0), 0);
          let before = 0;
          for (const f of files) { await fetchCached(fileUrl(reg, f!), fileKey(f!), (g) => p(before + g, total)); before += f!.size || 0; }
        }),
      } satisfies Item;
    });
    translation.push(...pairs.filter((x) => x.stored), ...pairs.filter((x) => !x.stored));
  }
  const groups: Group[] = [
    { name: "Speech models", color: KINDS.speech, items: speech },
    { name: "Voices", color: KINDS.voices, items: voices },
    { name: "Translation", color: KINDS.translation, items: translation,
      note: reg ? undefined : "The list of translation models couldn't be read just now, so only the runtime is shown." },
  ];
  if (tx.count) groups.push({ name: "Transcripts", color: KINDS.transcripts, items: [{
    id: "tx", name: `${tx.count} saved ${tx.count === 1 ? "transcript" : "transcripts"}`, sub: "The latest 40 are kept", bytes: tx.bytes, stored: true,
    verb: "Delete all", remove: forgetAllTranscripts,
  }] });
  return groups;
}
const storePanel = new StorePanel($<HTMLDialogElement>("store"), storeGroups);
$("storeBtn").onclick = () => storePanel.open();
$("storeClose").onclick = () => $<HTMLDialogElement>("store").close();
$("store").addEventListener("close", () => storeChanged());

// ---- engine dialog ----------------------------------------------------------------------------------------
$("engineBtn").onclick = async () => {
  const dlg = $<HTMLDialogElement>("engine"), fs = $("fsModel");
  fs.querySelectorAll(".opt").forEach((o) => o.remove());
  const [stored, manifests] = await Promise.all([
    storedModels(Object.fromEntries(MODELS.map((m) => [m.id, modelDir(m.id)]))),
    Promise.all(MODELS.map((m) => fetch(`${modelDir(m.id)}manifest.json`, { cache: "no-store" }).then((r): Promise<Manifest> | null => (r.ok ? r.json() : null)).catch(() => null))),
  ]);
  MODELS.forEach((m, i) => {
    const man = manifests[i];
    if (!man) return; // not published here
    const f = man.files, size = ["encoder-fp16.onnx", "encoder-fp16.onnx.data", "decoder.bin", "decoder.json", "align.onnx", "align.onnx.data"]
      .reduce((a, k) => a + (f[k]?.size || 0), 0);
    const opt = document.createElement("label");
    opt.className = "opt";
    opt.innerHTML = `<input type="radio" name="model" value="${m.id}"><b>${m.name}</b><span class="stored"></span><span class="why"></span>`;
    // (both spans are in the markup just set)
    opt.querySelector(".why")!.textContent = `${mb(size)} download. ${m.why}`;
    if (stored[m.id]) {
      const s = opt.querySelector(".stored")!;
      s.textContent = `${mb(stored[m.id])} stored `;
      if (m.id !== choice.model) {
        const rm = document.createElement("button");
        rm.type = "button"; rm.className = "remove"; rm.textContent = "Remove";
        rm.onclick = async (e) => { e.preventDefault(); await deleteStoredModel(modelDir(m.id)); s.textContent = "removed"; };
        s.append(rm);
      }
    }
    fs.append(opt);
  });
  const set = (name: string, v: string) => { const r = dlg.querySelector<HTMLInputElement>(`input[name=${name}][value="${v}"]`); if (r) r.checked = true; };
  set("model", choice.model);
  set("device", asr?.info.device === "wasm" || choice.device === "wasm" ? "wasm" : "webgpu");
  set("decoder", asr ? (asr.info.customDecoder ? "custom" : "webgpu") : choice.decoder || "custom");
  set("encoder", asr ? (asr.info.encoderFile === "encoder-fp16.onnx" ? "fp16" : "fp32") : choice.encoder || "fp16");
  const sync = () => {
    const gpu = dlg.querySelector<HTMLInputElement>("input[name=device]:checked")?.value !== "wasm";
    $<HTMLFieldSetElement>("fsDecoder").disabled = !gpu;
    $<HTMLFieldSetElement>("fsEncoder").disabled = !gpu || !gpuInfo?.f16;
  };
  dlg.querySelectorAll<HTMLInputElement>("input[name=device]").forEach((r) => (r.onchange = sync));
  sync();
  if (!navigator.gpu) dlg.querySelector<HTMLInputElement>("input[name=device][value=webgpu]")!.disabled = true; // the dialog has a WebGPU option
  dlg.showModal();
};
$("engine").addEventListener("close", () => {
  const dlg = $<HTMLDialogElement>("engine");
  if (dlg.returnValue !== "apply") return;
  const v = (n: string) => dlg.querySelector<HTMLInputElement>(`input[name=${n}]:checked`)?.value;
  const p = new URLSearchParams();
  const model = v("model");
  if (model && model !== "q4") p.set("model", model);
  if (v("device") === "wasm") p.set("device", "wasm");
  else {
    if (v("decoder") === "webgpu") p.set("decoder", "webgpu");
    if (v("encoder") === "fp32") p.set("encoder", "fp32");
  }
  sessionStorage.setItem("loadModel", "1"); // chosen here: load it straight away
  location.search = p.toString();
});

// ---- benchmark --------------------------------------------------------------------------------------------
let benchText = "";
$("benchRun").onclick = async () => {
  const model = asr!; // the button is enabled once the model has loaded
  busy = true;
  updateButtons();
  $("benchCopy").hidden = true;
  $("benchTable").hidden = true;
  const status = (t: string) => ($("benchStatus").textContent = t);
  try {
    status("Decoding the benchmark clip…");
    const clip = await decode(await (await fetch("assets/bench.wav")).blob());
    const results = await runBenchmark(model, clip, { compareOrt: $<HTMLInputElement>("benchOrt").checked, onStatus: status });
    const info = await deviceInfo(model);
    $("benchTable").innerHTML = "<tr><th>Decoder</th><th>× real time</th><th>Total</th><th>ms per token</th></tr>" +
      results.map((r) => `<tr><td>${r.name.replace(/ decoder.*$/, "").replace("custom WebGPU", "Custom")}</td><td>${r.realtime.toFixed(1)}</td><td>${ms(r.total)}</td><td>${r.msPerToken.toFixed(1)}</td></tr>`).join("");
    $("benchTable").hidden = false;
    $("benchInfo").textContent = `${(clip.length / SAMPLE_RATE).toFixed(1)} s clip, ${results[0].tokens} tokens. ${info}`;
    benchText = formatResults(results, info, clip.length / SAMPLE_RATE);
    const r = results[0];
    lastRun = { audioS: clip.length / SAMPLE_RATE, totalS: r.total / 1000, features: r.features, encoder: r.encoder, decoder: r.decoder, align: r.align, tokens: r.tokens };
    $("benchCopy").hidden = false;
    status("Done.");
    readout();
  } catch (e) {
    console.error(e);
    status(`The benchmark failed: ${asError(e).message}`);
  } finally {
    busy = false;
    updateButtons();
  }
};
$("benchCopy").onclick = async () => {
  await navigator.clipboard.writeText(benchText);
  $("benchCopy").textContent = "Copied";
  setTimeout(() => ($("benchCopy").textContent = "Copy results"), 1500);
};

voicesReadout();
setSource(source);
optsSummary();
if ($<HTMLInputElement>("spk").checked) setSpeakers(true, "startup");
