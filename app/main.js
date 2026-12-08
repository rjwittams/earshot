// The demo page. meters.js must load first: it counts GPU and WebAssembly memory as they are created.
import { snapshot, trackModel, trackRuns } from "./meters.js";
import { Transcriber, LANGUAGES, storedModels, deleteStoredModel } from "./asr.js";
import { SAMPLE_RATE } from "./features.js";
import { LiveSession, wavBlob } from "./live.js";
import { runBenchmark, formatResults, deviceInfo } from "./benchmark.js";
import { KineticTranscript } from "./kinetic.js";
import { Tape } from "./tape.js";
import { Score } from "./score.js";
import { Timeline } from "./timeline.js";
import { Loudness } from "./loudness.js";
import { VoiceModel } from "./speaker.js";
import { Speakers } from "./speakers.js";
import { labelled } from "./score.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const MODELS = [
  { id: "q4", name: "Nano", why: "Fast on phones and laptops alike." },
  { id: "large-q4", name: "Transcribe 2.0", why: "The full-size model: about four times slower, slightly more accurate." },
];
const names = new Intl.DisplayNames(["en"], { type: "language" });
for (const l of LANGUAGES) $("lang").append(new Option(names.of(l), l));

let asr = null, audio = null, audioName = "audio", segments = [], busy = false, live = null, lastRun = null, lastLive = null;
window.app = { get asr() { return asr; }, get segments() { return segments; }, get timeline() { return timeline; }, get speakers() { return speakers; }, snapshot }; // for the console and tests

const mb = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${Math.round(b / 1e6)} MB`);
const ms = (x) => `${Math.round(x)} ms`;

// ---- tape + player ----------------------------------------------------------------------------------------
const tape = new Tape($("tape"), { onSeek: (t) => seek(t) });
const player = $("player");
function seek(t) {
  if (!player.src) return;
  player.currentTime = t;
  tape.setPlayhead(t);
  highlight();
}
$("play").onclick = () => (player.paused ? player.play() : player.pause());
player.addEventListener("play", () => { $("play").textContent = "Pause"; requestAnimationFrame(follow); });
player.addEventListener("pause", () => ($("play").textContent = "Play"));
player.addEventListener("ended", () => ($("play").textContent = "Play"));
const loudness = new Loudness();
const playFrom = (t) => { seek(t); player.play(); };
const score = new Score($("score"), { onSeek: playFrom, loudness });
const timeline = new Timeline($("timeline"), { onSeek: playFrom, loudness });
const views = { score, timeline };
// Which transcript view is showing; the last thing rendered, so switching views can redraw it.
let view = ["score", "timeline"].includes(localStorage.getItem("view")) ? localStorage.getItem("view") : "text", shown = { done: [] };
for (const r of document.querySelectorAll("input[name=view]")) {
  r.checked = r.value === view;
  r.onchange = () => {
    view = r.value;
    localStorage.setItem("view", view);
    showView();
    rerender();
  };
}
function rerender() {
  shown.live ? renderLive(shown.finals, shown.tentative, shown.session, shown.pending) : shown.done.length || shown.partial ? render(shown.done, shown.partial) : null;
}
// ---- speakers ---------------------------------------------------------------------------------------------
let speakers = null, voiceModel = null, labelling = Promise.resolve();
const spkUI = { // what the views need to show speakers
  active: () => !!speakers,
  name: (id) => speakers.nameOf(id),
  color: (el, id) => getComputedStyle(el).getPropertyValue(`--spk${id % 6}`).trim(),
  chip: (id) => chip(id),
  version: () => speakers?.version || 0,
};
score.spk = timeline.spk = spkUI;
function chip(id) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "spk";
  b.style.setProperty("--c", `var(--spk${id % 6})`);
  b.textContent = speakers.nameOf(id);
  b.title = speakers.named(id) ? "Rename" : "Name this speaker";
  b.onclick = (e) => { e.stopPropagation(); nameChip(b, id); };
  return b;
}
function nameChip(b, id) {
  const inp = document.createElement("input");
  inp.value = speakers.named(id) ? speakers.nameOf(id) : "";
  inp.placeholder = speakers.nameOf(id);
  inp.setAttribute("aria-label", `Name for ${speakers.nameOf(id)}`);
  b.onclick = null;
  b.textContent = "";
  b.append(inp);
  inp.focus();
  let done = false;
  const finish = (save) => {
    if (done) return;
    done = true;
    if (save && inp.value.trim()) speakers.rename(id, inp.value);
    score.clear();
    rerender();
    voicesReadout();
  };
  inp.onkeydown = (e) => { if (e.key === "Enter") finish(true); else if (e.key === "Escape") finish(false); };
  inp.onblur = () => finish(true);
}
function voicesReadout() {
  const saved = Speakers.saved();
  $("voicesBox").hidden = !speakers && !saved.length;
  const dlEl = $("voices");
  dlEl.textContent = "";
  if (!saved.length) { dlEl.innerHTML = '<dt>None named yet</dt><dd></dd>'; return; }
  for (const v of saved) {
    const dt = document.createElement("dt"), dd = document.createElement("dd"), b = document.createElement("button");
    dt.textContent = v.name;
    b.className = "btn"; b.textContent = "Forget";
    b.onclick = () => { Speakers.forget(v.name); voicesReadout(); };
    dd.append(b);
    dlEl.append(dt, dd);
  }
}
/** Label segments' words with speakers (queued, one batch at a time), then redraw. */
// Early guesses for the sentence still being spoken, on a budget. A voice print costs ~15-45 ms on a laptop GPU,
// against hundreds for re-reading a long sentence, so the budget is the guesses' own share: at most GUESS_SHARE of
// the last 10 s, never while a committed sentence waits for the model (live mode is falling behind), and not when
// the models are nearly saturated. One voice print per update, so a loaded GPU simply gets fewer guesses.
const GUESS_SHARE = 0.1, GUESS_MAX_BUSY = 0.9;
let guessing = false;
const guessRuns = [];
function guessSpeakers(session, pending) {
  if (!speakers || guessing || !pending?.length || session.queue.length) return;
  const now = performance.now();
  while (guessRuns.length && guessRuns[0][0] < now - 10000) guessRuns.shift();
  const spent = guessRuns.reduce((a, [t, ms]) => a + ms, 0);
  if (spent > GUESS_SHARE * 10000 || snapshot().modelBusy > GUESS_MAX_BUSY) return;
  guessing = true;
  const s = speakers;
  s.guess(pending, (a, b) => session.audioRange(a, b), session.total / SAMPLE_RATE)
    .then((changed) => {
      if (!changed) return;
      guessRuns.push([performance.now(), voiceModel.lastRunMs || 0]);
      if (s === speakers && live === session) { s.annotate(shown.pending || []); rerender(); }
    })
    .catch((e) => console.error(e))
    .finally(() => { guessing = false; });
}
function labelSpeakers(segs, audioOf) {
  if (!speakers) return labelling;
  labelling = labelling.then(() => speakers?.label(segs, audioOf)).then(() => { score.clear(); rerender(); }).catch((e) => console.error(e));
  return labelling;
}
const audioOfClip = (a) => (t0, t1) => a.subarray(Math.floor(t0 * SAMPLE_RATE), Math.floor(t1 * SAMPLE_RATE));
$("spk").checked = localStorage.getItem("speakers") === "1";
$("spk").onchange = () => { optsSummary(); setSpeakers($("spk").checked); };
async function setSpeakers(on) {
  localStorage.setItem("speakers", on ? "1" : "0");
  if (!on) { speakers = null; score.clear(); rerender(); voicesReadout(); return; }
  if (!voiceModel) {
    const was = $("status").textContent;
    $("status").textContent = "Loading the voice model (27 MB the first time)…";
    try {
      voiceModel = await VoiceModel.load(undefined, { device: choice.device });
      trackRuns(voiceModel.session, "run");
    } catch (e) {
      $("status").innerHTML = "";
      const err = document.createElement("span");
      err.className = "err";
      err.textContent = `The voice model could not be loaded (${e.message}).`;
      $("status").append(err);
      $("spk").checked = false;
      return;
    }
    $("status").textContent = was;
  }
  speakers = new Speakers(voiceModel);
  if (demoMeta?.voices) speakers.seed(demoMeta.voices);
  voicesReadout();
  if (!live && audio && segments.length) {
    for (const s of segments) s.speakersDone = false;
    await labelSpeakers(segments, audioOfClip(audio));
  }
}

function showView() {
  const empty = $("out").querySelector(".empty");
  $("score").hidden = view !== "score" || !!empty;
  $("timeline").hidden = view !== "timeline" || !!empty;
  $("tlOpt").hidden = view !== "timeline";
  $("out").hidden = view !== "text" && !empty;
}
showView();
$("tlFit").checked = localStorage.getItem("tlFit") === "1";
$("timeline").classList.toggle("fit", $("tlFit").checked);
timeline.fit = $("tlFit").checked;
$("tlFit").onchange = () => {
  localStorage.setItem("tlFit", $("tlFit").checked ? "1" : "0");
  $("timeline").classList.toggle("fit", $("tlFit").checked);
  timeline.setFit($("tlFit").checked);
};

function follow() {
  tape.setPlayhead(player.currentTime);
  highlight();
  if (!player.paused) requestAnimationFrame(follow);
}
const showTape = (on) => ($("tapeHint").hidden = on);

// ---- model loading ----------------------------------------------------------------------------------------
const choice = {
  model: params.get("model") || "q4",
  device: params.get("device") === "wasm" ? "wasm" : "webgpu",
  decoder: params.get("decoder") || null,
  encoder: params.get("encoder") || null,
};
const modelName = (id) => MODELS.find((m) => m.id === id)?.name || id;
$("engineName").textContent = modelName(choice.model);

const t0 = performance.now();
Transcriber.load({
  model: choice.model,
  device: choice.device === "wasm" ? "wasm" : "auto",
  decoderDevice: choice.decoder,
  encoder: choice.encoder,
  onProgress: (got, total) => {
    $("modelStatus").textContent = `Downloading ${modelName(choice.model)}: ${Math.round(got / 1e6)}${total ? ` of ${Math.round(total / 1e6)}` : ""} MB. This happens once; afterwards it loads from this device.`;
    if (total) $("modelBar").style.width = `${(100 * got) / total}%`;
  },
}).then((t) => {
  asr = t;
  trackModel(asr);
  $("modelBar").style.width = "100%";
  $("modelBarWrap").classList.add("done");
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  const where = t.device === "webgpu" ? "the GPU" : "the CPU";
  const from = { opfs: "from this device", cache: "from the browser cache", network: "from the network" }[t.source] || t.source;
  const notes = [];
  if (t.decoderError) notes.push(`the hand-written decoder failed (${t.decoderError}), so ONNX Runtime's is used`);
  if (t.encoderError) notes.push(`the fp16 encoder failed (${t.encoderError}), so fp32 is used`);
  if (!t.persisted) notes.push("the browser may clear the stored model if space runs low");
  $("modelStatus").textContent = `${modelName(choice.model)} is ready on ${where}, loaded ${from} in ${secs} s.` + (notes.length ? ` Note: ${notes.join("; ")}.` : "");
  $("engineName").textContent = `${modelName(choice.model)} on ${t.device === "webgpu" ? "the GPU" : "the CPU"}`;
  $("benchOrtLabel").hidden = !t.gpuDecoder;
  const ortSize = (t.manifest.files["decoder.onnx"]?.size || 0) + (t.manifest.files["decoder.onnx.data"]?.size || 0);
  if (ortSize) $("benchOrtSize").textContent = `~${Math.round(ortSize / 1e6)} MB`;
  updateButtons();
  readout();
}).catch((e) => {
  console.error(e);
  $("modelStatus").innerHTML = "";
  const err = document.createElement("span");
  err.className = "err";
  err.textContent = `The model could not load: ${e.message}. Try Change to pick the CPU or a smaller model.`;
  $("modelStatus").append(err);
});

function updateButtons() {
  const idle = asr && !busy && !live;
  for (const r of document.querySelectorAll("input[name=source], input[name=pace]")) r.disabled = !!live || busy;
  $("mediaPick").disabled = $("open").disabled = !!live || busy;
  const st = $("start");
  st.disabled = !asr || (busy && !live) || (source === "tab" && !canShareTab);
  st.classList.toggle("on", !!live);
  st.textContent = live ? "Stop" : source === "mic" ? "Start listening" : source === "tab" ? "Choose a tab…"
    : pace === "live" ? "Play and transcribe" : busy ? "Transcribing…" : "Transcribe";
  $("play").hidden = !player.src || !!live;
  for (const id of ["copy", "srt", "json"]) $(id).disabled = !segments.length || busy;
  $("benchRun").disabled = !idle;
  $("lang").disabled = $("mode").disabled = !!live;
}

// ---- sources ----------------------------------------------------------------------------------------------
// Where the audio comes from: the microphone, another tab (or the screen), or media: an example, a file opened
// here, or an earlier recording. Media can be transcribed as it plays (the same path as live audio) or ahead of
// playback, as fast as the device allows.
let source = ["mic", "tab", "media"].includes(localStorage.getItem("source")) ? localStorage.getItem("source") : "media";
let pace = localStorage.getItem("pace") === "ahead" ? "ahead" : "live";
// tab audio needs getDisplayMedia with audio: desktop Chrome and Edge (not Safari, not phones)
const canShareTab = !!navigator.mediaDevices?.getDisplayMedia && !/iPhone|iPad|Android|Mobile/.test(navigator.userAgent) &&
  !(navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent)) && !/^((?!chrome|android).)*safari/i.test(navigator.userAgent);

// The examples: the hearing clips are U.S. government works (Senate Banking Committee video) and come with voice
// prints of the people in them, so their speakers are named from the first sentence.
const MEDIA = [
  { id: "reading", label: "Reading, 25 s", url: "assets/bench.wav" },
  { id: "kennedy", label: "Senate hearing: Kennedy, 7.7 min", url: "assets/hearing/kennedy.m4a", meta: "assets/hearing/kennedy.json" },
  { id: "britt", label: "Senate hearing: Britt, 6.8 min", url: "assets/hearing/britt.m4a", meta: "assets/hearing/britt.json" },
];
let mediaCount = 0;
function mediaOptions(select) {
  const pick = $("mediaPick");
  pick.replaceChildren();
  for (const [label, kind] of [["Examples", "example"], ["Opened here", "file"], ["Recorded here", "recording"]]) {
    const items = MEDIA.filter((m) => (m.kind || "example") === kind);
    if (!items.length) continue;
    const g = document.createElement("optgroup");
    g.label = label;
    for (const m of items) g.append(new Option(m.label, m.id));
    pick.append(g);
  }
  pick.value = select && MEDIA.some((m) => m.id === select) ? select : MEDIA[0].id;
}
mediaOptions(localStorage.getItem("media"));
$("mediaPick").onchange = () => { if (!MEDIA.find((m) => m.id === $("mediaPick").value)?.kind) localStorage.setItem("media", $("mediaPick").value); };
async function loadMedia(m) {
  if (!m.loaded) {
    const blob = m.blob || await fetch(m.url).then((r) => r.blob());
    const [a, meta] = await Promise.all([decode(blob), m.meta ? fetch(m.meta).then((r) => r.json()) : null]);
    m.loaded = { blob, audio: a, meta };
  }
  return m.loaded;
}
const minutes = (s) => (s < 90 ? `${Math.round(s)} s` : `${(s / 60).toFixed(1)} min`);
function addMedia(item) {
  MEDIA.push(item);
  const recs = MEDIA.filter((m) => m.kind === "recording"); // keep the last three recordings
  if (recs.length > 3) MEDIA.splice(MEDIA.indexOf(recs[0]), 1);
  mediaOptions(item.id);
}

const SOURCE_NOTES = {
  mic: "Transcribes what this device's microphone hears, as you speak.",
  tab: canShareTab
    ? "Choose a tab that's playing something, such as a video, and turn on sharing its audio. Some systems can share a whole screen's sound; a single window's can't be shared."
    : "Sharing a tab's sound needs Chrome or Edge on a computer.",
  live: "Plays it and transcribes as it plays, the same way as live audio.",
  ahead: "Transcribes it as fast as this device can. Play it back afterwards.",
};
function setSource(v) {
  source = v;
  localStorage.setItem("source", v);
  for (const r of document.querySelectorAll("input[name=source]")) r.checked = r.value === v;
  for (const r of document.querySelectorAll("input[name=pace]")) r.checked = r.value === pace;
  $("mediaOpts").hidden = v !== "media";
  $("sourceNote").textContent = SOURCE_NOTES[v === "media" ? pace : v];
  updateButtons();
}
for (const r of document.querySelectorAll("input[name=source]")) r.onchange = () => setSource(r.value);
for (const r of document.querySelectorAll("input[name=pace]")) r.onchange = () => { pace = r.value; localStorage.setItem("pace", pace); setSource("media"); };

$("start").onclick = () => {
  if (live) return toggleLive();
  if (source === "mic") return toggleLive(); // starts the microphone synchronously inside the click (iOS)
  if (source === "tab") return toggleLive(null, { tab: true });
  startMedia();
};
async function startMedia() {
  const m = MEDIA.find((x) => x.id === $("mediaPick").value);
  if (!m || busy) return;
  busy = true; updateButtons();
  $("status").textContent = `Loading ${m.label}…`;
  let got;
  try {
    got = await loadMedia(m);
  } catch (e) {
    busy = false; updateButtons();
    return fail(`That could not be read as audio (${e.message}). Try a WAV, MP3, M4A or video file.`);
  }
  busy = false;
  audioName = (m.name || m.label).replace(/\.[^.]+$/, "") || "audio";
  if (pace === "live") return toggleLive(got.audio, { meta: got.meta });
  audio = got.audio;
  if (player.src) URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(got.blob);
  tape.clip(audio, SAMPLE_RATE);
  tape.setSegments([], 0);
  loudness.fromAudio(audio, SAMPLE_RATE);
  demoMeta = got.meta;
  score.clear(); timeline.clear();
  showTape(true);
  run();
}
function fail(message, where = $("status")) {
  where.innerHTML = "";
  const err = document.createElement("span");
  err.className = "err";
  err.textContent = message;
  where.append(err);
}

async function decode(blob) {
  const ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  try {
    const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
    const out = new Float32Array(buf.length);
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const ch = buf.getChannelData(c);
      for (let i = 0; i < out.length; i++) out[i] += ch[i] / buf.numberOfChannels;
    }
    return out;
  } finally {
    ctx.close();
  }
}

/** A file opened or dropped here joins the media list and starts at the chosen pace. */
function openFile(f) {
  if (live || busy) return;
  addMedia({ id: `file${++mediaCount}`, kind: "file", label: f.name, name: f.name, blob: f });
  setSource("media");
  if (asr) startMedia();
}
$("open").onclick = () => $("file").click();
$("file").onchange = (e) => { if (e.target.files[0]) openFile(e.target.files[0]); e.target.value = ""; };
let dragDepth = 0;
addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files") && !live) { dragDepth++; $("drop").hidden = false; } });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drop").hidden = true; } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0; $("drop").hidden = true;
  const f = e.dataTransfer.files[0];
  if (f) openFile(f);
});

$("lang").onchange = $("mode").onchange = () => { optsSummary(); if (audio && asr && !busy && !live) run(); };

// ---- options and measurements -----------------------------------------------------------------------------
function optsSummary() {
  const l = $("lang").value ? names.of($("lang").value) : "any language";
  $("optsSum").textContent = `${l}${$("mode").value === "clean" ? ", clean" : ""}${$("spk").checked ? ", speakers" : ""}`;
}
addEventListener("pointerdown", (e) => { if ($("opts").open && !$("opts").contains(e.target)) $("opts").open = false; });
addEventListener("keydown", (e) => { if (e.key === "Escape" && $("opts").open) { $("opts").open = false; $("opts").querySelector("summary").focus(); } });
function setMeasuring(on) {
  document.body.classList.toggle("measuring", on);
  $("measureBtn").setAttribute("aria-pressed", on);
  localStorage.setItem("measuring", on ? "1" : "0");
}
$("measureBtn").onclick = () => setMeasuring(!document.body.classList.contains("measuring"));
setMeasuring(localStorage.getItem("measuring") === "1");

// ---- the transcript box: follows the newest words while they arrive, unless you scroll up -----------------
let pinned = true;
const tbody = $("tbody");
const keepLatest = () => { if (pinned && (live || busy)) tbody.scrollTop = tbody.scrollHeight; };
tbody.addEventListener("scroll", () => {
  pinned = tbody.scrollHeight - tbody.scrollTop - tbody.clientHeight < 48;
  $("latest").hidden = pinned || !(live || busy);
});
$("latest").onclick = () => { pinned = true; $("latest").hidden = true; tbody.scrollTop = tbody.scrollHeight; };
const grow = new ResizeObserver(keepLatest);
for (const id of ["out", "score", "timeline"]) grow.observe($(id));

async function run() {
  busy = true; segments = []; updateButtons();
  const dur = audio.length / SAMPLE_RATE;
  const start = performance.now();
  credit(demoMeta);
  tape.setSegments([], 0);
  try {
    const result = await asr.transcribe(audio, {
      language: $("lang").value || null,
      mode: $("mode").value,
      onToken: (done, partial) => render(done, partial),
      onSegment: (_, done) => {
        render(done);
        tape.setSegments(done, done.at(-1).end);
        $("status").textContent = `Transcribing… ${Math.min(100, (100 * done.at(-1).end) / dur).toFixed(0)}%`;
      },
    });
    segments = result;
    render(segments);
    if (speakers) {
      speakers.reset();
      if (demoMeta?.voices) speakers.seed(demoMeta.voices);
      $("status").textContent = "Telling the voices apart…";
      await labelSpeakers(segments, audioOfClip(audio));
    }
    tape.setSegments(segments);
    const secs = (performance.now() - start) / 1000;
    const sum = (k) => segments.reduce((a, s) => a + (s.timing[k] || 0), 0);
    lastRun = { audioS: dur, totalS: secs, features: sum("features"), encoder: sum("encoder"), decoder: sum("decoder"), align: sum("align"), tokens: sum("tokens") };
    $("status").textContent = `Done. ${dur.toFixed(1)} s of audio`;
    readout();
  } catch (e) {
    console.error(e);
    $("status").innerHTML = "";
    const err = document.createElement("span");
    err.className = "err";
    err.textContent = `Transcription failed: ${e.message}`;
    $("status").append(err);
  }
  busy = false; updateButtons();
}

// ---- transcript -------------------------------------------------------------------------------------------
const ts = (s, sep = ".") => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  const msec = Math.round((sec % 1) * 1000);
  return `${h ? String(h).padStart(2, "0") + ":" : ""}${String(m).padStart(2, "0")}:${String(Math.floor(sec)).padStart(2, "0")}${sep}${String(msec).padStart(3, "0")}`;
};

/** A segment's text, with each timed word as a clickable span (untimed text, e.g. punctuation, stays plain). */
let lastSpk = null; // the speaker of the last word rendered, so a label goes in where it changes
function segmentContent(s) {
  const frag = document.createDocumentFragment();
  if (!s.words?.length) { frag.append(s.text || "…"); return frag; }
  const text = s.text.normalize("NFKC");
  let at = 0;
  for (const w of s.words) {
    const i = text.indexOf(w.text, at);
    if (i < 0) continue;
    if (i > at) frag.append(text.slice(at, i));
    const el = document.createElement("span");
    el.className = "w";
    el.textContent = w.text;
    el.dataset.start = w.start;
    el.dataset.end = w.end;
    el.title = `${w.start.toFixed(2)}–${w.end.toFixed(2)} s`;
    el.onclick = () => { seek(w.start); player.play(); };
    if (speakers && w.speaker != null && w.speaker !== lastSpk) { frag.append(chip(w.speaker)); lastSpk = w.speaker; }
    frag.append(el);
    at = i + w.text.length;
  }
  if (at < text.length) frag.append(text.slice(at));
  return frag;
}

const kinetic = new KineticTranscript($("out"));
function render(done, partial) {
  shown = { done, partial };
  if (views[view]) {
    kinetic.reset(); // also forgets its word layer, so switching back to Text rebuilds it
    showView();
    views[view].update(done, partial ? [partial] : []);
    return;
  }
  kinetic.reset();
  const out = $("out");
  out.textContent = "";
  const all = partial ? [...done, partial] : done;
  lastSpk = null;
  for (const s of all) {
    const el = document.createElement("span");
    el.className = "seg";
    if (all.length > 1) {
      const t = document.createElement("span");
      t.className = "ts";
      t.textContent = ts(s.start).replace(/\.\d+$/, "");
      t.onclick = () => { seek(s.start); player.play(); };
      el.append(t);
    }
    el.append(segmentContent(s));
    if (s === partial) el.classList.add("pending");
    out.append(el);
  }
  wordEls = [...out.querySelectorAll(".w")];
}

let wordEls = [], lastWord = null;
function highlight() {
  const t = player.currentTime;
  views[view]?.setPlayhead(t);
  const w = wordEls.find((el) => t >= +el.dataset.start && t < +el.dataset.end) || null;
  if (w !== lastWord) { lastWord?.classList.remove("now"); w?.classList.add("now"); lastWord = w; }
}

function renderLive(finals, tentative, session, pending) {
  shown = { live: true, finals, tentative, session, pending };
  if (views[view]) {
    kinetic.reset();
    if (!finals.length && !tentative) { $("out").innerHTML = '<p class="empty">Listening… start speaking.</p>'; showView(); return; }
    showView();
    views[view].update(finals, pending?.length ? pending : tentative ? [{ text: tentative, ...pendingSpan(session, finals) }] : []);
    return;
  }
  if (kinetic.update([...finals.map((s) => ({ text: s.text, final: true })), { text: tentative || "", final: false }])) return;
  const out = $("out");
  out.textContent = "";
  for (const s of finals) {
    const el = document.createElement("span");
    el.append(segmentContent(s), " ");
    out.append(el);
  }
  if (tentative) {
    const el = document.createElement("span");
    el.className = "seg pending";
    el.style.display = "inline";
    el.textContent = tentative;
    out.append(el);
  }
  if (!finals.length && !tentative) out.innerHTML = '<p class="empty">Listening… start speaking.</p>';
}

/** The audio the tentative text covers: from the first utterance not yet committed up to now. */
function pendingSpan(s, finals) {
  const starts = [...s.queue.map((q) => q.start), ...(s.seg ? [s.seg.start] : [])].map((x) => x / SAMPLE_RATE);
  const end = s.total / SAMPLE_RATE;
  return { start: starts.length ? Math.min(...starts) : finals.at(-1)?.end ?? 0, end };
}

// ---- live -------------------------------------------------------------------------------------------------
let demoMeta = null; // the playing demo clip's title, source and voices
/** The source line under the transcript for a demo clip that needs one. */
function credit(meta) {
  $("stats").textContent = "";
  if (!meta?.source) return;
  const p = document.createElement("p"), a = document.createElement("a");
  p.className = "credit";
  a.href = meta.url; a.target = "_blank"; a.rel = "noopener"; a.textContent = "hearing page";
  p.append(`Source: ${meta.source} `, a, ".");
  $("stats").append(p);
}
async function toggleLive(demoClip, { tab = false, meta = null } = {}) {
  if (live) {
    const session = live;
    $("start").disabled = true;
    $("status").textContent = "Finishing the last sentence…";
    const { finals, audio: rec } = await live.stop();
    live = null;
    segments = finals;
    audio = rec;
    if (!session.media) audioName = "recording";
    player.src = URL.createObjectURL(wavBlob(rec));
    tape.clip(rec, SAMPLE_RATE);
    tape.setSegments(segments);
    loudness.fromAudio(rec, SAMPLE_RATE);
    if (speakers) await labelSpeakers(segments, audioOfClip(rec));
    timeline.live(false);
    score.clear(); timeline.clear();
    render(segments);
    const wasMedia = session.media;
    if (!wasMedia) {
      const n = MEDIA.filter((m) => m.kind === "recording").length + 1;
      addMedia({ id: `rec${++mediaCount}`, kind: "recording", label: `${session.tab ? "Tab recording" : "Recording"} ${n}, ${minutes(rec.length / SAMPLE_RATE)}`,
        name: "recording", loaded: { blob: wavBlob(rec), audio: rec, meta: null } });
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
  const session = new LiveSession(asr, {
    language: $("lang").value || null,
    mode: $("mode").value,
    onFrame: (t, rms) => { tape.frame(t, rms); loudness.frame(t, rms); },
    onUpdate: ({ finals, tentative, pending, latencyMs, error }) => {
      speakers?.annotate(pending || []);
      renderLive(finals, tentative, session, pending);
      if (speakers && finals.some((f) => !f.speakersDone)) labelSpeakers(finals, (a, b) => session.audioRange(a, b));
      else guessSpeakers(session, pending);
      if (tentative) tape.tick();
      if (live === session && latencyMs) lastLive = { latencyMs };
      if (error) $("status").innerHTML = `<span class="err">${error.message}</span>`;
    },
  });
  live = session;
  live.media = !!demoClip;
  const ended = () => live === session && toggleLive();
  const starting = demoClip
    ? live.startFromAudio(demoClip, { onEnded: ended })
    : live.start({ tab, onEnded: ended }); // creates the AudioContext synchronously inside the click (iOS)
  live.tab = tab;
  demoMeta = meta;
  tape.live(session);
  showTape(true);
  lastLive = null;
  $("stats").textContent = "";
  kinetic.reset();
  loudness.startLive();
  speakers?.reset();
  if (speakers && meta?.voices) speakers.seed(meta.voices);
  score.clear(); timeline.clear(); timeline.live(true);
  shown = { done: [] };
  credit(meta);
  $("out").innerHTML = `<p class="empty">${demoClip ? "Playing…" : tab ? "Listening to the tab…" : "Listening… start speaking."}</p>`;
  pinned = true;
  showView();
  updateButtons();
  const tick = setInterval(() => {
    if (live !== session) return clearInterval(tick);
    const d = session.debug();
    $("status").textContent = `${meta ? meta.title : demoClip ? "Playing" : tab ? "Listening to the tab" : "Listening"}, ${d.heard.toFixed(0)} s heard, ${d.finals} sentence${d.finals === 1 ? "" : "s"} committed` +
      `${d.inSpeech ? ", hearing speech" : ""}${d.queued ? `, ${d.queued} waiting for the model` : ""}.`;
  }, 250);
  try {
    await starting;
  } catch (e) {
    live = null; busy = false;
    tape.clear(); showTape(false); timeline.live(false);
    fail(tab
      ? (e.name === "NotAllowedError" ? "Sharing was cancelled." : `The sound could not be shared (${e.message}).`)
      : `The microphone is unavailable (${e.message}). Allow microphone access for this page, or choose Media to try an example.`);
    updateButtons();
  }
}

// ---- export -----------------------------------------------------------------------------------------------
const save = (name, text, type) => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
};
/** The transcript as text; with speakers, one paragraph per turn, each starting with the speaker's name. */
function plain() {
  if (!speakers || !segments.some((s) => s.words?.some((w) => w.speaker != null))) return segments.map((s) => s.text).join(" ");
  const turns = [];
  for (const s of segments) for (const w of labelled(s)) {
    if (!turns.length || turns.at(-1).id !== w.speaker) turns.push({ id: w.speaker, words: [] });
    turns.at(-1).words.push(w.label);
  }
  return turns.map((t) => `${speakers.nameOf(t.id)}: ${t.words.join(" ")}`).join("\n\n");
}
$("copy").onclick = async () => {
  await navigator.clipboard.writeText(plain());
  $("copy").textContent = "Copied";
  setTimeout(() => ($("copy").textContent = "Copy text"), 1200);
};
/** Subtitle cues: words grouped up to ~6 s / 84 characters, breaking after sentence ends and long pauses. */
function cues() {
  const out = [];
  for (const s of segments) {
    if (!s.words?.length) { out.push({ start: s.start, end: s.end, text: s.text }); continue; }
    const noSpace = /[぀-ヿ㐀-鿿]/.test(s.text) && !/ /.test(s.text.trim());
    const join = (ws) => ws.map((w) => w.text).join(noSpace ? "" : " ");
    let cur = [];
    const flush = () => { if (cur.length) out.push({ start: cur[0].start, end: cur.at(-1).end, text: join(cur) }); cur = []; };
    const text = s.text.normalize("NFKC");
    let at = 0;
    const words = s.words.map((w, i) => {
      const k = text.indexOf(w.text, at);
      const next = i + 1 < s.words.length ? text.indexOf(s.words[i + 1].text, k + w.text.length) : text.length;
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
const srtTime = (t) => ts(t, ",").padStart(12, "00:");
$("srt").onclick = () => save(`${audioName}.srt`,
  cues().map((c, i) => `${i + 1}\n${srtTime(c.start)} --> ${srtTime(c.end)}\n${c.text}\n`).join("\n"), "application/x-subrip");
$("json").onclick = () => save(`${audioName}.json`,
  JSON.stringify({ text: plain(), segments: segments.map(({ start, end, text, words }) => ({ start, end, text, words })),
    ...(speakers ? { speakers: Object.fromEntries(speakers.clusters.map((_, i) => [i, speakers.nameOf(i)])) } : {}) }, null, 2), "application/json");

// ---- readout ----------------------------------------------------------------------------------------------
const STAGES = [["features", "Sound features", "var(--graphite)"], ["encoder", "Encoder", "var(--tape)"],
  ["decoder", "Decoder", "color-mix(in srgb, var(--tape) 55%, var(--paper))"], ["align", "Word timings", "color-mix(in srgb, var(--graphite) 45%, var(--paper))"]];
function dl(el, rows) {
  el.replaceChildren(...rows.flatMap(([k, v, key]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    if (key) { const i = document.createElement("i"); i.className = "key"; i.style.background = key; dt.append(i); }
    dt.append(k); dd.textContent = v;
    return [dt, dd];
  }));
}
let gpuInfo = null;
navigator.gpu?.requestAdapter?.().then((a) => (gpuInfo = a && { name: [a.info?.vendor, a.info?.architecture].filter(Boolean).join(" ") || "unknown", f16: a.features.has("shader-f16") })).catch(() => {});

function readout() {
  const m = snapshot();
  if (live && lastLive) {
    $("speedBig").innerHTML = `${(lastLive.latencyMs / 1000).toFixed(2)} s<small>per update</small>`;
    $("speedNote").textContent = `Live mode re-reads the sentence in progress every 0.3 s of new audio. The model was busy ${Math.round(m.modelBusy * 100)}% of the last 10 s.`;
  } else if (lastRun) {
    const x = lastRun.audioS / lastRun.totalS;
    $("speedBig").innerHTML = `${x >= 10 ? Math.round(x) : x.toFixed(1)}×<small>real time</small>`;
    $("speedNote").textContent = `${lastRun.audioS.toFixed(1)} s of audio in ${lastRun.totalS.toFixed(2)} s, ${lastRun.tokens} tokens at ${(lastRun.decoder / Math.max(1, lastRun.tokens)).toFixed(1)} ms each.`;
    const total = STAGES.reduce((a, [k]) => a + lastRun[k], 0) || 1;
    $("stageBar").hidden = false;
    $("stageBar").replaceChildren(...STAGES.map(([k, , c]) => { const i = document.createElement("i"); i.style.width = `${(100 * lastRun[k]) / total}%`; i.style.background = c; return i; }));
    dl($("stages"), STAGES.map(([k, label, c]) => [label, ms(lastRun[k]), c]));
  }
  const page = m.pageBytes != null ? mb(m.pageBytes) : m.jsHeapBytes != null ? `${mb(m.jsHeapBytes + (m.wasmBytes || 0))}` : null;
  dl($("memory"), [
    ["Model on the GPU", m.gpuBytes != null ? `${mb(m.gpuBytes)} (peak ${mb(m.gpuPeakBytes)})` : "no WebGPU"],
    ["Page memory", page ?? (m.wasmBytes != null ? `WebAssembly ${mb(m.wasmBytes)}, JS not reported` : "not reported")],
    ["Stored models", m.storageUsed != null ? `${mb(m.storageUsed)} of ${mb(m.storageQuota)}` : "not reported"],
    ...(m.deviceMemoryGB ? [["Device memory", `${m.deviceMemoryGB} GB or more`]] : []),
  ]);
  dl($("proc"), [
    ["Main thread (5 s)", `${Math.round(m.mainThreadBusy * 100)}%`],
    ["Model busy (10 s)", `${Math.round(m.modelBusy * 100)}%`],
    ...(m.cpuPressure ? [["CPU pressure", m.cpuPressure]] : []),
    ...(m.cores ? [["CPU threads", String(m.cores)]] : []),
    ["GPU", gpuInfo ? `${gpuInfo.name}${gpuInfo.f16 ? ", 16-bit shaders" : ""}` : "no WebGPU"],
  ]);
}
setInterval(readout, 1000);
readout();

// ---- engine dialog ----------------------------------------------------------------------------------------
$("engineBtn").onclick = async () => {
  const dlg = $("engine"), fs = $("fsModel");
  fs.querySelectorAll(".opt").forEach((o) => o.remove());
  const [stored, manifests] = await Promise.all([
    storedModels(),
    Promise.all(MODELS.map((m) => fetch(`models/${m.id}/manifest.json`, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null))),
  ]);
  MODELS.forEach((m, i) => {
    const man = manifests[i];
    if (!man) return; // not published here
    const f = man.files, size = ["encoder-fp16.onnx", "encoder-fp16.onnx.data", "decoder.bin", "decoder.json", "align.onnx", "align.onnx.data"]
      .reduce((a, k) => a + (f[k]?.size || 0), 0);
    const opt = document.createElement("label");
    opt.className = "opt";
    opt.innerHTML = `<input type="radio" name="model" value="${m.id}"><b>${m.name}</b><span class="stored"></span><span class="why"></span>`;
    opt.querySelector(".why").textContent = `${mb(size)} download. ${m.why}`;
    if (stored[m.id]) {
      const s = opt.querySelector(".stored");
      s.textContent = `${mb(stored[m.id])} stored `;
      if (m.id !== choice.model) {
        const rm = document.createElement("button");
        rm.type = "button"; rm.className = "remove"; rm.textContent = "Remove";
        rm.onclick = async (e) => { e.preventDefault(); await deleteStoredModel(m.id); s.textContent = "removed"; };
        s.append(rm);
      }
    }
    fs.append(opt);
  });
  const set = (name, v) => { const r = dlg.querySelector(`input[name=${name}][value="${v}"]`); if (r) r.checked = true; };
  set("model", choice.model);
  set("device", asr?.device === "wasm" || choice.device === "wasm" ? "wasm" : "webgpu");
  set("decoder", asr ? (asr.gpuDecoder ? "custom" : "webgpu") : choice.decoder || "custom");
  set("encoder", asr ? (asr.encoderFile === "encoder-fp16.onnx" ? "fp16" : "fp32") : choice.encoder || "fp16");
  const sync = () => {
    const gpu = dlg.querySelector("input[name=device]:checked")?.value !== "wasm";
    $("fsDecoder").disabled = !gpu;
    $("fsEncoder").disabled = !gpu || !gpuInfo?.f16;
  };
  dlg.querySelectorAll("input[name=device]").forEach((r) => (r.onchange = sync));
  sync();
  if (!navigator.gpu) dlg.querySelector("input[name=device][value=webgpu]").disabled = true;
  dlg.showModal();
};
$("engine").addEventListener("close", () => {
  const dlg = $("engine");
  if (dlg.returnValue !== "apply") return;
  const v = (n) => dlg.querySelector(`input[name=${n}]:checked`)?.value;
  const p = new URLSearchParams();
  if (v("model") && v("model") !== "q4") p.set("model", v("model"));
  if (v("device") === "wasm") p.set("device", "wasm");
  else {
    if (v("decoder") === "webgpu") p.set("decoder", "webgpu");
    if (v("encoder") === "fp32") p.set("encoder", "fp32");
  }
  location.search = p.toString();
});

// ---- benchmark --------------------------------------------------------------------------------------------
let benchText = "";
$("benchRun").onclick = async () => {
  busy = true;
  updateButtons();
  $("benchCopy").hidden = true;
  $("benchTable").hidden = true;
  const status = (t) => ($("benchStatus").textContent = t);
  try {
    status("Decoding the benchmark clip…");
    const clip = await decode(await (await fetch("assets/bench.wav")).blob());
    const results = await runBenchmark(asr, clip, { compareOrt: $("benchOrt").checked, onStatus: status });
    const info = await deviceInfo(asr);
    $("benchTable").innerHTML = "<tr><th>Decoder</th><th>× real time</th><th>Total</th><th>ms per token</th></tr>" +
      results.map((r) => `<tr><td>${r.name.replace(/ decoder.*$/, "").replace("hand-written WebGPU", "Hand-written")}</td><td>${r.realtime.toFixed(1)}</td><td>${ms(r.total)}</td><td>${r.msPerToken.toFixed(1)}</td></tr>`).join("");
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
    status(`The benchmark failed: ${e.message}`);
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
if ($("spk").checked) setSpeakers(true);
