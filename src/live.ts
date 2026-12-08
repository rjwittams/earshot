// Live transcription from the microphone, modelled on simonw/cohere-transcribe-ui's live mode:
// energy VAD splits speech into utterances; the open utterance is re-transcribed every 0.3 s of
// new audio (tentative text) and committed after 1 s of silence, or force-split at 20 s.
// Re-reading is budgeted by time as well: after each re-read the next one waits until re-reads have used at most
// PARTIAL_DUTY of the time since, so a long utterance, a slow device or media played faster than real time gets
// fewer tentative updates instead of a backlog. Committed utterances always go first.
import { SAMPLE_RATE } from "./features.ts";
import type { ChunkResult, ChunkTranscriber, Segment } from "./types.ts";

/** What onUpdate receives. finals: committed utterances; tentative: the text not committed yet; pending: the
 * not-yet-committed utterances' latest transcripts, with provisional word timings. */
export interface LiveUpdate {
  finals: Segment[];
  tentative: string;
  pending?: Segment[];
  latencyMs?: number;
  error?: unknown;
}

export interface LiveOptions {
  language?: string | null;
  mode?: string;
  onUpdate: (u: LiveUpdate) => void;
  onLevel?: (level: number) => void;
  /** for every 30 ms frame, e.g. to draw the audio */
  onFrame?: (seconds: number, rms: number, isSpeech: boolean) => void;
}

/** What stop() resolves with: the committed utterances and everything recorded. */
export interface LiveResult { finals: Segment[]; audio: Float32Array }

/** debug()'s snapshot. */
export interface LiveDebug {
  heard: number;
  ctx?: AudioContextState;
  rate?: number;
  inSpeech: boolean;
  segSeconds: number;
  partials: number;
  partialGapS?: number | null;
  queued: number;
  finals: number;
  busy: boolean;
  level: number;
}

/** getDisplayMedia's options that lib.dom doesn't list yet (Chrome and Edge support them). */
interface TabCaptureOptions extends DisplayMediaStreamOptions {
  selfBrowserSurface?: "include" | "exclude";
  systemAudio?: "include" | "exclude";
  surfaceSwitching?: "include" | "exclude";
}

/** The utterance being heard. */
interface OpenUtterance { frames: Float32Array[]; start: number; speech: number; silence: number; lastPartialAt: number; id: number }
/** An utterance awaiting its final transcription. */
interface QueuedUtterance {
  audio: Float32Array;
  start: number;
  partial: string;
  partialSeg: Segment | null | undefined;
  continuing: boolean | undefined;
  forced?: boolean;
}

const FRAME = 480; // 30 ms at 16 kHz
const PREROLL_FRAMES = 17; // ~0.5 s kept before speech onset
const END_SILENCE_FRAMES = Math.round(1.0 / 0.03);
const MIN_SPEECH_FRAMES = Math.ceil(0.25 / 0.03);
const PARTIAL_EVERY = 0.3 * SAMPLE_RATE;
const PARTIAL_DUTY = 0.6;
const MAX_SEGMENT = 20 * SAMPLE_RATE;
const SPLIT_SEARCH = [5 * SAMPLE_RATE, 2 * SAMPLE_RATE]; // look for a quiet split 5 s..2 s before the end
const NOISE_HISTORY = 100;
const MIN_SPEECH_RMS = 0.002; // absolute floor; mostly the adaptive 3x-noise threshold decides

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(2048); this.n = 0; }
  process(inputs) {
    const input = inputs[0];
    if (input && input.length) {
      const len = input[0].length;
      for (let i = 0; i < len; i++) {
        let s = 0;
        for (let c = 0; c < input.length; c++) s += input[c][i];
        this.buf[this.n++] = s / input.length;
        if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice()); this.n = 0; }
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
`;

/** Stateful box-filter resampler from the device rate to 16 kHz. */
function makeResampler(fromRate: number) {
  const r = fromRate / SAMPLE_RATE;
  let rest = new Float32Array(0);
  return (input: Float32Array) => {
    const x = new Float32Array(rest.length + input.length);
    x.set(rest);
    x.set(input, rest.length);
    const n = Math.floor(x.length / r);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = Math.floor(i * r), b = Math.max(a + 1, Math.floor((i + 1) * r));
      let s = 0;
      for (let j = a; j < b; j++) s += x[j];
      out[i] = s / (b - a);
    }
    rest = x.slice(Math.floor(n * r));
    return out;
  };
}

const concat = (parts: readonly Float32Array[]) => {
  const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
};

const rms = (x: Float32Array, a = 0, b = x.length) => {
  let s = 0;
  for (let i = a; i < b; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, b - a));
};

const endsSentence = (t: string) => /[.!?。！？]["'”’)\]]*$/.test(t.trim());
const decapitalize = (t: string) => t.replace(/^(\P{L}*)(\p{Lu})(\p{Ll})/u, (_, p: string, a: string, b: string) => p + a.toLowerCase() + b);

export class LiveSession {
  asr: ChunkTranscriber;
  language: string | null;
  mode: string;
  onUpdate: (u: LiveUpdate) => void;
  onLevel?: (level: number) => void;
  onFrame?: (seconds: number, rms: number, isSpeech: boolean) => void;
  finals: Segment[];
  recording: Float32Array[];
  total: number;
  carry: Float32Array;
  preroll: Float32Array[];
  noise: number[];
  seg: OpenUtterance | null;
  queue: QueuedUtterance[];
  tentative: string;
  tentativeSeg?: Segment | null;
  busy: boolean;
  level: number;
  latencyMs: number;
  /** the next utterance continues a sentence that a forced split cut */
  continuing: boolean | undefined;
  segId: number;
  running?: boolean;
  stopping?: boolean;
  resolveStop?: ((r: LiveResult) => void) | null;
  ctx?: AudioContext;
  stream?: MediaStream;
  node?: AudioWorkletNode;
  player?: HTMLAudioElement;
  feed?: ReturnType<typeof setInterval>;
  rate?: number;
  partials?: number;
  partialGapS?: number | null;
  nextPartialAt?: number;
  lastPartialWall?: number;
  /** set by the page: fed from a clip (startFromAudio) rather than captured */
  media?: boolean;
  /** set by the page: listening to a browser tab */
  tab?: boolean;

  constructor(asr: ChunkTranscriber, { language = null, mode = "verbatim", onUpdate, onLevel, onFrame }: LiveOptions) {
    this.asr = asr; this.language = language; this.mode = mode;
    this.onUpdate = onUpdate; this.onLevel = onLevel; this.onFrame = onFrame;
    this.finals = [];
    this.recording = [];
    this.total = 0; // samples received
    this.carry = new Float32Array(0);
    this.preroll = [];
    this.noise = [];
    this.seg = null; // { frames: Float32Array[], start, speech, silence, lastPartialAt }
    this.queue = []; // utterances awaiting their final transcription: { audio, start, partial, continuing }
    this.tentative = "";
    this.busy = false;
    this.level = 0;
    this.latencyMs = 0;
    this.continuing = false;
    this.segId = 0;
  }

  /**
   * Must be called synchronously from a user gesture (iOS keeps late AudioContexts suspended).
   * tab: listen to another browser tab instead of the microphone (Chrome and Edge on desktop: the share dialog
   * offers "Also share tab audio"); onEnded is called if the user stops sharing. deviceId: which microphone
   * (the default if absent or no longer there).
   */
  async start({ tab = false, onEnded, deviceId = null }: { tab?: boolean; onEnded?: () => void; deviceId?: string | null } = {}) {
    this.ctx = new AudioContext();
    this.ctx.resume();
    if (tab) {
      const opts: TabCaptureOptions = {
        video: true, // required by the API; dropped below
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        selfBrowserSurface: "exclude", systemAudio: "include", surfaceSwitching: "include",
      };
      this.stream = await navigator.mediaDevices.getDisplayMedia(opts);
      const track = this.stream.getAudioTracks()[0];
      if (!track) {
        this.stream.getTracks().forEach((t) => t.stop());
        throw new Error("no sound was shared. Pick a tab and turn on sharing its audio; a window's sound can't be shared");
      }
      this.stream.getVideoTracks().forEach((t) => t.stop());
      track.onended = () => onEnded?.();
    } else {
      const audio = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: deviceId ? { ...audio, deviceId: { exact: deviceId } } : audio });
      } catch (e) {
        const name = (e as { name?: string }).name; // a DOMException (or Safari's OverconstrainedError)
        if (!deviceId || (name !== "OverconstrainedError" && name !== "NotFoundError")) throw e;
        this.stream = await navigator.mediaDevices.getUserMedia({ audio }); // that microphone is gone: the default
      }
    }
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
    await this.ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "capture");
    const resample = makeResampler(this.ctx.sampleRate);
    this.node.port.onmessage = (e: MessageEvent<Float32Array>) => this.ingest(resample(e.data));
    src.connect(this.node);
    this.node.connect(this.ctx.destination); // outputs silence; keeps the graph running
    this.running = true;
    // iOS can suspend/interrupt the context when the mic session starts; keep nudging it back
    const nudge = () => this.running && this.ctx!.state !== "running" && this.ctx!.resume().catch(() => {}); // ctx: set above
    this.ctx.onstatechange = nudge;
    nudge();
  }

  /** Feed a 16 kHz clip instead of the microphone, playing it as it goes, at `rate` times real time. The audio
   * fed follows what is heard: the player's position while it plays, a clock if the browser blocks playback. */
  async startFromAudio(clip: Float32Array, { onEnded, rate = 1 }: { onEnded?: () => void; rate?: number } = {}) {
    this.running = true;
    this.rate = rate;
    const player = (this.player = new Audio(URL.createObjectURL(wavBlob(clip))));
    player.preservesPitch = true;
    player.playbackRate = rate;
    player.play().catch(() => {});
    let fed = 0, clock = 0, last = performance.now();
    this.feed = setInterval(() => {
      const now = performance.now();
      clock += ((now - last) / 1000) * this.rate!; last = now; // rate: set above
      const playing = !player.paused && player.currentTime > 0;
      if (playing) clock = player.currentTime;
      const due = Math.min(clip.length, Math.floor((player.ended ? Infinity : clock) * SAMPLE_RATE));
      if (due > fed) { this.ingest(clip.slice(fed, due)); fed = due; }
      if (fed >= clip.length) { clearInterval(this.feed); onEnded?.(); }
    }, 50);
  }
  /** Media only: play faster or slower from now on. */
  setRate(rate: number) {
    this.rate = rate;
    if (this.player) this.player.playbackRate = rate;
  }

  /** Snapshot for a status line: what the session has heard and done so far. */
  debug(): LiveDebug {
    return {
      heard: this.total / SAMPLE_RATE,
      ctx: this.ctx?.state,
      rate: this.ctx?.sampleRate,
      inSpeech: !!this.seg,
      segSeconds: this.seg ? this.segLength() / SAMPLE_RATE : 0,
      partials: this.partials || 0,
      partialGapS: this.partialGapS,
      queued: this.queue.length,
      finals: this.finals.length,
      busy: this.busy,
      level: this.level,
    };
  }

  ingest(pcm: Float32Array) {
    if (!this.running) return;
    this.recording.push(pcm);
    let peak = 0;
    for (const v of pcm) peak = Math.max(peak, Math.abs(v));
    this.level = 0.7 * this.level + 0.3 * peak;
    this.onLevel?.(this.level);

    const data = concat([this.carry, pcm]);
    let o = 0;
    for (; o + FRAME <= data.length; o += FRAME) this.frame(data.subarray(o, o + FRAME).slice());
    this.carry = data.slice(o);
    if (this.seg && this.segLength() >= MAX_SEGMENT) this.forceSplit();
    this.pump();
  }

  frame(f: Float32Array) {
    const e = rms(f);
    this.noise.push(e);
    if (this.noise.length > NOISE_HISTORY) this.noise.shift();
    const floor = [...this.noise].sort((a, b) => a - b)[Math.floor(this.noise.length * 0.1)];
    const speech = e > Math.max(MIN_SPEECH_RMS, 3 * floor);
    const pos = this.total;
    this.total += FRAME;
    this.onFrame?.(pos / SAMPLE_RATE, e, speech);

    if (!this.seg) {
      if (speech) {
        const frames = [...this.preroll, f];
        this.seg = { frames, start: pos + FRAME - frames.length * FRAME, speech: 1, silence: 0, lastPartialAt: 0, id: ++this.segId };
        this.preroll = [];
      } else {
        this.preroll.push(f);
        if (this.preroll.length > PREROLL_FRAMES) this.preroll.shift();
      }
      return;
    }
    this.seg.frames.push(f);
    if (speech) { this.seg.speech++; this.seg.silence = 0; }
    else if (++this.seg.silence >= END_SILENCE_FRAMES) this.endSegment();
  }

  segLength() { return this.seg!.frames.length * FRAME; } // only while an utterance is open

  endSegment() {
    const s = this.seg;
    if (!s) return;
    this.seg = null;
    if (s.speech >= MIN_SPEECH_FRAMES) {
      this.queue.push({ audio: concat(s.frames), start: s.start, partial: this.tentative, partialSeg: this.tentativeSeg, continuing: this.continuing });
    }
    this.tentative = ""; this.tentativeSeg = null;
  }

  /** Over-long utterance: commit up to the quietest 0.1 s in the 5 s..2 s before the end. */
  forceSplit() {
    const s = this.seg;
    if (!s) return;
    const audio = concat(s.frames);
    const win = 1600;
    let best = Infinity, split = audio.length - SPLIT_SEARCH[1];
    for (let i = audio.length - SPLIT_SEARCH[0]; i + win <= audio.length - SPLIT_SEARCH[1]; i += 160) {
      const e = rms(audio, i, i + win);
      if (e < best) { best = e; split = i + win / 2; }
    }
    split = Math.floor(split / FRAME) * FRAME;
    this.queue.push({ audio: audio.slice(0, split), start: s.start, partial: this.tentative, partialSeg: this.tentativeSeg, continuing: this.continuing, forced: true });
    const restFrames = s.frames.slice(split / FRAME);
    this.seg = { frames: restFrames, start: s.start + split, speech: restFrames.length, silence: 0, lastPartialAt: 0, id: ++this.segId };
    this.tentative = ""; this.tentativeSeg = null;
  }

  async pump() {
    if (this.busy) return;
    this.busy = true;
    try {
      for (;;) {
        if (this.queue.length) {
          await this.commit(this.queue.shift()!);
        } else if (this.seg && this.seg.speech >= MIN_SPEECH_FRAMES && this.segLength() - this.seg.lastPartialAt >= PARTIAL_EVERY &&
          performance.now() >= (this.nextPartialAt || 0)) {
          const s = this.seg;
          s.lastPartialAt = this.segLength();
          const t0 = performance.now();
          // with word timestamps, so tentative words can be drawn where they were heard (the alignment heads
          // reuse the encoder's output and cost a few ms on a short utterance)
          const audio = concat(s.frames);
          const r = await this.asr.transcribeChunk(audio, { language: this.language, mode: this.mode, timestamps: true });
          this.latencyMs = performance.now() - t0;
          this.partials = (this.partials || 0) + 1;
          // the model's own time (not the wait for it), and the pause that keeps re-reads within their share
          const busyMs = ["features", "encoder", "decoder", "align"].reduce((a, k) => a + (r.timing?.[k] || 0), 0) || this.latencyMs;
          this.nextPartialAt = performance.now() + (busyMs * (1 - PARTIAL_DUTY)) / PARTIAL_DUTY;
          this.partialGapS = this.lastPartialWall ? (performance.now() - this.lastPartialWall) / 1000 : null;
          this.lastPartialWall = performance.now();
          if (this.seg === s) {
            this.tentative = this.continuing ? decapitalize(r.text) : r.text;
            this.tentativeSeg = this.segment(r, s.start, audio.length, this.continuing);
          }
          this.emit();
        } else break;
      }
    } catch (e) {
      console.error(e);
      this.onUpdate({ finals: this.finals, tentative: "", error: e });
    } finally {
      this.busy = false;
    }
    if (this.stopping && !this.queue.length) this.finish();
  }

  async commit(u: QueuedUtterance) {
    const t0 = performance.now();
    const r = await this.asr.transcribeChunk(u.audio, { language: this.language, mode: this.mode, timestamps: true });
    this.latencyMs = performance.now() - t0;
    const seg = this.segment(r, u.start, u.audio.length, u.continuing);
    if (seg) {
      this.finals.push(seg);
      this.continuing = u.forced && !endsSentence(seg.text);
    }
    this.emit();
  }

  /** A transcribed utterance as {start, end, text, words} in session seconds (null if nothing was said). */
  segment(r: ChunkResult, startSample: number, samples: number, continuing: boolean | undefined): Segment | null {
    if (!r.text) return null;
    const start = startSample / SAMPLE_RATE;
    const words = (r.words || []).map((w) => ({ ...w, start: w.start + start, end: w.end + start }));
    let text = r.text;
    if (continuing) {
      text = decapitalize(text);
      if (words[0]) words[0].text = decapitalize(words[0].text);
    }
    return { start, end: start + samples / SAMPLE_RATE, text, words };
  }

  emit() {
    // queued utterances show their last partial until their final arrives
    const pending = this.queue.map((u) => u.partial).filter(Boolean);
    const pendingSegs = [...this.queue.map((u) => u.partialSeg), this.tentativeSeg].filter((s): s is Segment => Boolean(s));
    this.onUpdate({ finals: this.finals, tentative: [...pending, this.tentative].filter(Boolean).join(" "), pending: pendingSegs, latencyMs: this.latencyMs });
  }

  /** The recorded audio between two times (s), e.g. to take a voice print of a committed sentence. */
  audioRange(t0: number, t1: number) {
    const a = Math.max(0, Math.floor(t0 * SAMPLE_RATE)), b = Math.floor(t1 * SAMPLE_RATE), out = new Float32Array(Math.max(0, b - a));
    let pos = 0;
    for (const c of this.recording) {
      const lo = Math.max(a, pos), hi = Math.min(b, pos + c.length);
      if (hi > lo) out.set(c.subarray(lo - pos, hi - pos), lo - a);
      pos += c.length;
      if (pos >= b) break;
    }
    return out;
  }

  /** Stop capturing, flush the open utterance; resolves with { finals, audio } when done. */
  stop(): Promise<LiveResult> {
    this.running = false;
    clearInterval(this.feed);
    this.player?.pause();
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.ctx?.close();
    if (this.seg) this.endSegment();
    this.stopping = true;
    return new Promise((resolve) => {
      this.resolveStop = resolve;
      this.pump();
    });
  }

  finish() {
    if (!this.resolveStop) return;
    const r = this.resolveStop;
    this.resolveStop = null;
    this.onUpdate({ finals: this.finals, tentative: "", latencyMs: this.latencyMs });
    r({ finals: this.finals, audio: concat(this.recording) });
  }
}

/** 16-bit PCM WAV for playback/download of the live recording. */
export function wavBlob(audio: Float32Array) {
  const buf = new ArrayBuffer(44 + audio.length * 2);
  const v = new DataView(buf);
  const w = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + audio.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, SAMPLE_RATE, true); v.setUint32(28, SAMPLE_RATE * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, audio.length * 2, true);
  for (let i = 0; i < audio.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, audio[i])) * 0x7fff, true);
  return new Blob([buf], { type: "audio/wav" });
}
