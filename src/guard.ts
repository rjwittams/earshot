// Guarding a chunk's decode (used by asr.ts; apart from it so it loads without ONNX Runtime).
import { SAMPLE_RATE } from "./features.ts";
import type { ChunkOptions, ChunkTiming, TranscriberResult } from "./asr.ts";

const ENERGY_WIN = 1600;
// After cohere-metal (github.com/BradleyFarquharson/cohere-metal, MIT): silence isn't
// decoded at all, and a decode that loops ("thank you. thank you. thank you…") or runs to the length limit is done
// again as two halves, split at the quietest point near the middle (twice at most, halves of 4 s or more).
const SILENT_PEAK = 1e-3, MIN_HALF_S = 4, MAX_SPLITS = 2;

/** Whether text is stuck repeating itself: a 1-4 word phrase five times running, or a 2-8 word phrase that's at
 * least four times over and half of all the words. */
export function hasLoop(text: string): boolean {
  const w = text.toLowerCase().split(/[^\p{L}\p{N}']+/u).filter(Boolean);
  if (w.length < 10) return false;
  const same = (a: number, b: number, n: number) => { for (let k = 0; k < n; k++) if (w[a + k] !== w[b + k]) return false; return true; };
  for (let span = 1; span <= 4 && w.length >= span * 5; span++) {
    let run = 1;
    for (let i = span; i + span <= w.length;) {
      if (same(i, i - span, span)) { if (++run >= 5) return true; i += span; }
      else { run = 1; i++; }
    }
  }
  for (let span = 2; span <= Math.min(8, Math.floor(w.length / 3)); span++) {
    const counts = new Map<string, number>();
    let most = 0;
    for (let i = 0; i + span <= w.length; i++) {
      const k = w.slice(i, i + span).join(" "), c = (counts.get(k) || 0) + 1;
      counts.set(k, c);
      most = Math.max(most, c);
    }
    if (most >= 4 && most * span * 2 >= w.length) return true;
  }
  return false;
}

/** The quietest 0.1 s near the middle of audio (in its middle half, within 2 s of the centre): where to cut it. */
export function quietMiddle(audio: Float32Array): number {
  const n = audio.length, mid = n >> 1, reach = Math.min(n >> 2, 2 * SAMPLE_RATE);
  const s = Math.max(n >> 2, mid - reach), e = Math.min(n - (n >> 2), mid + reach);
  let best = Infinity, cut = mid;
  for (let i = s; i + ENERGY_WIN <= e; i += ENERGY_WIN) {
    let en = 0;
    for (let j = i; j < i + ENERGY_WIN; j++) en += audio[j] * audio[j];
    if (en < best) { best = en; cut = i + (ENERGY_WIN >> 1); }
  }
  return cut;
}

/** Transcribes a chunk with transcribe, skipping silence and redoing a looping or capped decode in halves. */
export async function guardedChunk(transcribe: (audio: Float32Array, o: ChunkOptions) => Promise<TranscriberResult>,
  audio: Float32Array, o: ChunkOptions = {}, depth = 0): Promise<TranscriberResult> {
  const timing: ChunkTiming = { features: 0, encoder: 0, decoder: 0, tokens: 0 };
  let peak = 0;
  for (let i = 0; i < audio.length; i++) { const v = Math.abs(audio[i]); if (v > peak) peak = v; }
  if (peak < SILENT_PEAK) return { text: "", tokens: [], timing, ...(o.timestamps ? { words: [] } : {}) };
  const r = await transcribe(audio, o);
  if (!(r.capped || hasLoop(r.text)) || depth >= MAX_SPLITS || audio.length < 2 * MIN_HALF_S * SAMPLE_RATE) return r;
  const cut = quietMiddle(audio), language = o.language ?? r.language ?? null;
  const a = await guardedChunk(transcribe, audio.subarray(0, cut), { ...o, language }, depth + 1);
  const b = await guardedChunk(transcribe, audio.subarray(cut), { ...o, language, onToken: o.onToken && ((t) => o.onToken!([a.text, t].filter(Boolean).join(" "))) }, depth + 1);
  const sum = (k: keyof ChunkTiming) => (r.timing[k] || 0) + (a.timing[k] || 0) + (b.timing[k] || 0);
  const sep = /^(zh|ja)/.test(language || "") ? "" : " ";
  return {
    text: [a.text, b.text].filter(Boolean).join(sep),
    tokens: [...a.tokens, ...b.tokens],
    timing: { features: sum("features"), encoder: sum("encoder"), decoder: sum("decoder"), tokens: a.timing.tokens + b.timing.tokens, ...(o.timestamps ? { align: sum("align") } : {}) },
    ...(r.language ? { language: r.language } : {}),
    ...(o.timestamps ? { words: [...(a.words || []), ...(b.words || []).map((w) => ({ ...w, start: w.start + cut / SAMPLE_RATE, end: w.end + cut / SAMPLE_RATE }))] } : {}),
    alignmentError: a.alignmentError || b.alignmentError || null,
  };
}

