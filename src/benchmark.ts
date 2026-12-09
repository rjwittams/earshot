// In-page benchmark: a bundled 25 s clip through the loaded model, optionally also with ONNX Runtime's decoder.
// Each configuration gets one warm-up run (shader compilation) and then the median of `runs` timed runs.

import type { ChunkTiming } from "./asr.ts";
import type { Speech } from "./engine.ts";

/** One configuration's median times (ms) over the timed runs. */
export interface BenchResult {
  name: string; features: number; encoder: number; decoder: number; tokens: number; msPerToken: number; align: number;
  total: number; realtime: number; text: string;
}

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];

export async function deviceInfo(asr: Speech): Promise<string> {
  const { info } = asr;
  const parts = [info.device === "webgpu" ? "WebGPU" : "WASM", info.encoderFile === "encoder-fp16.onnx" ? "fp16 encoder" : "fp32 encoder"];
  if (info.device === "webgpu") {
    const a = await navigator.gpu?.requestAdapter?.().catch(() => null);
    const i = a?.info;
    if (i) parts.push([i.vendor, i.architecture, i.description].filter(Boolean).join(" "));
  }
  parts.push(asr.where === "worker" ? "models in a worker" : "models on the page");
  parts.push(navigator.userAgent.replace(/^Mozilla\/5\.0 /, ""));
  return parts.join(" · ");
}

/** @param audio 16 kHz mono */
export async function runBenchmark(asr: Speech, audio: Float32Array,
  { compareOrt = false, runs = 3, onStatus }: { compareOrt?: boolean; runs?: number; onStatus?: (msg: string) => void } = {}): Promise<BenchResult[]> {
  const seconds = audio.length / 16000;
  const configs: { name: string; ort: boolean; load?: boolean }[] = [];
  if (asr.info.customDecoder) configs.push({ name: "hand-written WebGPU decoder", ort: false });
  else configs.push({ name: `ONNX Runtime decoder (${asr.info.decoderDevice})`, ort: true });
  if (compareOrt && asr.info.customDecoder) configs.push({ name: "ONNX Runtime decoder (WebGPU)", ort: true, load: true });

  const results: BenchResult[] = [];
  try {
    for (const c of configs) {
      if (c.load) {
        onStatus?.("Loading ONNX Runtime's decoder for comparison…");
        await asr.loadOrtDecoder((got, total) => total && onStatus?.(`Downloading ONNX Runtime's decoder… ${Math.round((100 * got) / total)}%`));
      }
      await asr.useOrtDecoder(c.ort);
      const times: ChunkTiming[] = [];
      let text = "";
      for (let i = 0; i <= runs; i++) {
        onStatus?.(`${c.name}: ${i === 0 ? "warm-up" : `run ${i} of ${runs}`}…`);
        const r = await asr.transcribeChunk(audio, { language: "en", mode: "verbatim", timestamps: true });
        if (i > 0) times.push(r.timing);
        text = r.text;
      }
      const m = (k: keyof ChunkTiming) => median(times.map((t) => t[k] || 0));
      const total = median(times.map((t) => t.features + t.encoder + t.decoder + (t.align || 0)));
      results.push({
        name: c.name, features: m("features"), encoder: m("encoder"), decoder: m("decoder"), tokens: m("tokens"),
        msPerToken: m("decoder") / Math.max(1, m("tokens")), align: m("align"), total, realtime: seconds / (total / 1000), text,
      });
    }
  } finally {
    await asr.useOrtDecoder(false);
  }
  return results;
}

export function formatResults(results: BenchResult[], info: string, seconds: number): string {
  const ms = (x: number) => `${Math.round(x)} ms`;
  const lines = [`${seconds.toFixed(1)} s clip · ${info}`];
  for (const r of results)
    lines.push(`${r.name}: total ${ms(r.total)} (${r.realtime.toFixed(1)}x real time) · features ${ms(r.features)} · ` +
      `encoder ${ms(r.encoder)} · decoder ${ms(r.decoder)} for ${r.tokens} tokens (${r.msPerToken.toFixed(1)} ms/token) · timestamps ${ms(r.align)}`);
  return lines.join("\n");
}
