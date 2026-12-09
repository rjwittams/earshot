// The models themselves: the speech model and the voice model, run wherever this module is loaded (the model worker,
// or the page when a worker can't use the GPU). engine.ts is the page's way in; every method here takes and returns
// plain data or callbacks, so it can be called across postMessage.
import { usage, resetGpuPeak, trackRuns } from "./usage.ts"; // first: it counts GPU buffers as they are made
import { Transcriber } from "./asr.ts";
import { VoiceModel } from "./speaker.ts";
import type { ChunkOptions, LoadOptions, TimedSegment, TranscriberResult } from "./asr.ts";
import type { Segment, TranscribeOptions } from "./types.ts";
import type { Usage } from "./usage.ts";
import type { DecoderDevice, Device, EncoderFile, Manifest } from "./modelstore.ts";

/** What loaded, and how. */
export interface SpeechInfo {
  device: Device;
  decoderDevice: DecoderDevice;
  encoderFile: EncoderFile;
  /** the hand-written WebGPU decoder is in use */
  customDecoder: boolean;
  manifest: Manifest;
  source: string;
  persisted: boolean | undefined;
  loadMs: number;
  initMs: number;
  encoderError?: string;
  decoderError?: string;
}

/** transcribe()'s options as they cross: segments come one at a time, and the first callback also brings all of
 * them so far (the ones carried over from an earlier run). */
export interface WireTranscribeOptions extends TranscribeOptions {
  have?: Segment[];
  priority?: () => number | Promise<number>;
  onSegment?: (seg: TimedSegment, at: number, all?: TimedSegment[]) => void | Promise<unknown>;
  onToken?: (partial: Segment, all?: TimedSegment[]) => void;
}

export class ModelHost {
  speech?: Transcriber;
  voice?: VoiceModel;

  /** Whether WebGPU works here (it may not in a worker). */
  async gpu(): Promise<boolean> {
    return !!(globalThis.navigator?.gpu && (await navigator.gpu.requestAdapter().catch(() => null)));
  }

  async loadSpeech(o: LoadOptions): Promise<SpeechInfo> {
    const t = await Transcriber.load(o);
    trackRuns(t, "transcribeChunkNow");
    this.speech = t;
    return {
      device: t.device, decoderDevice: t.decoderDevice, encoderFile: t.encoderFile, customDecoder: !!t.gpuDecoder,
      manifest: t.manifest, source: t.source, persisted: t.persisted, loadMs: t.loadMs, initMs: t.initMs, encoderError: t.encoderError, decoderError: t.decoderError,
    };
  }

  transcribe(audio: Float32Array, { onSegment, onToken, ...o }: WireTranscribeOptions): Promise<TimedSegment[]> {
    let sent = false;
    const all = (segs: TimedSegment[]) => (sent ? undefined : ((sent = true), segs.slice()));
    return this.speech!.transcribe(audio, {
      ...o,
      onSegment: onSegment && ((seg, segs) => onSegment(seg, segs.indexOf(seg), all(segs))),
      onToken: onToken && ((segs, partial) => onToken(partial, all(segs))),
    });
  }

  transcribeChunk(audio: Float32Array, o?: ChunkOptions): Promise<TranscriberResult> { return this.speech!.transcribeChunk(audio, o); }

  /** For the benchmark: decode with ONNX Runtime's decoder (loaded with loadOrtDecoder) instead of the hand-written one. */
  useOrtDecoder(on: boolean): void { this.speech!.useOrtDecoder = on; }
  async loadOrtDecoder(onProgress?: (got: number, total: number) => void): Promise<void> { await this.speech!.loadOrtDecoder(onProgress); }

  async loadVoice(url: string, o: { device?: "webgpu" | "wasm" }): Promise<void> {
    if (this.voice) return;
    const v = await VoiceModel.load(url, o);
    trackRuns(v.session as unknown as Record<"run", (...a: never[]) => Promise<unknown>>, "run");
    this.voice = v;
  }

  /** A voice print, and the model's own time for it. */
  async embed(audio: Float32Array): Promise<{ print: Float32Array; ms: number }> {
    const print = await this.voice!.embed(audio);
    return { print, ms: this.voice!.lastRunMs || 0 };
  }

  usage(): Usage { return usage(); }
  resetGpuPeak(): void { resetGpuPeak(); }
}
