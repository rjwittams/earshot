// The page's way to the models. They run in a worker when it can use the GPU (so transcribing never holds up the
// page: drawing, playback, scrolling), else on the page itself. ?models-in=page or ?models-in=worker picks one.
// Either way the page sees the same Speech and Voice objects; host.ts has the models.
import { connect, own } from "./rpc.ts";
import type { Remote } from "./rpc.ts";
import type { ModelHost, SpeechInfo } from "./host.ts";
import type { ChunkOptions, LoadOptions, TimedSegment, TranscribeAllOptions, TranscriberResult } from "./asr.ts";
import type { ChunkTranscriber, VoiceEmbedder } from "./types.ts";

export type { SpeechInfo } from "./host.ts";
/** Where the models run. */
export type Where = "worker" | "page";

/** Where the models are, once chosen. */
export interface Models { host: Remote<ModelHost>; where: Where }

const abs = (url: string) => new URL(url, location.href).href; // the worker resolves URLs against its own script

async function pageHost(): Promise<Models> {
  const { ModelHost } = await import("./host.ts"); // loads ONNX Runtime on the page
  return { host: new ModelHost() as unknown as Remote<ModelHost>, where: "page" };
}

/** Start the models' host: a worker if it can use the GPU as well as the page can (or `want` says so). */
export async function openModels(want: Where | null = null): Promise<Models> {
  if (want === "page" || !globalThis.Worker) return pageHost();
  let worker: Worker | null = null;
  try {
    worker = new Worker(new URL("./engine_worker.js", import.meta.url), { type: "module" });
    const failed = new Promise<never>((_, rej) => worker!.addEventListener("error", (e) => rej(new Error(e.message || "the model worker didn't start")), { once: true }));
    const host = connect<ModelHost>(worker);
    const [here, there] = await Promise.all([
      navigator.gpu ? navigator.gpu.requestAdapter().then((a) => !!a, () => false) : false,
      Promise.race([host.gpu(), failed]),
    ]);
    if (here && !there && want !== "worker") throw new Error("no WebGPU in workers here");
    return { host, where: "worker" };
  } catch (e) {
    console.info("models run on the page:", (e as Error).message);
    worker?.terminate();
    return pageHost();
  }
}

/** The speech model. */
export class Speech implements ChunkTranscriber {
  host: Remote<ModelHost>;
  info: SpeechInfo;
  where: Where;
  constructor(m: Models, info: SpeechInfo) { this.host = m.host; this.where = m.where; this.info = info; }

  static async load(m: Models, o: LoadOptions): Promise<Speech> {
    const base = abs(o.base ?? "./");
    return new Speech(m, await m.host.loadSpeech({ ...o, base, dir: o.dir ? abs(o.dir) : undefined }));
  }

  /** Transcribe audio of any length (see Transcriber.transcribe). */
  async transcribe(audio: Float32Array, { onSegment, onToken, ...o }: TranscribeAllOptions = {}): Promise<TimedSegment[]> {
    let segs: TimedSegment[] = []; // the segments so far, kept here from what comes across
    const sync = (all?: TimedSegment[]) => { if (all) segs = all; };
    const result = await this.host.transcribe(own(audio), {
      ...o,
      onSegment: onSegment && ((seg, at, all) => {
        if (all) sync(all);
        else segs.splice(at, 0, seg);
        return onSegment(segs[at], segs);
      }),
      onToken: onToken && ((partial, all) => { sync(all); onToken(segs, partial); }),
    });
    // the page's own copies, which it may have added to (speakers) as they came
    return segs.length === result.length ? segs : result;
  }

  transcribeChunk(audio: Float32Array, o?: ChunkOptions): Promise<TranscriberResult> { return this.host.transcribeChunk(own(audio), o); }
  useOrtDecoder(on: boolean): Promise<void> { return this.host.useOrtDecoder(on); }
  loadOrtDecoder(onProgress?: (got: number, total: number) => void): Promise<void> { return this.host.loadOrtDecoder(onProgress); }
}

/** The voice model: voice prints for telling speakers apart. */
export class Voice implements VoiceEmbedder {
  host: Remote<ModelHost>;
  lastRunMs?: number;
  constructor(m: Models) { this.host = m.host; }

  static async load(m: Models, url = "models/wespeaker/voxceleb_resnet34_LM.onnx", o: { device?: "webgpu" | "wasm" } = {}): Promise<Voice> {
    await m.host.loadVoice(abs(url), o);
    return new Voice(m);
  }

  async embed(audio: Float32Array): Promise<Float32Array> {
    const { print, ms } = await this.host.embed(own(audio));
    this.lastRunMs = ms;
    return print;
  }
}
