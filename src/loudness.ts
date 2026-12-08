// How loud the audio is over time, shared by the transcript views that draw waveforms. A clip is measured in
// 10 ms frames; live audio arrives as LiveSession's 30 ms frames. Levels are scaled to the recording's own loud
// speech, so quiet and loud recordings both fill the strip.

export class Loudness {
  /** RMS per frame: a clip's 10 ms frames, or live audio's 30 ms frames as they arrive */
  env!: Float32Array | number[];
  /** seconds per frame */
  step!: number;
  /** the level of loud speech */
  ref!: number;
  constructor() { this.startLive(); }
  fromAudio(audio: Float32Array, rate: number) {
    const n = Math.round(rate * 0.01), env = new Float32Array(Math.ceil(audio.length / n));
    for (let i = 0; i < env.length; i++) {
      let s = 0;
      const a = i * n, b = Math.min(audio.length, a + n);
      for (let j = a; j < b; j++) s += audio[j] * audio[j];
      env[i] = Math.sqrt(s / Math.max(1, b - a));
    }
    Object.assign(this, { env, step: 0.01, ref: loudRef(env) });
  }
  startLive() { Object.assign(this, { env: [], step: 0.03, ref: 0 }); }
  frame(t: number, rms: number) {
    const i = Math.round(t / this.step);
    this.env[i] = rms;
    if (i % 100 === 0) this.ref = loudRef(this.env); // follow the speaker's level as it settles
  }
  get duration() { return this.env.length * this.step; }
  /** 0..1 at time t (s). */
  amp(t: number) {
    const f = t / this.step, i = Math.floor(f), a = this.env[i] || 0, b = this.env[i + 1] || 0;
    return Math.min(1, Math.sqrt((a + (b - a) * (f - i)) / (this.ref || 0.05)) * 0.7);
  }
}

/** The level of loud speech: the 95th percentile of the non-silent frames. */
function loudRef(env: ArrayLike<number>) {
  const v = Array.from(env).filter((x) => x > 1e-4).sort((a, b) => a - b);
  return v.length ? Math.max(1e-3, v[Math.floor(v.length * 0.95)]) : 0.05;
}

