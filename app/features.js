// Log-mel features matching transformers' CohereAsrFeatureExtractor (without dither).
// Input: 16 kHz mono Float32Array. Output: { data: Float32Array(frames * 128), frames }.

export const SAMPLE_RATE = 16000;
const N_FFT = 512;
const WIN = 400;
const HOP = 160;
const N_MELS = 128;
const N_BINS = N_FFT / 2 + 1;
const PREEMPH = 0.97;
const LOG_GUARD = 2 ** -24;
const EPS = 1e-5;

// Symmetric Hann window (torch periodic=False), centred inside the n_fft frame.
const window = new Float32Array(N_FFT);
{
  const off = (N_FFT - WIN) / 2;
  for (let i = 0; i < WIN; i++) window[off + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1));
}

// Radix-2 FFT tables.
const LOG2N = Math.log2(N_FFT);
const rev = new Uint16Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  let r = 0;
  for (let b = 0; b < LOG2N; b++) r |= ((i >> b) & 1) << (LOG2N - 1 - b);
  rev[i] = r;
}
const cosT = new Float64Array(N_FFT / 2);
const sinT = new Float64Array(N_FFT / 2);
for (let i = 0; i < N_FFT / 2; i++) {
  cosT[i] = Math.cos((2 * Math.PI * i) / N_FFT);
  sinT[i] = -Math.sin((2 * Math.PI * i) / N_FFT);
}

function fft(re, im) {
  for (let i = 0; i < N_FFT; i++) {
    const j = rev[i];
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = N_FFT / size;
    for (let start = 0; start < N_FFT; start += size) {
      for (let k = 0; k < half; k++) {
        const c = cosT[k * step], s = sinT[k * step];
        const a = start + k, b = a + half;
        const tr = re[b] * c - im[b] * s;
        const ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
}

/** @param {Float32Array} audio @param {Float32Array} melFilters [128 * 257] row-major */
export function logMel(audio, melFilters) {
  const T = audio.length;
  const frames = Math.floor(T / HOP); // valid frames (the last STFT frame is masked out upstream)
  if (frames < 2) throw new Error("audio too short");

  // pre-emphasis
  const x = new Float32Array(T);
  x[0] = audio[0];
  for (let i = 1; i < T; i++) x[i] = audio[i] - PREEMPH * audio[i - 1];

  const out = new Float32Array(frames * N_MELS);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float64Array(N_BINS);
  for (let f = 0; f < frames; f++) {
    const start = f * HOP - N_FFT / 2; // centre=True with zero padding
    for (let k = 0; k < N_FFT; k++) {
      const idx = start + k;
      re[k] = idx >= 0 && idx < T ? x[idx] * window[k] : 0;
      im[k] = 0;
    }
    fft(re, im);
    for (let k = 0; k < N_BINS; k++) power[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < N_MELS; m++) {
      let s = 0;
      const row = m * N_BINS;
      for (let k = 0; k < N_BINS; k++) s += melFilters[row + k] * power[k];
      out[f * N_MELS + m] = Math.log(s + LOG_GUARD);
    }
  }

  // per-mel-bin normalisation over time (unbiased std)
  for (let m = 0; m < N_MELS; m++) {
    let mean = 0;
    for (let f = 0; f < frames; f++) mean += out[f * N_MELS + m];
    mean /= frames;
    let v = 0;
    for (let f = 0; f < frames; f++) {
      const d = out[f * N_MELS + m] - mean;
      v += d * d;
    }
    const std = Math.sqrt(v / (frames - 1)) + EPS;
    for (let f = 0; f < frames; f++) out[f * N_MELS + m] = (out[f * N_MELS + m] - mean) / std;
  }
  return { data: out, frames };
}
