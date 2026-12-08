// Kaldi-style log mel filterbanks, as WeSpeaker was trained on (torchaudio.compliance.kaldi.fbank with
// num_mel_bins=80, dither=0, hamming window): 25 ms frames every 10 ms, DC removal, 0.97 pre-emphasis, 512-point
// power spectrum, 80 mel bands from 20 Hz, on int16-scale samples; then the utterance's mean is subtracted.

const SR = 16000, WIN = 400, HOP = 160, NFFT = 512, LOW_HZ = 20;
export const NMEL = 80;
const FLT_EPS = 1.1920928955078125e-7;

const hamming = Float64Array.from({ length: WIN }, (_, i) => 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (WIN - 1)));
const mel = (f: number) => 1127 * Math.log(1 + f / 700);
// triangular filters over FFT bins 0..255, as torchaudio.compliance.kaldi.get_mel_banks
const banks = (() => {
  const lo = mel(LOW_HZ), hi = mel(SR / 2), d = (hi - lo) / (NMEL + 1), out: { w: Float64Array; first: number; last: number }[] = [];
  for (let m = 0; m < NMEL; m++) {
    const l = lo + m * d, c = l + d, r = c + d, w = new Float64Array(NFFT / 2);
    let first = -1, last = -1;
    for (let k = 0; k < NFFT / 2; k++) {
      const x = mel((k * SR) / NFFT);
      w[k] = Math.max(0, Math.min((x - l) / (c - l), (r - x) / (r - c)));
      if (w[k] > 0) { if (first < 0) first = k; last = k; }
    }
    out.push({ w, first, last });
  }
  return out;
})();

// in-place radix-2 complex FFT of size NFFT
const rev = Uint16Array.from({ length: NFFT }, (_, i) => { let r = 0; for (let b = 0; b < 9; b++) r |= ((i >> b) & 1) << (8 - b); return r; });
const cosT = Float64Array.from({ length: NFFT / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / NFFT));
const sinT = Float64Array.from({ length: NFFT / 2 }, (_, i) => -Math.sin((2 * Math.PI * i) / NFFT));
function fft(re: Float64Array, im: Float64Array) {
  for (let i = 0; i < NFFT; i++) { const j = rev[i]; if (j > i) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let size = 2; size <= NFFT; size *= 2) {
    const half = size / 2, step = NFFT / size;
    for (let s = 0; s < NFFT; s += size) for (let k = 0; k < half; k++) {
      const c = cosT[k * step], n = sinT[k * step], a = s + k, b = a + half;
      const tr = re[b] * c - im[b] * n, ti = re[b] * n + im[b] * c;
      re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
    }
  }
}

/** 16 kHz Float32Array (-1..1) → { data: Float32Array(frames * 80), frames }, mean-normalised. */
export function fbank(audio: Float32Array): { data: Float32Array; frames: number } {
  const frames = audio.length < WIN ? 0 : 1 + Math.floor((audio.length - WIN) / HOP);
  const data = new Float32Array(frames * NMEL), re = new Float64Array(NFFT), im = new Float64Array(NFFT), x = new Float64Array(WIN);
  for (let f = 0; f < frames; f++) {
    let mean = 0;
    for (let i = 0; i < WIN; i++) { x[i] = audio[f * HOP + i] * 32768; mean += x[i]; }
    mean /= WIN;
    for (let i = 0; i < WIN; i++) x[i] -= mean;
    for (let i = WIN - 1; i > 0; i--) x[i] -= 0.97 * x[i - 1];
    x[0] -= 0.97 * x[0];
    re.fill(0); im.fill(0);
    for (let i = 0; i < WIN; i++) re[i] = x[i] * hamming[i];
    fft(re, im);
    for (let m = 0; m < NMEL; m++) {
      const { w, first, last } = banks[m];
      let e = 0;
      for (let k = first; k <= last; k++) e += w[k] * (re[k] * re[k] + im[k] * im[k]);
      data[f * NMEL + m] = Math.log(Math.max(e, FLT_EPS));
    }
  }
  for (let m = 0; m < NMEL; m++) { // subtract the utterance mean of each band
    let s = 0;
    for (let f = 0; f < frames; f++) s += data[f * NMEL + m];
    s /= frames || 1;
    for (let f = 0; f < frames; f++) data[f * NMEL + m] -= s;
  }
  return { data, frames };
}

