// Decoding audio files to 16 kHz mono without holding the whole decoded file.
//
// decodeAudioData decodes a whole file at its own rate, in every channel, before resampling: a one-hour stereo
// MP3 at 44.1 kHz peaked at 2.7 GB in Chrome and a 2.7-hour one at 7.3 GB, enough to lose the tab on a phone or
// tablet. MP3 (what podcasts nearly always are) is a run of self-delimiting frames, so it can be decoded in pieces of
// about a minute. Each piece starts a little early, because a frame's first output depends on the frame before;
// the overlap is matched against what's already decoded and dropped. Other formats are decoded whole.

export const RATE = 16000;

export interface Mp3Frames {
  /** byte offset of each frame */ offsets: Float64Array;
  /** byte length of each frame */ sizes: Int32Array;
  sampleRate: number;
  /** samples per frame: 1152 (MPEG-1) or 576 (MPEG-2 and 2.5) */ perFrame: number;
}

const BITRATES = [ // kbit/s by bitrate index, for layer III: MPEG-1, then MPEG-2 and 2.5
  [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
  [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
];
const RATES = [44100, 48000, 32000]; // MPEG-1; halved for MPEG-2, quartered for 2.5

/** The layer III frame header at b[i], or null. */
export function frameHeader(b: Uint8Array, i: number) {
  if (i + 4 > b.length || b[i] !== 0xff || (b[i + 1] & 0xe0) !== 0xe0) return null;
  const ver = (b[i + 1] >> 3) & 3, layer = (b[i + 1] >> 1) & 3; // ver: 3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5
  const br = b[i + 2] >> 4, sr = (b[i + 2] >> 2) & 3, pad = (b[i + 2] >> 1) & 1;
  if (ver === 1 || layer !== 1 || br === 0 || br === 15 || sr === 3) return null;
  const v1 = ver === 3, sampleRate = RATES[sr] / (v1 ? 1 : ver === 2 ? 2 : 4);
  const size = Math.floor(((v1 ? 144 : 72) * BITRATES[v1 ? 0 : 1][br] * 1000) / sampleRate) + pad;
  return { sampleRate, perFrame: v1 ? 1152 : 576, size };
}

/** Finds the frames of an MP3 file, or returns null if it isn't one. Reads it a few MB at a time. */
export async function mp3Frames(blob: Blob): Promise<Mp3Frames | null> {
  const STEP = 4 << 20;
  let at = 0, buf = new Uint8Array(await blob.slice(0, STEP).arrayBuffer());
  // an ID3v2 tag first: its size is in 7-bit bytes, and doesn't include the 10-byte header (or the footer)
  if (buf[0] === 0x49 && buf[1] === 0x44 && buf[2] === 0x33) {
    at = 10 + ((buf[6] << 21) | (buf[7] << 14) | (buf[8] << 7) | buf[9]) + (buf[5] & 0x10 ? 10 : 0);
  }
  let offsets = new Float64Array(1 << 16), sizes = new Int32Array(1 << 16), n = 0;
  let rate = 0, perFrame = 0, base = 0; // base: the file offset of buf[0]
  const load = async (from: number) => { base = from; buf = new Uint8Array(await blob.slice(from, from + STEP).arrayBuffer()); };
  if (at >= buf.length) await load(at);
  let misses = 0;
  while (at < blob.size) {
    if (at + 4 > base + buf.length) { if (base + buf.length >= blob.size) break; await load(at); }
    const h = frameHeader(buf, at - base);
    // the first frame must be followed by another like it, so a stray 0xFFE in a tag or image isn't taken for one
    let ok = !!h && (!rate ? await nextAgrees(blob, at + h.size, h.sampleRate) : h.sampleRate === rate);
    if (!ok) {
      if (n && ++misses > 64 << 10) break; // well past the audio: trailing tags or junk
      at++;
      continue;
    }
    misses = 0;
    if (!rate) { rate = h!.sampleRate; perFrame = h!.perFrame; }
    if (n === offsets.length) {
      const o = new Float64Array(n * 2), s = new Int32Array(n * 2);
      o.set(offsets); s.set(sizes); offsets = o; sizes = s;
    }
    offsets[n] = at; sizes[n++] = Math.min(h!.size, blob.size - at);
    at += h!.size;
  }
  if (n < 2) return null;
  return { offsets: offsets.subarray(0, n), sizes: sizes.subarray(0, n), sampleRate: rate, perFrame };
}
async function nextAgrees(blob: Blob, at: number, rate: number) {
  if (at >= blob.size) return true; // a one-frame file
  const h = frameHeader(new Uint8Array(await blob.slice(at, at + 4).arrayBuffer()), 0);
  return !!h && h.sampleRate === rate;
}

/** Mixes a decoded buffer to mono. */
export function mono(buf: AudioBuffer) {
  const out = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const ch = buf.getChannelData(c);
    for (let i = 0; i < out.length; i++) out[i] += ch[i] / buf.numberOfChannels;
  }
  return out;
}

/**
 * The shift of b against a (b[i] ≈ a[i + lag]) within ±range of guess that best matches them over a window,
 * with the correlation it reached (near 1 where they agree, low in silence).
 */
export function bestLag(a: Float32Array, b: Float32Array, guess: number, range: number, from: number, len: number) {
  let best = guess, top = -Infinity, energy = 0;
  for (let i = from; i < from + len; i++) energy += b[i] * b[i];
  for (let lag = guess - range; lag <= guess + range; lag++) {
    let dot = 0, ea = 0;
    for (let i = from; i < from + len; i++) {
      const x = a[i + lag] ?? 0;
      dot += x * b[i]; ea += x * x;
    }
    const c = dot / Math.sqrt(ea * energy + 1e-20);
    if (c > top) { top = c; best = lag; }
  }
  return { lag: best, corr: top };
}

const PIECE = 60, OVERLAP = 0.5; // seconds

/**
 * Decodes MP3 in pieces into 16 kHz mono. The overlap is aligned on the first seam by matching it against the
 * audio already decoded (decoders differ in what they trim at the start); later seams expect the same shift and
 * only search a few samples either side of it.
 */
export async function decodeMp3(blob: Blob, f: Mp3Frames, onProgress?: (done: number) => void) {
  const ctx = new AudioContext({ sampleRate: RATE });
  try {
    // pieces start on frames where the input and 16 kHz sample grids meet (every 49 frames at 44.1 kHz), so every
    // piece is resampled in the same phase and the seams don't drift
    const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
    const unit = f.sampleRate / gcd(f.sampleRate, RATE), q = unit / gcd(unit, f.perFrame);
    const frames = (secs: number) => Math.max(1, Math.round((secs * f.sampleRate) / f.perFrame / q)) * q;
    const n = f.offsets.length, step = frames(PIECE), back = frames(OVERLAP);
    const outRate = RATE / f.sampleRate;
    let out = new Float32Array(Math.ceil(n * f.perFrame * outRate) + RATE), w = 0;
    let shift: number | null = null; // out index of a piece's first sample, minus where its first frame starts
    for (let k = 0; k < n; k += step) {
      const k0 = Math.max(0, k - back), k1 = Math.min(n, k + step);
      const a = f.offsets[k0], b = f.offsets[k1 - 1] + f.sizes[k1 - 1];
      const piece = mono(await ctx.decodeAudioData(await blob.slice(a, b).arrayBuffer()));
      if (k === 0) {
        out.set(piece.subarray(0, Math.min(piece.length, out.length)));
        w = piece.length;
      } else {
        const nominal = Math.round(k0 * f.perFrame * outRate); // where the piece would start with no trimming
        if (shift === null) { // measure it on the loudest part of the overlap, after the decoder has settled
          const range = 3000, len = Math.round(0.25 * RATE), hop = Math.round(0.05 * RATE);
          let from = -1, top = 0;
          for (let i = Math.round(0.1 * RATE); i + len + range < Math.min(w - nominal, piece.length); i += hop) {
            let e = 0;
            for (let j = i; j < i + len; j += 4) e += piece[j] * piece[j];
            if (e > top) { top = e; from = i; }
          }
          if (from >= 0) {
            const m = bestLag(out, piece, nominal, range, from, len);
            if (m.corr > 0.9) shift = m.lag - nominal;
          }
        }
        // until it's known (the overlaps so far were silent), assume no trimming: a few ms at most
        const skip = Math.max(0, w - (nominal + (shift ?? 0))); // what's already written
        const add = piece.subarray(skip);
        if (w + add.length > out.length) { const o = new Float32Array(Math.ceil((w + add.length) * 1.1)); o.set(out.subarray(0, w)); out = o; }
        out.set(add, w);
        w += add.length;
      }
      onProgress?.(k1 / n);
    }
    return out.subarray(0, w);
  } finally {
    ctx.close();
  }
}

/** Any audio file to 16 kHz mono: MP3 in pieces, anything else in one go. */
export async function decodeAudio(blob: Blob, onProgress?: (done: number) => void) {
  const frames = await mp3Frames(blob).catch(() => null);
  if (frames) {
    try { return await decodeMp3(blob, frames, onProgress); }
    catch (e) { console.warn("decoding MP3 in pieces failed; decoding it whole", e); }
  }
  const ctx = new AudioContext({ sampleRate: RATE });
  try {
    return mono(await ctx.decodeAudioData(await blob.arrayBuffer()));
  } finally {
    ctx.close();
  }
}
