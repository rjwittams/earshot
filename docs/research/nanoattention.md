# Is nanoattention relevant to Earshot?

Looked at [justrach/nanoattention](https://github.com/justrach/nanoattention) at commit
[`79ebf21`](https://github.com/justrach/nanoattention/tree/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e) (v0.3.84),
2026-12-11. Line numbers below refer to that commit.

## Verdict

**Worth one small change: rewrite how `ATTN` in `src/gpu_decoder.ts` reads memory. Nothing else is worth porting
for attention.**

A prototype on this M4 made cross-attention about 2x faster and the whole decoder step about 18% faster, with the
same output to within float rounding. On the 25 s benchmark clip that is about 20–25 ms off ~310 ms (6–9%). It
needs no new WebGPU features and no change to the model files.

Not worth it: the encoder's attention, f16 KV caches, online softmax, kernel fusion.

## What nanoattention is

A native Zig + Metal inference engine for Apple Silicon: several LLMs, Parakeet, and Cohere Transcribe 2 (Nano and
2B), the same models Earshot runs. It is not an attention library. Its repo description is "Native Zig and Metal
inference for Flint with checked execution contracts".

I found no "fastest attention" claim in the repo's Markdown files or in its
[speech benchmark page](https://standardharness.com/research/apple-silicon-speech). The name may be doing that work,
or the claim was made somewhere else.

## What it measures

| Benchmark | What is timed | Shapes and precision | Hardware | Compared against |
|---|---|---|---|---|
| [Cohere Transcribe](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/docs/COHERE_TRANSCRIBE.md) / [speech report](https://standardharness.com/research/apple-silicon-speech) | **Whole transcription** of 5–30 s clips | Nano: Q8 encoder weights, half (fp16) encoder attention, decoder repacked to 5-bit with Q8 qkv and output head; head dim 96 (encoder), 128 (decoder) | M3 Ultra, 60 GPU cores | Its own earlier version, [cohere-metal](https://github.com/BradleyFarquharson/cohere-metal), mlx-audio |
| [Flint decode](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/benchmarks/README.md) | Whole-model LLM decode, tokens/s | INT4 weights, FP32 activations and KV | M3 Ultra | Stock MLX (FP32, BF16); a cross-hardware note against `rec` |
| [Liquid LFM decode](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/benchmarks/liquid-attention.md) | Whole-model decode; attention kernels profiled | INT4 weights, FP32 KV, head dim 64 / 128 | M3 Ultra | Stock MLX (wins on one model, loses on the other; loses prefill on both) |
| [`attnbench`](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/src/mega/attnbench.zig) | **Attention alone**, GPU time | One Inkling layer: 24 query heads, 8 KV heads, head dim 128, 1K–32K keys, synthetic bf16 K/V | Whatever it is run on | Only its own reference kernel |

For Nano it reports 25.68 s of audio in 38.9 ms (encoder about 20 ms, decoder 18.4 ms for 65 tokens, about
0.28 ms/token), against 39.5 ms for cohere-metal's fastest INT4 mode. These are the author's own figures on one
machine; I did not run them. They can't be compared with Earshot's ~310 ms: an M3 Ultra has six times the GPU cores
of the M4 Earshot's numbers come from.

## Where Earshot's time goes

From the README, 25 s clip, M4, Chrome: encoder ~200 ms, decoder ~100 ms (~1.5 ms/token), features 18 ms,
timestamps 18 ms.

### Encoder (about two thirds): attention is a few percent

- ONNX Runtime runs it. Attention is not fused: `encoder-fp16.onnx` has 24 `MatMul → Mul → Softmax → … → MatMul`
  chains.
- The README's profile puts three quarters of encoder time in the 4-bit matmuls (`MatMulNBits`).
- By multiply-adds (my arithmetic from `models/nano/config.json`, 313 frames): attention is ~0.15 G per layer
  against ~4.6 G for the linear layers, about 3%.

So even free attention would save perhaps 10 ms. nanoattention's tiled encoder attention
([`co_flash_attn_half_8k`](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/src/cohere/kernels.metal#L3671))
depends on Metal's `simdgroup_matrix`, which standard WGSL lacks, and using it would mean a custom encoder in place
of ONNX Runtime.

### Decoder (about a third): cross-attention is a third of it

Measured here: `GpuDecoder` with the real `decoder.bin`, random encoder K/V of 313 frames, in the Claude desktop
app's browser (Chromium, WebGPU on Metal), M4. Each kind of dispatch was run on its own, 31 shuffled rounds of 72
tokens. Minimum ms per token, since the machine was not idle:

| Kernel | ms/token | Share |
|---|---:|---:|
| 4-bit GEMV | 1.16 | 56% |
| **Cross-attention** | **0.66** | **32%** |
| Self-attention | 0.09 | 4% |
| RMSNorm | 0.09 | 4% |
| Per-head norm + RoPE + cache write | 0.06 | 3% |
| SiLU | 0.03 | 2% |
| Whole step | 2.07 | |

The parts add up to the whole, so dispatch and barrier overhead is small.

Cross-attention is far more expensive than its arithmetic (about 4% of the decoder's multiply-adds). It reads about
10 MB of K/V per token, and `ATTN` reads it badly:

- the score loop builds each `vec4` from four separate scalar loads (`gpu_decoder.ts:181`);
- the value loop gives each of 128 threads one component, which it gathers by walking all the keys with a stride of
  128 floats (`gpu_decoder.ts:208-209`).

## The prototype

Two changes to the shader, both taken from how nanoattention's
[decoder attention](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/src/cohere/kernels.metal#L4649-L4808)
(`co_dec_attn`, `co_dec_attn_4sg`) lays out its work:

1. Bind K and V as `array<vec4<f32>>` and load four values at a time.
2. In the value pass, use 32 threads × `vec4` to cover the 128 dimensions, and spend the other factor of four on
   splitting the keys into four slices, merged at the end.

```wgsl
// bindings: q, K, V, o all array<vec4<f32>>
var<workgroup> acc: array<vec4<f32>, 128>;
// kb = (p.base + (h / p.rep) * p.headStride) / 4u

// scores
for (var j = d; j < T; j += 128u) {
  let kr = kb + j * 32u;
  var s = vec4<f32>(0.0);
  for (var i = 0u; i < 32u; i++) { s += qs[i] * K[kr + i]; }
  let x = (s.x + s.y + s.z + s.w) * p.scale;
  sc[j] = x; m = max(m, x);
}
// ... max, exp and sum exactly as now ...

// values: 4 slices of the keys x 32 lanes of 4 values
let lane = d & 31u;
var a = vec4<f32>(0.0);
for (var j = d >> 5u; j < T; j += 4u) { a += sc[j] * V[kb + j * 32u + lane]; }
acc[d] = a;
workgroupBarrier();
if (d < 32u) { o[h * 32u + d] = (acc[d] + acc[d + 32u] + acc[d + 64u] + acc[d + 96u]) / total; }
```

Workgroup memory comes to about 11 KB, under WebGPU's default 16 KB limit.

Results, 313 frames, 61 shuffled rounds, median ms per token (a separate run from the table above):

| Variant | Cross-attention alone | Whole decoder step |
|---|---:|---:|
| Current `ATTN` | 0.83 | 2.31 |
| **vec4 + split keys** | **0.39** | **1.90** (−18%) |
| Same, with cross K/V in f16 | 0.30 | 1.82 (−21%) |

One cross-attention dispatch on random input differed from the current shader by at most 4e-8 (f16: 1e-5), on
outputs up to 0.06.

Not yet checked: Safari, the large model, an iPad or iPhone, and token-for-token output on the 28 clips. The
prototype ran only in the browser page; nothing in the repo changed. Timings were noisy (single runs of the whole
step reached 4 ms) and the baseline here is slower than the README's 1.5 ms/token, so trust the ratio more than the
milliseconds.

## nanoattention's techniques, one by one

| Technique | Portable to WGSL? | Worth it for Earshot? |
|---|---|---|
| Vector loads; keys split across SIMD groups with a merge step | Yes, plain WGSL | **Yes**, the prototype above |
| Split-K across several threadgroups per head (FlashDecoding) | Yes | Not yet. Only 8 workgroups run per attention dispatch, so there may be more to get after the rewrite; it adds a reduce pass |
| Streaming online softmax with `exp2` | Needs `simd_sum` per key, so the optional `subgroups` feature | No. At a few hundred keys, Earshot's two passes over a score array are fine |
| fp16 KV cache and cross K/V | Yes with `shader-f16` | No for now: 4% on top of the rewrite, needs the encoder to emit f16 K/V, a fallback shader, and a new check of the outputs |
| Tiled FlashAttention with `simdgroup_matrix` | No in standard WGSL | No (encoder only, and ONNX Runtime owns the encoder) |
| Fusing norms, RoPE, cache writes and the split-K reduction into neighbouring kernels | Mostly | No. Everything besides GEMV and attention is ~0.2–0.3 ms/token in total |
| Several tokens per submission, two in flight, end-of-text handled on the GPU | Yes | Already done (`GpuDecoder.decode`) |
| Decoder weights repacked to 5-bit; Q8 elsewhere | Possible | Not an attention matter, and changes outputs and download size |

## Outside the question

GEMV is still the largest part of the decoder (over half), and the encoder's `MatMulNBits` is the largest part of
the whole run. nanoattention has many GEMV variants
([`kernels.metal`](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/src/cohere/kernels.metal)),
mostly relying on SIMD-group operations. I did not study or test whether they would help Earshot's.

## Sources

- nanoattention at `79ebf21`:
  [README](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/README.md),
  [docs/COHERE_TRANSCRIBE.md](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/docs/COHERE_TRANSCRIBE.md),
  [benchmarks/](https://github.com/justrach/nanoattention/tree/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/benchmarks),
  [src/cohere/kernels.metal](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/src/cohere/kernels.metal),
  [src/mega/attnbench.zig](https://github.com/justrach/nanoattention/blob/79ebf2132d0cd92d06111cc1ddbfc9fa863f831e/src/mega/attnbench.zig)
- [Standard Harness, Apple Silicon speech benchmarks](https://standardharness.com/research/apple-silicon-speech),
  dated 2026-12-09
- Earshot: `README.md`, `src/gpu_decoder.ts`, `src/asr.ts`, `src/benchmark.ts`, `models/nano/config.json`,
  `onnx/q4/encoder-fp16.onnx`
