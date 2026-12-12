# Earshot

Speech to text that stays on your device: [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(450M, Apache 2.0) running entirely in the browser with ONNX Runtime Web (WebGPU, falling back to WASM), with word
timestamps, speaker labels from WeSpeaker voice prints, and live transcription of the microphone, another tab or a file.

The model files are on Hugging Face: [cohere-transcribe-2-nano-onnx-q4](https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4)
and, for the larger model, [cohere-transcribe-2-onnx-q4](https://huggingface.co/rjwittams/cohere-transcribe-2-onnx-q4).
The page loads them from there, except on localhost and LAN addresses, where it uses the local build in `app/models`
(`?models=hub` or `?models=local` overrides).

## Run

The page is TypeScript in `src/`, compiled file for file into `app/js/` (no bundler); ONNX Runtime Web comes from a
CDN through the page's import map.

```bash
npm install
npm run dev                          # tsc --watch: src/*.ts -> app/js/*.js
python3 scripts/serve.py 8790 app    # in another terminal
```

`npm run check` type-checks the sources and tests, `npm test` runs the tests (Node runs the `.ts` files directly),
and `npm run build && npm run site` assembles the static site in `site/`. Pushing to `main` does all of that in
GitHub Actions and publishes `site/` to the [Hugging Face Space](https://huggingface.co/spaces/rjwittams/earshot)
(it needs an `HF_TOKEN` repository secret with write access to the Space).

Open http://127.0.0.1:8790/. The engine button at the top right picks the model (Nano, or Transcribe 2.0
if its files are built), the device (WebGPU or WebAssembly), the decoder (custom WebGPU or ONNX
Runtime's) and the encoder precision. It shows which models are stored on the device and can remove them.
The choice lives in the URL, so it can be linked: `?model=q4-b64` (smallest, slower encoder), `?model=q4-b32`,
`?model=q4-traced` (the original traced decoder; these three only from a local build), `?model=large-q4`, `?decoder=webgpu` (ONNX Runtime's decoder
instead of the custom one), `?decoder=wasm`, `?device=wasm` (CPU only), `?encoder=fp32`.

The models run in a worker, so transcribing never holds up the page's drawing, playback or scrolling. Where a
worker can't use WebGPU but the page can, they run on the page instead (the model status says so);
`?models-in=page` or `?models-in=worker` forces one. `src/engine.ts` is the page's side (`Speech`, `Voice`),
`src/host.ts` the models' side, `src/rpc.ts` the calls between them (callbacks included), and `src/engine_worker.ts`
the worker. Anything that can pass messages can host the models the same way.

The page is split into `app/index.html` (layout and styles), `src/main.ts` (UI), `src/overview.ts` (the strip above the transcript:
the whole recording coloured by speaker, the part of the transcript in view boxed; click or drag to jump there),
`src/transcript.ts` (the transcript view, below) with `src/words.ts`, `src/loudness.ts` (the level data it draws),
`src/speaker.ts` + `src/fbank.ts` + `src/speakers.ts` (the Speakers option; see below) and `src/meters.ts` with `src/usage.ts` (the readout's measurements: GPU buffers
allocated through WebGPU, counted where the models run, JS + WebAssembly memory via `measureUserAgentSpecificMemory` where the page is
cross-origin isolated, main-thread busy time, model busy time, CPU pressure where `PressureObserver` exists,
and storage use). GPU memory is what the page allocated, not what the driver reports; no browser exposes GPU
or CPU utilisation directly.

## Model files

`app/models` links to `onnx/`. Rebuild from scratch:

```bash
uv sync
uv run hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir models/nano
PYTHONPATH=scripts uv run python scripts/export_onnx.py          # onnx/fp32 (~1.75 GB)
PYTHONPATH=scripts uv run python scripts/build_decoder.py onnx/fp32/decoder_fused.onnx  # fused-op decoder
uv run python scripts/quantize.py onnx/q4 4 4 32/64 asym         # 4-bit asym: encoder block 32, rest block 64
uv run python scripts/fix_gather.py onnx/q4/decoder.onnx         # portable embedding lookup
uv run python scripts/fuse_rmsnorm.py onnx/q4/encoder.onnx onnx/q4/encoder-fp16.onnx fp16  # fp16 encoder
uv run python scripts/export_webgpu.py onnx/q4                   # decoder.bin for the custom decoder
uv run python scripts/externalize.py onnx/q4                     # weights into <name>.onnx.data (browser memory)
uv run python scripts/manifest.py onnx/q4                        # sizes + sha256; browser re-downloads on change
PYTHONPATH=scripts uv run python scripts/export_assets.py        # mel filters, vocab, test fixtures
PYTHONPATH=scripts uv run python scripts/export_align_assets.py  # CTC tokenizer, alignment fixtures
uv run python scripts/check_onnx.py onnx/q4                      # accuracy on the 28 bundled clips
uv run python scripts/check_fused.py onnx/q4-traced onnx/q4/decoder.onnx 28  # fused == traced decoder
uv run python scripts/ref_decoder.py onnx/q4                     # numpy twin of the WebGPU decoder == ORT
npm test                                                         # log-mel, word timestamps vs transformers; live mode; speakers
```

### The larger model

[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B) has the same architecture
with a bigger encoder (1280 wide, 48 layers vs 768 and 24) and an 8-layer decoder; tokenizer and features are the
same. The scripts take `ASR_MODEL=large` (`scripts/paths.py`); the fp32 export is ~8 GB with external weight files
and needs ~11 GB of RAM. Open it with `?model=large-q4`.

```bash
uv run hf download CohereLabs/cohere-transcribe-2.0 --local-dir models/large
export ASR_MODEL=large PYTHONPATH=scripts
uv run python scripts/export_onnx.py                             # onnx/fp32-large
uv run python scripts/build_decoder.py onnx/fp32-large/decoder_fused.onnx
uv run python scripts/quantize.py onnx/large-q4 4 4 32/64 asym
uv run python scripts/fix_gather.py onnx/large-q4/decoder.onnx
uv run python scripts/fix_gather.py onnx/large-q4/align.onnx
uv run python scripts/fuse_rmsnorm.py onnx/large-q4/encoder.onnx onnx/large-q4/encoder-fp16.onnx fp16
uv run python scripts/export_webgpu.py onnx/large-q4
uv run python scripts/externalize.py onnx/large-q4
uv run python scripts/manifest.py onnx/large-q4
```

For LAN testing (iPad etc.) `python3 scripts/serve.py 8443 app --lan` serves HTTPS with a self-signed
certificate; WebGPU, the microphone and storage need a secure context.

Models are stored in OPFS (Cache API fallback) keyed by the manifest hash, so a page reload does not
download them again.

## How it is split

- `encoder.onnx`: log-mel features `[1, T, 128]` → FastConformer → cross-attention K/V for all 4 decoder layers.
  Pointwise convs are exported as MatMuls so they quantize to 4-bit too.
- `encoder.onnx` also returns the outputs of encoder blocks 8 and 18 for the alignment heads.
- `encoder-fp16.onnx`: the same 4-bit weights with fp16 activations, used where WebGPU has `shader-f16`
  (fp32 otherwise, and on WASM). Profiling showed the encoder is GPU-bound, three quarters in the 4-bit matmuls,
  so fp16 was the cheap lever: ~1.7x faster, identical accuracy on the 28 clips, 24 MB smaller.
  `scripts/fuse_rmsnorm.py` first swaps the 149 traced RMSNorms for SimplifiedLayerNormalization (which
  accumulates in fp32, so x^2 can't overflow and the 2.4e-10 epsilon survives), then converts, keeping the
  RoPE angle computation in fp32 (angles reach ~450 rad, where fp16 resolution is ~0.25 rad).
- `align.onnx` (14 MB): the CTC word-timestamp head and the word-boundary head. It gathers the CTC weight
  rows of the transcript's labels plus blank (a 4-bit table) and returns only those logits, unnormalized:
  Viterbi is unaffected by a per-frame constant, so the 15k-wide projection and its log-softmax never run
  (align 73 -> 17 ms). Forced alignment
  (Viterbi) and the boundary-placement DP are in TypeScript (`src/align.ts`), matching transformers exactly on the
  fixtures. Words are clickable, highlighted during playback, and used for SRT cues.
- `decoder.onnx`: one greedy step; returns last-position logits and the per-layer KV caches, which stay on the
  GPU between steps. It is not traced from PyTorch but built op by op (`scripts/build_decoder.py`) from ONNX
  Runtime's fused ops: SkipSimplifiedLayerNormalization (residual + RMSNorm), GroupQueryAttention (RoPE,
  causal mask and KV cache in one kernel), MultiHeadAttention over the encoder's K/V, MatMulNBits. That is 118
  nodes instead of 1042, with token-for-token identical output on the 28 clips. Used for the WASM fallback and
  `?decoder=webgpu`.
- `src/gpu_decoder.ts`: on WebGPU the decoder doesn't use ONNX Runtime at all. Profiling the ORT step showed the
  GPU busy for ~3 ms of each ~6-17 ms token; the rest was per-node CPU work. The custom decoder is seven
  WGSL kernels (4-bit GEMV, RMSNorm, per-head norm + RoPE + KV-cache write, attention, SiLU, embedding,
  argmax) recorded as one compute pass of 60 dispatches per token, reading the encoder's cross K/V straight
  from ORT's GPU buffers. Argmax runs on the GPU and the next token is queued before the previous one is read
  back. Weights are ORT's own 4-bit tensors (`decoder.bin`), and greedy output is token-identical to ORT.
  `scripts/ref_decoder.py` is its numpy twin.
- Feature extraction (pre-emphasis, STFT, slaney mel, per-bin normalisation), the tokenizer decode, prompt
  construction and >35 s chunking at quiet points are in plain TypeScript (`src/features.ts`, `src/tokenizer.ts`, `src/asr.ts`).
- Each chunk of a long recording is guarded (`src/guard.ts`, after
  [cohere-metal](https://github.com/BradleyFarquharson/cohere-metal) and
  [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)): silent chunks (peak under -60 dB) aren't
  decoded. The decoders stop as soon as a block of tokens repeats verbatim at the end, with as many copies as its
  length calls for (a single token 64 times, up to 27 tokens 8 times, 48 or more 4 times), so emphatic or sung
  repetition survives; the repeats are dropped. A decode that stops on a loop or runs to the 512-token limit is then
  done again as two halves split at the quietest point near the middle, at most twice; one still at the limit after
  that loses a repeating tail of 3 copies or more. Live mode doesn't use the halving yet.

Each .onnx file ships as a small graph plus `<name>.onnx.data` with the weights. ONNX Runtime Web uploads external
weights straight to the GPU; weights inside the .onnx are copied through its WebAssembly heap, which grew to
~450 MB for Nano's encoder and never shrinks, and that was enough to get the tab killed on an iPhone 15 Pro.
After loading, Nano holds ~85 MB of JS + WebAssembly memory and ~280-470 MB of GPU buffers (weights, plus
ONNX Runtime's reusable activation buffers); the large model ~130 MB and ~1.2-1.4 GB.

## Size and accuracy

Word/char error on the model card's 28 FLEURS test clips (14 languages), verbatim mode, greedy:

| variant | download (WebGPU) | differs from fp32 output | vs human reference (rough normalisation) |
|---|---|---|---|
| fp32 | 1750 MB | 0% | 17.76% |
| **q4 (asym, encoder block 32 fp16, decoder/align block 64)** | **286 MB** | 1.50% | 17.60% |
| q4-b32 (asym, block 32) | 321 MB | 1.68% | 17.84% |
| q4-b64 (asym, block 64) | 283 MB | 2.03% | 18.09% |
| 4-bit symmetric, block 32 | ~300 MB | 3.44% | 18.73% |

What changed in the default q4 (`scripts/check_onnx.py onnx/q4`): 21 of the 28 clips are identical to fp32. Of the
other 7, four are case or punctuation only (two Greek proper nouns lower-cased, a full stop added, a colon dropped),
and three change words, each time to the human reference's version: French "émigrant" → "immigrant", Dutch
"Niet-Anvalsverdrag" → "Niet-Aanvalsverdrag", Chinese "二十九岁" → "29岁" (that clip also spells a transliterated
name differently; both spellings are wrong). Those three are why q4 scores slightly better against the references;
with 28 clips that is luck, not a gain.

The larger model on the same clips: its published outputs score 17.03% against the human references (Nano's:
17.76%), and large q4 scores 16.63% (1.27 GB download, 2.15% from its reference outputs). On this small set the
bigger model is about one point better.

The block-32 encoder is ~4x faster than block 64 on WebGPU (ONNX Runtime's MatMulNBits has a faster path for
it), which is why the default mixes block sizes.

## Speed

25 s English clip on an M4 (Chrome, WebGPU), time after the GPU has finished each stage:

| | encoder | decoder | total incl. features + timestamps |
|---|---|---|---|
| first version (block 64 encoder, traced decoder in ORT) | ~1.5 s | ~18 ms/token | ~2.9 s |
| ORT fused decoder (`?decoder=webgpu`) | ~0.4 s | ~6 ms/token | ~1.1 s |
| block 32 encoder, custom decoder | ~0.4 s | ~2 ms/token | ~0.7-1.0 s (25-39x real time) |
| + fp16 encoder | ~0.2 s | ~1.5 ms/token | ~0.5 s (~50x real time) |
| + sparse mel / real FFT features (108 -> 18 ms) | ~0.2 s | ~1.5 ms/token | ~0.37 s (~70x real time) |
| + CTC over the transcript's labels only (timestamps 74 -> 18 ms) | ~0.2 s | ~1.5 ms/token | ~0.31 s (~83x real time) |
| **default: + attention reading K/V four at a time, keys split four ways ([notes](docs/research/nanoattention.md))** | **~0.2 s** | **~1.2 ms/token** | **~0.29 s (~87x real time)** |

Live mode updates take ~0.2 s median.

The larger model (`?model=large-q4`) on the same Mac: encoder ~0.9 s, decoder 3.1 ms/token, ~1.2 s in total
(~22x real time); it loads in ~20 s once stored. Live updates take 0.2-0.7 s as an utterance grows to 20 s.

The Benchmark panel at the bottom of the page measures this on any device: it transcribes a bundled 25 s
FLEURS clip (`app/assets/bench.wav`, CC BY 4.0) and can compare against ONNX Runtime's decoder. "Copy results"
gives a text summary with the GPU and browser.

## Live mode

Record with "Live" ticked transcribes while you speak, following simonw/cohere-transcribe-ui: an energy VAD
splits speech into utterances, the open utterance is re-transcribed every 0.3 s of new audio, and it is
committed (with word timestamps) after 1 s of silence or force-split at a quiet point after 20 s.

## Sources and the transcript view

"Copy link" writes the page's state as a URL that recreates it (and shows it in the address bar): `source`
(mic, tab, media), `media` (an example: reading, kennedy, britt), `pace` (live, ahead), `view` (script, timeline),
`wave` and `line` (0/1), `speakers` (0/1), `lang`, `style=clean`, `speed`, `full=1`, and the engine parameters. With
an example run ahead, `run=1` transcribes it as soon as the model is ready and `t` starts there: that stretch is
transcribed first and the rest filled in around it (Copy link includes the playback position), e.g.
`?source=media&media=britt&pace=ahead&view=timeline&line=1&speakers=1&run=1&t=120`. A link's settings are
remembered like ones chosen on the page. Files and recordings stay on the device, so a link can't include them.


The audio comes from the microphone, another tab (or the screen), or media: an example, a podcast episode, a file
opened or dropped on the page, or an earlier recording. The media menu (`src/picker.ts`, a small listbox) ends with "Open a file…",
which a native select can't offer reliably: the file dialog has to open inside the click that asked for it. With
more than one microphone, a second menu picks the input. The browser hides their names until the page may use the
microphone, so the menu offers "Show their names…" (it asks once) or fills them in after the first recording. The
choice is remembered by device id, or by name if the id changed, and a microphone that has gone falls back to the
default. On a
large enough window the page is one screen and only the transcript scrolls; on a wide one the transcript is set in
columns, filled to the box's height and cut between lines, paragraphs or gaps, and scrolling moves a page (a screen of
columns) at a time, so following the latest words shows the newest page; drag a column divider to set the column width (columns are
added or dropped as they fit; remembered per view), its first divider's button goes back to one full-width column, and
the handle at the right of one column brings columns back; its full-screen button shows the
transcript alone, in larger type. Media plays along (transcribed as it plays, the same path as live audio) or
runs ahead (transcribed as fast as the device allows, then played back). Speed (0.75× to 3×) sets the playback rate, and when media
plays along, how fast it is fed to the model. Live mode re-reads the sentence in progress every 0.3 s of new audio,
but no more often than keeps those re-reads to 60% of the model's time, so at higher speeds (or on a slow device, or
in a long sentence) the tentative text updates less often instead of falling behind; committed sentences always go
first. On an M-series laptop with Nano, the Kennedy clip at 3× kept the model under 62% busy and the committed text
within one sentence of the audio.

### Downloads

Everything the page downloads is handled one way (`src/downloads.ts`). Nothing downloads until something needs it:
the first Transcribe for the speech model (Nano is 286 MB with the fp16 encoder, 310 MB on GPUs without 16-bit
shaders), Tell speakers apart for the voice model (27 MB; it's on by default, so the first Transcribe asks for both
in one card), a language under Translate for its translation models
(15–50 MB for each direction to or from English, plus a 5 MB runtime once). Then a card beside the control says what it will download and how
big, with Download, Always download (later downloads don't ask; "On this device" can turn asking back on) and Cancel.
Every download shows on one progress line under the header, and a failed one says which host it couldn't reach.
A model already stored loads as the page opens, and the microphone and tab need another press once it's ready (the
browser only lets a click start them).

"On this device" (beside Measurements, with the total) lists what's stored: speech models, the voice model and any
named voices, the translation runtime and each language, and saved transcripts, each with its size and Delete (or
Download, for what isn't stored), and a map of it all in 4 MB squares. "Keep them" asks the browser not to clear the
files when space runs low. Models are stored in the Origin Private File System (the Cache API where there's none),
under their file's hash, so a republished model downloads again.

### Podcasts and long recordings

"Find a podcast…" in the media menu searches Apple's podcast directory, or takes a feed's or an episode's address,
and lists the latest episodes (`src/podcasts.ts`). Choosing one downloads it to the page and transcribes it at the
chosen pace; Copy link then includes the episode's address, so a link opens that episode at that moment. Apple's
search and episode lookup answer any page, and so do most feeds and audio hosts (Simplecast, Megaphone, Libsyn,
Transistor, Substack, the BBC: 11 of 15 popular podcasts in a check). Where a host doesn't, the browser won't let the
page read the audio, and the page says so and offers the episode to download and drop on the page instead.

Decoding a whole file at once (`decodeAudioData`) keeps every channel at the file's own rate until it's done: a
one-hour stereo MP3 peaked at 2.7 GB and a 2.7-hour one at 7.3 GB, enough to lose the tab on a tablet. MP3 is a run
of self-contained frames, so `src/decode.ts` decodes it a minute at a time, starting each piece half a second early
and matching the overlap against what's already decoded. Pieces start where the input and 16 kHz sample grids meet
(every 49 frames at 44.1 kHz), so the seams don't drift: an hour matches the whole-file decode with no offset at
the end. The 2.7-hour file now peaks at 833 MB, most of it the 16 kHz audio itself. Other formats are still decoded
whole. Running ahead, the transcript is redrawn at most a fifth of the time (redrawing costs more as it grows), and
an hour on Nano on an M4 takes about 66 s, decoding included.

Transcripts are kept on the device (IndexedDB, `src/store.ts`), per audio (its size and a hash of its first and
last MB) and per model, language and clean or verbatim. Opening the same audio again shows its transcript at once,
with a button to transcribe it again, and a run that was interrupted carries on with the chunks it hadn't done.
Its speakers are kept with it (who said each word, and the names given), so it reopens as you left it, even before the voice model loads. The last 40 transcripts are kept.

**Skip** (beside Play) has Pauses, Ads and Theme. Ads and Theme appear when the transcript has some (marked, or said
by an ad reader: see Marks below), with how long they last, and are jumped over whole, from just before the first
word to just before the next word that isn't skipped. Clicking into one plays it. Each is remembered on its own.

Skip Pauses shortens long silences as a recording plays (`src/silence.ts`). The parts it shortens are marked along the
foot of the overview waveform and shaded in the transcript's waveform strips. The pauses are found once, from the
10 ms loudness the waveforms already use, with a threshold set from the recording's own noise floor (8 dB above it,
at least 12 dB below speech, between −55 and −32 dBFS). A pause of 0.3 s or more keeps 0.1 s after speech, 0.07 s
before it and a fifth of the rest, up to 0.4 s in all; what's left plays at four times the speed, or, past 1.5 s, is
jumped over (where the browser mutes sped-up audio without speeding it up, as iPad Safari does, every pause of
0.3 s or more is jumped over instead). Transcribed words veto any part of a pause they overlap, so loudness finds the pauses and the words only
protect speech. It saves 3–6% on edited podcasts (Hard Fork, Mindscape, The Weekly Planet) and about a fifth on the
Senate hearing. How other players do it, and where these numbers come from: `docs/research/silence-skipping.md`.

### The transcript view

The transcript is one view (`src/transcript.ts`) with two presets. Both lay words out in rows with an optional
strip of waveform above each row and the speakers marked; they differ in what sets a word's place along its row:

- **Script** (text pace): words flow like text, a paragraph per speaker turn with the speaker's name, like a
  screenplay (a paragraph per sentence without speakers). With Waveform on, each word's audio, from its start to
  the next word's start, is stretched under it; a word widens if its audio would be squeezed past 90 px/s, and
  pauses over 0.6 s are squeezed and marked //.
- **Timeline** (time pace): a fixed scale, the audio wrapped into rows of equal duration, each word at its start
  time on a second or third line where words collide, with a small chevron after a word pointing to the next
  one when that is on another line. Speakers get a lane above each row. Rows without words fold
  into one line. With One line, the time axis is elastic instead: words sit at their real times where there's
  room, and where they crowd, time stretches locally so no word is squeezed below 75% of its width.

Every row keeps a map from x to time, so the waveform, hover, the playhead and seeking work the same in both.
Words are positioned elements that glide when a revision moves them: in live mode tentative words are faint and
settle where they land once committed.

## Detecting the language

With the language set to Detect, the decoder's prompt leaves the language slot open instead of filling it with
`<|unklang|>`, and the model's first token is then the language it hears (`<|de|>`, `<|ja|>`, …) before the words. It
names the right language on all 28 of the FLEURS clips that come with the model (two per language), and the words
after it are the same as with `<|unklang|>` on 25 of them (the other three differ by a name's spelling, a diacritic and a
colon). Each chunk keeps its language; the options show it ("English, detected"), alignment uses it (Chinese and
Japanese are timed character by character), and so does translation.

## Translation

Translate (beside the views) puts a translation under each paragraph of the Script view, sentence by sentence as the
words come. It uses Mozilla's Firefox Translations models: one small model (15–50 MB to download) for each direction to or from
English, so other pairs go through English. They run on the CPU in WebAssembly (Bergamot, Marian compiled to wasm), in
a worker of their own, so they don't compete with transcription for the GPU: the 7.7-minute Senate clip translates in
about 2.5 s, and transcribing it isn't slowed. The models come from a copy of Mozilla's on Hugging Face
([rjwittams/firefox-translations-models](https://huggingface.co/rjwittams/firefox-translations-models)), since Mozilla's
own storage only answers its own sites and localhost, and the runtime from
the `@browsermt/bergamot-translator` npm package (its wasm from jsDelivr, its JavaScript half in `app/vendor/bergamot`);
both are kept on the device after the first time. With the language set to Detect, the source language is the one
the speech model heard (above); for transcripts saved before it said, it's guessed from the words. `src/mt.ts` is the engine, `src/translation.ts` the page's side; `docs/research/translation-models.md`
compares the alternatives.

## Speakers

The Speakers checkbox labels who said what. Each sentence is cut into phrases at pauses; every phrase of 1 s or
more gets a 256-number voice print from WeSpeaker's ResNet34 (`Wespeaker/wespeaker-voxceleb-resnet34-LM`,
CC BY 4.0, 26.5 MB, downloaded on first use to `app/models/wespeaker/`) and joins the closest speaker so far
(cosine >= 0.42) or starts a new one. Shorter phrases take their neighbour's speaker. `src/fbank.ts` is a JS port
of the Kaldi filterbank WeSpeaker was trained on; it matches torchaudio to 2e-4 and gives the same embedding
(cosine 1.000). Naming a speaker (click their label) saves their average voice print on the device
(IndexedDB, `src/voicestore.ts`, about 1 KB a print; voices saved in localStorage before are moved over); later
recordings name a speaker whose print is within 0.5 of a saved one. Saved voices are listed under Voices, with Forget.
A name keeps any number of prints, each marked with the podcast it came from: naming someone again merges into their closest print if it sounds the same
(cosine >= 0.7), and otherwise adds one, so a voice heard through a different microphone, room or mood is matched by
whichever print is closest instead of by an average that matches none of them well. The name box suggests known
names; giving a speaker the name of another speaker in the same recording merges the two.

**Who's who** (in the transcript's header, or click a speaker's label) steps through the speakers one at a time,
most talk first (`src/walk.ts`; the design is `docs/mockups/voices.html`). Each step shows where they talk across
the recording and three clips to play (their longest turn, their first, one at random; Another clip plays more),
then: confirm a name recognised from a saved voice, type one, or pick a suggestion (the closest saved voices, and
speakers here who sound close). A clip that's someone else's moves to them with Not them. Dragging a speaker onto
another asks which it is:

- **Same person**: one voice split in two. Their words are shown as that person's, and the print is saved as one
  more of theirs. In the card the parts are numbered, "Tom · 2", and can carry a note ("on the phone").
- **Doing a voice** (an impression, a character, a quote read in an accent), optionally naming the character. Their
  words are shown as that person's, in their colour, dotted-underlined, labelled "Tom as a commentator". The print
  is saved apart, as Tom doing that voice (localStorage `voice-acts`), never mixed into Tom's own, so a later
  recording recognises it as Tom doing it, not as Tom, nor as whoever is imitated.

Both can be undone (× in the card's list of speakers), and the voices people do are listed under Voices, with Forget.

Above the steps, **Best guesses** lists each speaker not yet decided with their closest suggestion, and Take the
clear ones accepts those that are well ahead of the next suggestion (by 0.15 or more, and at least 0.3 similar):
how far ahead decides, not the score alone, so 0.45 against 0.12 is taken and 0.55 against 0.51 is left to go
through one at a time. A speaker named here is compared with their saved prints as well as with their voice here.

**Roles.** The board's columns sit in bands by role: Hosts, Guests, Ad readers, then Not sorted yet (the design is
`docs/mockups/categories.html`). Set one with the Host / Guest / Ad buttons on a column, by dragging the column's
name into a band, or with H, G and A. A named host is remembered with the show (the podcast's name), so they start
as a host there next time and as nobody in particular on another show. An ad reader is remembered on every show;
one with no name is saved as "Ad voice 1" and so on, so they're recognised elsewhere. A guest is for that recording
only. The same person can host one show and read ads on another: on a show they host, host wins. Taking a role off
forgets it. Roles are kept with the saved voices and go when the voice is forgotten.

**Marks** say what is playing rather than who is speaking (`src/marks.ts`): select words in the transcript as
for Who said these words, and the box's What is this? row marks them as Talk, Ad, Theme or Clip (a news report or a
voicemail played in the show). A host reading a sponsor's message is a host doing an ad. What an ad reader says is
an ad without marking it; Talk over their words says it isn't. Marked words are tinted, and the kind is named at the
start of each stretch. Marks are kept with the recording's speakers, so they reopen with the transcript. Not yet:
marking a stretch with no words (theme music), or suggesting marks from an ad detector or a fingerprint of the theme.

**Who said these words.** When a speaker change was missed, drag across the words in the transcript (or click one
and shift-click another) and pick who said them, or Someone new (`src/who.ts`; the design is
`docs/mockups/speakers-next.html`). In Who's who, clicking a word in a clip splits the clip there: the rest of the
clip goes to whoever you pick. Both use `Speakers.give`, and the voice prints move with the words: each phrase print
the words touch leaves the speaker it was added to, and the words given, and what stays of each phrase, are printed
again if they're a second or longer. Shorter stretches change only their labels. The people offered come closest in
voice first when the words are long enough for a print, otherwise closest in time.

In live mode a sentence is labelled once it is committed (after a 1 s pause, or 20 s), which can leave the labels
well behind the words. So the transcript also guesses early: each finished phrase of the sentence still being spoken
goes to the closest voice heard so far (dotted label; nobody's voice print changes), and the committed sentence's
labelling replaces the guess. A voice print costs ~15-45 ms on an M-series GPU, so guesses are budgeted by their own
share of the GPU (at most 10% of the last 10 s), and skip entirely while committed sentences wait for the model or
the models are over 90% busy. On the first 2.7 min of the Kennedy clip this cut the median label lag from 3.5 s to
1.9 s (90th percentile 13.6 s to 3.6 s), and 249 of 250 guessed words matched their final label.

`scripts/diar/` is the study behind this, on VoxConverse dev (73 recordings, 305 speakers, CC BY 4.0): pooled
layers of the ASR encoder carry little speaker identity (layer 2-3 best; with a trained LDA projection, 9.6% EER and
94% of sentences right), against WeSpeaker's 2.3% EER and 98%. On a 75 s, 4-speaker VoxConverse excerpt the page
labels 98% of words with the right speaker (the misses are a fourth speaker's one-word interjections).

The whole pipeline is tested the same way (`scripts/diar/vox_prep.py`, `vox_label.ts`, `vox_score.py`, run on an
NVIDIA GPU): 87 VoxConverse dev recordings (8.2 h, 373 speakers) cut into the app's chunks, transcribed by the nano
model with word times, and labelled by `src/speakers.ts` itself under Node, chunk by chunk, from no saved voices.
Against the reference turns (0.25 s collar, overlap scored): DER 5.1% (missed speech 3.4%, false alarm 0.5%,
confusion 1.2%), 98.5% of 87,443 words given the right speaker. It finds too many speakers (482 for 373; the
right number in 36 of 87 recordings): the extras are small groups of a few phrases each, which cost few words but
show up as extra people to name.

### Demo clips from the Senate hearing

The demo picker has two clips from the Senate Banking Committee hearing of December 3, 2026 ("Protecting
America's AI Advantage: Oversight of U.S. Export Controls", Jensen Huang testifying): Sen. Kennedy's questioning
(7.7 min) and Sen. Britt's (6.8 min). Committee video is a U.S. government work. Each clip ships with voice prints
of the people in it (`app/assets/hearing/*.json`), which seed the speaker clustering so they are named from the
first sentence; the prints are only used for those clips and are never added to the saved voices.
`scripts/hearing/fetch_clips.sh` downloads the captions and just the video segments needed and cuts the clips;
`scripts/hearing/prints.py` makes the prints; `scripts/hearing/score.py` scores the page's speaker labels against
the captions' speaker labels ("SEN. KENNEDY:"), which trail the audio by ~3.3 s. Against the captions, 85% (Kennedy)
and 91% (Britt) of words get the right speaker; labelling each phrase with its majority caption speaker scores 97%,
and many remaining mismatches are lines the live captioner attributed to the wrong person, so the true figure is
higher. The real errors are mostly sub-second replies ("Yes, sir") in fast back-and-forth.

"Tab or screen" (desktop Chrome and Edge) transcribes another tab's sound, e.g. a video playing there, through the
browser's screen-share dialog with "Also share tab audio". Some systems can share a whole screen's sound; a single
window's can't be shared.

## Licence

Apache 2.0 (`LICENSE`). The models keep their own licences: Cohere Transcribe 2 is Apache 2.0, WeSpeaker's
ResNet34 is CC BY 4.0, and Mozilla's translation models and the Bergamot runtime are MPL 2.0. The bundled Senate
hearing clips are US government work.
