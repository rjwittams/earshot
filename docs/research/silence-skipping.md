# Silence skipping in podcast players and audio tools

Research notes for designing silence skipping in Earshot (browser; whole episode already decoded to 16 kHz mono
Float32; playback through an `HTMLAudioElement`) and later Skim (Expo, macOS/iPad). Compiled 2026-12-08.

Conventions: dBFS figures are computed from the code's linear thresholds (16-bit: `20·log10(level/32768)`; float:
`20·log10(level)`). "Code" citations are to a shallow clone of the default branch on 2026-12-08, with the commit given
once per repo. **[unverified]** marks claims I could not check against a primary source; **[secondary]** marks
claims where only third-party sources exist.

## Summary table

| Tool | Detector | Min gap before acting | Silence kept | Transition | User levels |
|---|---|---|---|---|---|
| media3 / ExoPlayer ≥1.3 (AntennaPod, likely others) | per-sample peak, any channel > 1024 (−30 dBFS) | 100 ms (actually 25 ms stereo / 50 ms mono before 1.11.1, bug) | 50 ms + 20 % of the rest + 50 ms, capped at 2 s | linear fade to 10 % volume, muted middle, linear fade back. No hard cut | on/off |
| media3 / ExoPlayer <1.3 | same | 150 ms | 20 ms each side | hard cut | on/off |
| Pocket Casts Android | per-sample peak, any channel > 250 (−42.4 dBFS) | Mild 416 / Medium 300 / Mad Max 83 ms | Mild 582 ms, Medium 450 ms, Mad Max 0 (fixed; see note) | hard cut, no fade | Off/Mild/Medium/Mad Max |
| Pocket Casts iOS | RMS per 1152-sample buffer (~26 ms), L/R RMS averaged; −45.2/−45.8/−46.0 dBFS | Mild 20 / Medium 16 / Mad Max 4 buffers (~520/420/105 ms) | Mild ~730 ms, Medium ~630 ms, Mad Max ~26 ms | one-buffer linear fade-out on last kept silence, one-buffer fade-in on first speech buffer | Off/Mild/Medium/Mad Max |
| Overcast Smart Speed | not public ("perceptual filter" since some release) | not public | not public | "speed up the silence" per Arment; details not public | on/off |
| Castro Trim Silence | not public | not public | not public | "accelerate those parts" | on/off (per show) |
| YouTube Music "Trim silence" | not public | not public | not public | not public | on/off **[secondary]** |
| Spotify, Apple Podcasts | none found | | | | |
| auto-editor | peak over all channels per timebase tick (30 fps for audio-only = 33 ms) > 0.04 (−28 dBFS) | `--smooth` mincut 0.2 s | `--margin` 0.2 s each side | cut (or other `--when-inactive` action) | CLI flags |
| Audacity Truncate Silence | per-sample, all channels < −20 dB (default) | 0.5 s | truncate to 0.5 s, or compress excess by 50 % | cut centred in the gap, 100-sample linear crossfade | dialog |
| Descript Shorten word gaps | gaps from the transcript, per user reports | user sets (e.g. >750 ms) | user sets (e.g. 200 ms) | not documented | dialog |
| Jump Cutter (browser extension) | RMS over 20 ms window, mean square over channels; ~−44.5 dBFS default | ~164 ms (`marginAfter`) | the margins | `playbackRate` ≈2.16× during silence (default), or seek in experimental mode | sliders |
| ffmpeg `silenceremove` | RMS (default), 20 ms window, configurable | `stop_duration` | `stop_silence` | cut | filter options |

## media3 / ExoPlayer `SilenceSkippingAudioProcessor` (used by AntennaPod)

Source: `libraries/exoplayer/src/main/java/androidx/media3/exoplayer/audio/SilenceSkippingAudioProcessor.java` in
github.com/androidx/media, last change 9b8000d7eb (2026-08-25).

**Defaults** (lines 47–76): `DEFAULT_SILENCE_RETENTION_RATIO = 0.2f`, `DEFAULT_MIN_VOLUME_TO_KEEP_PERCENTAGE = 10`,
`DEFAULT_SILENCE_THRESHOLD_LEVEL = 1024`, `DEFAULT_MINIMUM_SILENCE_DURATION_US = 100_000`,
`DEFAULT_MAX_SILENCE_TO_KEEP_DURATION_US = 2_000_000`. The old `DEFAULT_PADDING_SILENCE_US = 20_000` is deprecated.
`DefaultAudioSink.DefaultAudioProcessorChain` builds it with the no-arg constructor, so apps that only call
`setSkipSilenceEnabled(true)` get these defaults (DefaultAudioSink.java line 169).

**Detection.** Absolute, per sample: `isNoise` is `abs(sample) > silenceThresholdLevel` (line 761), 16-bit PCM only.
`findNoisePosition`/`findNoiseLimit` walk every 2-byte sample across all channels, so one loud sample in any channel
makes the frame noisy. No windowing, no noise-floor tracking. 1024/32768 is −30 dBFS peak, which is high: quiet
speakers, soft consonants and room tone can count as silence.

**Algorithm** (`outputShortenedSilenceBuffer`, line 433; `calculateShortenedSilenceLength`, line 508). It buffers
`minimumSilenceDuration` of possible silence. If noise comes back before the buffer fills, the silence is output
unchanged. Otherwise:
1. the first half-buffer (50 ms by default) is output with a linear FADE_OUT from 100 % to 10 %;
2. the middle is output at 10 % volume (MUTE), shortened to `retentionRatio` × its length (20 %), and stops growing
   once total kept silence reaches `maxSilenceToKeepDuration` (2 s);
3. the last half-buffer, plus the shortened tail, is output with a linear FADE_IN from 10 % to 100 %.

So a 1 s gap becomes about 50 + 0.2 × 900 + 50 = 280 ms, and a 500 ms gap about 180 ms. The middle has
discontinuities because samples are dropped, but they are inaudible at 10 % of an already sub-threshold signal
(class javadoc at `shortenSilenceSilenceUntilNoise`). The 10 % floor is deliberate: the comment on
`DEFAULT_MIN_VOLUME_TO_KEEP_PERCENTAGE` says completely silent audio sounds like playback has stopped.

**Version history**
| Version | Change | Source |
|---|---|---|
| ExoPlayer 2.x to media3 1.2 | min 150 ms, 20 ms padding kept at each edge, everything else dropped with a hard cut | file at 2fc5590e7a, lines 45–57 |
| media3 1.3.0 (2024-03-06) | "Improve silence skipping algorithm with smooth volume ramp; retained minimal silence and more natural silence durations" (google/ExoPlayer#7423). Commit bb533332f4 (2024-01-29): padding becomes a ratio of the original silence up to a max; volume ramps down and up and keeps a small percentage of the noise | RELEASENOTES.md 1.3.0; commit bb533332f4 |
| media3 1.3.0 | `onPositionDiscontinuity` emitted when silence is skipped (#765); skipped-silence reporting made more deterministic (#1035) | RELEASENOTES.md |
| media3 1.4.0 | crash fix on format change, e.g. stereo to mono (#1352) | RELEASENOTES.md |
| media3 1.11.1 (2026-09-10) | buffer-size bug fixed (PR #3271). From 1.3.0 the buffer was sized in frames rather than bytes (`durationUsToFrames(...) / 2 * 2`), so the effective minimum silence was 100 ms ÷ bytes-per-frame: **25 ms for 16-bit stereo, 50 ms for mono**, with 12.5/25 ms fades. The same PR fixed per-channel fade percentages being computed from the byte index | PR #3271 body; commit 9b8000d7eb diff |

So every AntennaPod/media3 user between early 2024 and September 2026 had a much more aggressive skipper than the
defaults say: it acted on 25 ms gaps in stereo files.

**Complaints.** The issue that prompted the 2024 rewrite (google/ExoPlayer#7423) reports skip silence on film music
"just rolls over few second with no apparent reason", producing audio glitches: quiet music under the −30 dBFS
peak threshold gets treated as silence.

### AntennaPod

AntennaPod (commit 69ed9d1822) uses media3 1.11.1 (`gradle/libs.versions.toml` line 4) and only calls
`exoPlayer.setSkipSilenceEnabled(enabled)`
(`playback/service/src/main/java/de/danoeh/antennapod/playback/service/Media3PlaybackService.java` lines 335, 671,
1057), so it gets the defaults above. The UI is a checkbox in the speed dialog plus a per-feed override;
`FeedPreferences.SkipSilence` is `OFF, GLOBAL, AGGRESSIVE` (`model/.../FeedPreferences.java` line 64), and
"AGGRESSIVE" just means on.

## Pocket Casts

### Android (custom processor, not media3's)

Commit 35b65d05c2. Files under
`modules/services/repositories/src/main/java/au/com/shiftyjelly/pocketcasts/repositories/playback/`.

- `ShiftyAudioProcessorChain.kt` lines 20–38 build three `ShiftyTrimSilenceProcessor`s:
  | Level (`TrimMode`) | `minimumSilenceDuration` | `paddingSilenceDuration` |
  |---|---|---|
  | LOW = "Mild" | 416 ms | 291 ms |
  | MEDIUM = "Medium" | 300 ms | 225 ms |
  | HIGH = "Mad Max" | 83 ms | 0 |
  Labels: `models/type/TrimMode.kt` lines 11–30.
- `ShiftyTrimSilenceProcessor.kt` is the pre-1.3 ExoPlayer algorithm ported to Kotlin (PR #2276, 2024-05-29),
  with `DEFAULT_SILENCE_THRESHOLD_LEVEL: Short = 250` (line 307), about −42.4 dBFS per-sample peak on any channel
  (`findNoisePosition`, lines 270–279).
- Behaviour (lines 162–215): after `minimumSilenceDuration` of silence it outputs the first `padding` of the gap,
  drops the rest, and on noise outputs the last `padding` before the noise. Every gap longer than the minimum
  becomes exactly 2 × padding: **Mild → 582 ms, Medium → 450 ms, Mad Max → 0 ms**, with a hard splice and no fade.
- My reading of the code (not run): for Mild and Medium, 2 × padding is longer than the minimum, so a 416–582 ms
  gap in Mild comes out longer than it went in. The two paddings overlap, duplicating up to 166 ms of near-silence,
  and `skippedFrames += (maybeSilenceBufferSize - paddingBufferSize * 2)` (line 183) adds a negative number.
  Harmless to the ear (sub-threshold) but odd.
- The chain puts silence trimming before `SonicAudioProcessor` (speed), so gap lengths are in content time.

### iOS (different algorithm)

Commit e69704dd6f. `podcasts/AudioReadTask.swift`:
- Works on buffers of `Constants.Audio.defaultFrameSize = 1152` frames (`podcasts/Constants.swift` line 321): 26.1 ms
  at 44.1 kHz, 24 ms at 48 kHz.
- Detector: RMS of each buffer via `vDSP_rmsqv`. For stereo, the mean of the left and right RMS
  (`podcasts/AudioUtils.swift` lines 39–62). Mono files are converted to stereo first, for an iOS 16 spatial-audio
  bug (lines 269–282).
- Parameters (lines 366–401):
  | Level | `minRMS` | dBFS | min gap (buffers ≈ ms @44.1k) | buffers re-inserted |
  |---|---|---|---|---|
  | Mild (`.low`) | 0.0055 | −45.2 | 20 ≈ 522 | 14 |
  | Medium | 0.00511 | −45.8 | 16 ≈ 418 | 12 |
  | Mad Max (`.high`) | 0.005 | −46.0 | 4 ≈ 104 | 0 |
- Splice (lines 299–346): when speech returns after a long-enough gap, it keeps the first `n+1` silent buffers
  (the last one faded out linearly), drops the middle, keeps the last `n−1` buffers, then **fades in the first
  speech buffer** linearly over its whole 26 ms. Kept silence: Mild 28 buffers ≈ 730 ms, Medium 24 ≈ 630 ms,
  Mad Max one faded buffer ≈ 26 ms. Fading in the first speech buffer softens word onsets, worst on Mad Max where
  there is no lead-in.
- Guards: no trimming in the last 5 s of the file (lines 292–294). Gaps over 1000 buffers (~26 s) are flushed as
  if speech had returned (`maxSilenceAmountToSave`, line 9).
- History: parameters are unchanged since the initial open-source commit e39c856710 (2022-07-11). Later commits
  only vectorised RMS and fades (a7342c345f, 2024) and changed mono handling.

So the two platforms differ: iOS uses a ~3–4 dB lower threshold and RMS instead of peak, keeps more silence, and fades.

### Official description and complaints

- Support page: "Trim silences from audio without altering the cadence of the host"; three levels, Mild is the
  default; not available for HLS video or on Web/Desktop; savings shown under Profile > Stats
  (https://support.pocketcasts.com/article/playback-effects/). No published average saving.
- Forum reports: speech garbled or choppy to the point key words are hard to understand
  (https://forums.pocketcasts.com/forums/topic/garbled-audio/); faint background noise stops trimming compared with
  Overcast/Castro (https://forums.pocketcasts.com/forums/topic/trim-silence-sensitivity); episodes going silent or
  stuck at the end with Trim Silence on
  (https://forums.pocketcasts.com/forums/topic/risky-biz-cast-continuing-to-play-with-000-remaining). The
  sensitivity complaint matches the fixed −42/−46 dBFS thresholds with no noise-floor adaptation.

## Overcast Smart Speed (closed source)

Developer statements:
- Launch post (https://marco.org/2014/07/16/overcast): "Smart Speed shortens silences"; "saves time without sounding
  weird"; built on Core Audio with vDSP.
- Interview (https://techcrunch.com/2014/07/20/why-marco-arment-built-a-podcast-app/): wanted "dynamic shifting of
  the speed based on silence" and to "speed up the silence more than the rest of it". This suggests silences are
  sped up rather than cut, but it is not conclusive. **[unverified: speed-up vs cut]**
- Time saved (https://marco.org/2015/01/23/smart-speed-test): on his shows it "usually averages about 15% faster",
  and more aggressive settings gain little and sound less natural. In 2015 the cumulative total across users was
  55 years (https://marco.org/2015/02/17/listen-to-podcasts-at-whatever-speed-you-want).
- Voice Boost 2 post (https://marco.org/2020/01/31/voiceboost2): Smart Speed was "entirely rewritten". It is a
  streaming process that does not scan the file or look far ahead, uses the measured loudness when Voice Boost is
  on, and works over AirPlay 2.
- App Store note: "Smart Speed now uses a perceptual filter for more accurate silence detection on shows with
  mastering errors" (undated, seen via search of the App Store listing). This suggests some loudness weighting
  rather than raw amplitude. **[version/date unverified]**
- Site: "dynamically shortens silences in talk shows" (https://overcast.fm). On/off only, no levels.
- No thresholds, windows or padding have been published. I found no ATP or Under the Radar transcript with details.

Complaints **[secondary]**: quiet passages in music treated as silence, subtly throwing off timing
(https://coyotetracks.org/blog/trim-silence/, 2026-02-18). The same post suggests some producers leave 2–3 s
pauses in, assuming listeners trim.

## Castro Trim Silence (closed source)

Only the developer's App Store copy: "Castro will analyze podcast audio as it plays to detect silent parts and
accelerate those parts" (https://apps.apple.com/us/app/id1080840241). On/off, global or per podcast, Castro Plus
only. "Accelerate" means rate change, not cutting, if the copy is literal. No parameters published.
Reviews **[secondary]** say voices "still sound natural" and show a per-episode saving
(https://www.macstories.net/reviews/castro-3-review-the-castro-youve-always-wanted/).

## Spotify, YouTube, Apple Podcasts

- **Spotify:** no silence trimming found. A 2022-era leak reported a silence-cutting tool in testing **[secondary]**
  (https://tecnoblog.net/noticias/spotify-prepara-funcao-que-pula-pausas-de-silencio-em-podcasts/). The 2026
  "Skip ahead" button jumps segments (intros, ads), not silences
  (https://support.spotify.com/us/creators/article/understanding-skip-ahead-button/).
- **YouTube:** YouTube Music on Android added a "Trim silence" toggle in the speed menu for podcasts (Aug 2025)
  **[secondary]** (https://www.androidauthority.com/youtube-music-trim-silence-2-3588028). Google Podcasts had the
  same before it shut down. I found no YouTube Help page and nothing showing a "skip silence" setting in the main
  YouTube Android app; YouTube was testing "Auto Speed" instead **[secondary]**. Implementation unknown (plausibly
  media3's processor, **[unverified]**).
- **Apple Podcasts:** no silence skipping as of 2026 **[secondary]** (coyotetracks post above; Podnews coverage of
  Apple adding dialogue enhancement and more speeds, not silence trimming).

## auto-editor (open source CLI)

Commit 9974393021 (v31.12.0), Nim sources in `src/`.
- **Detection** (`src/editmethods.nim` lines 31–38; `src/analyze/audio.nim` `readChunk` ~lines 149–171): `audio`
  method, threshold 0.04. Each timebase tick is "loud" if the **peak** absolute sample in that chunk, over all
  channels (or one channel via `channel=`), divided by 32767 exceeds the threshold. 0.04 ≈ −28 dBFS.
- **Window** = one frame of the timeline: the video's frame rate, or 30/1 for audio-only (`src/media.nim`
  `recommendedTimebase`, lines ~252–256), so 33 ms.
- **Margins** (`src/cli.nim` lines 174–182, `src/log.nim` line 170): `--margin 0.2s` (before and after each loud
  section, separately settable), plus `--intro-margin` and `--outro-margin`.
- **Smoothing** (`src/cli.nim` lines 183–188, `src/log.nim` line 173): `--smooth 0.2s,0.1s`, meaning silent runs
  shorter than 0.2 s (mincut) are kept and loud runs shorter than 0.1 s (minclip) are dropped.
- **Action**: `--when-inactive cut` by default (`src/log.nim` line 175). Other actions include speed changes; the
  old `--silent-speed` (default 99999) is deprecated (`src/cli.nim` line 213).

## Audacity Truncate Silence

`au3/libraries/au3-builtin-effects/TruncSilenceBase.{h,cpp}` in github.com/audacity/audacity (master c1126b1200).
- Parameters (`.h` lines 102–139): Threshold −20 dB (range −80…−20); Action = "Truncate Detected Silence" or
  "Compress Excess Silence"; Minimum 0.5 s; Truncate to 0.5 s; Compress 50 %; Independent (per track) false.
- Detection (`.cpp` ~lines 595–598): a sample frame is silent only if `fabs(sample) < DB_TO_LINEAR(threshold)` in
  **all** channels. A run counts once it reaches `Minimum` frames.
- Output length (`.cpp` lines 374–388): truncate gives `min(Truncate, len)`; compress gives
  `Minimum + (len − Minimum) × Compress%`.
- Splice: the cut is **centred** in the silence, `cutStart = (start + end − cutLen) / 2` (line 400), and joined with
  a linear crossfade of `DEF_BlendFrameCount = 100` samples (lines 81, 411–447). That is 2.3 ms at 44.1 kHz.

## Descript "Shorten word gaps"

- Help (https://help.descript.com/script-editing/shorten-word-gaps.md): pick gaps "more than" or "between" given
  durations and set a new length, then Shorten or Shorten all. It now costs AI credits. Docs do not say whether
  gaps come from the transcript or the waveform, or how splices are smoothed.
- User feedback on Descript's own board
  (https://feedback.descript.com/feature-requests/p/only-remove-silence-from-shorten-word-gaps-strip-silence)
  says gaps are taken from the **transcript**, so untranscribed laughter, breaths or missed words ("yeah") get
  cut: "Silence has nothing to do with transcription." **[mechanism per users, not confirmed by Descript]**

## Other notable implementations

### Jump Cutter browser extension (closest analogue to Earshot)

github.com/WofWca/jumpcutter, commit b5201e3b3a. It works on arbitrary `<video>`/`<audio>` elements in the browser.
- **Stretching controller (default).** Web Audio `createMediaElementSource` feeds an AudioWorklet that computes RMS
  over a 20 ms sliding window, with the mean square taken over channels
  (`src/entry-points/content/VolumeFilter/VolumeFilterProcessor.ts`). When volume stays below threshold for
  `marginAfter`, it raises `playbackRate`. Defaults (`src/settings/defaultSettings.ts` lines 33–41, 51): threshold
  0.00595 RMS (≈ −44.5 dBFS), `marginAfter` 0.164 s, `marginBefore` 0, silence speed 2.16× the sounded speed. A
  positive `marginBefore` needs a ~200 ms output delay and time-stretching of the delayed audio, because without
  lookahead soft onsets get eaten ("throb" becomes "rob"; README).
- **Cloning controller (experimental).** A hidden clone element plays ahead to find silence ranges, then the
  original either speeds up or **seeks** over each range
  (`ElementPlaybackControllerCloning.ts` `maybeSeekOrSpeedup`, ~line 593). Defaults: threshold 0.01 (−40 dBFS),
  `marginBefore` 0.05 s, `marginAfter` 0.03 s. The decision rule:
  - time saved by seeking = gap / soundedSpeed − expectedSeekDuration
  - time saved by speeding up = gap / soundedSpeed − gap / silenceSpeed
  - do whichever saves more, or nothing if neither is positive.

  `expectedSeekDuration` is a rolling mean of the last 5 measured `seeking`→`seeked` times, starting at 150 ms
  (`SeekDurationProphet`, lines 90–147). Ranges under 10 ms are ignored (`Lookahead.ts` line 696).
- **Browser limits** (`src/helpers/maxPlaybackRate.ts`, `getGeckoLikelyMaxNonMutedPlaybackRate.ts`): Chromium
  throws above `playbackRate` 16; Firefox mutes above 8 (≥97, `media.audio.playbackrate.muting_threshold`) or 4
  (older). Chromium <128 had an audio/`currentTime` desync bug triggered by frequent rate changes
  (`browserHasAudioDesyncBug.ts`, citing https://issues.chromium.org/issues/40190553). Safari limits:
  **[unverified]**.

### ffmpeg `silenceremove`

From `doc/filters.texi` (FFmpeg master): detection `rms` by default (also `peak`, `avg`, `median`, `ptp`, `dev`)
over `window=0.02` s. For mid-file removal: `stop_periods=-1`, `stop_duration` (min silence), `stop_threshold`
(dB or ratio, default 0), `stop_silence` (max silence kept, default 0). `stop_mode=all` (default) requires every
channel to be silent. It cuts, with no crossfade.

### VLC

I found no built-in silence skipping. **[unverified, not researched in depth]**

### Research on pauses, intelligibility and naturalness

From Arons, "Techniques, Perception, and Applications of Time-Compressed Speech" (MIT Media Lab, 1992;
https://ocw.mit.edu/courses/mas-632-conversational-computer-systems-fall-2008/ee5c83dac8079f6d25bb657f5ed393bd_arons_timecomp.pdf),
§5.5 and §9.4:
- Removing all silence gives speech that is "natural, but many people find it exhausting to listen to because the
  speaker never pauses for breath" (quoting Neuburg 1978).
- Maxemchuk (1980) cut playback time 50–75 % for dictation by removing silences, inserting **1/8 s wherever a pause
  ≥ 1 s** had been, which was enough to keep ideas from running together. Word intelligibility was unaffected.
- Pause types: hesitation pauses average **200–250 ms**; juncture pauses (talker-controlled, at clause and sentence
  boundaries) **500–1000 ms**; breath stops in reading ~**400 ms**. Minimum pause durations in the literature range
  50–800 ms, mostly 250–500 ms.
- Juncture pauses matter for comprehension (Lass); pauses between clauses help recall, pauses within clauses hurt.
  For a fixed compression it may be better to compress words more than inter-word intervals (Aaronson).
- Later work: nonuniform compression that compresses pauses more than speech (Mach1) gave 5–31 point comprehension
  gains over linear compression at high rates (https://engineering.purdue.edu/~malcolm/interval/1997-061/).
  Pause removal helps intelligibility mainly at high rates (https://www.arxiv.org/pdf/1901.07239).

## Common failure modes across tools

| Problem | Cause | Seen in |
|---|---|---|
| Music, quiet passages or fades skipped | fixed absolute threshold with no content awareness | media3 #7423; Overcast (coyotetracks) |
| Trimming stops in noisy rooms | fixed threshold below room tone, no noise-floor tracking | Pocket Casts forum |
| Soft onsets clipped ("throb" → "rob") | no lookahead, or onset fade-in | Jump Cutter README; Pocket Casts iOS fades the first speech buffer |
| Choppy or "breathless" speech | gaps removed to ~0 (Mad Max, media3's 25 ms bug, auto-editor 0 margin) | Arons/Neuburg; Pocket Casts forum |
| Clicks at splices | hard cuts of non-zero signal | Pocket Casts Android, old media3 (mitigated only by the low threshold) |
| "Playback stopped" feeling | digital-zero silence | media3 keeps 10 % volume to avoid it |
| Stereo-specific effects | "any channel" vs "all channels" vs averaged RMS change what counts as silence when one channel is quiet | media3/PC Android (any), Audacity/ffmpeg (all), PC iOS (mean RMS) |
| Untranscribed sounds cut | transcript-based gaps | Descript |

## What this suggests for Earshot

Earshot can see the whole episode in advance, which streaming players can't. With the full 16 kHz mono PCM, it
can find every silence offline before playback, with unlimited lookahead and episode-level statistics, and then
drive the `HTMLAudioElement` from that list. This matches Jump Cutter's cloning mode, minus the clone. It also
already has a 10 ms RMS envelope and a "loud speech" reference (95th percentile) in `src/loudness.ts`, plus word
timestamps.

**Detection (offline, once per episode)**
- Frames: reuse the 10 ms RMS envelope, smoothed to ~30 ms (3 frames) for the decision.
- Threshold: adaptive, not fixed. Estimate the noise floor N as the 10th–15th percentile of frame dBFS and the
  speech level S from `loudRef`. Threshold T = min(N + 6…10 dB, S − 25…30 dB), clamped to [−55, −32] dBFS. For
  reference, the fixed choices in the wild sit between −28 dBFS (auto-editor, peak) and −46 dBFS (Pocket Casts
  iOS, RMS). A fixed −42 to −45 dBFS RMS is a fair fallback.
- Hysteresis: require ≥ 30–50 ms above T to end a silence; drop "speech" islands < 80–100 ms that are surrounded
  by silence (auto-editor's minclip 0.1 s). This avoids clicks and pops splitting gaps.
- Word timestamps as a veto: never act inside [word.start − 60 ms, word.end + 80 ms]. Energy decides where
  silence is and the transcript only protects speech, avoiding Descript's failure mode where untranscribed sounds
  are treated as silence.
- Music and long low-level passages: skip acting in regions with no words but sustained energy near T (e.g. > 5 s
  of frames within 6 dB of T). Optionally refuse to act within a few seconds of file start and end (Pocket Casts
  iOS skips the last 5 s).

**How much to keep**
- Minimum gap before acting: 300 ms (between media3's 100 ms and Pocket Casts Mild's 416 ms; above the 200–250 ms
  hesitation-pause mean).
- Kept silence = clamp(pre + post + r × (gap − pre − post), min, cap), with pre-pad 100 ms after speech (decays,
  final consonants) and post-pad 60–80 ms before speech (soft onsets). Suggested levels:
  | Level | min gap | r | cap |
  |---|---|---|---|
  | Gentle | 500 ms | 0.3 | 600 ms (≈ Pocket Casts Mild/Medium) |
  | Default | 300 ms | 0.2 | 400 ms |
  | Strong | 200 ms | 0.1 | 200 ms (never below ~150 ms; Mad Max at 0 is what people call choppy) |

  A ratio, not a fixed pad, keeps the long-vs-short pause contrast that marks sentence and topic boundaries
  (media3's 2024 rationale; Arons on juncture pauses).
- Report time saved per episode. Overcast's ~15 % is a realistic target to sanity-check against.

**Seek, rate change, or both**
- **Rate change during the silence** (Castro, apparently Overcast, Jump Cutter default). Set `playbackRate` to
  e.g. 4× (Chrome allows 16, Firefox mutes above 8) at the start of the removable part and back at its end. No
  decoder flush, no gap, and room tone continues, so it sounds natural. A rate r removes (1 − 1/r) of the span, so
  4× removes 75 % and 8× 87.5 %. Risks: rate switches must be timed from a `requestAnimationFrame` or `setTimeout`
  loop predicted from `currentTime`, since `timeupdate` fires only every 15–250 ms (HTML spec); timing jitter
  must be absorbed by the pads; old Chromium desynced on frequent rate changes. Pitch doesn't matter for silence,
  but `preservesPitch` is already on, which is fine.
- **Seek** (`currentTime = end − postPad`). Removes everything, but each seek costs a decoder flush and an audible
  hiccup of unknown length (Jump Cutter assumes 150 ms until measured). A hard jump of room tone can also click;
  ramp `volume` (or a GainNode if the element goes through Web Audio) down over ~10 ms before and up after
  `seeked`. Seeking only pays off when the removable span is clearly longer than the measured seek latency.
- **Recommendation:** rate change by default, and seek only when the removable span exceeds ~1.5–2 s (long dead
  air) and measured seek latency is small. Use Jump Cutter's rule: pick whichever of "span − seekLatency" and
  "span × (1 − 1/r)" is larger, with a running estimate of seek latency. Keep the 16 kHz PCM for analysis only.
  Playing it through Web Audio would allow true crossfades but would lose fidelity versus the original file.
  Decoding the original to an AudioBuffer would fix that, at the cost of roughly 1.3 GB/hour for 44.1 kHz stereo
  float.

**Open questions**
1. Does `HTMLAudioElement.currentTime` line up with the decoded PCM timeline to ±20 ms for VBR MP3 without a seek
   index, and for AAC/M4A, in Chrome, Safari and Firefox? If not, both seek targets and rate-switch times drift.
   Measure before tuning pads.
2. Real seek latency and glitch length for a fully buffered blob/object-URL source in each browser.
3. Safari's `playbackRate` ceiling and whether it mutes at high rates. Its behaviour on rapid rate changes.
4. Should levels track the user's base speed (trim less at 2× because pauses are already short), as Arons'
   processing-time argument suggests?
5. Skim (Expo on macOS/iPad): `expo-audio`/AVPlayer gives no sample access. Either precompute a silence map
   (from Earshot-style analysis, or decode on device) and drive AVPlayer `rate`/`seek` the same way, or write a
   native AVAudioEngine module like Pocket Casts iOS and Overcast. The silence-map approach lets both apps share
   one detector.
6. Overcast's actual mechanism (speed-up vs cut, "perceptual filter") is not public. If it matters, look for ATP
   or Under the Radar episode transcripts. I found none in text.
