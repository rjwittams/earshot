# Small machine-translation models for in-browser use

Research notes for adding per-sentence translation to the transcription app. The app transcribes ar, de, el, en, es,
fr, it, ja, ko, nl, pl, pt, vi, zh. It already ships onnxruntime-web 1.31 and hand-written WebGPU kernels as plain ES
modules with no bundler. Translation would run while transcription holds the GPU, so the budget is under ~300 MB of
download, ideally under 150 MB. Compiled 2026-12-09.

Conventions:

- "Our 14" means the 14 languages above. "13 pairs" means en<->X for the 13 non-English ones (26 directions).
- File sizes come from the Hugging Face API (`https://huggingface.co/api/models/<repo>?blobs=true`), read on
  2026-12-09. The `tree/main` URL for each repo is given; the API URL with `?blobs=true` returns the same sizes as JSON.
- An encoder-decoder download = encoder + merged decoder (`decoder_model_merged_*`), the pair transformers.js loads.
  Tokenizer files are extra (5-17 MB).
- **Mozilla FLORES+ eval** = Mozilla's final-evaluation database, which runs Bergamot, NLLB-200-distilled-600M,
  OPUS-MT, Google and Microsoft on the same test set (FLORES+ devtest, `openlanguagedata/flores_plus` revision 4.3; see
  [eval_datasets.py](https://github.com/mozilla/translations/blob/main/pipeline/eval/eval_datasets.py)). Data:
  [db.sqlite](https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/db.sqlite), tables
  `final_evals` and `final_eval_metrics`, dataset `flores200-plus`. Dashboard:
  [mozilla.github.io/translations/final-evals](https://mozilla.github.io/translations/final-evals/). It only covers
  English-centric directions. It is the one source that scores several of these candidates on the same set.
- **[unverified]** marks claims I could not check against a primary source.

## Comparison table

Quality columns use different test sets and metrics; only compare numbers within the same source. "Ours" = how many
of our 14 languages the model covers.

| Model | Params | Ours | Directions | License | Browser artifacts today (download) | Reported quality (source) | Fits ≤150 MB? |
|---|---|---|---|---|---|---|---|
| **versorMT-EU10** (baseline) | 45M | 9 (no ar, ja, ko, vi, zh) | any-to-any, 90 dirs | **Custom** Software Mansion AI License v1.0 (free non-commercial) | runntime int8 safetensors 68.9 MB; WebGPU via `runntime` ([tree](https://huggingface.co/software-mansion/versorMT-EU10/tree/main)) | FLORES-200 avg over 90 dirs: chrF 52.9, COMET-22 83.8; NLLB-600M on the same dirs 53.1 / 84.9 ([card](https://huggingface.co/software-mansion/versorMT-EU10)) | yes |
| **Firefox / Bergamot** (Mozilla) | 17-59M per direction | **14 (all 26 en<->X directions shipped)** | English-pivot (one model per direction) | MPL-2.0 (repo license, [firefox-translations-models](https://github.com/mozilla/firefox-translations-models), [translations](https://github.com/mozilla/translations)) | Marian intgemm8 binaries, 17.1-59.5 MB uncompressed per direction, served gzipped ([registry JSON](https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/models.json)). Runs in WASM (CPU) via bergamot-translator. No ONNX, no WebGPU. | Mozilla FLORES+ eval, avg over our 26 directions: chrF 58.3, COMET-22 0.867 (vs NLLB-600M 54.8 / 0.854; Google 61.5 / 0.895) ([db](https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/db.sqlite)). Per-direction table below. | **yes**: ≤60 MB per direction, ≤~120 MB for a pivoted pair |
| **OPUS-MT / Marian** (Helsinki-NLP), per-pair | ~75M **[unverified]** | 14 via a mix of pairs, but gaps in ONNX builds (below) | per pair, English-centric | Varies per repo: CC-BY-4.0 ([en-de card](https://huggingface.co/Helsinki-NLP/opus-mt-en-de)), Apache-2.0 ([mul-en](https://huggingface.co/Helsinki-NLP/opus-mt-mul-en)) | Xenova ONNX, transformers.js. en-de int8 ("quantized"): encoder 49.4 + merged decoder 56.7 = ~106 MB; q4f16 70.8 + 75.1 = ~146 MB ([tree](https://huggingface.co/Xenova/opus-mt-en-de/tree/main/onnx)) | Mozilla FLORES+ eval over the 20 of our directions that have an OPUS-MT model: chrF 55.8, COMET-22 0.844. Card for en-de: newstest2019 BLEU 40.9, chrF 0.654 ([card](https://huggingface.co/Helsinki-NLP/opus-mt-en-de)) | yes, per direction |
| OPUS-MT `mul-en` / `en-mul` | ~77M **[unverified]** | most (en-mul needs a `>>xxx<<` target token) | many-to-English / English-to-many | Apache-2.0 ([mul-en](https://huggingface.co/Helsinki-NLP/opus-mt-mul-en)) | Xenova ONNX: int8 52.5 + 59.8 = ~112 MB each direction ([mul-en tree](https://huggingface.co/Xenova/opus-mt-mul-en/tree/main/onnx), [en-mul tree](https://huggingface.co/Xenova/opus-mt-en-mul/tree/main/onnx)) | Card lists Tatoeba scores per language; I did not tabulate them. Not in Mozilla's eval. | yes (both ~225 MB) |
| **NLLB-200-distilled-600M** (Meta) | 615M | 14 | any-to-any, 200 langs | **CC-BY-NC-4.0**; card says "not released for production deployment" ([card](https://huggingface.co/facebook/nllb-200-distilled-600M)) | Xenova ONNX, transformers.js (WebGPU possible). int8 ("quantized"): 419.1 + 475.5 = ~895 MB; q4f16: 612.3 + 641.6 = ~1.25 GB ([tree](https://huggingface.co/Xenova/nllb-200-distilled-600M/tree/main/onnx)) | Meta metrics.csv, FLORES-200 chrF++: avg en->X over our 13 = 48.5, X->en = 58.6 ([metrics.csv](https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_600m/metrics.csv)). Mozilla FLORES+: chrF 54.8, COMET-22 0.854 | no |
| M2M-100 418M (Meta) | 418M | 14 | any-to-any, 100 langs | MIT ([tree](https://huggingface.co/facebook/m2m100_418M)) | Xenova ONNX, transformers.js. int8: 287.9 + 344.1 = ~632 MB; q4f16: 349.9 + 379.2 = ~729 MB ([tree](https://huggingface.co/Xenova/m2m100_418M/tree/main/onnx)) | Not on card | no |
| SMaLL-100 | 0.3B (card) | 14 | any-to-any, 100+ langs | MIT ([card](https://huggingface.co/alirezamsh/small100)) | Official repo has an fp32 `model.onnx` 1.86 GB; community int8 ONNX exists (e.g. [R4kSo1997/small100-onnx-int8_v2](https://huggingface.co/R4kSo1997/small100-onnx-int8_v2)), not checked. Needs a custom tokenizer (card). | Card: "comparable results to M2M-100 (1.2B)", "3.6x smaller and 4.3x faster" ([card](https://huggingface.co/alirezamsh/small100), [arXiv 2210.11621](https://arxiv.org/abs/2210.11621)) | no (int8 likely 300+ MB **[unverified]**) |
| MADLAD-400 3B-MT (Google) | 2.94B | 14 | any-to-any, 400+ langs | Apache-2.0 | GGUF q2k 965 MB in the official repo ([tree](https://huggingface.co/google/madlad400-3b-mt/tree/main)); several community ONNX ports | not checked | no |
| SeamlessM4T v2 large (text-to-text) | 2.3B | 14 | any-to-any | **CC-BY-NC-4.0** ([tree](https://huggingface.co/facebook/seamless-m4t-v2-large)) | none checked; checkpoints 9-11 GB | not checked | no |
| TranslateGemma 4B (Google, Jan 2026) | 4.3B | 55 langs (WMT24++); list not on card, so per-language coverage **[unverified]** | any-to-any via prompt | Gemma terms (commercial use allowed, gated, prohibited-use policy) ([card](https://huggingface.co/google/translategemma-4b-it)) | [onnx-community text-only ONNX](https://huggingface.co/onnx-community/translategemma-text-4b-it-ONNX/tree/main/onnx): q4f16 ~2.7 GB | WMT24++ (55 langs) MetricX 5.32, COMET 81.6 ([card](https://huggingface.co/google/translategemma-4b-it)); [arXiv 2601.09012](https://arxiv.org/abs/2601.09012) | no |
| **Hy-MT3-1.8B** (Tencent, Nov 2026) | 1.79B | 14 (102 langs) | prompt-based; card does not say any-to-any vs pivot | **Apache-2.0** ([LICENSE.txt](https://huggingface.co/tencent/Hy-MT3-1.8B/blob/main/LICENSE.txt)) | Community transformers.js ONNX q4f16 ~1.07 GB ([konstbet](https://huggingface.co/konstbet/Hy-MT3-1.8B-ONNX/tree/main/onnx), [ryusei-46 WebGPU](https://huggingface.co/ryusei-46/Hy-MT3-1.8B-ONNX-WebGPU/tree/main/onnx)); official GGUF Q4_K_M 1.35 GB ([tree](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/tree/main)) | No numbers for 1.8B in card text, only a chart image and a claim it beats Microsoft Translator ([card](https://huggingface.co/tencent/Hy-MT3-1.8B)) | no |
| Hy-MT2-1.8B / HY-MT1.5-1.8B (Tencent) | ~1.8B | 13 (no el) | prompt-based | Hy-MT2: Apache-2.0 ([card](https://huggingface.co/tencent/Hy-MT2-1.8B)). **HY-MT1.5: Tencent HY Community License, which excludes the EU, UK and South Korea** ([License.txt](https://huggingface.co/tencent/HY-MT1.5-1.8B/blob/main/License.txt)) | 1.25-bit GGUF 461.9 MB ([Hy-MT2](https://huggingface.co/tencent/Hy-MT2-1.8B-1.25Bit-GGUF/tree/main)); card claims 1.5x speed for it. HY-MT1.5 ONNX q4f16 ~1.23 GB ([onnx-community](https://huggingface.co/onnx-community/HY-MT1.5-1.8B-ONNX/tree/main/onnx)) | Card: no numbers for 1.8B in text ([Hy-MT2 card](https://huggingface.co/tencent/Hy-MT2-1.8B)) | no (1.25-bit GGUF needs llama.cpp/wasm, not ORT) |
| Hunyuan-MT-7B, Seed-X-PPO-7B | 7-8B | Seed-X: 13 (no el) per card metadata | prompt-based | Hunyuan-MT-7B: Tencent license **[unverified terms]**; Seed-X: OpenMDW ([card](https://huggingface.co/ByteDance-Seed/Seed-X-PPO-7B)) | none usable | not checked | no |
| Tower+ 2B / TowerInstruct 7B (Unbabel) | 2.6B / 6.7B | TowerInstruct: 10 langs **[unverified list]** | prompt-based | **CC-BY-NC-SA-4.0** (Tower+ 2B), **CC-BY-NC-4.0** (TowerInstruct) ([Tower+ 2B](https://huggingface.co/Unbabel/Tower-Plus-2B)) | none | not checked | no |
| EuroLLM-1.7B-Instruct | 1.66B | 13 (no vi) | prompt-based | Apache-2.0 ([card](https://huggingface.co/utter-project/EuroLLM-1.7B-Instruct)) | community ONNX only (e.g. [keisuke-miyako int4](https://huggingface.co/keisuke-miyako/EuroLLM-1.7B-Instruct-onnx-int4)), size not checked | Card: FLORES-200 avg 86.89 (metric unnamed, probably COMET), WMT-24 79.32 ([card](https://huggingface.co/utter-project/EuroLLM-1.7B-Instruct)) | no (~1 GB at 4-bit **[unverified]**) |
| LMT-60-0.6B (NiuTrans, Nov 2025) | 0.75B (Qwen3-0.6B base) | 14 (60 langs) | **Chinese-English-centric**, 234 dirs | Apache-2.0 ([card](https://huggingface.co/NiuTrans/LMT-60-0.6B)) | none; same arch as [onnx-community/Qwen3-0.6B-ONNX](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/tree/main/onnx), whose q4f16 is 569.8 MB | 0.6B numbers not on card ([arXiv 2511.07003](https://arxiv.org/abs/2511.07003)) | no |
| MiLMMT-46-1B (Xiaomi, Aug 2026) | 1.0B (Gemma-3-1B base) | 14 (46 langs) | prompt-based, likely any-to-any (card does not say) | Gemma terms ([card](https://huggingface.co/xiaomi-research/MiLMMT-46-1B-v1.0)) | none; Gemma-3-1B ONNX q4f16 is 763 MB ([onnx-community](https://huggingface.co/onnx-community/gemma-3-1b-it-ONNX/tree/main/onnx)) | only a chart image on card ([arXiv 2608.10812](https://arxiv.org/abs/2608.10812)) | no |
| Aya (Cohere) | tiny-aya 3.3B; aya-expanse 8B; North-Small-Translate 218B | | prompt-based | **CC-BY-NC-4.0** ([tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global), [North-Small-Translate](https://huggingface.co/CohereLabs/North-Small-Translate-1.0)) | none | not checked | no |
| Qwen3-0.6B (general LLM, prompted) | 0.6B | 14 | prompt-based | Apache-2.0 | onnx-community, transformers.js: q4f16 569.8 MB; WebGPU int4 543.3 MB ([tree](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/tree/main)) | no MT numbers | no |
| **Chrome Translator API** | n/a (browser-managed) | **14** (Chrome's list has all of them) | pairs of listed languages; check with `availability()` | n/a | zero download for the page; Chrome fetches language packs on first use | none published | n/a |

Not covered because they serve only one or two of our languages: LFM2-350M-ENJP-MT (en/ja, LFM license), PLaMo-3-translate
and CAT-Translate (ja/en), sarvam-translate (Indic).

### Bergamot vs NLLB-600M vs OPUS-MT, same test set

Mozilla FLORES+ eval ([db.sqlite](https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/db.sqlite),
dataset `flores200-plus`). Bergamot row = the model the [registry](https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/models.json)
marks as released (Desktop where Desktop and Android differ). Size = uncompressed model file from the registry. "—" =
no OPUS-MT model in Mozilla's eval for that direction.

| Dir | Bergamot arch / MB | Bergamot chrF / COMET-22 | NLLB-600M | OPUS-MT | Google |
|---|---|---|---|---|---|
| en-ar | base-memory / 31.6 | 61.3 / .860 | 53.9 / .836 | 54.5 / .833 | 62.0 / .890 |
| ar-en | base-memory / 31.6 | 64.8 / .860 | 62.9 / .856 | 61.2 / .844 | 69.4 / .887 |
| en-de | base-memory / 31.6 | 65.9 / .867 | 59.9 / .843 | 63.6 / .847 | 67.5 / .893 |
| de-en | base-memory / 31.6 | 67.4 / .881 | 65.9 / .880 | 66.7 / .883 | 70.4 / .900 |
| en-el | tiny / 17.1 | 53.7 / .872 | 49.5 / .862 | 51.3 / .863 | 57.7 / .907 |
| el-en | tiny / 17.1 | 59.4 / .855 | 59.8 / .862 | — | 66.2 / .888 |
| en-es | base-memory / 31.6 | 56.1 / .854 | 54.2 / .850 | 55.2 / .850 | 58.1 / .879 |
| es-en | base-memory / 31.6 | 58.1 / .857 | 58.7 / .861 | 58.4 / .860 | 62.2 / .880 |
| en-fr | base-memory / 31.6 | 70.8 / .865 | 67.1 / .859 | 69.9 / .862 | 71.1 / .894 |
| fr-en | base-memory / 31.6 | 68.1 / .886 | 66.3 / .880 | 66.9 / .883 | 71.1 / .899 |
| en-it | base-memory / 31.6 | 59.1 / .866 | 56.3 / .860 | 57.6 / .852 | 62.6 / .902 |
| it-en | base-memory / 31.6 | 60.9 / .869 | 60.8 / .868 | 60.0 / .866 | 65.2 / .889 |
| en-ja | base-memory / 43.8 | 39.6 / .900 | 27.3 / .844 | — | 45.1 / .928 |
| ja-en | base / 59.5 | 56.4 / .862 | 52.1 / .851 | 48.9 / .826 | 59.3 / .888 |
| en-ko | base / 59.5 | 37.0 / .865 | 32.0 / .862 | — | 38.4 / .911 |
| ko-en | base / 59.5 | 57.5 / .864 | 54.1 / .854 | 50.0 / .827 | 60.8 / .891 |
| en-nl | base-memory / 31.6 | 58.4 / .865 | 55.1 / .851 | 56.9 / .850 | 60.0 / .894 |
| nl-en | base-memory / 31.6 | 59.3 / .866 | 58.4 / .862 | 58.2 / .862 | 61.2 / .880 |
| en-pl | base-memory / 31.6 | 52.2 / .868 | 46.6 / .836 | — | 55.1 / .912 |
| pl-en | base-memory / 31.6 | 56.9 / .847 | 55.9 / .841 | 55.4 / .838 | 61.6 / .872 |
| en-pt | base-memory / 31.6 | 72.0 / .889 | 67.7 / .878 | — | 70.8 / .907 |
| pt-en | base-memory / 31.6 | 71.2 / .887 | 70.0 / .887 | — | 73.7 / .902 |
| en-vi | base-memory / 31.6 | 60.5 / .871 | 55.2 / .858 | 45.7 / .758 | 61.3 / .907 |
| vi-en | tiny / 17.1 | 59.1 / .849 | 59.4 / .857 | 52.9 / .816 | 64.0 / .884 |
| en-zh | base-memory / 43.8 | 33.1 / .863 | 22.3 / .760 | 29.3 / .824 | 43.0 / .901 |
| zh-en | base / 59.5 | 58.1 / .861 | 54.1 / n/a | 53.8 / .844 | 60.2 / .879 |
| **avg** | | **58.3 / .867** (26) | 54.8 / .854 (26; 25 for COMET) | 55.8 / .844 (20) | 61.5 / .895 (26) |

Bergamot beats NLLB-600M on chrF in 23 of 26 directions (it loses el-en, es-en, vi-en by under 1 chrF). The largest
gaps favour Bergamot on en->ja/ko/zh, where NLLB-600M is weak. NLLB's own metrics.csv agrees on that: en->ja 23.6, en->zh
19.6 chrF++ ([metrics.csv](https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_600m/metrics.csv)).

## Notes per candidate

**Firefox / Bergamot.** The old `mozilla/firefox-translations-models` repo is archived. Models now live in Google Cloud
Storage, listed in the [registry JSON](https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/models.json)
with path, uncompressed size, hash, parameter count and FLORES+ metrics per direction. Each direction needs three files:
model (`*.intgemm.alphas.bin.gz`), SentencePiece vocab, and a lexical shortlist. Sizes: tiny 17.1 MB, base-memory 31.6
MB (43.8 for CJK), base 59.5 MB. Runtime is Marian compiled to WASM (`inference/wasm` in
[mozilla/translations](https://github.com/mozilla/translations/tree/main/inference/wasm)); the standalone npm package
`@browsermt/bergamot-translator` was last published as 0.4.9 in 2022
([npm](https://registry.npmjs.org/@browsermt/bergamot-translator)). Running on the CPU is a plus here: it does not compete
with the transcription kernels for the GPU. X->Y between two non-English languages takes two hops through English, as
Firefox does.

The student architectures are small transformer encoders (6 layers, dim 256/384/512) with an SSRU recurrent decoder (2
or 4 layers) ([student.base-memory.yml](https://github.com/mozilla/translations/blob/main/pipeline/train/configs/model/student.base-memory.yml),
[student.base.yml](https://github.com/mozilla/translations/blob/main/pipeline/train/configs/model/student.base.yml),
[student.tiny.yml](https://github.com/mozilla/translations/blob/main/pipeline/train/configs/model/student.tiny.yml)).
The un-quantized Marian `.npz` checkpoints are public. For example, the released en-de student is 125 MB fp32:
`models/en-de/retrain_hr_fix_names_SCgGhxUPQ2WAECHLRtzrMg/student-finetuned/final.model.npz.best-chrf.npz` in the same
bucket (artifact URLs are in the `artifacts` table of the db).

**OPUS-MT.** Xenova has transformers.js ONNX builds for 76 OPUS-MT repos
([search](https://huggingface.co/models?author=Xenova&search=opus-mt)). For our languages it has en->{ar, de, es, fr,
it, nl, vi, zh, ROMANCE (covers pt), mul} and {ar, de, es, fr, it, ja, ko, nl, pl, vi, zh, ROMANCE, mul}->en. Missing:
en->el, en->ja (only `en-jap`, Bible data), en->ko, en->pl, el->en. Helsinki-NLP has PyTorch models for several of the
gaps (`opus-mt-en-el`, `opus-mt-tc-big-en-el`, `opus-mt-tc-big-el-en`, `opus-mt-tc-big-en-ko`, `opus-mt-tc-big-en-pt`,
`opus-tatoeba-en-ja`; [Helsinki-NLP models](https://huggingface.co/Helsinki-NLP)). On Mozilla's FLORES+ eval, OPUS-MT
trails Bergamot on chrF in 19 of the 20 directions it covers (es-en is the exception, 58.4 vs 58.1), and it is about 3x
the download per direction.

**NLLB-200-distilled-600M.** Best coverage (any-to-any). Too big: the int8 ONNX is ~895 MB because the 256k-token shared
embedding dominates. CC-BY-NC, and the card says it is a research model, not for production. Max input 512 tokens
([card](https://huggingface.co/facebook/nllb-200-distilled-600M)). On the versorMT card, NLLB-600M takes 1,954 ms per
sentence on a laptop CPU in fp32 PyTorch, against 128 ms for versorMT
([versorMT card](https://huggingface.co/software-mansion/versorMT-EU10)).

**versorMT-EU10.** The only small any-to-any model, but it lacks 5 of our languages (ar, ja, ko, vi, zh). Its card
compares only against NLLB-600M on the 90 EU10 directions, so its numbers cannot be put next to the Mozilla table.

**LLM-based MT (TranslateGemma, Hy-MT, EuroLLM, Tower, Seed-X, LMT, MiLMMT, Qwen).** None fits the budget. The smallest
MT-tuned decoder-only model with good coverage is LMT-60-0.6B, and a 4-bit Qwen3-0.6B-sized ONNX is already ~570 MB.
Hy-MT3-1.8B (Apache-2.0, 102 languages) is the most interesting of the 2026 releases, but it is ~1.07 GB at q4f16. The
official 462 MB 1.25-bit GGUF would need a llama.cpp WASM runtime rather than onnxruntime-web. Prompted LLMs also cost
more per sentence: every output token is a full decoder step over ~1-2B parameters, against ~10-30M decoder parameters
for a Bergamot student (`decoderParameters` in the registry).

## Chrome built-in Translator API

- **Where it runs:** Chrome 138+ desktop. Edge 148. Not Firefox or Safari
  ([MDN browser-compat-data](https://github.com/mdn/browser-compat-data/blob/main/api/Translator.json)). BCD lists Chrome
  Android 161 "on eligible devices", but Chrome's own docs page says the API doesn't work on mobile devices
  ([developer.chrome.com](https://developer.chrome.com/docs/ai/translator-api)). BCD also notes possible geographic
  restrictions.
- **Languages:** Chrome's list has 39 codes, including all 14 of ours (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt,
  vi, zh, plus zh-Hant) ([docs](https://developer.chrome.com/docs/ai/translator-api)). The docs say the list may change.
  Probe each pair with `Translator.availability({sourceLanguage, targetLanguage})`; I did not find a statement on
  whether non-English pairs are direct or pivoted.
- **API:** `Translator.availability()`, `Translator.create({sourceLanguage, targetLanguage, monitor})` (with
  `downloadprogress` events), `translator.translate(text)`, `translator.translateStreaming(text)`.
- **Constraints:** not available in Web Workers. Top-level window and same-origin iframes only, unless the iframe has
  `allow="translator"`. Secure context. Check for user activation before `create()` when a pack has to be downloaded.
  Availability reports `downloadable` for every pair until a site creates a translator for it (privacy)
  ([docs](https://developer.chrome.com/docs/ai/translator-api), [MDN](https://developer.mozilla.org/en-US/docs/Web/API/Translator)).
- **Quality:** Google publishes no numbers for the on-device models.

## Quant / port targets

| Target | Why | Effort |
|---|---|---|
| Bergamot students → ONNX or the app's own WebGPU kernels | Best quality/size in the table, MPL-2.0, all 26 directions; would run on the existing ORT/WebGPU stack instead of a second WASM runtime | Medium. No off-the-shelf converter: HF's Marian converter targets OPUS-MT transformer decoders, not SSRU. The architecture is simple (post-norm transformer encoder + SSRU decoder, configs above), and `.npz` weights are public. Or skip conversion and run the Bergamot WASM build in a worker. |
| OPUS-MT gaps (`opus-mt-tc-big-*`, `opus-mt-en-el`, `opus-tatoeba-en-ja`) | Fill missing ONNX directions | Low. Standard Marian; `optimum` / transformers.js `scripts/convert.py` handle it. tc-big models are larger, sizes not checked. |
| NLLB-600M with the vocab pruned to our 14 languages | Any-to-any in one model | Medium. The 256k×1024 shared embedding is ~262M of the 615M params; pruning it, then int8, might land near 400 MB **[unverified estimate]**. Still over budget, and still CC-BY-NC. |
| LMT-60-0.6B, MiLMMT-46-1B, Hy-MT3-1.8B | 2025-26 MT-tuned LLMs with full coverage and permissive or Gemma licenses | Medium-high. Decoder-only export with KV cache (onnxruntime-genai builder or the onnx-community/transformers.js export path; Qwen3 and Gemma3 are already supported). The result is 0.57-1.07 GB at 4-bit, over budget. |

## Recommendation

**(a) Best quality within ~150 MB covering most of our 14: Bergamot (Firefox Translations) models.** They are the only
small option covering all 14 languages. Each direction is 17-60 MB uncompressed. In Mozilla's FLORES+ eval they average
chrF 58.3 / COMET-22 0.867 over our 26 directions, ahead of NLLB-600M (54.8 / 0.854) at about 1/15th the download. The
license is MPL-2.0. A session with a fixed source and target downloads at most two models (pivot through English), e.g.
ja->de = 59.5 + 31.6 MB. They run on the CPU in WASM, leaving the GPU to transcription. versorMT-EU10 is smaller as a
single any-to-any model, but it misses ar/ja/ko/vi/zh and carries a custom non-commercial license.

**(b) Zero-download option: Chrome's Translator API.** It covers all 14 languages on Chrome 138+ desktop and Edge 148.
It needs no model hosting and uses no app GPU memory. Limits: Chromium only, main thread only (no workers), a user
gesture to trigger the first language-pack download, and no published quality numbers. Use it as the first choice when
`'Translator' in self` and the pair's availability is not `unavailable`.

**(c) Prototype first:**

1. Chrome Translator API behind feature detection. It is a few dozen lines, works for the 14 languages, and gives the
   UX (per-sentence streaming, latency while transcribing) something to test against.
2. Bergamot in a Web Worker, using the WASM build from `mozilla/translations/inference/wasm` and fetching models from
   the registry on demand. Start with en<->de and en<->ja to cover base-memory and base sizes. Measure ms/sentence while
   the transcription kernels are running.
3. Only if WASM speed or the second runtime is a problem: port the SSRU student to the app's own WebGPU/ORT path. Fall
   back to OPUS-MT via ONNX for directions where that is easier.

NLLB, M2M-100 and all the LLM translators are out of budget today. Recheck Hy-MT3 / LMT-60 if a sub-300 MB 2-bit ONNX
build appears.
