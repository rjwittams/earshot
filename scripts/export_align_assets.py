"""CTC tokenizer asset for the browser, plus fixtures to test the JS word alignment against transformers."""

import json
import os

import soundfile as sf
import torch
from transformers import AutoProcessor

from wrappers import MODEL_DIR, load_model

CLIPS = [
    "en_us-1671__row_000110", "en_us-1852__row_000300", "fr_fr-1735__row_000425", "de_de-1919__row_000298",
    "ja_jp-1744__row_000641", "cmn_hans_cn-1759__row_000709", "ar_eg-1672__row_000408", "ko_kr-1679__row_000071",
    "vi_vn-1675__row_000005", "el_gr-1716__row_000235",
]


def main():
    tok = json.load(open(f"{MODEL_DIR}/alignment_tokenizer/tokenizer.json"))
    vocab = tok["model"]["vocab"]
    merges = [" ".join(m) if isinstance(m, list) else m for m in tok["model"]["merges"]]
    json.dump({"vocab": vocab, "merges": merges, "blank": vocab["▁"]}, open("app/assets/ctc_tokenizer.json", "w"), ensure_ascii=False)
    print("ctc tokenizer", os.path.getsize("app/assets/ctc_tokenizer.json") // 1024, "KB")

    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    proc.feature_extractor.dither = 0.0
    model = load_model()
    samples = {s["sample_id"]: s for s in json.load(open(f"{MODEL_DIR}/tests/samples.json"))["samples"]}
    fixtures = []
    for clip in CLIPS:
        s = samples[clip]
        lang = s["language"]
        a, sr = sf.read(f"{MODEL_DIR}/tests/{s['audio']}", dtype="float32")
        inp = proc.apply_transcription_request(a, language=lang)
        with torch.no_grad():
            out = model.generate(**inp, return_alignment_logits=True)
        seq = out.sequences[0].tolist()
        text = proc.decode(out.sequences, skip_special_tokens=True)[0]
        mask = inp["attention_mask"]
        words, labels, _ = proc._alignment_targets(text, lang)
        n = int(mask.sum())
        S = -(-n // 8)
        lp = out.alignment_logits.word_timestamp_logits[0, :S].float().log_softmax(-1)
        blank = vocab["▁"]
        ctc = lp[:, labels + [blank]]
        boundary = torch.nn.functional.logsigmoid(out.alignment_logits.word_boundary_logits[0, :n].float())
        timed = proc.align_word_timestamps(text, out.alignment_logits, mask, language=lang)
        fixtures.append({
            "id": clip, "language": lang, "text": text,
            "tokens": [t for t in seq[6:] if t not in (3,)],
            "words": [[w, l] for w, l in words],
            "frames": n,
            "ctc": [round(v, 5) for v in ctc.flatten().tolist()], "ctc_shape": list(ctc.shape),
            "boundary": [round(v, 5) for v in boundary.flatten().tolist()],
            "expected": [[c["text"], *c["timestamp"]] for c in timed["chunks"]],
            "error": timed["alignment_error"],
        })
        print(clip, len(words), "words", timed["alignment_error"])
    json.dump(fixtures, open("tests/fixtures/align.json", "w"), ensure_ascii=False)
    print("fixtures", os.path.getsize("tests/fixtures/align.json") // 1024, "KB")


if __name__ == "__main__":
    main()
