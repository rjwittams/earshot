"""Score browser transcripts of the 28 test clips with check_onnx.py's metrics.

usage: score_browser.py results.json   (results.json: {sample_id: text}, verbatim mode, language given)
"""

import json
import sys

from check_onnx import MODEL_DIR, edit_distance, normalize


def main():
    got = json.load(open(sys.argv[1]))
    samples = json.load(open(f"{MODEL_DIR}/tests/samples.json"))["samples"]
    ok = errs = words = gerrs = gwords = 0
    for s in samples:
        text = got[s["sample_id"]].strip()
        ref = s["outputs"]["verbatim"]["transcript"]
        unit = list if s["language"] in ("zh", "ja", "ko") else str.split
        errs += edit_distance(unit(ref), unit(text))
        words += len(unit(ref))
        gt = normalize(s["reference"])
        gerrs += edit_distance(unit(gt), unit(normalize(text)))
        gwords += len(unit(gt))
        ok += text == ref
    print(f"{ok}/{len(samples)} exact, vs fp32 output: {100 * errs / words:.2f}%, vs human reference (normalized): {100 * gerrs / gwords:.2f}%")


if __name__ == "__main__":
    main()
