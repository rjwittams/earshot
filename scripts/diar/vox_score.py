"""Scores vox_label.ts's speaker labels against VoxConverse's reference turns.

  python vox_score.py <vox dir> <labels dir> [--fill 1.0] [--collar 0.25]

Per recording and pooled (time-weighted):
  DER        diarization error rate (miss + false alarm + confusion over reference speech), 10 ms frames, no scoring
             within `collar` of a reference turn's edges, overlapped speech scored (one label per frame on our
             side, so overlap is partly missed by design). Our speech is the transcribed words, with gaps of up to
             `fill` s between two words of the same speaker filled in.
  confusion  the share of reference speech, where we have a label too, that went to the wrong speaker: the part
             of DER the speaker labelling is responsible for (miss and false alarm come mostly from the words)
  words      words right: each word's reference speaker is whoever speaks most of its span (words in overlap or
             outside any turn left out); our speakers mapped one-to-one to theirs to maximise the time they share
  speakers   how many we found against how many there are
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

FR = 100  # frames per second


def frames(turns, n, ids):
    m = np.zeros((len(ids), n), bool)
    for s, e, k in turns:
        m[ids[k], int(round(s * FR)):int(round(e * FR))] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vox")
    ap.add_argument("labels")
    ap.add_argument("--fill", type=float, default=1.0)
    ap.add_argument("--collar", type=float, default=0.25)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    tot = dict(ref=0, miss=0, fa=0, conf=0, confb=0, both=0, wok=0, wn=0, nref=0, nhyp=0, exact=0, recs=0)
    for path in sorted(glob.glob(f"{a.labels}/*.json")):
        rec = os.path.basename(path)[:-5]
        ref = json.load(open(f"{a.vox}/ref/{rec}.json"))
        hyp = json.load(open(path))
        n = int(np.ceil(ref["duration"] * FR)) + 1
        rid = {k: i for i, k in enumerate(sorted({t[2] for t in ref["turns"]}))}
        R = frames(ref["turns"], n, rid)
        # our turns: words, same-speaker gaps up to `fill` filled
        turns, words = [], [w for w in hyp["words"] if w[2] is not None]
        for w in words:
            if turns and turns[-1][2] == w[2] and w[0] - turns[-1][1] <= a.fill:
                turns[-1][1] = max(turns[-1][1], w[1])
            else:
                turns.append([w[0], w[1], w[2]])
        hid = {k: i for i, k in enumerate(sorted({t[2] for t in turns}))}
        H = frames(turns, n, hid) if hid else np.zeros((0, n), bool)
        # scored frames: not within the collar of a reference turn edge
        keep = np.ones(n, bool)
        c = int(round(a.collar * FR))
        for s, e, _ in ref["turns"]:
            for t in (int(round(s * FR)), int(round(e * FR))):
                keep[max(0, t - c):t + c] = False
        R, H = R[:, keep], H[:, keep]
        # optimal one-to-one map of our speakers to theirs, by shared time
        share = (H[:, None, :] & R[None, :, :]).sum(-1) if len(hid) else np.zeros((0, len(rid)))
        rows, cols = linear_sum_assignment(-share) if len(hid) else ([], [])
        mp = dict(zip(rows, cols))
        nr, nh = R.sum(0), H.sum(0)
        correct = np.zeros(R.shape[1], int)
        for h, r in mp.items():
            correct += H[h] & R[r]
        ref_t = nr.sum()
        miss = np.maximum(nr - nh, 0).sum()
        fa = np.maximum(nh - nr, 0).sum()
        conf = (np.minimum(nr, nh) - correct).sum()
        both = ((nr > 0) & (nh > 0)).sum()
        conf_both = (((nr > 0) & (nh > 0)) & (correct == 0)).sum()
        # words
        inv = {v: k for k, v in rid.items()}
        wok = wn = 0
        Rall = frames(ref["turns"], n, rid)
        for s, e, h, _ in words:
            span = Rall[:, int(round(s * FR)):max(int(round(s * FR)) + 1, int(round(e * FR)))]
            if span.shape[1] == 0 or (span.sum(0) > 1).any() or not span.any():
                continue
            wn += 1
            wok += mp.get(hid[h]) == int(span.sum(1).argmax())
        der = (miss + fa + conf) / max(ref_t, 1)
        tot["ref"] += ref_t; tot["miss"] += miss; tot["fa"] += fa; tot["conf"] += conf; tot["confb"] += conf_both; tot["both"] += both
        tot["wok"] += wok; tot["wn"] += wn; tot["nref"] += len(rid); tot["nhyp"] += len(hid); tot["exact"] += len(rid) == len(hid); tot["recs"] += 1
        if not a.quiet:
            print(f"{rec}: DER {100 * der:5.1f}%  confusion {100 * conf_both / max(both, 1):5.1f}%  words {100 * wok / max(wn, 1):5.1f}%  speakers {len(hid)}/{len(rid)}")
    t = tot
    print(f"\n{t['recs']} recordings: DER {100 * (t['miss'] + t['fa'] + t['conf']) / t['ref']:.1f}% "
          f"(miss {100 * t['miss'] / t['ref']:.1f}, false alarm {100 * t['fa'] / t['ref']:.1f}, confusion {100 * t['conf'] / t['ref']:.1f}); "
          f"confusion where both speak {100 * t['confb'] / t['both']:.1f}%; words right {100 * t['wok'] / t['wn']:.1f}% of {t['wn']}; "
          f"speakers found {t['nhyp']} of {t['nref']} (exact count in {t['exact']} recordings)")


if __name__ == "__main__":
    main()
