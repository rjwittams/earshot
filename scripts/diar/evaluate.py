"""Speaker-separability of pooled ASR encoder layers vs a WeSpeaker baseline, within each recording.

  .venv/bin/python scripts/diar/evaluate.py data/diar/emb.npz

Metrics (all computed within recordings only, i.e. the diarization setting):
  EER / AUC   same- vs different-speaker cosine scores over all segment pairs of the same recording
  clu         agglomerative clustering (cosine, average linkage, oracle #speakers) per recording; Hungarian-mapped
              duration-weighted segment accuracy (1 - speaker-confusion share), pooled over recordings
Variants: raw, ms (= minus per-recording mean, then L2 norm), lda (ms -> shrinkage LDA trained on the other half
of the recordings, 2-fold, no shared recordings/speaker labels).
"""

import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score, roc_curve


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2


def mean_sub(x, rec):
    x = x.copy()
    for r in np.unique(rec):
        m = rec == r
        x[m] -= x[m].mean(0)
    return l2(x)


def evaluate(x, rec, spk, dur):
    x = l2(x.astype(np.float64))
    ys, ss = [], []
    ok = tot = 0.0
    for r in np.unique(rec):
        m = np.where(rec == r)[0]
        xr, sr, dr = x[m], spk[m], dur[m]
        iu = np.triu_indices(len(m), 1)
        ss.append((xr @ xr.T)[iu])
        ys.append((sr[:, None] == sr[None, :])[iu])
        labs = np.unique(sr)
        pred = AgglomerativeClustering(n_clusters=len(labs), metric="cosine", linkage="average").fit_predict(xr)
        c = np.zeros((len(labs), len(labs)))
        for j, l in enumerate(labs):
            for k in range(len(labs)):
                c[j, k] = dr[(sr == l) & (pred == k)].sum()
        a, b = linear_sum_assignment(-c)
        ok += c[a, b].sum()
        tot += dr.sum()
    y, s = np.concatenate(ys), np.concatenate(ss)
    return dict(eer=eer(y, s), auc=roc_auc_score(y, s), clu=ok / tot)


def lda_2fold(x, rec, spk, dims):
    recs = np.unique(rec)
    fold = np.isin(rec, recs[::2])
    out = np.zeros((len(x), dims))
    lab = np.char.add(np.char.add(rec, "/"), spk)
    for tr in (fold, ~fold):
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=dims)
        lda.fit(x[tr], lab[tr])
        out[~tr] = lda.transform(x[~tr])
    return out


def fmt(name, r):
    return f"{name:<28} EER {r['eer'] * 100:5.1f}%  AUC {r['auc']:.3f}  clu {r['clu'] * 100:5.1f}%"


def main():
    d = np.load(sys.argv[1] if len(sys.argv) > 1 else "data/diar/emb.npz")
    rec, spk, dur = d["rec"], d["spk"], d["dur"]
    mean, std = d["enc_mean"].astype(np.float64), d["enc_std"].astype(np.float64)
    L = mean.shape[1]
    n_spk = len({(a, b) for a, b in zip(rec, spk)})
    print(f"{len(np.unique(rec))} recordings, {n_spk} speakers, {len(rec)} segments, "
          f"{dur.sum() / 3600:.2f} h, seg dur median {np.median(dur):.1f} s")
    # chance level for clustering: everything in the biggest speaker's cluster
    big = sum(max(dur[(rec == r) & (spk == s)].sum() for s in np.unique(spk[rec == r])) for r in np.unique(rec))
    print(f"majority-speaker baseline clu {big / dur.sum() * 100:.1f}%\n")

    res = {}
    print("layer  (0 = subsampler)        raw mean | mean+ms | mean+std raw | mean+std ms")
    for i in range(L):
        a = evaluate(mean[:, i], rec, spk, dur)
        b = evaluate(mean_sub(mean[:, i], rec), rec, spk, dur)
        ms = np.concatenate([mean[:, i], std[:, i]], 1)
        ms = (ms - ms.mean(0)) / ms.std(0).clip(1e-6)  # put mean and std parts on one scale
        c = evaluate(ms, rec, spk, dur)
        e = evaluate(mean_sub(ms, rec), rec, spk, dur)
        res[i] = (a, b, c, e)
        print(f"L{i:<3} " + " | ".join(f"{r['eer'] * 100:4.1f}% {r['auc']:.3f} {r['clu'] * 100:4.1f}%" for r in (a, b, c, e)),
              flush=True)

    print("\nbaseline WeSpeaker ResNet34-LM (256-d)")
    w = d["wespeaker"].astype(np.float64)
    print(fmt("  raw", evaluate(w, rec, spk, dur)))
    print(fmt("  minus rec mean", evaluate(mean_sub(w, rec), rec, spk, dur)))

    best = sorted(range(L), key=lambda i: res[i][1]["eer"])[:3]
    print(f"\nLDA (2-fold over recordings) on best layers by ms-EER: {[f'L{i}' for i in best]}")
    for i in best:
        for feat, x in (("mean", mean[:, i]), ("mean+std", np.concatenate([mean[:, i], std[:, i]], 1))):
            x = (x - x.mean(0)) / x.std(0).clip(1e-6)
            x = mean_sub(x, rec)
            for dims in (32, 64, 128):
                z = lda_2fold(x, rec, spk, dims)
                print(fmt(f"  L{i} {feat} lda{dims}", evaluate(mean_sub(z, rec), rec, spk, dur)), flush=True)
    # concat of a few layers
    x = np.concatenate([mean[:, i] for i in best], 1)
    x = mean_sub((x - x.mean(0)) / x.std(0).clip(1e-6), rec)
    print(fmt(f"  concat {best} lda128", evaluate(mean_sub(lda_2fold(x, rec, spk, 128), rec), rec, spk, dur)))
    z = lda_2fold(mean_sub(w, rec), rec, spk, 128)
    print(fmt("  WeSpeaker ms lda128", evaluate(mean_sub(z, rec), rec, spk, dur)))

    # by segment duration (best layer + lda vs wespeaker)
    i = best[0]
    x = mean_sub((mean[:, i] - mean[:, i].mean(0)) / mean[:, i].std(0).clip(1e-6), rec)
    z = mean_sub(lda_2fold(x, rec, spk, 64), rec)
    wm = mean_sub(w, rec)
    print(f"\nEER by min segment duration in pair (L{i} mean lda64 vs WeSpeaker ms)")
    for lo, hi in ((1, 2), (2, 4), (4, 10.1)):
        for name, e in ((f"L{i}", z), ("wespeaker", wm)):
            ys, ss = [], []
            for r in np.unique(rec):
                m = np.where(rec == r)[0]
                iu = np.triu_indices(len(m), 1)
                dmin = np.minimum(dur[m][:, None], dur[m][None, :])[iu]
                sel = (dmin >= lo) & (dmin < hi)
                ss.append((l2(e[m]) @ l2(e[m]).T)[iu][sel])
                ys.append((spk[m][:, None] == spk[m][None, :])[iu][sel])
            y, s = np.concatenate(ys), np.concatenate(ss)
            print(f"  {lo}-{hi:g}s {name:<10} pairs {len(y):6d}  EER {eer(y, s) * 100:5.1f}%  AUC {roc_auc_score(y, s):.3f}")


if __name__ == "__main__":
    main()
