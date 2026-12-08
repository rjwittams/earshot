"""Prototype: phrase-level online clustering (as app/speakers.js), then a window pass inside long phrases."""
import json, re, sys, collections
import numpy as np, soundfile as sf, torch, torchaudio.compliance.kaldi as kaldi, onnxruntime as ort
exec(open("scripts/hearing/score.py").read().split("norm = lambda")[0].replace("import json, re, sys, collections, statistics", ""))
sess = ort.InferenceSession("data/diar/wespeaker/voxceleb_resnet34_LM.onnx", providers=["CPUExecutionProvider"])
def embed(a):
    f = kaldi.fbank(torch.from_numpy(a * 32768)[None], num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                    sample_frequency=16000, window_type="hamming", energy_floor=0.0)
    f = (f - f.mean(0, keepdim=True)).numpy()[None]
    e = sess.run(None, {"feats": f})[0][0]; return e / np.linalg.norm(e)
unit = lambda v: v / np.linalg.norm(v)

def phrases(words, pause):
    out = []
    for i, w in enumerate(words):
        if not out or w["s"] - words[i-1]["e"] >= pause or re.search(r"[.?!]$", words[i-1]["t"]): out.append([])
        out[-1].append(w)
    return out

def run(audio, words, pause=0.4, win=0, hop=0.5, margin=0.1, join=0.42, known=None):
    A = lambda a, b: audio[max(0, int(a * 16000)):int(b * 16000)]
    cl = [] if known is None else [{"sum": p.copy(), "n": 1000} for p in known]
    lab = [None] * len(words); idx = {id(w): i for i, w in enumerate(words)}
    last = None
    for ph in phrases(words, pause):
        s, e = ph[0]["s"], ph[-1]["e"]
        k = None
        if e - s >= 1.0:
            p = embed(A(s - 0.05, e + 0.05))
            sims = [float(p @ unit(c["sum"])) for c in cl]
            if known is not None or (sims and max(sims) >= join):
                k = int(np.argmax(sims)); cl[k]["sum"] += p; cl[k]["n"] += 1
            else:
                cl.append({"sum": p.copy(), "n": 1}); k = len(cl) - 1
        k = last if k is None else k
        for w in ph: lab[idx[id(w)]] = k
        # window pass: inside long phrases, words whose windows clearly match another speaker switch
        if win and e - s >= 2 * win and k is not None and len(cl) > 1:
            t = s
            votes = collections.defaultdict(list)
            while t + win <= e + 1e-6:
                q = embed(A(t, t + win))
                sims = np.array([float(q @ unit(c["sum"])) for c in cl])
                b = int(np.argmax(sims))
                if b != k and sims[b] - sims[k] > margin:
                    for w in ph:
                        c = (w["s"] + w["e"]) / 2
                        if t <= c < t + win: votes[idx[id(w)]].append(b)
                t += hop
            for i, v in votes.items(): lab[i] = collections.Counter(v).most_common(1)[0][0]
        if k is not None: last = lab[idx[id(ph[-1])]]
    return lab, cl

def score(name, lab, words, lag):
    t0 = CLIPS[name]; tl = turns(caption_lines(), t0, t0 + 500)
    def ref(t):
        cur = None
        for ct, who, _ in tl:
            if ct - t0 <= t + lag: cur = who
            else: break
        return cur
    pairs = [(k, ref((w["s"] + w["e"]) / 2)) for k, w in zip(lab, words)]
    pairs = [(k, r) for k, r in pairs if r and r != "OTHER"]
    cnt = collections.Counter(pairs); used, mp = set(), {}
    for (k, r), n in cnt.most_common():
        if k not in mp and r not in used: mp[k] = r; used.add(r)
    return sum(n for (k, r), n in cnt.items() if mp.get(k) == r) / len(pairs), mp

if __name__ == "__main__":
    for name, lag in (("kennedy", 3.3), ("britt", 3.2)):
        audio, _ = sf.read(f"data/hearing/{name}.wav", dtype="float32")
        words = json.load(open(f"data/hearing/{name}.hyp.json"))
        for cfg in (dict(), dict(pause=0.25), dict(win=1.5), dict(win=1.5, margin=0.05), dict(win=2.0, margin=0.1), dict(pause=0.25, win=1.5, margin=0.1)):
            lab, cl = run(audio, words, **cfg)
            acc, mp = score(name, lab, words, lag)
            print(f"{name} {cfg}: {100*acc:.1f}%  speakers={len(cl)}")
