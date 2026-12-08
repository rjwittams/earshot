"""Voice prints for the hearing demo clips -> app/assets/hearing/<clip>.json.
Each person's print is the duration-weighted mean WeSpeaker embedding of their phrases of 1 s or more, counting
only phrases where the caption's speaker label and the page's clustering agree (live captions misattribute some
lines). Needs data/hearing/<clip>.wav, captions.txt and <clip>.hyp.json (the page's words, see README)."""
import sys, json, collections
sys.argv = ["x"]
exec(open("scripts/hearing/resegment.py").read().split("if __name__")[0])
import soundfile as sf
NAMES = {"MR. HUANG": "Jensen Huang", "SEN. KENNEDY": "Sen. John Kennedy", "CHAIR SCOTT": "Sen. Tim Scott (chair)", "SEN. BRITT": "Sen. Katie Britt"}
CLIPS_META = {
    "kennedy": ("Senate hearing: Sen. Kennedy questions Jensen Huang", ["CHAIR SCOTT", "SEN. KENNEDY", "MR. HUANG"], "1:32:30", 3.3),
    "britt": ("Senate hearing: Sen. Britt questions Jensen Huang", ["CHAIR SCOTT", "SEN. BRITT", "MR. HUANG"], "2:14:31", 3.2),
}
prints = collections.defaultdict(list)
for name, (_, _, _, lag) in CLIPS_META.items():
    audio, _ = sf.read(f"data/hearing/{name}.wav", dtype="float32")
    words = json.load(open(f"data/hearing/{name}.hyp.json"))
    lab, cl = run(audio, words)
    _, mp = score(name, lab, words, lag)
    t0 = CLIPS[name]; tl = turns(caption_lines(), t0, t0 + 500)
    def ref(t):
        cur = None
        for ct, who, _ in tl:
            if ct - t0 <= t + lag: cur = who
            else: break
        return cur
    i = 0
    for ph in phrases(words, 0.4):
        k = lab[i]; i += len(ph)
        s, e = ph[0]["s"], ph[-1]["e"]
        if e - s < 1.0: continue
        r = collections.Counter(ref((w["s"] + w["e"]) / 2) for w in ph).most_common(1)[0][0]
        if r in NAMES and mp.get(k) == r: prints[r].append((e - s, embed(audio[int(s * 16000):int(e * 16000)])))
avg = {r: unit(sum(d * e for d, e in xs)) for r, xs in prints.items()}
for clip, (title, people, start, _) in CLIPS_META.items():
    json.dump({"title": title,
               "source": f"U.S. Senate Committee on Banking, Housing, and Urban Affairs, \"Protecting America's AI Advantage: Oversight of U.S. Export Controls\", December 3, 2026 (hearing video from {start}). U.S. government work.",
               "url": "https://www.banking.senate.gov/hearings/protecting-americas-ai-advantage-oversight-of-us-export-controls",
               "voices": [{"name": NAMES[p], "print": [round(float(x), 5) for x in avg[p]]} for p in people]},
              open(f"app/assets/hearing/{clip}.json", "w"))
    print(clip, [(NAMES[p], len(prints[p])) for p in people])
