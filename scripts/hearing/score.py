"""Score the page's speaker labels against the hearing captions' speaker labels ("SEN. KENNEDY:" etc)."""
import json, re, sys, collections, statistics
CLIPS = {"kennedy": 5544 + 6, "britt": 8064 + 7}

def caption_lines():
    out = []
    for l in open("data/hearing/captions.txt"):
        t, text = l.split("  ", 1)
        h, m, s = map(int, t.split(":"))
        out.append((h * 3600 + m * 60 + s, text.strip()))
    return out

def turns(lines, t0, t1):
    who, out = None, []
    for t, text in lines:
        m = re.match(r"^(SEN\.|CHAIR|MR\.|MS\.)\s*([A-Z .'-]+?):", text)
        if m: who = (m[1] + " " + m[2]).replace("CHAIR SCOTT", "CHAIR SCOTT").strip()
        elif text.startswith(">>"): who = "OTHER"
        if t0 - 30 <= t <= t1 + 30: out.append((t, who, text))
    return out

norm = lambda w: re.sub(r"[^a-z0-9']", "", w.lower())
for name in sys.argv[1:]:
    t0 = CLIPS[name]
    hyp = json.load(open(f"data/hearing/{name}.hyp.json"))
    dur = max(w["e"] for w in hyp)
    tl = turns(caption_lines(), t0, t0 + dur)
    # caption delay: words that occur once in the clip in both
    cap_words = collections.defaultdict(list)
    for t, who, text in tl:
        for w in re.sub(r"^[A-Z. ]+:", "", text).split(): cap_words[norm(w)].append(t - t0)
    hyp_words = collections.defaultdict(list)
    for w in hyp: hyp_words[norm(w["t"])].append(w["s"])
    lags = [cap_words[k][0] - hyp_words[k][0] for k in hyp_words if len(k) > 5 and len(hyp_words[k]) == 1 and len(cap_words.get(k, [])) == 1]
    lag = statistics.median(lags)
    # reference speaker at a time (audio) = the caption turn active at time + lag
    def ref(t):
        cur = None
        for ct, who, _ in tl:
            if ct - t0 <= t + lag: cur = who
            else: break
        return cur
    pairs = [(w["k"], ref((w["s"] + w["e"]) / 2)) for w in hyp]
    pairs = [(k, r) for k, r in pairs if r and r != "OTHER"]
    cnt = collections.Counter(pairs)
    used, mp = set(), {}
    for (k, r), n in cnt.most_common():
        if k not in mp and r not in used: mp[k] = r; used.add(r)
    ok = sum(n for (k, r), n in cnt.items() if mp.get(k) == r)
    print(f"{name}: caption delay {lag:.1f} s (from {len(lags)} words); {ok}/{len(pairs)} words right = {100*ok/len(pairs):.1f}%")
    print("  ", dict(cnt.most_common()))

