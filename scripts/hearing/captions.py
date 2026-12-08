"""Collapse the hearing's roll-up WebVTT captions (data/hearing/vtt/) into one timed line each: captions.txt."""
import glob, re
cues = []
for f in sorted(glob.glob("data/hearing/vtt/*.vtt")):
    for b in open(f).read().split("\n\n"):
        m = re.match(r"(\d+):(\d+):([\d.]+) -->", b.strip())
        lines = b.strip().split("\n")[1:]
        if m and lines: cues.append((int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), lines[-1].strip()))
out, cur, t0 = [], None, None
for t, l in cues:  # a roll-up line grows cue by cue; keep it once, at the time it first appeared
    if cur is not None and l.startswith(cur): cur = l; continue
    if cur and (not out or out[-1][1] != cur): out.append((t0, cur))
    cur, t0 = l, t
if cur: out.append((t0, cur))
with open("data/hearing/captions.txt", "w") as f:
    for t, l in out: f.write(f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}  {l}\n")
