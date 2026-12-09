#!/usr/bin/env python3
"""Fetch a corpus of podcast episodes for ad-detection work.

Reads an OPML subscription list, takes the newest few episodes of each feed and downloads their audio, one at a
time, into OUT/audio/<feed>/<episode>.<ext>. Every download is logged in OUT/manifest.jsonl with what's needed to
compare it with a later download of the same episode (dynamically inserted ads differ between fetches): the
enclosure URL, the URL it redirected to, the headers, size, hash and when it was fetched. Run it again with
--refetch to download episodes already in the manifest a second time (as fetch 2, 3, ...).

Standard library only. Feeds whose URL carries a token (private feeds) are skipped, as are those named with --skip.

    python3 podcast_corpus.py subscriptions.opml OUT --per-feed 3 --max-gb 40 --skip "Run it Red"
"""
import argparse, hashlib, json, os, re, sys, time, urllib.request, xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse, parse_qs

UA = "earshot-corpus/0.1 (podcast research)"
NS = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}


def slug(s, n=60):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n] or "x"


def private(url):
    q = parse_qs(urlparse(url).query)
    return any(k.lower() in ("token", "key", "auth", "access_token", "subscriber", "uid") for k in q) or "private" in url.lower()


def get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout)


def feeds(opml, skip):
    seen = set()
    for o in ET.parse(opml).getroot().iter("outline"):
        url, title = o.get("xmlUrl"), (o.get("text") or o.get("title") or "").strip()
        if not url:
            continue
        key = slug(title, 20)
        if private(url) or "private feed" in title.lower():
            print(f"skip (private): {title[:40]}", file=sys.stderr); continue
        if any(s.lower() in title.lower() for s in skip) or key in seen:
            print(f"skip: {title[:40]}", file=sys.stderr); continue
        seen.add(key)
        yield title, url


def episodes(feed_url, n):
    root = ET.fromstring(get(feed_url).read())
    items = []
    for it in root.iter("item"):
        enc = it.find("enclosure")
        if enc is None or not (enc.get("type", "").startswith("audio") or re.search(r"\.(mp3|m4a|aac|ogg|opus)(\?|$)", enc.get("url", ""))):
            continue
        pub = it.findtext("pubDate")
        try:
            when = parsedate_to_datetime(pub).astimezone(timezone.utc).isoformat() if pub else None
        except (TypeError, ValueError):
            when = None
        items.append({
            "guid": (it.findtext("guid") or enc.get("url")).strip(),
            "title": (it.findtext("title") or "").strip(),
            "published": when,
            "duration": it.findtext("itunes:duration", namespaces=NS),
            "url": enc.get("url"),
            "length": int(enc.get("length") or 0) or None,
            "type": enc.get("type"),
        })
    items.sort(key=lambda e: e["published"] or "", reverse=True)
    return items[:n]


def download(url, path):
    """Streams url to path (via a .part file); returns the final URL, the headers and the sha256."""
    h = hashlib.sha256()
    with get(url, timeout=120) as r, open(path + ".part", "wb") as f:
        final, headers = r.geturl(), dict(r.headers)
        while chunk := r.read(1 << 20):
            f.write(chunk); h.update(chunk)
    os.replace(path + ".part", path)
    return final, headers, h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("opml"); ap.add_argument("out")
    ap.add_argument("--per-feed", type=int, default=3)
    ap.add_argument("--max-gb", type=float, default=40)
    ap.add_argument("--skip", action="append", default=[])
    ap.add_argument("--refetch", action="store_true", help="download episodes already fetched again, as a new fetch")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "audio"), exist_ok=True)
    mpath = os.path.join(a.out, "manifest.jsonl")
    done = {}
    if os.path.exists(mpath):
        for line in open(mpath):
            r = json.loads(line); done[r["guid"]] = max(done.get(r["guid"], 0), r["fetch"])
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(a.out, "audio")) for f in fs)
    cap = a.max_gb * 1e9
    for title, furl in feeds(a.opml, a.skip):
        try:
            eps = episodes(furl, a.per_feed)
        except Exception as e:
            print(f"feed failed: {title[:40]}: {e}", file=sys.stderr); continue
        for ep in eps:
            n = done.get(ep["guid"], 0)
            if n and not a.refetch:
                continue
            if total + (ep["length"] or 100e6) > cap:
                print(f"stopping: {total / 1e9:.1f} GB, the cap is {a.max_gb} GB", file=sys.stderr); return
            ext = os.path.splitext(urlparse(ep["url"]).path)[1][:5] or ".mp3"
            rel = os.path.join("audio", slug(title), f"{slug(ep['title'], 50)}-{hashlib.sha1(ep['guid'].encode()).hexdigest()[:8]}-f{n + 1}{ext}")
            os.makedirs(os.path.dirname(os.path.join(a.out, rel)), exist_ok=True)
            t0 = time.time()
            try:
                final, headers, sha = download(ep["url"], os.path.join(a.out, rel))
            except Exception as e:
                print(f"download failed: {ep['title'][:40]}: {e}", file=sys.stderr); continue
            size = os.path.getsize(os.path.join(a.out, rel))
            total += size
            rec = {"feed": title, "feed_url": furl, **ep, "fetch": n + 1, "file": rel, "bytes": size, "sha256": sha,
                   "final_url": final, "headers": {k: v for k, v in headers.items() if k.lower() in ("etag", "last-modified", "content-length", "content-type", "x-amz-cf-pop", "via", "server")},
                   "fetched_at": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1)}
            with open(mpath, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[ep["guid"]] = n + 1
            print(f"{total / 1e9:6.1f} GB  {title[:28]:28}  {ep['title'][:50]}", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
