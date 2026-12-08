#!/bin/sh
# The two Senate hearing demo clips (U.S. government works): Senate Banking Committee, "Protecting America's AI
# Advantage: Oversight of U.S. Export Controls", December 3, 2026, recording banking120326. Downloads the caption
# track (~5 MB) and only the 12 s video segments the clips need (~80 MB), into data/hearing/ (not committed).
set -e
B=https://www-senate-gov-media-srs.akamaized.net/hls/live/2036799/banking/banking120326/master
D=data/hearing
mkdir -p $D/vtt $D/ts
curl -s -A "Mozilla/5.0" $B/text_1.m3u8 -o $D/text_1.m3u8
grep vtt $D/text_1.m3u8 | xargs -P 16 -I{} curl -s -A "Mozilla/5.0" -o $D/vtt/{} $B/{}
{ seq 463 502; seq 673 708; } | xargs -P 8 -I{} sh -c 'f=$(printf "index_1_%05d.ts" {}); [ -s '$D'/ts/$f ] || curl -s -A "Mozilla/5.0" -o '$D'/ts/$f '$B'/$f'
clip() { # name, first segment, last segment, offset into the first segment (s), duration (s)
  seq $2 $3 | while read n; do printf "file 'ts/index_1_%05d.ts'\n" $n; done > $D/$1.list
  ffmpeg -loglevel error -y -f concat -safe 0 -i $D/$1.list -ss $4 -t $5 -vn -ac 1 -ar 16000 $D/$1.wav
  ffmpeg -loglevel error -y -i $D/$1.wav -c:a aac -b:a 48k app/assets/hearing/$1.m4a
}
clip kennedy 463 502 6 460   # 1:32:30-1:40:10
clip britt 673 708 7 409     # 2:14:31-2:21:20
python3 scripts/hearing/captions.py   # data/hearing/captions.txt: the roll-up captions as timed lines
