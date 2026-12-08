"""Write onnx/<variant>/manifest.json: size and sha256 of each model file. The browser keys its stored
copies by hash, so republishing a model invalidates them.

usage: manifest.py onnx/q4 [onnx/q4-b32 ...]
"""

import hashlib
import json
import os
import sys

for d in sys.argv[1:]:
    files = {}
    for name in sorted(os.listdir(d)):
        if not name.endswith((".onnx", ".bin", ".json")) or name == "manifest.json":
            continue
        h = hashlib.sha256()
        with open(os.path.join(d, name), "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        files[name] = {"size": os.path.getsize(os.path.join(d, name)), "sha256": h.hexdigest()}
    json.dump({"files": files}, open(os.path.join(d, "manifest.json"), "w"), indent=1)
    print(d, {k: v["sha256"][:12] for k, v in files.items()})
