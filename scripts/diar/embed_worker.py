"""WeSpeaker on the GPU for vox_label.ts: reads requests on stdin, writes 256 float32 per request on stdout.
A request is a little-endian uint32 frame count, then frames x 80 float32 filterbank features (src/fbank.ts).

  python embed_worker.py voxceleb_resnet34_LM.onnx
"""
import sys

import numpy as np
import onnxruntime as ort

ort.preload_dlls()
s = ort.InferenceSession(sys.argv[1], providers=["CUDAExecutionProvider"])
assert s.get_providers()[0] == "CUDAExecutionProvider", s.get_providers()
inp, out = sys.stdin.buffer, sys.stdout.buffer
while True:
    head = inp.read(4)
    if len(head) < 4:
        break
    n = int(np.frombuffer(head, "<u4")[0])
    feats = np.frombuffer(inp.read(n * 80 * 4), "<f4").reshape(1, n, 80)
    e = s.run(["embs"], {"feats": feats})[0].reshape(-1).astype("<f4")
    out.write(e.tobytes())
    out.flush()
