"""Move each model's weights into "<name>.onnx.data" beside a small graph file (run last, before manifest.py).

ONNX Runtime Web uploads external weights straight to the GPU; weights inside the .onnx file are copied through
its WebAssembly heap first, which grows to ~2x the file and never shrinks (~450 MB for Nano's encoder, which is
enough to get the tab killed on an iPhone). Python onnx/onnxruntime read either form.

usage: externalize.py onnx/q4 [onnx/large-q4 ...]
"""

import os
import sys

import onnx
from onnx.external_data_helper import uses_external_data


def main():
    for d in sys.argv[1:]:
        for name in sorted(os.listdir(d)):
            if not name.endswith(".onnx"):
                continue
            path = os.path.join(d, name)
            graph_only = onnx.load(path, load_external_data=False)
            if any(uses_external_data(t) for t in graph_only.graph.initializer):
                print(path, "already external")
                continue
            m = onnx.load(path)
            data = path + ".data"
            if os.path.exists(data):
                os.remove(data)
            os.remove(path)  # don't write through a hard link into another variant's copy
            onnx.save_model(m, path, save_as_external_data=True, all_tensors_to_one_file=True,
                            location=name + ".data", size_threshold=1024)
            print(path, os.path.getsize(path) // 1024, "KB +", os.path.getsize(data) // 2**20, "MB data")


if __name__ == "__main__":
    main()
