"""Weight-only quantization of the fp32 export.

usage: quantize.py <out_dir> <enc_bits> <dec_bits> [block_size | enc_block/dec_block] [algo]
bits: 4 or 8 for MatMulNBits, 0 to leave fp32.
block: e.g. 64, or 32/64 for a block-32 encoder (ORT WebGPU runs it ~4x faster) with block-64 decoder and
alignment heads (smaller; the hand-written WebGPU decoder doesn't care).
algo: sym (default), asym, hqq, kquant
"""

import os
import sys

import numpy as np
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    HQQWeightOnlyQuantConfig,
    KQuantWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)

from paths import FP32_DIR as SRC
OPS = ("MatMul", "Gather")
AXES = (("MatMul", 0), ("Gather", 1))


def config(bits, block, algo):
    if algo == "hqq":
        return HQQWeightOnlyQuantConfig(block_size=block, bits=bits, op_types_to_quantize=OPS, quant_axes=AXES)
    if algo == "kquant":
        return KQuantWeightOnlyQuantConfig(op_types_to_quantize=OPS)
    return DefaultWeightOnlyQuantConfig(
        block_size=block,
        is_symmetric=algo == "sym",
        bits=bits,
        op_types_to_quantize=OPS,
        quant_axes=AXES,
    )


def keep_fp32(model, small_matmuls):
    """Nodes to leave unquantized: Gathers from 1-D tables (a bias lookup has nothing to block-quantize) and,
    with small_matmuls, MatMuls with < 1M weights (ORT WebGPU runs these slowly as 4-bit, ~5 ms each in the
    alignment boundary head, and they cost little as fp32)."""
    inits = {i.name: i for i in model.graph.initializer}
    out = []
    for n in model.graph.node:
        w = inits.get(n.input[1] if n.op_type == "MatMul" and len(n.input) > 1 else n.input[0] if n.input else None)
        if w is None:
            continue
        if n.op_type == "Gather" and len(w.dims) < 2:
            out.append(n.name)
        elif n.op_type == "MatMul" and small_matmuls and int(np.prod(w.dims)) < 1 << 20:
            out.append(n.name)
    return out


def quantize(name, bits, out, block, algo, src=None):
    model = onnx.load(f"{SRC}/{src or name}")
    if bits:
        exclude = keep_fp32(model, small_matmuls=name == "align.onnx")
        q = MatMulNBitsQuantizer(model, nodes_to_exclude=exclude, algo_config=config(bits, block, algo))
        q.process()
        model = q.model.model
    onnx.save(model, f"{out}/{name}")
    print(name, round(os.path.getsize(f"{out}/{name}") / 2**20, 1), "MB")


def main():
    out, eb, db = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    blocks = (sys.argv[4] if len(sys.argv) > 4 else "32").split("/")
    eblock, dblock = int(blocks[0]), int(blocks[-1])
    algo = sys.argv[5] if len(sys.argv) > 5 else "sym"
    os.makedirs(out, exist_ok=True)
    quantize("encoder.onnx", eb, out, eblock, algo)
    # the hand-built fused decoder (build_decoder.py) if present, else the traced one
    fused = os.path.exists(f"{SRC}/decoder_fused.onnx")
    quantize("decoder.onnx", db, out, dblock, algo, "decoder_fused.onnx" if fused else None)
    quantize("align.onnx", eb, out, dblock, algo)


if __name__ == "__main__":
    main()
