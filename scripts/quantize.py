"""Weight-only quantization of the fp32 export.

usage: quantize.py <out_dir> <enc_bits> <dec_bits> [block_size] [algo]
bits: 4 or 8 for MatMulNBits, 0 to leave fp32.
algo: sym (default), asym, hqq, kquant
"""

import os
import sys

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    HQQWeightOnlyQuantConfig,
    KQuantWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)

SRC = "onnx/fp32"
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


def quantize(name, bits, out, block, algo, src=None):
    model = onnx.load(f"{SRC}/{src or name}")
    if bits:
        q = MatMulNBitsQuantizer(model, algo_config=config(bits, block, algo))
        q.process()
        model = q.model.model
    onnx.save(model, f"{out}/{name}")
    print(name, round(os.path.getsize(f"{out}/{name}") / 2**20, 1), "MB")


def main():
    out, eb, db = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    block = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    algo = sys.argv[5] if len(sys.argv) > 5 else "sym"
    os.makedirs(out, exist_ok=True)
    quantize("encoder.onnx", eb, out, block, algo)
    # the hand-built fused decoder (build_decoder.py) if present, else the traced one
    fused = os.path.exists(f"{SRC}/decoder_fused.onnx")
    quantize("decoder.onnx", db, out, block, algo, "decoder_fused.onnx" if fused else None)
    quantize("align.onnx", eb, out, block, algo)


if __name__ == "__main__":
    main()
