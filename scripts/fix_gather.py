"""Replace com.microsoft GatherBlockQuantized (no WASM kernel) with standard ONNX ops.

The packed 4-bit table becomes a uint8 [V, H/2] initializer; rows are gathered, split into
nibbles with float Floor/Mul/Sub (portable across EPs), then dequantized per block.

usage: fix_gather.py <decoder.onnx>   (rewritten in place)
"""

import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def unpack_uint4(t, shape):
    raw = np.frombuffer(t.raw_data, dtype=np.uint8)
    lo, hi = raw & 0x0F, raw >> 4
    flat = np.stack([lo, hi], -1).reshape(-1)[: int(np.prod(shape))]
    return flat.reshape(shape)


def ids_rank(m, name):
    for vi in list(m.graph.input) + list(onnx.shape_inference.infer_shapes(m).graph.value_info):
        if vi.name == name:
            return len(vi.type.tensor_type.shape.dim)
    raise ValueError(f"unknown rank for {name}")


def main(path):
    m = onnx.load(path)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    idx = next(i for i, n in enumerate(g.node) if n.op_type == "GatherBlockQuantized")
    node = g.node[idx]
    data_name, ids, scales_name, zp_name = node.input
    attrs = {a.name: a.i for a in node.attribute}
    assert attrs["gather_axis"] == 0 and attrs["quantize_axis"] == 1, attrs
    block = attrs["block_size"]
    V, H = list(inits[data_name].dims)
    nb = H // block
    r = ids_rank(m, ids)  # leading dims of the gathered rows (decoder: [1, n]; align: [n])
    lead = [0] * r  # Reshape's 0 copies the input dim

    q = unpack_uint4(inits[data_name], (V, H))  # uint8 values 0..15
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)  # [V, H/2], low nibble = even index
    zp = unpack_uint4(inits[zp_name], (V, nb)).astype(np.uint8)
    scales = numpy_helper.to_array(inits[scales_name]).astype(np.float32)

    for name in (data_name, zp_name, scales_name):
        g.initializer.remove(inits[name])
    p = "emb_"
    g.initializer.extend([
        numpy_helper.from_array(packed, p + "packed"),
        numpy_helper.from_array(zp, p + "zp"),
        numpy_helper.from_array(scales, p + "scales"),
        numpy_helper.from_array(np.array(16.0, np.float32), p + "c16"),
        numpy_helper.from_array(np.array(lead + [H // 2, 1], np.int64), p + "shape_pairs"),
        numpy_helper.from_array(np.array(lead + [nb, block], np.int64), p + "shape_blocks"),
        numpy_helper.from_array(np.array(lead + [nb, 1], np.int64), p + "shape_bcast"),
        numpy_helper.from_array(np.array(lead + [H], np.int64), p + "shape_out"),
    ])
    out = node.output[0]
    N = helper.make_node
    new = [
        N("Gather", [p + "packed", ids], [p + "rows"], axis=0),             # [1, n, H/2] uint8
        N("Cast", [p + "rows"], [p + "rows_f"], to=TensorProto.FLOAT),
        N("Div", [p + "rows_f", p + "c16"], [p + "div"]),
        N("Floor", [p + "div"], [p + "hi"]),
        N("Mul", [p + "hi", p + "c16"], [p + "hi16"]),
        N("Sub", [p + "rows_f", p + "hi16"], [p + "lo"]),
        N("Reshape", [p + "lo", p + "shape_pairs"], [p + "lo4"]),            # [1, n, H/2, 1]
        N("Reshape", [p + "hi", p + "shape_pairs"], [p + "hi4"]),
        N("Concat", [p + "lo4", p + "hi4"], [p + "pairs"], axis=r + 1),      # [1, n, H/2, 2]
        N("Reshape", [p + "pairs", p + "shape_blocks"], [p + "q"]),          # [1, n, nb, block]
        N("Gather", [p + "zp", ids], [p + "zp_rows"], axis=0),               # [1, n, nb]
        N("Cast", [p + "zp_rows"], [p + "zp_f"], to=TensorProto.FLOAT),
        N("Reshape", [p + "zp_f", p + "shape_bcast"], [p + "zp4"]),
        N("Gather", [p + "scales", ids], [p + "sc_rows"], axis=0),
        N("Reshape", [p + "sc_rows", p + "shape_bcast"], [p + "sc4"]),
        N("Sub", [p + "q", p + "zp4"], [p + "centered"]),
        N("Mul", [p + "centered", p + "sc4"], [p + "deq"]),
        N("Reshape", [p + "deq", p + "shape_out"], [out]),                   # [1, n, H]
    ]
    del g.node[idx]
    for k, n in enumerate(new):
        g.node.insert(idx + k, n)
    if not any(n.op_type == "SimplifiedLayerNormalization" for n in m.graph.node):  # ORT-only op, unknown to the checker
        onnx.checker.check_model(m)
    onnx.save(m, path)
    print("rewrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
