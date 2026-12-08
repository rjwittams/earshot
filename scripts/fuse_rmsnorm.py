"""Replace traced RMSNorm chains (Cast, Pow, ReduceMean, Add eps, Sqrt, Div, Mul, Cast, Mul weight) with ORT's
SimplifiedLayerNormalization, which accumulates in fp32 even for fp16 inputs. Then optionally convert to fp16.

usage: fuse_rmsnorm.py <in.onnx> <out.onnx> [fp16]
"""

import sys

import onnx
from onnx import helper, numpy_helper


def main():
    src, dst = sys.argv[1], sys.argv[2]
    m = onnx.load(src)
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    inits = {i.name for i in g.initializer}

    def const_value(name):
        if name in inits:
            return numpy_helper.to_array(next(i for i in g.initializer if i.name == name))
        n = prod.get(name)
        if n is not None and n.op_type == "Constant":
            return numpy_helper.to_array(n.attribute[0].t)
        return None

    def only(name, op):
        cs = cons.get(name, [])
        return cs[0] if len(cs) == 1 and cs[0].op_type == op else None

    remove, fused = set(), 0
    for p in [n for n in g.node if n.op_type == "Pow"]:
        rm = only(p.output[0], "ReduceMean")
        add = rm and only(rm.output[0], "Add")
        sq = add and only(add.output[0], "Sqrt")
        div = sq and only(sq.output[0], "Div")
        mul = div and only(div.output[0], "Mul")
        if not mul:
            continue
        xin = p.input[0]
        if xin not in mul.input:
            continue
        chain = [p, rm, add, sq, div, mul]
        x = xin
        c0 = prod.get(xin)
        if c0 is not None and c0.op_type == "Cast" and {c.name for c in cons[xin]} == {p.name, mul.name}:
            x = c0.input[0]
            chain.append(c0)
        out = mul.output[0]
        c1 = only(out, "Cast")
        if c1:
            chain.append(c1)
            out = c1.output[0]
        wmul = only(out, "Mul")
        if not wmul:
            continue
        w = [i for i in wmul.input if i != out][0]
        if w not in inits:
            continue
        eps = float(const_value(add.input[1]))
        chain.append(wmul)
        sln = helper.make_node("SimplifiedLayerNormalization", [x, w], [wmul.output[0]], name=p.name.replace("/Pow", "/SLN"),
                               axis=-1, epsilon=eps, stash_type=1)
        g.node.insert(list(g.node).index(p), sln)
        remove |= {id(n) for n in chain}
        fused += 1
    keep = [n for n in g.node if id(n) not in remove]
    del g.node[:]
    g.node.extend(keep)
    print("fused", fused, "RMSNorms;", len(keep), "nodes")
    if len(sys.argv) > 3 and sys.argv[3] == "fp16":
        from onnx import TensorProto
        from onnxconverter_common import float16
        # RoPE angles reach ~450 rad, where fp16 resolution is ~0.25 rad: keep the rotary subgraph in fp32
        rotary = [n.name for n in m.graph.node if n.name.startswith("/rotary_emb/")]
        m = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True, node_block_list=rotary)
        # the traced model's own Cast(to=float32) nodes (residual stream, attention) would reintroduce fp32
        graph_outputs = {o.name for o in m.graph.output}
        retarget = 0
        for n in m.graph.node:
            if n.op_type == "Cast" and not n.name.startswith("/rotary_emb/") and not graph_outputs & set(n.output) \
                    and "graph_input_cast" not in n.name:
                for at in n.attribute:
                    if at.name == "to" and at.i == TensorProto.FLOAT:
                        at.i = TensorProto.FLOAT16
                        retarget += 1
        # cast the rotary subgraph's fp32 outputs (cos, sin) to fp16 where the rest of the graph consumes them
        g = m.graph
        rot = [n for n in g.node if n.name.startswith("/rotary_emb/")]
        rot_out = {o for n in rot for o in n.output}
        boundary = sorted({i for n in g.node if not n.name.startswith("/rotary_emb/") for i in n.input if i in rot_out})
        for t in boundary:
            h = t + "_fp16"
            for n in g.node:
                if not n.name.startswith("/rotary_emb/"):
                    for k, i in enumerate(n.input):
                        if i == t:
                            n.input[k] = h
            last = max(k for k, n in enumerate(g.node) if t in n.output)
            g.node.insert(last + 1, helper.make_node("Cast", [t], [h], name=f"/rotary_emb_out/{t.strip('/')}", to=TensorProto.FLOAT16))
        # graph outputs that are also used inside (the h_ts / h_wb taps sit on the residual stream): the inside
        # should read the fp16 tensor before the output's fp32 cast
        for n in g.node:
            if n.op_type == "Cast" and graph_outputs & set(n.output):
                o, src = n.output[0], n.input[0]
                for x in g.node:
                    if x is not n:
                        for k, i in enumerate(x.input):
                            if i == o:
                                x.input[k] = src
        print("fp16:", sum(n.op_type == "Cast" for n in g.node), "casts,", retarget, "retargeted,", len(boundary), "rotary outputs cast")
    onnx.save(m, dst)


if __name__ == "__main__":
    main()
