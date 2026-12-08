"""Build the decoder step directly from ONNX Runtime's fused ops instead of tracing it.

The traced decoder has ~650 kernels per token (RMSNorm, RoPE and attention decomposed into small
elementwise ops), so on WebGPU a step is launch-bound. Here each layer is about 20 kernels:
SkipSimplifiedLayerNormalization for residual+RMSNorm, GroupQueryAttention for self-attention (rotary,
causal mask and KV cache inside), MultiHeadAttention for cross-attention over the encoder's K/V.

Inputs:  input_ids int64 [1, n]
         past_k_{i}, past_v_{i} float [1, KVH, P, D] for each layer i
         cross_k, cross_v float [L, H, S, D] (from the encoder)
         seqlens_k int32 [1] = P + n - 1, total_seq_len int32 [] = P + n
Outputs: logits float [1, V] (last position), present_k_{i}, present_v_{i} [1, KVH, P + n, D]

usage: PYTHONPATH=scripts build_decoder.py onnx/fp32/decoder_fused.onnx
"""

import sys

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from wrappers import load_model

MS = "com.microsoft"


def main():
    out = sys.argv[1]
    model = load_model()
    dec = model.model.decoder
    cfg = model.config.decoder_config
    L, H, KVH, D, E = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
    V, eps = cfg.vocab_size, cfg.rms_norm_eps
    theta = cfg.rope_parameters["rope_theta"]
    max_pos = cfg.max_position_embeddings

    inits, nodes = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name))
        return name

    def w(name, t):
        return const(name, t.detach().float().numpy())

    def linear(x, lin, name):
        # nn.Linear stores [out, in]; MatMul wants [in, out]
        wt = w(name + ".weight", lin.weight.T)
        nodes.append(helper.make_node("MatMul", [x, wt], [name], name=name))
        if lin.bias is not None:
            b = w(name + ".bias", lin.bias)
            nodes.append(helper.make_node("Add", [name, b], [name + "_b"], name=name + "_b"))
            return name + "_b"
        return name

    def sln(x, weight, name):
        nodes.append(helper.make_node("SimplifiedLayerNormalization", [x, w(name + ".weight", weight)], [name],
                                      name=name, axis=-1, epsilon=eps, stash_type=1))
        return name

    def skip_sln(x, skip, weight, name):
        """returns (normed, x + skip)"""
        nodes.append(helper.make_node("SkipSimplifiedLayerNormalization", [x, skip, w(name + ".weight", weight)],
                                      [name, "", "", name + "_sum"], name=name, domain=MS, epsilon=eps))
        return name, name + "_sum"

    def head_norm(x, weight, heads, name):
        """per-head RMSNorm of [1, n, heads*D]"""
        shp4 = const(name + ".shape4", np.array([1, -1, heads, D], dtype=np.int64))
        shp3 = const(name + ".shape3", np.array([1, -1, heads * D], dtype=np.int64))
        nodes.append(helper.make_node("Reshape", [x, shp4], [name + "_4d"], name=name + "_r4"))
        y = sln(name + "_4d", weight, name)
        nodes.append(helper.make_node("Reshape", [y, shp3], [name + "_3d"], name=name + "_r3"))
        return name + "_3d"

    inv = 1.0 / theta ** (np.arange(0, D, 2, dtype=np.float64) / D)
    ang = np.arange(max_pos, dtype=np.float64)[:, None] * inv[None]
    cos_cache = const("cos_cache", np.cos(ang).astype(np.float32))
    sin_cache = const("sin_cache", np.sin(ang).astype(np.float32))

    x = "embeds"
    nodes.append(helper.make_node("Gather", [w("embed_tokens.weight", dec.embed_tokens.weight), "input_ids"], [x], name="embed"))

    inputs = [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "n"])]
    outputs = []
    for i in range(L):
        for kv in ("k", "v"):
            inputs.append(helper.make_tensor_value_info(f"past_{kv}_{i}", TensorProto.FLOAT, [1, KVH, "past", D]))
    inputs += [
        helper.make_tensor_value_info("cross_k", TensorProto.FLOAT, [L, H, "enc_len", D]),
        helper.make_tensor_value_info("cross_v", TensorProto.FLOAT, [L, H, "enc_len", D]),
        helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [1]),
        helper.make_tensor_value_info("total_seq_len", TensorProto.INT32, []),
    ]

    resid = None  # pending residual stream: x holds the sublayer output to add to resid
    for i, layer in enumerate(dec.layers):
        p = f"l{i}"
        sa, ca = layer.self_attn, layer.encoder_attn
        # self-attention
        if resid is None:
            hs = sln(x, layer.input_layernorm.weight, f"{p}.ln1")
            resid = x
        else:
            hs, resid = skip_sln(x, resid, layer.input_layernorm.weight, f"{p}.ln1")
        q = head_norm(linear(hs, sa.q_proj, f"{p}.q"), sa.q_norm.weight, H, f"{p}.qn")
        k = head_norm(linear(hs, sa.k_proj, f"{p}.k"), sa.k_norm.weight, KVH, f"{p}.kn")
        v = linear(hs, sa.v_proj, f"{p}.v")
        nodes.append(helper.make_node(
            "GroupQueryAttention",
            [q, k, v, f"past_k_{i}", f"past_v_{i}", "seqlens_k", "total_seq_len", cos_cache, sin_cache],
            [f"{p}.attn", f"present_k_{i}", f"present_v_{i}"],
            name=f"{p}.gqa", domain=MS, num_heads=H, kv_num_heads=KVH, do_rotary=1, rotary_interleaved=0,
            scale=D ** -0.5))
        x = linear(f"{p}.attn", sa.o_proj, f"{p}.o")
        # cross-attention over precomputed encoder K/V
        hs, resid = skip_sln(x, resid, layer.post_attention_layernorm.weight, f"{p}.ln2")
        q = head_norm(linear(hs, ca.q_proj, f"{p}.cq"), ca.q_norm.weight, H, f"{p}.cqn")
        lo, hi = const(f"{p}.lo", np.array([i], dtype=np.int64)), const(f"{p}.hi", np.array([i + 1], dtype=np.int64))
        ax0 = const(f"{p}.ax0", np.array([0], dtype=np.int64))
        for kv in ("k", "v"):
            g = f"{p}.cross_{kv}"
            nodes.append(helper.make_node("Slice", [f"cross_{kv}", lo, hi, ax0], [g], name=g))  # [1, H, S, D]
        nodes.append(helper.make_node("MultiHeadAttention", [q, f"{p}.cross_k", f"{p}.cross_v"], [f"{p}.cattn"],
                                      name=f"{p}.mha", domain=MS, num_heads=H, scale=D ** -0.5))
        x = linear(f"{p}.cattn", ca.o_proj, f"{p}.co")
        # SwiGLU MLP
        hs, resid = skip_sln(x, resid, layer.final_layernorm.weight, f"{p}.ln3")
        mlp = layer.mlp
        g = linear(hs, mlp.gate_proj, f"{p}.gate")
        u = linear(hs, mlp.up_proj, f"{p}.up")
        nodes.append(helper.make_node("Sigmoid", [g], [f"{p}.sig"], name=f"{p}.sig"))
        nodes.append(helper.make_node("Mul", [g, f"{p}.sig"], [f"{p}.silu"], name=f"{p}.silu"))
        nodes.append(helper.make_node("Mul", [f"{p}.silu", u], [f"{p}.gu"], name=f"{p}.gu"))
        x = linear(f"{p}.gu", mlp.down_proj, f"{p}.down")
        outputs += [helper.make_tensor_value_info(f"present_{kv}_{i}", TensorProto.FLOAT, [1, KVH, "total", D]) for kv in ("k", "v")]

    # last position only, then final norm and LM head
    last = const("last.start", np.array([-1], dtype=np.int64))
    end = const("last.end", np.array([2**62], dtype=np.int64))
    ax = const("last.axis", np.array([1], dtype=np.int64))
    nodes.append(helper.make_node("Slice", [x, last, end, ax], ["x_last"], name="x_last"))
    nodes.append(helper.make_node("Slice", [resid, last, end, ax], ["r_last"], name="r_last"))
    hs, _ = skip_sln("x_last", "r_last", dec.norm.weight, "norm")
    logits3 = linear(hs, model.proj_out, "lm_head")
    nodes.append(helper.make_node("Reshape", [logits3, const("logits.shape", np.array([1, V], dtype=np.int64))], ["logits"], name="logits"))
    outputs.insert(0, helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, V]))

    graph = helper.make_graph(nodes, "decoder_fused", inputs, outputs, inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid(MS, 1)])
    m.ir_version = 10
    onnx.save(m, out)
    print(out, len(nodes), "nodes")


if __name__ == "__main__":
    with torch.no_grad():
        main()
