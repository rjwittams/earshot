"""Export-friendly wrappers around the transformers CohereAsrV2 model.

Batch size 1, no padding masks. The encoder graph also precomputes the decoder's
cross-attention keys/values, so the decoder step only does self-attention work.
"""

import torch
from torch import nn
from transformers import AutoModelForSpeechSeq2Seq

from paths import MODEL_DIR


def load_model():
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_DIR, dtype=torch.float32, attn_implementation="eager"
    )
    return model.eval()


def rms(x, w, eps):
    var = x.pow(2).mean(-1, keepdim=True)
    return w * (x * torch.rsqrt(var + eps))


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


def conv_module(conv, x):
    """The conformer conv module with its kernel-1 convs as matmuls (so they quantize like linears)."""
    pw1 = conv.pointwise_conv1
    x = nn.functional.linear(x, pw1.weight[:, :, 0], pw1.bias)  # [1, T, 2C]
    x = nn.functional.glu(x, dim=-1)
    x = conv.depthwise_conv(x.transpose(1, 2))
    x = conv.activation(conv.norm(x)).transpose(1, 2)
    pw2 = conv.pointwise_conv2
    return nn.functional.linear(x, pw2.weight[:, :, 0], pw2.bias)


def conformer_block(layer, x, pe):
    x = x + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(x))
    x = x + layer.self_attn(hidden_states=layer.norm_self_att(x), position_embeddings=pe, attention_mask=None)[0]
    x = x + conv_module(layer.conv, layer.norm_conv(x))
    return x + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(x))


class EncoderWrapper(nn.Module):
    """features [1, T, 128] -> cross_k, cross_v [L, H, S, D], h_ts, h_wb [1, S, E] (E = encoder width).

    h_ts / h_wb are the outputs of the encoder blocks the alignment heads read (before the final norm).
    """

    def __init__(self, model):
        super().__init__()
        m = model.model
        self.enc = m.encoder
        self.proj = m.multi_modal_projector
        self.dec_layers = m.decoder.layers
        dc = model.config.decoder_config
        self.h = dc.num_attention_heads
        self.d = dc.head_dim
        self.eps = dc.rms_norm_eps
        ac = model.config.alignment_head_config
        self.ts_layer, self.wb_layer = ac.word_timestamp_layer, ac.word_boundary_layer

    def forward(self, features):
        enc = self.enc
        x = enc.subsampler(features)
        pos = torch.arange(x.shape[1], device=x.device)[None]
        pe = enc.rotary_emb(x, pos)
        taps = {}
        for i, layer in enumerate(enc.layers):
            x = conformer_block(layer, x, pe)
            taps[i] = x
        hidden = enc.out_norm(x)
        e = self.proj(hidden)
        ks, vs = [], []
        for layer in self.dec_layers:
            a = layer.encoder_attn
            k = a.k_proj(e).view(1, -1, self.h, self.d)
            k = rms(k, a.k_norm.weight, self.eps).transpose(1, 2)
            v = a.v_proj(e).view(1, -1, self.h, self.d).transpose(1, 2)
            ks.append(k[0])
            vs.append(v[0])
        return torch.stack(ks), torch.stack(vs), taps[self.ts_layer], taps[self.wb_layer]


class AlignWrapper(nn.Module):
    """Alignment heads, gathering only the CTC log-probs of the transcript's labels.

    h_ts, h_wb [1, S, E], features [1, T, 128], labels int64 [L]
    -> ctc [S, L + 1] (CTC logits of each label, then of the blank), boundary [T, 2] (log-sigmoid start/end)

    The CTC logits are not log-softmax normalised: every alignment path visits exactly one state per frame, so a
    per-frame constant cannot change the Viterbi path, and skipping it avoids a [S, 14965] matmul that was ~2/3 of
    the alignment cost. Only the rows for the transcript's labels and the blank are gathered.
    """

    def __init__(self, model):
        super().__init__()
        head = model.alignment_head
        cfg = head.config
        self.ctc = head.word_timestamp_head[str(cfg.word_timestamp_layer)]
        self.proj = head.projector
        self.wb = head.word_boundary_head
        self.blank = cfg.vocab_size - 1

    def forward(self, h_ts, h_wb, features, labels):
        idx = torch.cat([labels, torch.tensor([self.blank], dtype=labels.dtype)])
        w = self.ctc.weight[:, :, 0].index_select(0, idx)  # [L+1, E] (Gather; quantizes to 4-bit)
        b = self.ctc.bias.index_select(0, idx)
        ctc = h_ts[0] @ w.T + b  # [S, L+1]
        x = self.proj(h_wb, features)  # [1, C, T]
        for block in self.wb.blocks:
            r = x
            h = block.norm(x)
            h = block.activation(block.conv(h))
            pw = block.pointwise_conv
            h = nn.functional.linear(h.transpose(1, 2), pw.weight[:, :, 0], pw.bias).transpose(1, 2)
            x = r + h
        cl = self.wb.classifier
        b = nn.functional.linear(x.transpose(1, 2), cl.weight[:, :, 0], cl.bias)[0]  # [T, 2]
        return ctc, nn.functional.logsigmoid(b)


class DecoderWrapper(nn.Module):
    """One decoding step with an explicit KV cache.

    input_ids [1, n], past_k/past_v [L, KVH, P, D], cross_k/cross_v [L, H, S, D]
    -> logits [1, V] for the last position, present_k/present_v [L, KVH, P+n, D]
    """

    def __init__(self, model):
        super().__init__()
        m = model.model
        self.dec = m.decoder
        self.lm_w = model.proj_out.weight
        self.lm_b = model.proj_out.bias
        dc = model.config.decoder_config
        self.h = dc.num_attention_heads
        self.kvh = dc.num_key_value_heads
        self.d = dc.head_dim
        self.eps = dc.rms_norm_eps
        ac = model.config.alignment_head_config
        self.ts_layer, self.wb_layer = ac.word_timestamp_layer, ac.word_boundary_layer
        self.scale = self.d ** -0.5

    def forward(self, input_ids, past_k, past_v, cross_k, cross_v):
        dec = self.dec
        n = input_ids.shape[1]
        p = past_k.shape[2]
        x = dec.embed_tokens(input_ids)
        pos = (torch.arange(n, device=x.device) + p)[None]
        cos, sin = dec.rotary_emb(x, pos)
        cos, sin = cos[:, None], sin[:, None]  # [1,1,n,D]
        # causal mask over past + new keys
        kpos = torch.arange(p + n, device=x.device)
        qpos = torch.arange(n, device=x.device) + p
        mask = torch.where(kpos[None, :] <= qpos[:, None], 0.0, float("-inf"))
        rep = self.h // self.kvh
        new_k, new_v = [], []
        for i, layer in enumerate(dec.layers):
            sa = layer.self_attn
            r = x
            hs = rms(x, layer.input_layernorm.weight, self.eps)
            q = rms(sa.q_proj(hs).view(1, n, self.h, self.d), sa.q_norm.weight, self.eps).transpose(1, 2)
            k = rms(sa.k_proj(hs).view(1, n, self.kvh, self.d), sa.k_norm.weight, self.eps).transpose(1, 2)
            v = sa.v_proj(hs).view(1, n, self.kvh, self.d).transpose(1, 2)
            q = rope(q, cos, sin)
            k = rope(k, cos, sin)
            k = torch.cat([past_k[i][None], k], dim=2)
            v = torch.cat([past_v[i][None], v], dim=2)
            new_k.append(k[0])
            new_v.append(v[0])
            kr = k.repeat_interleave(rep, dim=1)
            vr = v.repeat_interleave(rep, dim=1)
            w = torch.softmax(q @ kr.transpose(2, 3) * self.scale + mask, dim=-1)
            o = (w @ vr).transpose(1, 2).reshape(1, n, -1)
            x = r + sa.o_proj(o)

            ca = layer.encoder_attn
            r = x
            hs = rms(x, layer.post_attention_layernorm.weight, self.eps)
            q = rms(ca.q_proj(hs).view(1, n, self.h, self.d), ca.q_norm.weight, self.eps).transpose(1, 2)
            w = torch.softmax(q @ cross_k[i][None].transpose(2, 3) * self.scale, dim=-1)
            o = (w @ cross_v[i][None]).transpose(1, 2).reshape(1, n, -1)
            x = r + ca.o_proj(o)

            r = x
            x = r + layer.mlp(rms(x, layer.final_layernorm.weight, self.eps))
        x = rms(x[:, -1], dec.norm.weight, self.eps)
        logits = x @ self.lm_w.T
        if self.lm_b is not None:
            logits = logits + self.lm_b
        return logits, torch.stack(new_k), torch.stack(new_v)
