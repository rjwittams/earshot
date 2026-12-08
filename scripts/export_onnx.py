"""Export fp32 encoder.onnx, decoder.onnx and align.onnx into onnx/fp32/ (onnx/fp32-<model> with ASR_MODEL set)."""

import os

import torch

from wrappers import AlignWrapper, DecoderWrapper, EncoderWrapper, load_model

from paths import FP32_DIR as OUT


def main():
    os.makedirs(OUT, exist_ok=True)
    model = load_model()
    enc, dec = EncoderWrapper(model).eval(), DecoderWrapper(model).eval()
    cfg = model.config.decoder_config
    L, H, KVH, D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    feats = torch.randn(1, 800, 128)
    with torch.no_grad():
        torch.onnx.export(
            enc,
            (feats,),
            f"{OUT}/encoder.onnx",
            input_names=["features"],
            output_names=["cross_k", "cross_v", "h_ts", "h_wb"],
            dynamic_axes={
                "features": {1: "frames"},
                "cross_k": {2: "enc_len"},
                "cross_v": {2: "enc_len"},
                "h_ts": {1: "enc_len"},
                "h_wb": {1: "enc_len"},
            },
            opset_version=20,
            dynamo=False,
        )
        ck, cv, hts, hwb = enc(feats)
        torch.onnx.export(
            AlignWrapper(model).eval(),
            (hts, hwb, feats, torch.tensor([5, 100, 2000])),
            f"{OUT}/align.onnx",
            input_names=["h_ts", "h_wb", "features", "labels"],
            output_names=["ctc", "boundary"],
            dynamic_axes={
                "h_ts": {1: "enc_len"},
                "h_wb": {1: "enc_len"},
                "features": {1: "frames"},
                "labels": {0: "n_labels"},
                "ctc": {0: "enc_len", 1: "n_labels_1"},
                "boundary": {0: "frames"},
            },
            opset_version=20,
            dynamo=False,
        )
        ids = torch.tensor([[13764, 7, 4, 5, 221, 28]])
        pk = torch.zeros(L, KVH, 3, D)
        pv = torch.zeros(L, KVH, 3, D)
        torch.onnx.export(
            dec,
            (ids, pk, pv, ck, cv),
            f"{OUT}/decoder.onnx",
            input_names=["input_ids", "past_k", "past_v", "cross_k", "cross_v"],
            output_names=["logits", "present_k", "present_v"],
            dynamic_axes={
                "input_ids": {1: "n"},
                "past_k": {2: "past_len"},
                "past_v": {2: "past_len"},
                "cross_k": {2: "enc_len"},
                "cross_v": {2: "enc_len"},
                "present_k": {2: "total_len"},
                "present_v": {2: "total_len"},
            },
            opset_version=20,
            dynamo=False,
        )
    for f in os.listdir(OUT):
        print(f, os.path.getsize(f"{OUT}/{f}") // 2**20, "MB")


if __name__ == "__main__":
    main()
