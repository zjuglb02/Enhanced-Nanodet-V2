# -*- coding: utf-8 -*-
"""2GiB cgroup 下安全重建 chinese_clip_rbt3_text.bin(替代 prepare_rn50_rbt3.py 的两步)。

extract: 纯 dict 过滤,不 import nanodet_text、不构建任何 nn.Module(完整 CLIP 含
         随机初始化 RN50 视觉塔,在 2GiB cgroup 下会 OOM,exit 137)。
check:   只建 BertModel(cn_clip 直接类),不碰视觉塔;断言权重加载与 CLS 投影可用。

用法: python tools/prepare_rbt3_lean.py
"""

import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_PATH = "/root/autodl-tmp/clip_cn_rn50.pt"
OUT_PATH = os.path.join(REPO_ROOT, "weights", "chinese_clip_rbt3_text.bin")


def extract():
    ckpt = torch.load(FULL_PATH, map_location="cpu")
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    keys = list(sd.keys())
    if keys and keys[0].startswith("module."):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    keep = {k: v for k, v in sd.items()
            if k.startswith("bert.") or k == "text_projection"}
    n_layer = len({k.split(".")[3] for k in keep if k.startswith("bert.encoder.layer.")})
    assert n_layer == 3, "RBT3 应为 3 层,得到 {}".format(n_layer)
    assert tuple(keep["text_projection"].shape) == (768, 1024), \
        "text_projection shape 异常: {}".format(tuple(keep["text_projection"].shape))
    n_params = sum(v.numel() for v in keep.values())
    torch.save(keep, OUT_PATH)
    print("[extract] saved {} ({:.1f} MB, {} tensors, {:.1f}M params)".format(
        OUT_PATH, os.path.getsize(OUT_PATH) / 1024 / 1024, len(keep), n_params / 1e6))


def check():
    """最小自检:仅文本塔前向(2GiB 内安全)。"""
    from cn_clip.clip.configuration_bert import BertConfig
    from cn_clip.clip.modeling_bert import BertModel
    from cn_clip.clip import _tokenizer

    bert_config = BertConfig(
        vocab_size_or_config_json_file=21128,
        hidden_size=768,
        num_hidden_layers=3,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
    )
    bert = BertModel(bert_config)
    payload = torch.load(OUT_PATH, map_location="cpu")
    sd = {k[len("bert."):]: v for k, v in payload.items() if k.startswith("bert.")}
    proj = payload["text_projection"]
    missing, unexpected = bert.load_state_dict(sd, strict=False)
    assert not unexpected, "unexpected: {}".format(unexpected[:5])
    assert not [k for k in missing if "pooler" not in k], \
        "missing non-pooler keys: {}".format([k for k in missing if "pooler" not in k][:5])

    texts = ["the lady with the blue shirt", "bus on the left"]
    ids = torch.zeros(len(texts), 52, dtype=torch.long)
    pad = _tokenizer.vocab["[PAD]"]
    from cn_clip.clip import tokenize

    ids = tokenize(texts, context_length=52)
    attn = ids.ne(pad).type(bert.embeddings.word_embeddings.weight.dtype)
    with torch.no_grad():
        x = bert(ids, attention_mask=attn)[0]
        emb = x[:, 0, :] @ proj
    assert emb.shape == (len(texts), 1024) and abs(emb.norm(dim=-1).max().item()) > 0
    print("[check] text-only forward OK: emb {} (unnormalized), layers=3".format(
        tuple(emb.shape)))


if __name__ == "__main__":
    extract()
    check()
    print("ALL OK -> {}".format(OUT_PATH))
