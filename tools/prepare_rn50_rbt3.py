# -*- coding: utf-8 -*-
"""下载并抽取 CN-CLIP 最小文本塔 RBT3(cn-clip-rn50 的官方搭档),一次即可。

用途:RBT3 文本塔对照训练(102M 12 层 RoBERTa-base -> 38M 3 层 RBT3)。
产出:
    weights/chinese_clip_rbt3_text.bin   仅文本塔(bert 3 层 + text_projection,~160MB)

用法:
    python tools/prepare_rn50_rbt3.py [--skip-download]   # 全量 checkpoint 已在
                                          # /root/autodl-tmp/clip_cn_rn50.pt 时可直接抽取
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_PATH = "/root/autodl-tmp/clip_cn_rn50.pt"
OUT_PATH = os.path.join(REPO_ROOT, "weights", "chinese_clip_rbt3_text.bin")
DOWNLOAD_URL = (
    "https://hf-mirror.com/OFA-Sys/chinese-clip-rn50/resolve/main/clip_cn_rn50.pt"
)


def download():
    if os.path.isfile(FULL_PATH):
        print("[prepare] found full checkpoint: {} ({:.1f} MB)".format(
            FULL_PATH, os.path.getsize(FULL_PATH) / 1024 / 1024))
        return
    print("[prepare] downloading cn-clip RN50 from hf-mirror ...")
    ret = os.system(
        "curl -L -C - --retry 3 --progress-bar -o '{}' '{}'".format(FULL_PATH, DOWNLOAD_URL)
    )
    if ret != 0 or not os.path.isfile(FULL_PATH):
        raise RuntimeError("download failed: {}".format(DOWNLOAD_URL))


def extract():
    from nanodet_text.text_encoder import load_clip_state_dict

    sd = load_clip_state_dict(FULL_PATH)
    keep = {k: v for k, v in sd.items()
            if k.startswith("bert.") or k == "text_projection"}
    n_layer = len({k.split(".")[3] for k in keep if k.startswith("bert.encoder.layer.")})
    assert n_layer == 3, "RBT3 应为 3 层,得到 {}".format(n_layer)
    assert tuple(keep["text_projection"].shape) == (768, 1024), \
        "text_projection shape 异常: {}".format(tuple(keep["text_projection"].shape))
    n_params = sum(v.numel() for v in keep.values())
    torch.save(keep, OUT_PATH)
    print("[prepare] saved {} ({:.1f} MB, {} tensors, {:.1f}M params)".format(
        OUT_PATH, os.path.getsize(OUT_PATH) / 1024 / 1024, len(keep), n_params / 1e6))
    del sd, keep


def self_check():
    from nanodet_text.text_encoder import build_text_encoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = build_text_encoder({"name": "chinese_clip_rbt3",
                              "ckpt_path": OUT_PATH, "device": device})
    names = ["人", "行人", "汽车", "狗"]
    emb = enc.embed_class_names(names)
    assert emb.shape == (len(names), 1024), emb.shape
    assert torch.allclose(emb.norm(dim=-1), torch.ones(len(names), device=emb.device),
                          atol=1e-4)
    sim = (emb[:1] @ emb.t()).squeeze(0)
    print("[check] embed dim = {}, normalized ok".format(emb.shape[1]))
    for n, s in zip(names, sim.tolist()):
        print("[check]   cos(人, {}) = {:.4f}".format(n, s))
    assert sim[1] > sim[2] and sim[1] > sim[3], \
        "similarity ordering unexpected: {}".format(sim.tolist())
    print("[check] ALL OK -> {}".format(OUT_PATH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    if not args.skip_download:
        download()
    extract()
    self_check()
