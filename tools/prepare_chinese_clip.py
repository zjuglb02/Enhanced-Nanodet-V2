# -*- coding: utf-8 -*-
"""下载并自检 Chinese-CLIP ViT-B/16 权重(一次即可)。

用法:
    python tools/prepare_chinese_clip.py
    python tools/prepare_chinese_clip.py --skip-download   # 权重已手动放置时只做自检

产出:
    weights/chinese_clip_vitb16_full.bin   cn_clip 原生 checkpoint(~753MB)
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_PATH = os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin")
DOWNLOAD_URL = (
    "https://hf-mirror.com/OFA-Sys/chinese-clip-vit-base-patch16/"
    "resolve/main/clip_cn_vit-b-16.pt"
)


def download():
    if os.path.isfile(CKPT_PATH):
        size = os.path.getsize(CKPT_PATH)
        print("[prepare] found existing checkpoint: {} ({:.1f} MB)".format(
            CKPT_PATH, size / 1024 / 1024))
        return
    os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
    print("[prepare] downloading Chinese-CLIP ViT-B/16 from hf-mirror ...")
    print("[prepare] url: {}".format(DOWNLOAD_URL))
    ret = os.system(
        "curl -L -C - --retry 3 --progress-bar -o '{}' '{}'".format(
            CKPT_PATH, DOWNLOAD_URL
        )
    )
    if ret != 0 or not os.path.isfile(CKPT_PATH):
        raise RuntimeError(
            "download failed; please manually download\n  {}\n"
            "and save it to {}".format(DOWNLOAD_URL, CKPT_PATH)
        )


def self_check():
    from nanodet_text.text_encoder import ChineseCLIPTextEncoder
    from nanodet_text.visual_encoder import ChineseCLIPVisualEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[check] building text encoder on {} ...".format(device))
    encoder = ChineseCLIPTextEncoder(CKPT_PATH, device=device)

    names = ["人", "行人", "汽车", "狗"]
    emb = encoder.embed_class_names(names)
    assert emb.shape == (len(names), 512), emb.shape
    assert torch.allclose(
        emb.norm(dim=-1), torch.ones(len(names), device=emb.device), atol=1e-4
    )
    sim = (emb[:1] @ emb.t()).squeeze(0)  # cos("人", ·)
    print("[check] embed dim = {}, normalized ok".format(emb.shape[1]))
    for n, s in zip(names, sim.tolist()):
        print("[check]   cos(人, {}) = {:.4f}".format(n, s))
    assert sim[1] > sim[2], "cos(人,行人) should exceed cos(人,汽车)"

    # 语义排序:人 vs 行人/狗 应高于 人 vs 汽车
    assert sim[1] > sim[3] > sim[2], "similarity ordering unexpected: {}".format(sim.tolist())

    print("[check] building visual encoder ...")
    visual = ChineseCLIPVisualEncoder(CKPT_PATH, device=device)
    import numpy as np

    dummy = (np.random.rand(240, 320, 3) * 255).astype("uint8")
    vemb = visual.embed_crop(dummy)
    assert vemb.shape == (1, 512) and vemb.dtype == torch.float32
    # 同一 512 维空间:图块嵌入与文本嵌入可点积
    cross = (vemb @ emb.t()).squeeze(0)
    print("[check] image-text cross similarity = {}".format(
        [round(v, 3) for v in cross.tolist()]))
    print("[check] ALL OK -> {}".format(CKPT_PATH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true",
                        help="只做自检,不下载")
    args = parser.parse_args()
    if not args.skip_download:
        download()
    self_check()
