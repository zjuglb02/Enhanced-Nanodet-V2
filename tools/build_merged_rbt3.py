# -*- coding: utf-8 -*-
"""用 CN-CLIP 最小文本塔 RBT3 重编 refcoco_merged 句嵌入 -> workspace/refcoco_merged_rbt3/。

目的:小文本塔对照实验(唯一变量 = 文本编码器)。句子/json/sent_ids
与 workspace/refcoco_merged/ 完全一致,仅 sent_emb.npy 换为 RBT3
(cn-clip-rn50 的官方文本塔,3 层 ~38M)编码,输出 1024 维(RN50 对齐空间)。

用法:
    python tools/build_merged_rbt3.py [--device cuda:0]
"""

import argparse
import json
import os
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

SRC = os.path.join(REPO_ROOT, "workspace", "refcoco_merged")
DST = os.path.join(REPO_ROOT, "workspace", "refcoco_merged_rbt3")
BATCH = 1024
EMBED_DIM = 1024  # RBT3 + RN50 官方 text_projection 维度


def main():
    p = argparse.ArgumentParser(description="Rebuild merged sent_emb with RBT3 (1024-d)")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    os.makedirs(DST, exist_ok=True)
    for fname in ("ref_train.json", "ref_val.json", "sent_ids.npy", "texts.json"):
        src, dst = os.path.join(SRC, fname), os.path.join(DST, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            print("[merged-rbt3] copied", fname)

    from nanodet_text.text_encoder import build_text_encoder

    enc = build_text_encoder({
        "name": "chinese_clip_rbt3",
        "ckpt_path": os.path.join(REPO_ROOT, "weights", "chinese_clip_rbt3_text.bin"),
        "device": args.device,
    })

    ids = np.load(os.path.join(SRC, "sent_ids.npy"))
    texts = json.load(open(os.path.join(SRC, "texts.json")))
    keys = [str(int(i)) for i in ids]
    assert all(k in texts for k in keys), "sent_ids 与 texts 键不齐"
    sentences = [texts[k] for k in keys]

    out = np.zeros((len(sentences), EMBED_DIM), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, len(sentences), BATCH):
            batch = sentences[s:s + BATCH]
            emb = enc.embed_texts(batch).cpu().numpy().astype(np.float16)
            assert emb.shape[1] == EMBED_DIM, "编码维度 {} != {}".format(emb.shape[1], EMBED_DIM)
            out[s:s + BATCH] = emb
            if (s // BATCH) % 20 == 0:
                print("[merged-rbt3] {}/{}".format(s, len(sentences)), flush=True)

    np.save(os.path.join(DST, "sent_emb.npy"), out)
    # 抽查:嵌入非零、行范数≈1
    norms = np.linalg.norm(out[:1000].astype(np.float32), axis=1)
    print("[merged-rbt3] saved {} x {} | 范数 min/max = {:.4f}/{:.4f}".format(
        *out.shape, norms.min(), norms.max()))
    assert norms.min() > 0.99 and norms.max() < 1.01, "归一化异常"


if __name__ == "__main__":
    main()
