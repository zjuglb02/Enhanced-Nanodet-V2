# -*- coding: utf-8 -*-
"""用英文 CLIP 文本塔重编 refcoco_merged 句嵌入 -> workspace/refcoco_merged_en/。

目的:英文编码器训练对照实验(唯一变量 = 文本嵌入空间)。句子/json/sent_ids
与 workspace/refcoco_merged/ 完全一致,仅 sent_emb.npy 换为 OpenAI CLIP ViT-B/16
编码(经 build_text_encoder 分发,name=clip_en,与训练/评测同一入口)。

用法:
    python tools/build_merged_en.py [--device cuda:0]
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
DST = os.path.join(REPO_ROOT, "workspace", "refcoco_merged_en")
BATCH = 1024


def main():
    p = argparse.ArgumentParser(description="Rebuild merged sent_emb with English CLIP")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    os.makedirs(DST, exist_ok=True)
    for fname in ("ref_train.json", "ref_val.json", "sent_ids.npy", "texts.json"):
        src, dst = os.path.join(SRC, fname), os.path.join(DST, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            print("[merged-en] copied", fname)

    from nanodet_text.text_encoder import build_text_encoder

    enc = build_text_encoder({
        "name": "clip_en",
        "ckpt_path": os.path.join(REPO_ROOT, "weights", "clip_vitb16_en_text.bin"),
        "device": args.device,
    })

    ids = np.load(os.path.join(SRC, "sent_ids.npy"))
    texts = json.load(open(os.path.join(SRC, "texts.json")))
    keys = [str(int(i)) for i in ids]
    assert all(k in texts for k in keys), "sent_ids 与 texts 键不齐"
    sentences = [texts[k] for k in keys]

    out = np.zeros((len(sentences), 512), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, len(sentences), BATCH):
            batch = sentences[s:s + BATCH]
            emb = enc.embed_texts(batch).cpu().numpy().astype(np.float16)
            out[s:s + BATCH] = emb
            if (s // BATCH) % 20 == 0:
                print("[merged-en] {}/{}".format(s, len(sentences)), flush=True)

    np.save(os.path.join(DST, "sent_emb.npy"), out)
    # 抽查:嵌入非零、行范数≈1
    norms = np.linalg.norm(out[:1000].astype(np.float32), axis=1)
    print("[merged-en] saved {} x {} | 范数 min/max = {:.4f}/{:.4f}".format(
        *out.shape, norms.min(), norms.max()))
    assert norms.min() > 0.99 and norms.max() < 1.01, "归一化异常"


if __name__ == "__main__":
    main()
