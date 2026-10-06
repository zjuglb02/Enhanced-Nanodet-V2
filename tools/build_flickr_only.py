# -*- coding: utf-8 -*-
"""从 merged+Flickr 组合训练集里抽出 Flickr-only 训练集(验证"两域混合互扰"猜想)。

⚠ 组合集存在已知 id 冲突:merged train sent_id 上限 2,104,559 与 flickr 的
800,000+ 命名空间重叠 120,191 个(LUT 后写覆盖,影响混合训练监督,不影响评测
——val id 222-142,043 与 flickr 段零重叠)。因此本脚本**不按 id 过滤**,按
拼接位置取尾部:flickr images/anns 是组合 json 的最后 565,392 条,emb 行是
npy 尾部 565,392 行(合并段 = 321,327 train + 10,834 val = 332,161 行)。
样本 id 沿用 800000+(单源数据集内无冲突)。

产出 workspace/refcoco_flickr_only/:
    ref_train.json / sent_emb.npy / sent_ids.npy / texts.json / stats.json

    python tools/build_flickr_only.py
"""

import json
import os

import numpy as np

SRC = os.path.join("workspace", "refcoco_flickr_train")
DST = os.path.join("workspace", "refcoco_flickr_only")


def main():
    os.makedirs(DST, exist_ok=True)
    train = json.load(open(os.path.join(SRC, "ref_train.json")))
    texts = json.load(open(os.path.join(SRC, "texts.json")))
    embs = np.load(os.path.join(SRC, "sent_emb.npy"))
    ids = np.load(os.path.join(SRC, "sent_ids.npy"))

    flk_imgs = [im for im in train["images"]
                if len(os.path.splitext(im["file_name"])[0]) != 12]
    n = len(flk_imgs)
    assert n == 565392, "flickr 样本数异常: {}".format(n)
    # 尾部位置切分(见文件头说明);切完回验名字
    pos_imgs = train["images"][-n:]
    pos_anns = train["annotations"][-n:]
    assert all(len(os.path.splitext(im["file_name"])[0]) != 12 for im in pos_imgs), \
        "尾部位置切分与名字过滤不一致"
    flk_embs = embs[-n:]
    flk_sids = ids[-n:]
    assert len(flk_sids) == n and int(flk_sids[0]) == pos_imgs[0]["id"], \
        "emb 尾部行与 image 记录未对齐"
    flk_texts = {str(im["id"]): texts[str(im["id"])]
                 for im in pos_imgs if str(im["id"]) in texts}

    out = dict(info=train.get("info", {}), licenses=train.get("licenses", []),
               categories=train["categories"], images=pos_imgs,
               annotations=pos_anns)
    json.dump(out, open(os.path.join(DST, "ref_train.json"), "w"))
    np.save(os.path.join(DST, "sent_emb.npy"), flk_embs.astype(np.float16))
    np.save(os.path.join(DST, "sent_ids.npy"), flk_sids)
    json.dump(flk_texts, open(os.path.join(DST, "texts.json"), "w"))
    json.dump(dict(samples=n, emb_rows=int(len(flk_sids)),
                   iters_per_epoch_b24=n // 24),
              open(os.path.join(DST, "stats.json"), "w"), indent=1)
    print("[flk-only] DONE: {} samples | emb {} | texts {} | iters/epoch(b24) ~{}".format(
        n, len(flk_sids), len(flk_texts), n // 24))


if __name__ == "__main__":
    main()
