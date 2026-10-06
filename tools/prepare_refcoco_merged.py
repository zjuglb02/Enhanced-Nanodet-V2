# -*- coding: utf-8 -*-
"""RefCOCO + RefCOCO+ + RefCOCOg(train splits)合并 -> 416_s 扩数据训练集。

动机(见 workspace/refcoco_experiment_log.md §15):416_s vs 640_l 对照证明
容量不是瓶颈(120k 句规模下 2.6x 参数零收益),杠杆在数据多样性。RefCOCO+
(无方位词、颜色/纹理指称)与 RefCOCOg(长句、场景描述)与 RefCOCO 同池
COCO 2014 图、同 jxu124 parquet schema,图片零下载。

产物(workspace/refcoco_merged/):
    ref_train.json : 三数据集 train 合并,~321k 句(每句一条样本,COCO 格式)
    ref_val.json   : 原 workspace/refcoco/ref_val.json 原样复制(协议不变)
    sent_emb.npy / sent_ids.npy / texts.json : 合并 train+val 的句嵌入与文本
    ref_train_smoke.json : 冒烟子集
sent_id 偏移:refcoco 保持原 id(val 兼容);refcocoplus +1e6;refcocog +2e6。

用法(仓库根目录):
    python tools/prepare_refcoco_merged.py \
        --parquet /tmp/refcoco_train.parquet /tmp/refcocoplus_train.parquet /tmp/refcocog_train.parquet
"""

import argparse
import json
import os
import shutil
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

IMG_DIR = "/root/autodl-tmp/COCO2017/train2017"
# 数据集 -> (parquet 文件名关键字, sent_id 偏移)
SPECS = [
    ("refcoco_train", 0),
    ("refcocoplus_train", 1000000),
    ("refcocog_train", 2000000),
]


def parse_args():
    p = argparse.ArgumentParser(description="RefCOCO/+/g train merge -> NanoDet-Text data")
    p.add_argument("--parquet", nargs=3, required=True,
                   help="依次为 refcoco/refcocoplus/refcocog 的 train parquet")
    p.add_argument("--src-dir", type=str, default="workspace/refcoco",
                   help="复用其 ref_val.json / texts.json(协议不变)")
    p.add_argument("--out-dir", type=str, default="workspace/refcoco_merged")
    p.add_argument("--ckpt", type=str,
                   default=os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin"))
    p.add_argument("--emb-batch", type=int, default=512)
    p.add_argument("--smoke-samples", type=int, default=9600)
    p.add_argument("--img-check", type=int, default=200, help="随机抽查图片存在性条数")
    return p.parse_args()


def convert_train(path, offset, name):
    """parquet -> 合并样本列表;返回 (samples, texts, n_img_missing)。"""
    import random

    import pyarrow.parquet as pq

    rows = pq.ParquetFile(path).read().to_pydict()
    samples, texts = [], []
    miss = 0
    checked = set()
    rng = random.Random(0)
    for r in range(len(rows["image_id"])):
        iid = int(rows["image_id"][r])
        info = json.loads(rows["raw_image_info"][r])
        x1, y1, x2, y2 = rows["bbox"][r]  # parquet 内为 xyxy
        w, h = x2 - x1, y2 - y1
        if w < 1 or h < 1:
            continue
        fname = "{:012d}.jpg".format(iid)
        if fname not in checked and len(checked) < 200000:
            checked.add(fname)
            if rng.random() < 0.005 and not os.path.isfile(os.path.join(IMG_DIR, fname)):
                miss += 1
        for sent in rows["sentences"][r]:
            sid = int(sent["sent_id"]) + offset
            text = (sent.get("sent") or sent.get("raw") or "").strip()
            if not text:
                continue
            samples.append(dict(
                image=dict(id=sid, file_name=fname,
                           width=int(info["width"]), height=int(info["height"])),
                bbox=[round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)]))
            texts.append((sid, text))
    print("[merge] {}: {} 句,图片抽查缺失 {}".format(name, len(samples), miss))
    return samples, texts


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, TOOLS_DIR)
    from prepare_refcoco import bbox_sanity

    for path in args.parquet:
        assert bbox_sanity(path), "bbox 不是 xyxy?请人工核对 parquet 格式:{}".format(path)

    all_samples, all_texts = [], []
    for path, (_, offset), (name, _) in zip(args.parquet, SPECS, SPECS):
        samples, texts = convert_train(path, offset, name)
        all_samples += samples
        all_texts += texts

    # 抽查缺失超阈值直接报错(避免拿不到图的样本混入训练)
    import random
    rng = random.Random(0)
    probe = rng.sample(all_samples, min(args.img_check, len(all_samples)))
    missing = [s for s in probe
               if not os.path.isfile(os.path.join(IMG_DIR, s["image"]["file_name"]))]
    assert not missing, "图片缺失 {} 例,如 {} -> 数据与本地图池不符".format(
        len(missing), missing[0]["image"]["file_name"])

    # train json
    ann_id = 1
    images, annotations = [], []
    for s in all_samples:
        x, y, w, h = s["bbox"]
        images.append(dict(s["image"]))
        annotations.append(dict(id=ann_id, image_id=s["image"]["id"], category_id=1,
                                bbox=[x, y, w, h], area=round(w * h, 2), iscrowd=0))
        ann_id += 1
    coco = dict(
        info=dict(description="RefCOCO+RefCOCO+RefCOCOg merged train for NanoDet-Text"),
        licenses=[], images=images, annotations=annotations,
        categories=[dict(id=1, name="目标")])
    train_json = os.path.join(args.out_dir, "ref_train.json")
    with open(train_json, "w") as f:
        json.dump(coco, f)
    print("[merge] train: {} 句 / {} 图 -> {}".format(
        len(annotations), len({im["file_name"] for im in images}), train_json))

    # 冒烟子集
    with open(train_json) as f:
        d = json.load(f)
    keep = set(im["id"] for im in d["images"][: args.smoke_samples])
    d["images"] = [im for im in d["images"] if im["id"] in keep]
    d["annotations"] = [a for a in d["annotations"] if a["image_id"] in keep]
    with open(os.path.join(args.out_dir, "ref_train_smoke.json"), "w") as f:
        json.dump(d, f)
    print("[merge] smoke: {} 句 -> ref_train_smoke.json".format(len(d["annotations"])))

    # val 原样复制(协议与 sent_id 零变动)
    shutil.copyfile(os.path.join(args.src_dir, "ref_val.json"),
                    os.path.join(args.out_dir, "ref_val.json"))

    # 全量句子(合并 train + 原 val 的文本)
    with open(os.path.join(args.src_dir, "texts.json")) as f:
        old_texts = json.load(f)
    with open(os.path.join(args.out_dir, "ref_val.json")) as f:
        val = json.load(f)
    val_sids = set(im["id"] for im in val["images"])
    for sid in val_sids:
        key = str(sid)
        assert key in old_texts, "val sent_id {} 缺文本".format(sid)
        all_texts.append((sid, old_texts[key]))

    # 嵌入:唯一句子串只编码一次,再按 (sid) 行展开
    import numpy as np
    import torch
    from nanodet_text.text_encoder import ChineseCLIPTextEncoder

    uniq = sorted(set(t for _, t in all_texts))
    text2row = {t: i for i, t in enumerate(uniq)}
    print("[merge] encoding {} unique sentences(共 {} 句样本)...".format(len(uniq), len(all_texts)))
    enc = ChineseCLIPTextEncoder(args.ckpt)
    uniq_emb = np.zeros((len(uniq), 512), dtype=np.float16)
    t0 = __import__("time").time()
    for i in range(0, len(uniq), args.emb_batch):
        e = enc.embed_texts(uniq[i: i + args.emb_batch]).cpu().numpy().astype(np.float16)
        uniq_emb[i: i + e.shape[0]] = e
        if (i // args.emb_batch) % 50 == 0:
            print("[merge]   {}/{}  ({:.0f} 句/s)".format(
                i, len(uniq), i / max(__import__("time").time() - t0, 1e-9)), flush=True)

    rows = sorted(set(all_texts))  # 与原 prepare 一致:按 (sid, text) 排序
    embs = np.zeros((len(rows), 512), dtype=np.float16)
    for r, (sid, t) in enumerate(rows):
        embs[r] = uniq_emb[text2row[t]]
    np.save(os.path.join(args.out_dir, "sent_emb.npy"), embs)
    np.save(os.path.join(args.out_dir, "sent_ids.npy"),
            np.array([sid for sid, _ in rows], dtype=np.int64))
    with open(os.path.join(args.out_dir, "texts.json"), "w") as f:
        json.dump({str(sid): t for sid, t in rows}, f, ensure_ascii=False)
    print("[merge] embeddings -> {}/sent_emb.npy {},耗时 {:.0f}s".format(
        args.out_dir, embs.shape, __import__("time").time() - t0))


if __name__ == "__main__":
    main()
