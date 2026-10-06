# -*- coding: utf-8 -*-
"""RefCOCO(jxu124/refcoco parquet 版)-> NanoDet-Text 逐样本文本条件训练数据。

产物(workspace/refcoco/):
    ref_train.json / ref_val.json : COCO 格式,每条样本 = 一句指称
        (images[].id = sent_id,该句唯一的 GT 框挂在同名 image_id 下)
    sent_emb.npy  / sent_ids.npy  : 句嵌入矩阵 [N,512] fp16 + 对应 sent_id
    texts.json                    : sent_id -> 句子文本(评测/演示用)
    ref_train_smoke.json          : 训练冒烟用小子集

图片零下载:RefCOCO 基于 COCO 2014 划分,与本地 COCO2017/train2017 为同一批图,
file_name 直接映射为 2017 文件名。

用法(仓库根目录):
    python tools/prepare_refcoco.py \
        --parquet /tmp/refcoco_train.parquet /tmp/refcoco_val.parquet \
        --splits train val --out-dir workspace/refcoco
"""

import argparse
import json
import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def parse_args():
    p = argparse.ArgumentParser(description="RefCOCO parquet -> NanoDet-Text data")
    p.add_argument("--parquet", nargs=2, action="append", required=True,
                   metavar=("SPLIT", "PATH"),
                   help="split 与 parquet 路径,如 train /tmp/refcoco_train.parquet")
    p.add_argument("--out-dir", type=str, default="workspace/refcoco")
    p.add_argument("--ckpt", type=str,
                   default=os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin"))
    p.add_argument("--emb-batch", type=int, default=512)
    p.add_argument("--smoke-samples", type=int, default=4800)
    p.add_argument("--skip-emb", action="store_true", help="跳过句嵌入计算(已有缓存时)")
    return p.parse_args()


def convert_split(split, path, out_dir):
    """parquet -> COCO json(每句一条样本)+ 收集句子。"""
    import pyarrow.parquet as pq

    rows = pq.ParquetFile(path).read().to_pydict()
    images, annotations, texts = [], [], []
    ann_id = 1
    for r in range(len(rows["image_id"])):
        info = json.loads(rows["raw_image_info"][r])
        iid = int(rows["image_id"][r])
        x1, y1, x2, y2 = rows["bbox"][r]  # parquet 内为 xyxy
        w, h = x2 - x1, y2 - y1
        if w < 1 or h < 1:
            continue
        file_name = "{:012d}.jpg".format(iid)  # 2014 文件名 -> 本地 2017 同名图
        for sent in rows["sentences"][r]:
            sid = int(sent["sent_id"])
            text = (sent.get("sent") or sent.get("raw") or "").strip()
            if not text:
                continue
            images.append(dict(id=sid, file_name=file_name,
                               width=int(info["width"]), height=int(info["height"])))
            annotations.append(dict(id=ann_id, image_id=sid, category_id=1,
                                    bbox=[round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                                    area=round(w * h, 2), iscrowd=0))
            ann_id += 1
            texts.append((sid, text))
    coco = dict(
        info=dict(description="RefCOCO (jxu124 parquet) for NanoDet-Text per-sample training"),
        licenses=[],
        images=images,
        annotations=annotations,
        categories=[dict(id=1, name="目标")],
    )
    out_json = os.path.join(out_dir, "ref_{}.json".format(split))
    with open(out_json, "w") as f:
        json.dump(coco, f)
    print("[refcoco] {}: {} samples / {} images -> {}".format(
        split, len(annotations), len({im["file_name"] for im in images}), out_json))
    return texts, out_json


def bbox_sanity(path, n_check=100):
    """抽查 bbox 是否 xyxy(与 segmentation 多边形外包盒对比)。"""
    import json as _json

    import pyarrow.parquet as pq

    rows = pq.ParquetFile(path).read(columns=["bbox", "raw_anns"]).to_pydict()
    total = min(n_check, len(rows["bbox"]))
    better_xyxy = 0
    for i in range(total):
        try:
            seg = _json.loads(rows["raw_anns"][i])["segmentation"]
            if not isinstance(seg, list) or not seg[0]:
                continue
            xs, ys = seg[0][0::2], seg[0][1::2]
            gx1, gy1, gx2, gy2 = min(xs), min(ys), max(xs), max(ys)
            b = rows["bbox"][i]
            def iou(p):
                px1, py1, px2, py2 = p
                ix = max(0, min(px2, gx2) - max(px1, gx1))
                iy = max(0, min(py2, gy2) - max(py1, gy1))
                inter = ix * iy
                a1 = (px2 - px1) * (py2 - py1)
                a2 = (gx2 - gx1) * (gy2 - gy1)
                return inter / max(a1 + a2 - inter, 1e-9)
            if iou(b) > iou([b[0], b[1], b[0] + b[2], b[1] + b[3]]):
                better_xyxy += 1
        except Exception:
            continue
    print("[refcoco] bbox 格式抽查: {}/{} 行 xyxy 解释更贴合 segmentation".format(
        better_xyxy, total))
    return better_xyxy >= total * 0.8


def compute_embeddings(all_texts, out_dir, ckpt, batch):
    """全部句子 -> ChineseCLIP 文本嵌入(裸句,无模板),fp16 落盘。"""
    import numpy as np
    import torch

    from nanodet_text.text_encoder import ChineseCLIPTextEncoder

    all_texts = sorted(set(all_texts))
    print("[refcoco] encoding {} unique sentences ...".format(len(all_texts)))
    enc = ChineseCLIPTextEncoder(ckpt)
    embs = np.zeros((len(all_texts), 512), dtype=np.float16)
    for i in range(0, len(all_texts), batch):
        chunk = [t for _, t in all_texts[i : i + batch]]
        e = enc.embed_texts(chunk).cpu().numpy().astype(np.float16)
        embs[i : i + e.shape[0]] = e
        if (i // batch) % 20 == 0:
            print("[refcoco]   {}/{}".format(i, len(all_texts)), flush=True)
    np.save(os.path.join(out_dir, "sent_emb.npy"), embs)
    np.save(os.path.join(out_dir, "sent_ids.npy"),
            np.array([sid for sid, _ in all_texts], dtype=np.int64))
    texts_map = {str(sid): t for sid, t in all_texts}
    with open(os.path.join(out_dir, "texts.json"), "w") as f:
        json.dump(texts_map, f, ensure_ascii=False)
    print("[refcoco] embeddings -> {}/sent_emb.npy {}".format(out_dir, embs.shape))
    del enc


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    all_texts = []
    train_json = None
    for split, path in args.parquet:
        if split == args.parquet[0][0]:  # 第一个 split 做格式抽查
            assert bbox_sanity(path), "bbox 不是 xyxy?请人工核对 parquet 格式"
        texts, out_json = convert_split(split, path, args.out_dir)
        all_texts += texts
        if split == "train":
            train_json = out_json

    # 冒烟小子集(训练 json 的前 N 条样本)
    if train_json and args.smoke_samples > 0:
        with open(train_json) as f:
            d = json.load(f)
        keep = set(im["id"] for im in d["images"][: args.smoke_samples])
        d["images"] = [im for im in d["images"] if im["id"] in keep]
        d["annotations"] = [a for a in d["annotations"] if a["image_id"] in keep]
        smoke_json = os.path.join(args.out_dir, "ref_train_smoke.json")
        with open(smoke_json, "w") as f:
            json.dump(d, f)
        print("[refcoco] smoke subset: {} samples -> {}".format(len(d["annotations"]), smoke_json))

    if not args.skip_emb:
        compute_embeddings(all_texts, args.out_dir, args.ckpt, args.emb_batch)


if __name__ == "__main__":
    main()
