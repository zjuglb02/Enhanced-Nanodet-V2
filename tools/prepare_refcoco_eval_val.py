# -*- coding: utf-8 -*-
"""RefCOCO+ / RefCOCOg 的 validation parquet -> 评测用 ref json + texts json。

用途(方案A):把我们的模型放到 RefCOCO+/g 的完整 val 上做 REC 评测,
与 RefCOCO val(现有协议)构成三个数据集的横评;YOLOE 零样本用同一批 json。
与训练无关:test_refcoco.py 由 --texts 在线编码句子,不需要 sent_emb。

parquet 每行 = 一个 reference(内嵌该 ref 的全部句子,与 train parquet 同构);
逐句展开成样本,image.id = sent_id + 数据集偏移(与训练词表一致):
    refcocoplus +1,000,000;refcocog +2,000,000。
bbox 为 xyxy(经 bbox_sanity 核验)→ 转 xywh。

产物(workspace/refcoco_eval/):
    refcocoplus_val.json / refcocog_val.json : COCO 格式,每句一条样本
    texts_refcocoplus_val.json / texts_refcocog_val.json : {str(sent_id): text}

用法(仓库根目录):
    python tools/prepare_refcoco_eval_val.py \
        --parquet /tmp/refcocoplus_validation.parquet /tmp/refcocog_validation.parquet
"""

import argparse
import json
import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

IMG_DIR = "/root/autodl-tmp/COCO2017/train2017"
SPECS = [
    ("refcocoplus", 1000000),
    ("refcocog", 2000000),
]


def parse_args():
    p = argparse.ArgumentParser(description="RefCOCO+/g val parquet -> eval jsons")
    p.add_argument("--parquet", nargs=2, required=True,
                   help="依次为 refcocoplus / refcocog 的 validation parquet")
    p.add_argument("--out-dir", type=str, default="workspace/refcoco_eval")
    return p.parse_args()


def convert(path, offset, name):
    """parquet -> (images, annotations, texts);逐句一条样本。"""
    import pyarrow.parquet as pq

    rows = pq.ParquetFile(path).read().to_pydict()
    images, annotations, texts = [], [], []
    ann_id = 1
    n_miss = 0
    for r in range(len(rows["image_id"])):
        iid = int(rows["image_id"][r])
        info = json.loads(rows["raw_image_info"][r])
        fname = "{:012d}.jpg".format(iid)
        if not os.path.isfile(os.path.join(IMG_DIR, fname)):
            n_miss += 1
            continue
        x1, y1, x2, y2 = rows["bbox"][r]  # xyxy
        w, h = x2 - x1, y2 - y1
        if w < 1 or h < 1:
            continue
        for sent in rows["sentences"][r]:
            sid = int(sent["sent_id"]) + offset
            text = (sent.get("sent") or sent.get("raw") or "").strip()
            if not text:
                continue
            images.append(dict(id=sid, file_name=fname,
                               width=int(info["width"]), height=int(info["height"])))
            annotations.append(dict(id=ann_id, image_id=sid, category_id=1,
                                    bbox=[round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                                    area=round(w * h, 2), iscrowd=0))
            texts.append((sid, text))
            ann_id += 1
    print("[{}] {} 句(缺图 {} 行被丢弃)".format(name, len(images), n_miss))
    return images, annotations, texts


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, TOOLS_DIR)
    from prepare_refcoco import bbox_sanity

    for path in args.parquet:
        assert bbox_sanity(path), "bbox 不是 xyxy?请人工核对:{}".format(path)

    for path, (name, offset) in zip(args.parquet, SPECS):
        images, annotations, texts = convert(path, offset, name)
        coco = dict(
            info=dict(description="{} val (sent-level) for NanoDet-Text REC eval".format(name)),
            licenses=[], images=images, annotations=annotations,
            categories=[dict(id=1, name="目标")])
        out_json = os.path.join(args.out_dir, "{}_val.json".format(name))
        with open(out_json, "w") as f:
            json.dump(coco, f)
        with open(os.path.join(args.out_dir, "texts_{}_val.json".format(name)), "w") as f:
            json.dump({str(sid): t for sid, t in texts}, f, ensure_ascii=False)
        print("[{}] -> {}({} 图文件,{} 句)".format(
            name, out_json, len({im["file_name"] for im in images}), len(images)))


if __name__ == "__main__":
    main()
