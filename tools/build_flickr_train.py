# -*- coding: utf-8 -*-
"""merged + Flickr30k train 短语 组合训练集(攻短语域 -32pp 的正主)。

数据 = workspace/refcoco_merged(321,327 句,含全部嵌入)+ Flickr30k **train 切分**
的全部带框视觉短语(val/test 切分不进训练,test 保持评测干净)。
Flickr 短语多为 "Two young guys"/"white dog" 式名词短语,与 test 同分布;
每个 (短语, 框) 一条样本(同短语多框 = 教"任一实例都对",与 REC hit 协议一致)。

产出 workspace/refcoco_flickr_train/:
    ref_train.json / sent_emb.npy / sent_ids.npy / texts.json  (直接可训)
联合图片目录 /root/autodl-tmp/allimg/(COCO + Flickr 软链,单 img_path 兼容两种图)。

    python tools/build_flickr_train.py
"""

import json
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

SRC = os.path.join(REPO, "workspace", "refcoco_merged")
FLK = os.path.join(REPO, "workspace", "refcoco_flickr_train")
ANN_ROOT = "/tmp/flickr_annotations"
SPLIT = "/tmp/flickr_train.txt"
IMG_FLICKR = "/root/autodl-tmp/flickr30k/flickr30k-images"
IMG_COCO = "/root/autodl-tmp/COCO2017/train2017"
IMG_ALL = "/root/autodl-tmp/allimg"
SID0 = 800000          # flickr 样本 sent_id 起点
MAX_BOX_PER_PHRASE = 3 # chain 多框时最多取 3 个(按面积降序),防 "crowd" 类扇出


def parse_sentence_line(line):
    from prepare_flickr_entities import parse_sentence_line as _psl
    return _psl(line)


def parse_xml(path):
    from prepare_flickr_entities import parse_xml as _px
    return _px(path)


def main():
    import cv2
    import torch
    os.makedirs(FLK, exist_ok=True)

    train = json.load(open(os.path.join(SRC, "ref_train.json")))
    texts = json.load(open(os.path.join(SRC, "texts.json")))
    embs = np.load(os.path.join(SRC, "sent_emb.npy"))
    ids = np.load(os.path.join(SRC, "sent_ids.npy"))
    print("[flk-train] merged: {} samples, {} emb rows".format(len(train["images"]), len(ids)))

    # ---- Flickr train 短语样本 ----
    img_ids = [l.strip() for l in open(SPLIT) if l.strip()]
    flk_images, flk_anns, flk_texts = [], [], []
    emb_rows, emb_ids = [], []
    sid, ann_id, n_skip = SID0, 1, 0
    uniq = {}
    for imgid in img_ids:
        fname = imgid + ".jpg"
        fpath = os.path.join(IMG_FLICKR, fname)
        sent_path = os.path.join(ANN_ROOT, "Sentences", imgid + ".txt")
        xml_path = os.path.join(ANN_ROOT, "Annotations", imgid + ".xml")
        if not (os.path.isfile(fpath) and os.path.isfile(sent_path) and os.path.isfile(xml_path)):
            n_skip += 1
            continue
        chain_boxes = {}
        for chain, xyxy in parse_xml(xml_path):
            chain_boxes.setdefault(chain, []).append(xyxy)
        im = cv2.imread(fpath)
        if im is None:
            n_skip += 1
            continue
        h, w = im.shape[:2]
        with open(sent_path, encoding="utf-8") as f:
            lines = [l for l in f.read().split("\n") if l.strip()]
        for line in lines:
            sent = parse_sentence_line(line)
            if not sent:
                continue
            for ph in sent["phrases"]:
                boxes = chain_boxes.get(ph["chain"], [])
                if not boxes:
                    continue  # 非视觉短语
                boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                for x1, y1, x2, y2 in boxes[:MAX_BOX_PER_PHRASE]:
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 2 or bh < 2:
                        continue
                    flk_images.append(dict(id=sid, file_name=fname, width=w, height=h))
                    flk_anns.append(dict(id=ann_id, image_id=sid, category_id=1,
                                         bbox=[round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                                         area=round(bw * bh, 2), iscrowd=0))
                    ann_id += 1
                    flk_texts.append((sid, ph["text"]))
                    if ph["text"] not in uniq:
                        uniq[ph["text"]] = len(emb_rows)  # 先占位,编码后回填
                    emb_ids.append(sid)
                    emb_rows.append(ph["text"])  # 暂存文本,编码后替换为向量
                    sid += 1
    print("[flk-train] flickr train: {} samples(缺图跳过 {})".format(len(flk_images), n_skip))

    # ---- 编码唯一短语 ----
    from nanodet_text.text_encoder import ChineseCLIPTextEncoder
    enc = ChineseCLIPTextEncoder(os.path.join(REPO, "weights", "chinese_clip_vitb16_full.bin"), device="cuda:0")
    uniq_texts = sorted(set(emb_rows))
    print("[flk-train] encoding {} unique phrases ...".format(len(uniq_texts)))
    lut = {}
    with torch.no_grad():
        B = 256
        for i in range(0, len(uniq_texts), B):
            e = enc.embed_texts(uniq_texts[i:i + B]).float().cpu().numpy().astype(np.float16)
            e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
            for j, t in enumerate(uniq_texts[i:i + B]):
                lut[t] = e[j]
            if (i // B) % 50 == 0:
                print("  {}/{}".format(i, len(uniq_texts)), flush=True)
    emb_rows = np.stack([lut[t] for t in emb_rows]).astype(np.float16)

    # ---- 联合图片目录(软链,单 img_path)----
    if not os.path.isdir(IMG_ALL):
        os.makedirs(IMG_ALL)
        n1 = n2 = 0
        for f in os.listdir(IMG_COCO):
            os.symlink(os.path.join(IMG_COCO, f), os.path.join(IMG_ALL, f)); n1 += 1
        for f in os.listdir(IMG_FLICKR):
            p = os.path.join(IMG_ALL, f)
            if not os.path.exists(p):
                os.symlink(os.path.join(IMG_FLICKR, f), p); n2 += 1
        print("[flk-train] allimg: +{} coco +{} flickr symlinks".format(n1, n2))
    else:
        for f in os.listdir(IMG_FLICKR):
            p = os.path.join(IMG_ALL, f)
            if not os.path.exists(p):
                os.symlink(os.path.join(IMG_FLICKR, f), p)

    # ---- 合并落盘 ----
    out = dict(info=train.get("info", {}), licenses=train.get("licenses", []),
               categories=train["categories"],
               images=train["images"] + flk_images,
               annotations=train["annotations"] + flk_anns)
    json.dump(out, open(os.path.join(FLK, "ref_train.json"), "w"))
    emb2 = np.concatenate([embs, emb_rows], 0).astype(np.float16)
    ids2 = np.concatenate([ids, np.array(emb_ids, dtype=np.int64)], 0)
    np.save(os.path.join(FLK, "sent_emb.npy"), emb2)
    np.save(os.path.join(FLK, "sent_ids.npy"), ids2)
    texts2 = dict(texts)
    for s, t in flk_texts:
        texts2[str(s)] = t
    json.dump(texts2, open(os.path.join(FLK, "texts.json"), "w"))
    json.dump(dict(flickr_samples=len(flk_images), skipped_imgs=n_skip,
                   total_train=len(out["images"]), total_emb_rows=len(emb2),
                   iters_per_epoch_b24=len(out["images"]) // 24),
              open(os.path.join(FLK, "stats.json"), "w"), indent=1)
    print("[flk-train] DONE: train {} + {} = {} | emb {} | iters/epoch(b24) ~{}".format(
        len(train["images"]), len(flk_images), len(out["images"]), len(emb2),
        len(out["images"]) // 24))


if __name__ == "__main__":
    main()
