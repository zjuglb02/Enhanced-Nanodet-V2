# -*- coding: utf-8 -*-
"""短语增强训练集构建(治 Flickr 短语域 -32pp 的结构性短板)。

失败模式:merged 训练集被完整指称句主导,裸类词/超短短语(“man”“white dog”
这类 Flickr 风格查询)是分布外,模型不知该检测什么。两个增量来源:

  Source A  COCO train2017 类名样本:每图每出现的类别取最大实例框,
            查询句 = COCO 英文类名(与现协议一致,英文过中文CLIP文本塔)。
            同图多类名样本互为 distractor_vocab 硬负例,直接教类别词判别。
  Source B  merged 训练集中 <=8 字符的短指称句整体复制一份(过采样,
            把数据分布往短语端重加权;嵌入行直接复制,无需重新编码)。

输出 workspace/refcoco_merged_phrase/:
    ref_train.json / sent_emb.npy / sent_ids.npy / texts.json / phrase_stats.json
val 不变(评测协议沿用 workspace/refcoco_merged/ref_val.json)。

    python tools/build_phrase_aug.py \
        --coco-ann /root/autodl-tmp/COCO2017/annotations/instances_train2017.json \
        --per-class-cap 500 --max-short-len 8
"""

import argparse
import collections
import json
import os
import random
import sys

import numpy as np

if os.path.dirname(os.path.dirname(os.path.abspath(__file__))) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "workspace", "refcoco_merged")
DST = os.path.join(REPO, "workspace", "refcoco_merged_phrase")
SID_A = 500000   # Source A(COCO 类名)sent_id 起点
SID_B = 600000   # Source B(短句复制)sent_id 起点


def parse_args():
    p = argparse.ArgumentParser(description="build phrase-augmented RefCOCO train set")
    p.add_argument("--coco-ann", default="/root/autodl-tmp/COCO2017/annotations/instances_train2017.json")
    p.add_argument("--per-class-cap", type=int, default=500)
    p.add_argument("--max-short-len", type=int, default=8)
    p.add_argument("--ckpt", default=os.path.join(REPO, "weights", "chinese_clip_vitb16_full.bin"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(DST, exist_ok=True)

    train = json.load(open(os.path.join(SRC, "ref_train.json")))
    texts = json.load(open(os.path.join(SRC, "texts.json")))
    embs = np.load(os.path.join(SRC, "sent_emb.npy"))
    ids = np.load(os.path.join(SRC, "sent_ids.npy"))
    lut = {int(i): r for r, i in enumerate(ids)}
    train_ids = {im["id"] for im in train["images"]}
    print("[phrase] base train: {} samples, emb rows {}".format(len(train["images"]), len(ids)))

    new_images, new_anns, new_texts = [], [], []
    new_emb_rows, new_emb_ids = [], []
    nid = 1  # 新 ann id(与训练样本 sent_id 解耦,只要求唯一)

    # ---- Source A: COCO 类名 ----
    print("[phrase] loading COCO instances ...")
    coco = json.load(open(args.coco_ann))
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    img_meta = {im["id"]: im for im in coco["images"]}
    by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            continue
        by_img[a["image_id"]].append(a)
    del coco

    pairs = []  # (cat_name, img_id, box_xywh, area)
    for iid, anns in by_img.items():
        best = {}
        for a in anns:
            c = a["category_id"]
            if c not in best or a["area"] > best[c]["area"]:
                best[c] = a
        for c, a in best.items():
            pairs.append((cat_name[c], iid, a["bbox"], a["area"]))
    random.shuffle(pairs)
    per_cls = collections.Counter()
    kept_a = []
    for name, iid, box, _ in pairs:
        if per_cls[name] >= args.per_class_cap:
            continue
        per_cls[name] += 1
        kept_a.append((name, iid, box))
        if len(kept_a) >= args.per_class_cap * len(cat_name) * 2:
            break
    print("[phrase] source A kept {} ({} classes used)".format(len(kept_a), len(per_cls)))

    from nanodet_text.text_encoder import ChineseCLIPTextEncoder
    enc = ChineseCLIPTextEncoder(args.ckpt, device=args.device)
    uniq = sorted({n for n, _, _ in kept_a})
    with __import__("torch").no_grad():
        uemb = enc.embed_texts(uniq).float().cpu().numpy().astype(np.float16)
    uemb = uemb / (np.linalg.norm(uemb, axis=1, keepdims=True) + 1e-9)
    uemb_lut = {n: uemb[r] for r, n in enumerate(uniq)}

    for k, (name, iid, box) in enumerate(kept_a):
        im = img_meta[iid]
        sid = SID_A + k
        new_images.append(dict(id=sid, file_name="{:012d}.jpg".format(iid),
                               width=im["width"], height=im["height"]))
        new_anns.append(dict(id=nid, image_id=sid, category_id=1,
                             bbox=[round(float(v), 2) for v in box],
                             area=round(float(box[2] * box[3]), 2), iscrowd=0))
        nid += 1
        new_texts.append((sid, name))
        new_emb_rows.append(uemb_lut[name])
        new_emb_ids.append(sid)

    # ---- Source B: 短指称句复制 ----
    src_img = {im["id"]: im for im in train["images"]}
    ann_by_img = {a["image_id"]: a for a in train["annotations"]}
    n_b = 0
    for sid_s, text in texts.items():
        sid = int(sid_s)
        if sid not in train_ids or len(text) > args.max_short_len:
            continue
        im = src_img[sid]
        new_sid = SID_B + sid
        new_images.append(dict(id=new_sid, file_name=im["file_name"],
                               width=im["width"], height=im["height"]))
        ann = ann_by_img[sid]
        new_anns.append(dict(id=nid, image_id=new_sid, category_id=1,
                             bbox=ann["bbox"], area=ann["area"], iscrowd=0))
        nid += 1
        new_texts.append((new_sid, text))
        row = lut[sid]
        new_emb_rows.append(embs[row])
        new_emb_ids.append(new_sid)
        n_b += 1
    print("[phrase] source B duplicated {} short refs (<= {} chars)".format(n_b, args.max_short_len))

    # ---- 落盘 ----
    out_json = dict(info=train.get("info", {}), licenses=train.get("licenses", []),
                    categories=train["categories"])
    out_json["images"] = train["images"] + new_images
    out_json["annotations"] = train["annotations"] + new_anns
    json.dump(out_json, open(os.path.join(DST, "ref_train.json"), "w"))
    emb2 = np.concatenate([embs, np.stack(new_emb_rows)], 0).astype(np.float16)
    ids2 = np.concatenate([ids, np.array(new_emb_ids, dtype=np.int64)], 0)
    np.save(os.path.join(DST, "sent_emb.npy"), emb2)
    np.save(os.path.join(DST, "sent_ids.npy"), ids2)
    texts2 = dict(texts)
    for sid, t in new_texts:
        texts2[str(sid)] = t
    json.dump(texts2, open(os.path.join(DST, "texts.json"), "w"))
    json.dump(dict(source_a=len(kept_a), per_class=dict(per_cls), source_b=n_b,
                   total_train=len(out_json["images"]), total_emb_rows=len(emb2)),
              open(os.path.join(DST, "phrase_stats.json"), "w"), ensure_ascii=False, indent=1)
    print("[phrase] DONE: train {} + {} = {} samples | emb rows {} | iters/epoch(b24) ~{}".format(
        len(train["images"]), len(new_images), len(out_json["images"]),
        len(emb2), len(out_json["images"]) // 24))


if __name__ == "__main__":
    main()
