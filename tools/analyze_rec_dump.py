#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对 test_refcoco.py --dump 的逐句结果做错误归因。

分桶:
  ok                 IoU>=0.5
  no_det             没有检出框
  loc_0_50           0 < IoU < 0.5        -> 定位不准(粗框/偏移)
  wrong_obj_conf     IoU=0 且 score>=阈值  -> 自信地指错对象(文本理解)
  weak_det           IoU=0 且 score< 阈值  -> 检出弱
  cross_match        预测框与同图其他句子的 GT 框 IoU>=0.5(且与目标 <0.3)
                     -> 确证指到了另一个指称物(理解错的子集)

用法:
    python tools/analyze_rec_dump.py --dump dump.jsonl \
        --ref-json workspace/refcoco_merged_rbt3/ref_val.json [--conf 0.3]
"""
import argparse
import json
from collections import defaultdict


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dump", required=True)
    p.add_argument("--ref-json", required=True)
    p.add_argument("--conf", type=float, default=0.3)
    args = p.parse_args()

    ref = json.load(open(args.ref_json))
    gt = defaultdict(list)      # sent_id -> [xyxy]
    by_file = defaultdict(list)  # file_name -> [sent_id]
    id2file = {}
    for im in ref["images"]:
        id2file[im["id"]] = im["file_name"]
        by_file[im["file_name"]].append(im["id"])
    for a in ref["annotations"]:
        x, y, w, h = a["bbox"]
        gt[a["image_id"]].append([x, y, x + w, y + h])

    recs = [json.loads(l) for l in open(args.dump)]
    n = len(recs)
    buckets = defaultdict(int)
    for r in recs:
        if r["ok"]:
            buckets["ok"] += 1
            continue
        pred, score, iou_v = r.get("pred"), r.get("score"), r["iou"]
        if pred is None:
            buckets["no_det"] += 1
            continue
        if iou_v > 0:
            buckets["loc_0_50"] += 1
            continue
        # IoU=0:是否指到了同图其他指称物
        cross = False
        for sid in by_file[id2file[r["sent_id"]]]:
            if sid == r["sent_id"]:
                continue
            for box in gt[sid]:
                if iou(pred, box) >= 0.5:
                    # 其他句的 GT 还需与本句目标基本不重叠,才算"另一个物体"
                    if all(iou(box, t) < 0.3 for t in gt[r["sent_id"]]):
                        cross = True
                    break
            if cross:
                break
        if cross:
            buckets["cross_match"] += 1
        elif score is not None and score >= args.conf:
            buckets["wrong_obj_conf"] += 1
        else:
            buckets["weak_det"] += 1

    fails = n - buckets["ok"]
    print("total={} ok={} fail={} (acc={:.4f})".format(
        n, buckets["ok"], fails, buckets["ok"] / n))
    order = ["cross_match", "wrong_obj_conf", "loc_0_50", "weak_det", "no_det"]
    for k in order:
        v = buckets[k]
        print("  {:14s} {:5d}  {:5.1%} of fail  {:5.1%} of total".format(
            k, v, v / fails, v / n))
    comp = buckets["cross_match"] + buckets["wrong_obj_conf"]
    print("理解类(指错对象,含 cross_match) = {} ({:.1%} of fail);"
          " 定位类(loc_0_50) = {} ({:.1%} of fail)".format(
              comp, comp / fails, buckets["loc_0_50"],
              buckets["loc_0_50"] / fails))


if __name__ == "__main__":
    main()

