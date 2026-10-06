# -*- coding: utf-8 -*-
"""YOLOE 零样本 REC/短语定位评测(与 tools/test_refcoco.py 协议完全对齐)。

区别于 /tmp/eval_yoloe_rec.py(300 句硬编码),本脚本参数化:
任意 --ref-json + --texts 组合(RefCOCO/+/g val、Flickr30k Entities test),
--max-refs 0 = 全量。协议:每句文本提示 → 预测框取分数 top-1;IoU>=0.5
且命中该样本任意一个 GT 框记对(多 GT = Flickr chain 并集口径);空预测记错。

用法(仓库根目录):
    python tools/eval_yoloe_rec.py --ref-json workspace/refcoco_eval/refcocoplus_val.json \
        --texts workspace/refcoco_eval/texts_refcocoplus_val.json \
        --img-dir /root/autodl-tmp/COCO2017/train2017 --weights yoloe-v8s-seg.pt
"""

import argparse
import json
import os
import time


def parse_args():
    p = argparse.ArgumentParser(description="YOLOE zero-shot REC eval (top-1, IoU>=0.5)")
    p.add_argument("--ref-json", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--img-dir", required=True)
    p.add_argument("--weights", default="yoloe-v8s-seg.pt")
    p.add_argument("--max-refs", type=int, default=0, help="0 = 全量")
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    from ultralytics import YOLOE

    model = YOLOE(args.weights)
    # 关键:get_text_pe 用 param.device 决定文本塔设备,且默认每次调用都重新
    # torch.jit.load 600MB 文本塔(cache_clip_model=False)。先整体上 GPU,
    # 再走内部缓存接口,单句开销从 ~0.65s 降到 ~0.1s。
    model.to(args.device)

    data = json.load(open(args.ref_json))
    texts = json.load(open(args.texts))
    gt_by_img = {}
    for a in data["annotations"]:
        gt_by_img.setdefault(a["image_id"], []).append(a["bbox"])  # xywh
    imgs = data["images"] if args.max_refs <= 0 else data["images"][: args.max_refs]

    n_ok = n_tot = n_empty = 0
    t0 = time.time()
    for i, info in enumerate(imgs):
        sent = texts.get(str(info["id"]))
        if not sent:
            continue
        n_tot += 1
        pe = model.model.get_text_pe([sent], cache_clip_model=True)  # 单句词表,文本塔缓存复用
        model.set_classes([sent], pe)
        r = model.predict(os.path.join(args.img_dir, info["file_name"]),
                          conf=args.conf, verbose=False, device=args.device)[0]
        if r.boxes is None or len(r.boxes) == 0:
            n_empty += 1
            continue
        x1, y1, x2, y2 = map(float, r.boxes.xyxy[0].tolist())  # 已按分数排序
        hit = False
        for gx, gy, gw, gh in gt_by_img.get(info["id"], []):
            ix = max(0, min(x2, gx + gw) - max(x1, gx))
            iy = max(0, min(y2, gy + gh) - max(y1, gy))
            inter = ix * iy
            union = (x2 - x1) * (y2 - y1) + gw * gh - inter
            if union > 0 and inter / union >= 0.5:
                hit = True
                break
        n_ok += hit
        if (i + 1) % 200 == 0:
            print("[yoloe] {}/{} acc={:.4f} ({:.1f} 句/s)".format(
                i + 1, len(imgs), n_ok / max(n_tot, 1), (i + 1) / (time.time() - t0)),
                flush=True)
    print("DONE: {}/{} = {:.4f} acc@0.5 | 空预测 {}".format(
        n_ok, n_tot, n_ok / max(n_tot, 1), n_empty))


if __name__ == "__main__":
    main()
