# -*- coding: utf-8 -*-
"""Top-K 候选诊断 + CLIP 重排 + 多尺度 TTA 的 REC 评测(新评估路线的验证脚本)。

回答三个问题(单次遍历同时给出):
  A. oracle@K   :top-K 候选里含 GT(IoU>=0.5)的比例 —— 重排路线的天花板
  B. rerank@K   :冻结 Chinese-CLIP 视觉塔对 top-K 候选裁块重打分后的 top-1 精度
  C. TTA top-1  :多尺度(默认 416+608)跨尺度 NMS 融合后的 top-1 精度
对照基线 = 各尺度单独的 top-1(应与 tools/test_refcoco.py 一致)。

    python tools/eval_topk_rerank.py --config config/refcoco_text_416_s_v5L.yml \
        --model workspace/refcoco_text_416_s_v5L/epoch_snapshots/model_epoch12.ckpt \
        --ref-json workspace/refcoco/ref_val.json --texts workspace/refcoco/texts.json \
        --scales 416,608 --topk 5
"""

import argparse
import copy
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
for p in (REPO_ROOT, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanodet_text  # noqa: F401  注册 build_model 补丁

from nanodet.data.transform import Pipeline  # noqa: E402
from nanodet.model.arch import build_model  # noqa: E402
from nanodet.util import load_config, cfg  # noqa: E402
from nanodet_text.text_encoder import ChineseCLIPTextEncoder  # noqa: E402
from nanodet_text.visual_encoder import ChineseCLIPVisualEncoder  # noqa: E402
from test_refcoco import load_checkpoint_weights  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="top-K oracle / CLIP rerank / multi-scale TTA")
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ref-json", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--img-dir", default="/root/autodl-tmp/COCO2017/train2017")
    p.add_argument("--scales", default="416,608", help="逗号分隔的推理输入边长")
    p.add_argument("--flip-tta", action="store_true", help="每尺度额外水平翻转推理")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--max-refs", type=int, default=0)
    p.add_argument("--weights", default="raw", choices=["raw", "ema"])
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def greedy_nms(dets, iou_thr):
    """dets: [N,5](xyxy,score) -> 保序去重。"""
    if len(dets) == 0:
        return dets
    order = np.argsort(-dets[:, 4])
    keep = []
    for idx in order:
        b = dets[idx]
        ok = True
        for k in keep:
            bk = dets[k]
            ix = max(0, min(b[2], bk[2]) - max(b[0], bk[0]))
            iy = max(0, min(b[3], bk[3]) - max(b[1], bk[1]))
            inter = ix * iy
            u = (b[2] - b[0]) * (b[3] - b[1]) + (bk[2] - bk[0]) * (bk[3] - bk[1]) - inter
            if u > 0 and inter / u > iou_thr:
                ok = False
                break
        if ok:
            keep.append(idx)
    return dets[keep]


def iou_hit(px1, py1, px2, py2, gts):
    for gx, gy, gw, gh in gts:
        ix = max(0, min(px2, gx + gw) - max(px1, gx))
        iy = max(0, min(py2, gy + gh) - max(py1, gy))
        inter = ix * iy
        union = (px2 - px1) * (py2 - py1) + gw * gh - inter
        if union > 0 and inter / union >= 0.5:
            return True
    return False


def main():
    args = parse_args()
    load_config(cfg, args.config)
    scales = [int(s) for s in args.scales.split(",")]

    model_cfg = copy.deepcopy(cfg.model)
    model_cfg.arch.pop("class_names", None)
    model_cfg.arch.pop("text_encoder", None)
    model_cfg.arch.pop("templates", None)
    model = build_model(model_cfg)
    mode = load_checkpoint_weights(model, args.model, args.weights)
    print("[rerank] 权重模式: {} ({})".format(args.weights, mode), flush=True)
    model = model.to(args.device).eval()

    ckpt_path = cfg.model.arch.get("text_encoder", {}).get(
        "ckpt_path", os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin"))
    tenc = ChineseCLIPTextEncoder(ckpt_path, device=args.device)
    venc = ChineseCLIPVisualEncoder(ckpt_path, device=args.device).eval()

    data = json.load(open(args.ref_json))
    texts = json.load(open(args.texts))
    gt_by_img = {}
    for a in data["annotations"]:
        gt_by_img.setdefault(a["image_id"], []).append(a["bbox"])
    imgs = data["images"] if args.max_refs <= 0 else data["images"][: args.max_refs]

    pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)
    stat = dict(n=0)
    for s in scales:
        stat["top1_{}".format(s)] = 0
    stat["tta_top1"] = 0
    for k in (1, 3, 5, 10):
        if k <= args.topk:
            stat["oracle{}".format(k)] = 0
    stat["rerank"] = 0
    stat["fuse50"] = 0
    stat["fuse30"] = 0
    stat["fuse50_gain_only"] = 0  # tta_top1 错但融合重排对

    t0 = time.time()
    for i, info in enumerate(imgs):
        sent = texts.get(str(info["id"]))
        if not sent:
            continue
        img = cv2.imread(os.path.join(args.img_dir, info["file_name"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = gt_by_img.get(info["id"], [])
        emb = tenc.embed_texts([sent])
        model.set_text_embeddings(emb, names=[sent])

        all_dets = []
        for s in scales:
            for flip in ((False, True) if args.flip_tta else (False,)):
                cur = img[:, ::-1, :] if flip else img
                meta = dict(img_info=dict(file_name=info["file_name"], height=h, width=w, id=0),
                            raw_img=cur, img=cur)
                meta = pipeline(None, meta, (s, s))
                meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1)).unsqueeze(0).to(args.device)
                meta["img_info"]["height"] = np.array([h])
                meta["img_info"]["width"] = np.array([w])
                meta["img_info"]["id"] = np.array([0])
                meta["raw_img"] = [cur]
                meta["warp_matrix"] = [meta["warp_matrix"]]
                with torch.no_grad():
                    results = model.inference(meta)
                det = results[0].get(0, [])
                if not det:
                    continue
                arr = np.asarray([d[:5] for d in det], dtype=np.float64).copy()
                if flip:  # 框坐标从翻转图映射回原图
                    x1 = w - arr[:, 2]
                    x2 = w - arr[:, 0]
                    arr[:, 0], arr[:, 2] = x1, x2
                all_dets.append(arr)
                if not flip:
                    stat["top1_{}".format(s)] += int(iou_hit(*arr[np.argmax(arr[:, 4])][:4], gts))
        if not all_dets:
            continue
        cat = np.concatenate(all_dets, 0)
        kept = greedy_nms(cat, args.nms_iou)
        cand = kept[: args.topk]
        stat["n"] += 1
        hit_any = [iou_hit(*b[:4], gts) for b in cand]
        stat["tta_top1"] += int(hit_any[0])
        for k in (1, 3, 5, 10):
            if k <= args.topk:
                stat["oracle{}".format(k)] += int(any(hit_any[:k]))

        # CLIP 重排:对 top-K 裁块重打分;纯 CLIP 与 融合(检测分+CLIP分)三口径
        boxes = [[max(b[0], 0), max(b[1], 0), min(b[2], w), min(b[3], h)] for b in cand]
        good = [j for j, b in enumerate(boxes) if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
        det_scores = np.array([cand[j][4] for j in good], dtype=np.float64)
        if good:
            with torch.no_grad():
                crop_emb = venc.embed_crop(img, [boxes[j] for j in good])  # [n,512]
                sims = (crop_emb @ emb.t()).squeeze(1).float().cpu().numpy()

            def minmax(v):
                rng = v.max() - v.min()
                return (v - v.min()) / rng if rng > 0 else np.ones_like(v)

            cn, dn = minmax(sims), minmax(det_scores)
            picks = {
                "rerank": good[int(np.argmax(sims))],
                "fuse50": good[int(np.argmax(0.5 * dn + 0.5 * cn))],
                "fuse30": good[int(np.argmax(0.3 * dn + 0.7 * cn))],
            }
        else:
            picks = {k: 0 for k in ("rerank", "fuse50", "fuse30")}
        for key, best in picks.items():
            stat[key] += int(hit_any[best])
        stat["fuse50_gain_only"] += int(hit_any[picks["fuse50"]] and not hit_any[0])

        if (i + 1) % 200 == 0:
            n = max(stat["n"], 1)
            print("[rerank] {}/{} | tta_top1 {:.4f} | oracle{} {:.4f} | fuse50 {:.4f} | {:.1f} ref/s".format(
                i + 1, len(imgs), stat["tta_top1"] / n, args.topk,
                stat["oracle{}".format(args.topk)] / n if args.topk in (1, 3, 5, 10) else 0,
                stat["fuse50"] / n, (i + 1) / max(time.time() - t0, 1e-9)), flush=True)

    n = max(stat["n"], 1)
    parts = ["n={}".format(stat["n"])]
    for s in scales:
        parts += ["top1@{} {:.4f}".format(s, stat["top1_{}".format(s)] / n)]
    parts += ["tta_top1 {:.4f}".format(stat["tta_top1"] / n)]
    for k in (1, 3, 5, 10):
        if k <= args.topk:
            parts += ["oracle{} {:.4f}".format(k, stat["oracle{}".format(k)] / n)]
    parts += ["rerank_pure@{} {:.4f}".format(args.topk, stat["rerank"] / n),
              "fuse50 {:.4f}(净增{})".format(stat["fuse50"] / n, stat["fuse50_gain_only"]),
              "fuse30 {:.4f}".format(stat["fuse30"] / n)]
    print("[rerank] DONE: " + " | ".join(parts))


if __name__ == "__main__":
    main()
