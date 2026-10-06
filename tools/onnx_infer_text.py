# -*- coding: utf-8 -*-
"""NanoDet-Text ONNX 推理(单句指称检测,新增文件,不改上游 onnx_infer.py)。

流程与 tools/test_refcoco.py 完全对齐,仅把检测器前向换成 onnxruntime:
    cv2 读图 → val Pipeline 预处理 → Chinese-CLIP 文本塔编码句子(PyTorch,
    冻结,不在 ONNX 图内)→ onnxruntime 前向 → numpy 解码(分布投影 +
    distance2bbox + 逐类贪心 NMS)→ warp 回原图 → 打印/可视化。

用法(仓库根目录):
    python tools/onnx_infer_text.py \
        --config config/refcoco_text_416_s_merged_ep12fin.yml \
        --onnx onnx_weights/nanodet_text_416_refcoco_ep12fin.onnx \
        --img <图片路径> --text "the man to the left in blue" \
        [--out out.jpg] [--score-thr 0.3] [--device cuda:0]

输出:解码后的检测框(原图坐标,xyxy + score);--out 时画框保存。
"""

import argparse
import math
import os
import sys

sys.path.append(os.getcwd())

import cv2
import numpy as np
import onnxruntime as ort
import torch

import nanodet_text  # noqa: F401
from nanodet.data.transform import Pipeline
from nanodet.data.transform.warp import warp_boxes
from nanodet.util import cfg, load_config
from nanodet_text.text_encoder import build_text_encoder


def build_session(onnx_path, device):
    providers = ["CPUExecutionProvider"]
    if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    return sess


def preprocess(img, cfg):
    """与 test_refcoco.py 的 meta/pipeline 处理逐行一致。"""
    h, w = img.shape[:2]
    meta = dict(
        img_info=dict(file_name="", height=h, width=w, id=0),
        raw_img=img, img=img,
    )
    pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)
    meta = pipeline(None, meta, cfg.data.val.input_size)
    net_img = meta["img"].transpose(2, 0, 1)[None].astype(np.float32)  # [1,3,H,W]
    meta["img_info"]["height"] = np.array([h])
    meta["img_info"]["width"] = np.array([w])
    meta["img_info"]["id"] = np.array([0])
    meta["raw_img"] = [img]
    warp = meta["warp_matrix"]
    meta["warp_matrix"] = [warp if isinstance(warp, np.ndarray) else warp[0]]
    meta["net_img"] = net_img
    return meta


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def distribution_project(reg, reg_max):
    """Integral 的 numpy 复现:reg [..., 4*(reg_max+1)] -> [..., 4]。"""
    proj = np.linspace(0, reg_max, reg_max + 1, dtype=np.float32)
    x = softmax(reg.reshape(*reg.shape[:-1], 4, reg_max + 1), axis=-1)
    return (x * proj).sum(axis=-1)


def distance2bbox(points, distance, max_shape):
    x1 = points[..., 0] - distance[..., 0]
    y1 = points[..., 1] - distance[..., 1]
    x2 = points[..., 0] + distance[..., 2]
    y2 = points[..., 1] + distance[..., 3]
    x1 = x1.clip(0, max_shape[1]); y1 = y1.clip(0, max_shape[0])
    x2 = x2.clip(0, max_shape[1]); y2 = y2.clip(0, max_shape[0])
    return np.stack([x1, y1, x2, y2], -1)


def greedy_nms(boxes, scores, iou_thr):
    """按分数降序的贪心 NMS。boxes [N,4] xyxy, scores [N]。"""
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = ((boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
                 + (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
                 - inter)
        order = rest[inter / np.maximum(union, 1e-9) < iou_thr]
    return keep


def decode(preds, cfg, score_thr=0.05, nms_iou=0.6, max_det=100):
    """ONNX 输出 [B, N, K+4*(reg_max+1)] -> 每图 {cls: [xyxy+score]}(网络输入坐标)。"""
    reg_max = cfg.model.arch.head.reg_max
    strides = cfg.model.arch.head.strides
    input_h, input_w = cfg.data.val.input_size[1], cfg.data.val.input_size[0]
    n_reg = 4 * (reg_max + 1)
    n_cls = preds.shape[-1] - n_reg

    cls_scores = preds[..., :n_cls]           # 图内已过 sigmoid
    bbox_preds = preds[..., n_cls:]

    featmap_sizes = [(math.ceil(input_h / s), math.ceil(input_w / s)) for s in strides]
    centers = []
    for (fh, fw), s in zip(featmap_sizes, strides):
        xs = (np.arange(fw, dtype=np.float32)) * s
        ys = (np.arange(fh, dtype=np.float32)) * s
        yy, xx = np.meshgrid(ys, xs, indexing="ij")  # 与 torch.meshgrid('ij') 对齐
        pri = np.stack([xx.flatten(), yy.flatten(),
                        np.full(xx.size, s, np.float32),
                        np.full(xx.size, s, np.float32)], -1)
        centers.append(pri)
    center_priors = np.concatenate(centers, 0)[None]  # [1,N,4]

    dis = distribution_project(bbox_preds, reg_max) * center_priors[..., 2, None]
    bboxes = distance2bbox(center_priors[..., :2], dis, (input_h, input_w))  # [B,N,4]

    det_results = []
    for b in range(preds.shape[0]):
        det = {}
        for c in range(n_cls):
            sc = cls_scores[b, :, c]
            inds = np.where(sc > score_thr)[0]
            if inds.size == 0:
                continue
            keep = greedy_nms(bboxes[b, inds], sc[inds], nms_iou)[:max_det]
            sel = inds[np.array(keep, dtype=int)]
            det[c] = np.concatenate(
                [bboxes[b, sel], sc[sel, None]], axis=1).astype(np.float32)
        det_results.append(det)
    return det_results


def draw(img, dets, text, score_thr):
    vis = img.copy()
    boxes = []
    for c, arr in dets.items():
        for row in arr:
            if row[-1] > score_thr:
                boxes.append(row)
    boxes.sort(key=lambda r: r[-1])
    for i, (x1, y1, x2, y2, s) in enumerate(boxes):
        color = (int(255 * (i % 3 == 0)), int(255 * (i % 3 == 1)), int(255 * (i % 3 == 2)))
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = "{:.2f}".format(float(s))
        if all(ord(ch) < 128 for ch in text):  # cv2 画不了中文,英文句子才标注
            label = "{} | {:.2f}".format(text[:60], float(s))
        cv2.putText(vis, label, (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return vis


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="NanoDet-Text ONNX inference (single-sentence referring).")
    ap.add_argument("--config", required=True, help="训练 .yml(取预处理/头参数)")
    ap.add_argument("--onnx", required=True, help="export_text_onnx.py 的产物")
    ap.add_argument("--img", required=True, help="输入图片")
    ap.add_argument("--text", required=True, help="指称句(编码器语言需与训练一致)")
    ap.add_argument("--encoder-ckpt", default=None,
                    help="文本塔权重(默认 weights/chinese_clip_vitb16_full.bin)")
    ap.add_argument("--out", default=None, help="可视化保存路径(默认 onnx 旁 _vis/)")
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--nms-iou", type=float, default=0.6)
    ap.add_argument("--device", default="cuda:0", help="cpu 或 cuda:0")
    args = ap.parse_args()

    load_config(cfg, args.config)
    sess = build_session(args.onnx, args.device)

    enc_cfg = dict(cfg.model.arch.get("text_encoder", {}))
    enc_cfg.setdefault("ckpt_path", os.path.join(
        os.getcwd(), "weights", "chinese_clip_vitb16_full.bin"))
    enc_cfg["device"] = args.device
    encoder = build_text_encoder(enc_cfg)
    emb = encoder.embed_texts([args.text]).float().cpu().numpy()  # [1,512]

    img = cv2.imread(args.img)
    assert img is not None, "读不到图: {}".format(args.img)
    meta = preprocess(img, cfg)

    outs = sess.run(None, {"data": meta["net_img"], "text_emb": emb})
    det = decode(outs[0], cfg, nms_iou=args.nms_iou)[0]

    # warp 回原图坐标(keep_ratio=False 时 warp 为恒等,逻辑保持通用)
    warp_inv = np.linalg.inv(meta["warp_matrix"][0])
    h, w = img.shape[:2]
    print("[onnx-infer] query: {}".format(args.text))
    n_shown = 0
    for c in sorted(det):
        arr = det[c].copy()
        arr[:, :4] = warp_boxes(arr[:, :4], warp_inv, w, h)
        for x1, y1, x2, y2, s in arr:
            if s <= args.score_thr:
                continue
            n_shown += 1
            print("  det{}: [{:.1f}, {:.1f}, {:.1f}, {:.1f}]  score={:.4f}".format(
                n_shown, x1, y1, x2, y2, s))
    if n_shown == 0:
        print("  (无高于 --score-thr {:.2f} 的检测)".format(args.score_thr))

    out_path = args.out
    if out_path is None:
        base = os.path.splitext(os.path.basename(args.onnx))[0]
        out_dir = os.path.join(os.path.dirname(args.onnx), base + "_vis")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(args.img))
    cv2.imwrite(out_path, draw(img, det, args.text, args.score_thr))
    print("[onnx-infer] vis saved: {}".format(out_path))


if __name__ == "__main__":
    main()
