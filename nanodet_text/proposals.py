# -*- coding: utf-8 -*-
# 无标签伪标注的候选框生成:纯 numpy 的稠密多尺度滑窗。
# 不依赖选择性搜索/额外检测模型——候选质量由 CLIP 打分阶段把关,
# 这里只需要"覆盖率高、数量可控"的框。

import torch
import numpy as np
from torchvision.ops import nms as _tv_nms


def _box_iou_matrix(a, b):
    """a [N,4], b [M,4] (x1,y1,x2,y2) -> IoU [N,M]。"""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def dedup_boxes(boxes, iou_thr=0.9, max_boxes=4000, seed=0):
    """近似去重(greedy NMS,按面积从大到小保留),并限数。boxes [N,4]。"""
    if len(boxes) == 0:
        return boxes
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    keep = _tv_nms(
        torch.from_numpy(boxes[order]).float(),
        torch.from_numpy(areas[order]).float(),
        iou_thr,
    ).numpy()
    keep = order[keep]
    if len(keep) > max_boxes:
        rng = np.random.RandomState(seed)
        keep = np.sort(rng.choice(keep, size=max_boxes, replace=False))
    return boxes[keep]


def generate_proposals(
    width,
    height,
    work_max=640,
    scales=(
        (20, (0.05,), (0.5, 1.0, 2.0)),
        (24, (0.09,), (0.5, 1.0, 2.0)),
        (32, (0.16,)),
        (44, (0.28,)),
        (64, (0.50,)),
        (96, (0.85,)),
    ),
    ratios=(0.5, 0.8, 1.25, 2.0),
    min_size=24,
    dedup_iou=0.9,
    max_boxes=6000,
    seed=0,
):
    """稠密多尺度候选框。

    默认锚点按 COCO val2017 前 500 图的 GT 统计设计(sqrt(面积) 占比
    p10~p90 = 0.026~0.486,宽高比 p5~p95 = 0.28~3.13),frac 档距约 1.8 倍,
    ±1.45 倍可覆盖 84% 的 GT 面积、±1.6 倍覆盖 90% 的宽高比。

    Args:
        width, height: 原图尺寸。
        work_max: 工作分辨率长边(网格与框尺寸都在此分辨率上定义,再缩回原图)。
        scales: (stride, (frac, ...)[, (ratios...)]) 序列;stride 为网格间距,
            frac 为框面积占工作图面积的比例的平方根(0.05 ≈ 0.25% 面积的小框,
            0.85 ≈ 72% 面积的大框);可选第三元素覆盖该档的宽高比(小框档给
            更少比例以控制总数)。
        ratios: 全局宽高比候选。
        min_size: 工作分辨率下的最小框边长(太小的框 CLIP 无法分辨)。
        dedup_iou / max_boxes: 去重与数量上限。

    Returns:
        np.float32 [N, 4],原图坐标 x1,y1,x2,y2。
    """
    scale_img = min(work_max / max(width, height), 1.0)
    ww, wh = max(int(round(width * scale_img)), 32), max(int(round(height * scale_img)), 32)
    img_area = ww * wh

    all_boxes = []
    for grp in scales:
        stride, fracs = grp[0], grp[1]
        grp_ratios = grp[2] if len(grp) > 2 else ratios
        xs = np.arange(stride // 2, ww, stride)
        ys = np.arange(stride // 2, wh, stride)
        if len(xs) == 0:
            xs = np.array([ww // 2])
        if len(ys) == 0:
            ys = np.array([wh // 2])
        cx, cy = np.meshgrid(xs, ys)
        cx, cy = cx.reshape(-1).astype(np.float32), cy.reshape(-1).astype(np.float32)
        for frac in fracs:
            area = (frac ** 2) * img_area
            for r in grp_ratios:
                bw = np.sqrt(area * r)
                bh = np.sqrt(area / r)
                bw = float(np.clip(bw, min_size, ww))
                bh = float(np.clip(bh, min_size, wh))
                x1 = np.clip(cx - bw / 2, 0, ww - bw)
                y1 = np.clip(cy - bh / 2, 0, wh - bh)
                all_boxes.append(
                    np.stack([x1, y1, x1 + bw, y1 + bh], axis=1)
                )
    boxes = np.concatenate(all_boxes, axis=0).astype(np.float32)

    # 缩回原图坐标
    boxes /= max(scale_img, 1e-9)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)

    # 过滤退化框(原图像素下太小的框)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    keep_min = (w >= min_size * scale_img) & (h >= min_size * scale_img)
    boxes = boxes[keep_min]
    return dedup_boxes(boxes, iou_thr=dedup_iou, max_boxes=max_boxes, seed=seed)
