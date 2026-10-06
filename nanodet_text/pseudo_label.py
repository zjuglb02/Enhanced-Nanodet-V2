# -*- coding: utf-8 -*-
# 伪标注核心管线:候选框 -> 冻结 Chinese-CLIP 视觉塔逐框编码 ->
# 与词表文本嵌入的相似度 -> softmax 概率 -> 阈值/自适应阈值/NMS -> 伪框。

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms as _tv_nms

from .proposals import generate_proposals
from .text_encoder import DEFAULT_TEMPLATES, ChineseCLIPTextEncoder
from .visual_encoder import ChineseCLIPVisualEncoder


class PseudoLabeler(object):
    """对一张图/一批图产生伪标注。

    Args:
        ckpt_path: Chinese-CLIP 权重(cn_clip 原生格式)。
        vocab: 中文词表,类别下标 = 词表顺序。
        templates: 文本 prompt 模板。
        batch_size: 视觉塔一次编码的裁块数。
        use_fp16: 视觉塔半精度(编码加速,嵌入出口仍转 fp32)。
    """

    # CLIP 归一化常数(与 cn_clip image_transform 一致)
    MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def __init__(
        self,
        ckpt_path,
        vocab,
        templates=DEFAULT_TEMPLATES,
        device=None,
        batch_size=256,
        use_fp16=True,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.vocab = list(vocab)
        if self.device.startswith("cuda"):
            torch.backends.cudnn.benchmark = True  # 输入固定 224²,让 cudnn 自动调优

        self.visual = ChineseCLIPVisualEncoder(ckpt_path, device=self.device)
        if use_fp16 and self.device.startswith("cuda"):
            self.visual.convert_to_fp16()
        self.text_enc = ChineseCLIPTextEncoder(ckpt_path, device=self.device)
        with torch.no_grad():
            self.text_emb = self.text_enc.embed_class_names(self.vocab, templates)  # [K,512]
        # CLIP 学到的温度系数(封顶 100,同 CLIP 惯例)
        self.logit_scale = float(min(self.visual.clip.logit_scale.exp().item(), 100.0))

    # ---- 打分 ----
    def _crop_batch(self, img_bgr, boxes):
        """BGR 图上裁框并做几何预处理 -> uint8 RGB [n,224,224,3](未归一化)。

        cv2 INTER_AREA 快速路径,近似 cn_clip image_transform 的
        Resize((224,224), BICUBIC+antialias)(实测归一化域 mean 差 0.012,
        对 CLIP 嵌入影响可忽略);归一化在 score() 里于 GPU 上完成——
        本机 torch CPU 广播运算极慢,CPU 侧只做 uint8 拷贝。
        """
        h, w = img_bgr.shape[:2]
        n = len(boxes)
        out = np.empty((n, 224, 224, 3), dtype=np.uint8)
        for j, (x1, y1, x2, y2) in enumerate(boxes.tolist()):
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(x2), w), min(int(y2), h)
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                crop = np.zeros((224, 224, 3), np.uint8)
            out[j] = cv2.cvtColor(
                cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
        return out

    def _norm_buffers(self):
        if not hasattr(self, "_norm_mean"):
            self._norm_mean = torch.tensor(self.MEAN, device=self.device)[:, None, None]
            self._norm_std = torch.tensor(self.STD, device=self.device)[:, None, None]
        return self._norm_mean, self._norm_std

    @torch.no_grad()
    def score(self, img_bgr, boxes):
        """boxes [N,4] -> (probs [N,K] softmax 概率, cos_sim [N,K])。"""
        mean, std = self._norm_buffers()
        probs, sims = [], []
        for i in range(0, len(boxes), self.batch_size):
            raw = self._crop_batch(img_bgr, boxes[i : i + self.batch_size])
            x = torch.from_numpy(raw).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - mean) / std
            emb = self.visual.embed_tensor(x)  # [n,512] fp32 L2norm
            sim = emb @ self.text_emb.t()  # 余弦相似度
            logits = sim * self.logit_scale
            probs.append(F.softmax(logits, dim=1).cpu())
            sims.append(sim.cpu())
        return torch.cat(probs, dim=0), torch.cat(sims, dim=0)

    # ---- 由分数得到伪框 ----
    def boxes_from_scores(
        self,
        boxes,
        probs,
        sims,
        prob_thr=0.3,
        sim_quantile=0.997,
        nms_thr=0.5,
        topk_per_class=20,
        min_score=0.05,
    ):
        """每类:绝对概率阈值 AND 类内相似度分位数阈值(自适应,免逐类调阈)
        -> 按概率降序 NMS -> 每类截断 topk。见模块级 boxes_to_anns。"""
        return boxes_to_anns(
            boxes,
            probs,
            sims,
            len(self.vocab),
            prob_thr=prob_thr,
            sim_quantile=sim_quantile,
            nms_thr=nms_thr,
            topk_per_class=topk_per_class,
            min_score=min_score,
        )

    def annotate_image(self, img_bgr, proposals_kwargs=None, **score_kwargs):
        """单图完整管线 -> ann 列表。"""
        h, w = img_bgr.shape[:2]
        kwargs = dict(proposals_kwargs or {})
        boxes = generate_proposals(w, h, **kwargs)
        probs, sims = self.score(img_bgr, boxes)
        return self.boxes_from_scores(boxes, probs, sims, **score_kwargs)


def boxes_to_anns(
    boxes,
    probs,
    sims,
    num_classes,
    prob_thr=0.10,
    sim_quantile=0.90,
    nms_thr=0.6,
    topk_per_class=40,
    min_score=0.05,
):
    """CLIP 打分结果 -> 伪框 ann 列表(不依赖 PseudoLabeler 实例,便于缓存后处理)。

    每类:绝对概率阈值 AND 类内相似度分位数阈值(自适应,免逐类调阈)
    -> 按概率降序 NMS -> 每类截断 topk。

    Args:
        boxes: np/tensor [N,4](x1,y1,x2,y2)。
        probs / sims: np/tensor [N,K] softmax 概率 / 余弦相似度。
        num_classes: 词表大小 K。

    Returns:
        list[dict]: COCO ann 风格 {bbox:[x,y,w,h], category_id(1..K), score}。
    """
    if not torch.is_tensor(boxes):
        boxes = torch.from_numpy(np.ascontiguousarray(boxes))
    if not torch.is_tensor(probs):
        probs = torch.from_numpy(np.ascontiguousarray(probs))
    if not torch.is_tensor(sims):
        sims = torch.from_numpy(np.ascontiguousarray(sims))
    anns = []
    n = len(boxes)
    if n == 0:
        return anns
    for k in range(num_classes):
        col_p, col_s = probs[:, k], sims[:, k]
        keep = col_p > prob_thr
        if col_s.numel() > 1 and keep.any():
            q = torch.quantile(col_s, sim_quantile)
            keep = keep & (col_s >= q)
        idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        idx = idx[col_p[idx].argsort(descending=True)]
        keep_idx = _tv_nms(boxes[idx], col_p[idx], nms_thr)
        idx = idx[keep_idx][:topk_per_class]
        for i in idx.tolist():
            if float(col_p[i]) < min_score:
                continue
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            anns.append(
                dict(
                    bbox=[x1, y1, x2 - x1, y2 - y1],
                    category_id=k + 1,
                    score=round(float(col_p[i]), 4),
                )
            )
    return anns


def write_coco_json(images, anns_by_image, vocab, out_path):
    """写标准 COCO json。

    Args:
        images: [{id, file_name, width, height}, ...]
        anns_by_image: {image_id: [ann dict(PseudoLabeler.boxes_from_scores 产出)]}
        vocab: 词表(categories id = 词表下标 + 1)。
    """
    import json
    import os

    coco = dict(
        info=dict(description="pseudo labels by nanodet_text (Chinese-CLIP)"),
        licenses=[],
        images=[],
        annotations=[],
        categories=[dict(id=k + 1, name=n, supercategory="") for k, n in enumerate(vocab)],
    )
    ann_id = 1
    for im in images:
        coco["images"].append(
            dict(
                id=int(im["id"]),
                file_name=im["file_name"],
                width=int(im["width"]),
                height=int(im["height"]),
            )
        )
        for ann in anns_by_image.get(im["id"], []):
            x, y, bw, bh = ann["bbox"]
            coco["annotations"].append(
                dict(
                    id=ann_id,
                    image_id=int(im["id"]),
                    category_id=int(ann["category_id"]),
                    bbox=[round(v, 2) for v in (x, y, bw, bh)],
                    area=round(bw * bh, 2),
                    iscrowd=0,
                    score=ann["score"],
                )
            )
            ann_id += 1
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(coco, f)
    return ann_id - 1
