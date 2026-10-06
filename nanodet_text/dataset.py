# -*- coding: utf-8 -*-
# PseudoCocoDataset:读取伪标注 COCO json 的数据集。
# 与 CocoDataset 的唯一差别:ann 里的 `score`(CLIP 置信度)被读出为
# `gt_scores`,随 meta 进入损失(软标签 QFL);缺 score 的 ann 按 1.0 处理,
# 因此也完全兼容普通人工标注的 COCO json。

import os

import cv2
import numpy as np
import torch

from nanodet.data.dataset.coco import CocoDataset


class PseudoCocoDataset(CocoDataset):
    def get_img_annotation(self, idx):
        """同 CocoDataset.get_img_annotation,额外收集每框的 score。"""
        img_id = self.img_ids[idx]
        ann_ids = self.coco_api.getAnnIds([img_id])
        anns = self.coco_api.loadAnns(ann_ids)
        gt_bboxes, gt_labels, gt_scores, gt_bboxes_ignore = [], [], [], []
        for ann in anns:
            if ann.get("ignore", False):
                continue
            x1, y1, w, h = ann["bbox"]
            if ann["area"] <= 0 or w < 1 or h < 1:
                continue
            if ann["category_id"] not in self.cat_ids:
                continue
            bbox = [x1, y1, x1 + w, y1 + h]
            if ann.get("iscrowd", False):
                gt_bboxes_ignore.append(bbox)
            else:
                gt_bboxes.append(bbox)
                gt_labels.append(self.cat2label[ann["category_id"]])
                gt_scores.append(float(ann.get("score", 1.0)))
        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.int64)
            gt_scores = np.array(gt_scores, dtype=np.float32)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.array([], dtype=np.int64)
            gt_scores = np.array([], dtype=np.float32)
        if gt_bboxes_ignore:
            gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
        else:
            gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)
        return dict(
            bboxes=gt_bboxes,
            labels=gt_labels,
            bboxes_ignore=gt_bboxes_ignore,
            scores=gt_scores,
        )

    def _build_meta(self, idx):
        img_info = self.get_per_img_info(idx)
        file_name = img_info["file_name"]
        image_path = os.path.join(self.img_path, file_name)
        img = cv2.imread(image_path)
        if img is None:
            print("image {} read failed.".format(image_path))
            raise FileNotFoundError("Cant load image! Please check image path!")
        ann = self.get_img_annotation(idx)
        meta = dict(
            img=img,
            img_info=img_info,
            gt_bboxes=ann["bboxes"],
            gt_labels=ann["labels"],
            gt_scores=ann["scores"],
        )
        if self.use_instance_mask:
            meta["gt_masks"] = ann["masks"]
        if self.use_keypoint:
            meta["gt_keypoints"] = ann["keypoints"]
        return meta

    def get_train_data(self, idx):
        meta = self._build_meta(idx)
        input_size = self.input_size
        if self.multi_scale:
            input_size = self.get_random_size(self.multi_scale, input_size)
        meta = self.pipeline(self, meta, input_size)
        meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1))
        return meta

    def get_val_data(self, idx):
        return self.get_train_data(idx)


class RefCocoDataset(CocoDataset):
    """RefCOCO 指称数据集:每条样本 = 一张图 + 一个指称句 + 该句唯一的 GT 框。

    数据由 tools/prepare_refcoco.py 产出:
        - COCO json 里 images[].id = sent_id(每句一条"图像"记录,同图多句
          即多条样本),该句的 GT 框挂在同名 image_id 下,category 恒为 1;
        - 句嵌入矩阵(sent_emb.npy [N,512] fp16 + sent_ids.npy)按 sent_id 查行,
          随 meta 以 "text_emb" 进入 arch.forward_train 的逐样本文本条件。
    """

    def __init__(self, sent_emb_path, sent_ids_path, num_distractors=8, **kwargs):
        super(RefCocoDataset, self).__init__(**kwargs)
        import numpy as _np

        embs = _np.load(sent_emb_path)
        ids = _np.load(sent_ids_path)
        assert len(ids) == len(embs), "sent_emb/sent_ids 行数不一致"
        self._emb_lut = {int(i): embs[r] for r, i in enumerate(ids)}
        self._emb_ids = [int(i) for i in ids]
        self.num_distractors = int(num_distractors)
        # v6 同图硬负例:file_name -> 该图全部指称句 sent_id(RefCOCO 每图 3-6 句,
        # 同图其他句描述同图其他物体,是最强的图内对比负类)
        self._img_sent_ids = {}
        for i in range(len(self.img_ids)):
            fn = self.get_per_img_info(i)["file_name"]
            self._img_sent_ids.setdefault(fn, []).append(int(self.img_ids[i]))

    def _sample_distractors(self, file_name, own_sent_id):
        """同图其他指称句(不足/缺图时用全局随机句兜底),恒返回 [M,512] fp16。"""
        others = [
            s for s in self._img_sent_ids.get(file_name, ()) if s != own_sent_id
        ]
        m = self.num_distractors
        if others:
            sel = np.random.choice(
                others, size=m, replace=len(others) < m
            )
            return np.stack([self._emb_lut[int(s)] for s in sel], 0)
        pool = np.array(self._emb_ids)
        sel = np.random.choice(pool, size=m, replace=False)
        return np.stack([self._emb_lut[int(s)] for s in sel], 0)

    def _build_meta(self, idx):
        img_info = self.get_per_img_info(idx)
        file_name = img_info["file_name"]
        image_path = os.path.join(self.img_path, file_name)
        img = cv2.imread(image_path)
        if img is None:
            print("image {} read failed.".format(image_path))
            raise FileNotFoundError("Cant load image! Please check image path!")
        ann = self.get_img_annotation(idx)
        meta = dict(
            img=img,
            img_info=img_info,
            gt_bboxes=ann["bboxes"],
            gt_labels=ann["labels"],
            text_emb=self._emb_lut[int(self.img_ids[idx])],  # [512] fp16
            text_emb_neg=self._sample_distractors(file_name, int(self.img_ids[idx])),
        )
        if self.use_instance_mask:
            meta["gt_masks"] = ann["masks"]
        if self.use_keypoint:
            meta["gt_keypoints"] = ann["keypoints"]
        return meta

    def get_train_data(self, idx):
        meta = self._build_meta(idx)
        input_size = self.input_size
        if self.multi_scale:
            input_size = self.get_random_size(self.multi_scale, input_size)
        meta = self.pipeline(self, meta, input_size)
        meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1))
        return meta

    def get_val_data(self, idx):
        return self.get_train_data(idx)
