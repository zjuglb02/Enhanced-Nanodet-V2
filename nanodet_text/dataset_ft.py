# -*- coding: utf-8 -*-
# RefCocoDatasetFT:RefCocoDataset 的 token-id 版,供文本塔在线微调。
# 句子嵌入不再能离线预计算,meta 改为携带预分词 token ids
# (tools/build_merged_rbt3_tokens.py 按 sent_ids.npy 顺序产出 tokens.npy),
# 由 NanoDetTextFT.forward_train 在线编码。distractor_vocab 模式只用
# batch 内循环移位词表,不需要 text_emb_neg / sent_emb,故不加载它们。

import os

import cv2
import numpy as np
import torch

from nanodet.data.dataset.coco import CocoDataset

from .dataset import RefCocoDataset


class RefCocoDatasetFT(RefCocoDataset):
    """同 RefCocoDataset,但 meta 提供 text_ids(int [52])而非 text_emb。"""

    def __init__(self, tokens_path, sent_ids_path, **kwargs):
        # 跳过 RefCocoDataset.__init__ 的 sent_emb 加载(不再需要),直接挂 CocoDataset
        CocoDataset.__init__(self, **kwargs)
        toks = np.load(tokens_path)
        ids = np.load(sent_ids_path)
        assert len(ids) == len(toks), "tokens/sent_ids 行数不一致"
        assert toks.shape[1] >= 2, "token 序列长度异常: {}".format(toks.shape)
        self._tok_lut = {int(i): toks[r] for r, i in enumerate(ids)}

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
            text_ids=self._tok_lut[int(self.img_ids[idx])],  # [52] int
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
