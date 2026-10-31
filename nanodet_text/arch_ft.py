# -*- coding: utf-8 -*-
# NanoDetTextFT:文本塔在线微调版 NanoDetText。
# 与父类的唯一结构区别:text encoder 注册为子模块(随 .to(device) 移动、
# 进 state_dict/ckpt、评测可复原;父类是构建期用完即弃)。训练时 meta
# 携带预分词 token ids,在线编码并让梯度回传微调塔末两层;词表循环移位、
# 双头注入、loss 与 finally 清理全部复用父类 forward_train(只换 meta 的
# 文本字段,即把 text_ids 编码成 text_emb 再委托)。

import numpy as np
import torch

from .arch import NanoDetText
from .text_encoder_rbt3_ft import CLIPRbt3TextEncoderFT


class NanoDetTextFT(NanoDetText):
    """文本条件检测器(文本塔微调版)。

    Args:
        与 NanoDetText 相同的 backbone/fpn/head/aux_head/detach_epoch/
        distractor_vocab 等;class_names 恒为 None(无离线全局词表)。
        text_encoder (dict): {"name": "chinese_clip_rbt3_ft",
            "ckpt_path": ..., "grad_checkpointing": ...}。
    """

    def __init__(self, *args, text_encoder=None, **kwargs):
        kwargs["class_names"] = None  # 确保跳过父类的离线 set_vocabulary
        super(NanoDetTextFT, self).__init__(*args, **kwargs)
        enc_cfg = dict(text_encoder or {})
        name = enc_cfg.pop("name", "chinese_clip_rbt3_ft")
        assert name == "chinese_clip_rbt3_ft", (
            "NanoDetTextFT 仅支持 chinese_clip_rbt3_ft 文本塔,得到: {}".format(name)
        )
        self.text_encoder = CLIPRbt3TextEncoderFT(**enc_cfg)
        assert self.head.embed_dim == self.text_encoder.embed_dim, (
            "head.embed_dim({}) 与文本塔输出维度({})不一致".format(
                self.head.embed_dim, self.text_encoder.embed_dim)
        )

    def forward_train(self, gt_meta):
        ids = gt_meta.get("text_ids", None)
        assert ids is not None, (
            "NanoDetTextFT 需要 meta['text_ids'](须配 RefCocoDatasetFT 数据集)"
        )
        if not torch.is_tensor(ids):
            ids = torch.as_tensor(np.asarray(ids))
        img = gt_meta["img"]
        ids = ids.to(device=img.device, dtype=torch.long)  # [B, L]
        emb = self.text_encoder.embed_ids(ids)  # [B, D] L2 归一化,带梯度
        meta = dict(gt_meta)
        meta.pop("text_ids", None)
        meta["text_emb"] = emb  # 委托父类:normalize/循环移位词表/双头注入/finally 清除
        return super(NanoDetTextFT, self).forward_train(meta)
