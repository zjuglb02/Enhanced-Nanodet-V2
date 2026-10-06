# -*- coding: utf-8 -*-
# NanoDetText:文本条件开放词汇版 NanoDet-Plus。
# 结构与 NanoDetPlus 完全一致(backbone + GhostPAN + 双 FPN/双头),
# 区别仅在于主/辅头都是文本相似度头,词表嵌入由冻结的 Chinese-CLIP
# 文本编码器离线计算(见 set_vocabulary)。

import copy

import numpy as np
import torch
import torch.nn.functional as F

from nanodet.model.backbone import build_backbone
from nanodet.model.fpn import build_fpn
from nanodet.model.arch.one_stage_detector import OneStageDetector

from .head import NanoDetTextHead, SimpleConvTextHead
from .text_encoder import ChineseCLIPTextEncoder, DEFAULT_TEMPLATES, build_text_encoder


class NanoDetText(OneStageDetector):
    """文本条件检测器。

    与 NanoDetPlus 相同的参数之外,额外接受:
        class_names (list[str], optional): 训练词表(中文类名)。
            提供时在构建期离线计算文本嵌入并写入双头。
        text_encoder (dict, optional): 文本编码器配置
            {"ckpt_path": ..., "device": ..., "context_length": ...}。
        templates (list[str], optional): prompt 模板,默认 ["一张{}的照片"]。
    """

    def __init__(
        self,
        backbone,
        fpn,
        aux_head,
        head,
        detach_epoch=0,
        class_names=None,
        text_encoder=None,
        templates=None,
        distractor_vocab=False,
        same_image_distractors=False,
    ):
        super(OneStageDetector, self).__init__()
        self.backbone = build_backbone(backbone)
        if fpn is not None:
            self.fpn = build_fpn(fpn)
        self.aux_fpn = copy.deepcopy(self.fpn)

        head_cfg = dict(head)
        head_cfg.pop("name", None)
        self.head = NanoDetTextHead(**head_cfg)

        aux_head_cfg = dict(aux_head)
        aux_head_cfg.pop("name", None)
        self.aux_head = SimpleConvTextHead(**aux_head_cfg)

        self.epoch = 0
        self.detach_epoch = detach_epoch
        # 逐样本混合词表(YOLOE 式):训练时每图词表 = [自己的句, 同 batch 其余句],
        # 迫使嵌入在"图内"区分句子(K=1 时 QFL 无图内对比,见实验记录 §5/v4)
        self.distractor_vocab = bool(distractor_vocab)
        # v6:干扰句改用**同图其他指称句**(dataset 的 meta["text_emb_neg"]),
        # 描述的就是本图其他物体,比跨 batch 句更"硬";优先于 distractor_vocab
        self.same_image_distractors = bool(same_image_distractors)

        self.templates = tuple(templates) if templates else DEFAULT_TEMPLATES
        self.vocabulary = None
        if class_names is not None:
            self.set_vocabulary(class_names, text_encoder_cfg=text_encoder)

    def forward_train(self, gt_meta):
        img = gt_meta["img"]
        feat = self.backbone(img)
        fpn_feat = self.fpn(feat)
        if self.epoch >= self.detach_epoch:
            aux_fpn_feat = self.aux_fpn([f.detach() for f in feat])
            dual_fpn_feat = (
                torch.cat([f.detach(), aux_f], dim=1)
                for f, aux_f in zip(fpn_feat, aux_fpn_feat)
            )
        else:
            aux_fpn_feat = self.aux_fpn(feat)
            dual_fpn_feat = (
                torch.cat([f, aux_f], dim=1) for f, aux_f in zip(fpn_feat, aux_fpn_feat)
            )

        # 逐样本文本条件(RefCOCO 式):meta 携带每图句子嵌入 [B, 512] 时,
        # 作为 [B,1,D] 词表注入双头(句子已离线预编码,训练零 CLIP 开销)
        batch_emb = gt_meta.get("text_emb", None)
        if batch_emb is not None:
            if not torch.is_tensor(batch_emb):
                batch_emb = torch.as_tensor(np.asarray(batch_emb))
            batch_emb = (
                batch_emb.to(device=img.device, dtype=torch.float32)
            )
            assert batch_emb.dim() == 2 and batch_emb.shape[1] == self.head.embed_dim, (
                "expect meta['text_emb'] [B, {}], got {}".format(
                    self.head.embed_dim, tuple(batch_emb.shape))
            )
            batch_emb = F.normalize(batch_emb, dim=-1)  # [B,D]
            neg = gt_meta.get("text_emb_neg", None)
            if self.same_image_distractors and neg is not None:
                # v6:词表 = [自己的句(第 0 类), 同图其他指称句 × M]——同图硬负例。
                # GT 格上干扰句被 QFL 压到 0,而干扰句描述的正是本图其他物体,
                # 文本不可分的嵌入无法满足,图内绑定由此产生(实验记录 §7)
                if not torch.is_tensor(neg):
                    neg = torch.as_tensor(np.asarray(neg))
                neg = neg.to(device=img.device, dtype=torch.float32)  # [B, M, D]
                neg = F.normalize(neg, dim=-1)
                batch_emb = torch.cat(
                    [batch_emb.unsqueeze(1), neg], dim=1
                )  # [B, 1+M, D]
            elif self.distractor_vocab and batch_emb.shape[0] > 1:
                # [B,K,D],K=B:第 b 行 = [t_b, t_{b+1}, ..., t_{b-1}](自己的句在
                # 第 0 类,其余为图内干扰负类)。QFL 在 GT 格上把干扰句压到 0——
                # 文本不可分的"显著物体方向"会让干扰句得分与自己的句一样高而
                # 违反 0 目标,嵌入因此被迫在图内区分句子(YOLOE 的共享词表
                # 免费提供的正是这份对比;K=1 时它消失,v4 跨图对比补错了位置)
                n = batch_emb.shape[0]
                rows = torch.arange(n, device=batch_emb.device)
                idx = (rows.unsqueeze(1) + rows.unsqueeze(0)) % n
                batch_emb = batch_emb[idx]  # [B, B, D]
            else:
                batch_emb = batch_emb.unsqueeze(1)  # [B,1,D]
            self.head.set_batch_text_embeddings(batch_emb)
            self.aux_head.set_batch_text_embeddings(batch_emb)
        try:
            head_out = self.head(fpn_feat)
            aux_head_out = self.aux_head(dual_fpn_feat)
            loss, loss_states = self.head.loss(head_out, gt_meta, aux_preds=aux_head_out)
        finally:
            if batch_emb is not None:  # 清掉,避免泄漏到推理/固定词表路径
                self.head.set_batch_text_embeddings(None)
                self.aux_head.set_batch_text_embeddings(None)
        return head_out, loss, loss_states

    @torch.no_grad()
    def set_vocabulary(self, names, text_encoder_cfg=None, text_encoder=None,
                       templates=None):
        """开放词汇入口:换词表即换分类权重,无需重训。

        Args:
            names (list[str]): 任意中文词表,如 ["狗", "猫", "遥控器"]。
            text_encoder_cfg (dict, optional): 编码器配置
                {"ckpt_path": ...};传入已构建的 text_encoder 时忽略。
            text_encoder (ChineseCLIPTextEncoder, optional): 复用已构建的编码器。
            templates (list[str], optional): 覆盖默认 prompt 模板。

        Returns:
            本次使用的 ChineseCLIPTextEncoder(调用方可复用或显式释放)。
        """
        if text_encoder is None:
            cfg = dict(text_encoder_cfg or {})
            text_encoder = build_text_encoder(cfg)
        templates = tuple(templates) if templates else self.templates
        embeddings = text_encoder.embed_class_names(names, templates)
        self.head.set_text_embeddings(embeddings)
        self.aux_head.set_text_embeddings(embeddings)
        self.vocabulary = list(names)
        return text_encoder

    @torch.no_grad()
    def set_text_embeddings(self, embeddings, names=None):
        """直接写入词表嵌入(例如来自 CLIP 视觉塔的图例嵌入)。"""
        self.head.set_text_embeddings(embeddings)
        self.aux_head.set_text_embeddings(embeddings)
        self.vocabulary = list(names) if names is not None else None
