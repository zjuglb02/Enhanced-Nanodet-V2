# -*- coding: utf-8 -*-
# 文本条件检测头:镜像 nanodet/model/head/nanodet_plus_plus_head.py 的
# NanoDetPlusPlusHead 与 simple_conv_head.py 的 SimpleConvHead,
# 差别只有一点——分类权重不再是固定的 num_classes x C 卷积核,
# 而是 "区域嵌入 @ 文本嵌入^T * logit_scale" 的相似度 logits:
#
#     cls_convs -> AsymmetricDecoupleConv(., embed_dim, 4*(reg_max+1))
#     cls_feat  = L2Normalize(cls_feat)
#     logits    = logit_scale * text_emb @ cls_feat
#
# 损失(QFL/DFL/GIoU)与标签分配(DynamicSoftLabelAssigner)完全沿用原逻辑;
# QFL 的背景类下标 = pred.size(1) = 词表行数,天然支持任意词表大小。

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nanodet.util import bbox2distance, distance2bbox, multi_apply, overlay_bbox_cv
from nanodet.data.transform.warp import warp_boxes
from nanodet.model.module.activation import activations
from nanodet.model.module.conv import ConvModule, DepthwiseConvModule
from nanodet.model.module.init_weights import normal_init
from nanodet.model.module.nms import multiclass_nms
from nanodet.model.module.scale import Scale
from nanodet.model.head.nanodet_plus_plus_head import AsymmetricDecoupleConv
from nanodet.model.head.assigner.dsl_assigner import DynamicSoftLabelAssigner
from nanodet.model.head.gfl_head import Integral, reduce_mean
from nanodet.model.loss.gfocal_loss import DistributionFocalLoss, QualityFocalLoss
from nanodet.model.loss.iou_loss import GIoULoss

DEFAULT_LOGIT_SCALE_INIT = math.log(1 / 0.07)
DEFAULT_LOGIT_SCALE_MAX = math.log(100.0)


class _TextHeadMixin(object):
    """NanoDetTextHead / SimpleConvTextHead 共用的文本相似度逻辑。"""

    @property
    def num_prompts(self):
        """当前词表行数(训练时 = num_classes;推理 set_vocabulary 后可任意;
        逐样本条件注入时以 batch 词表宽度为准——v5 混合词表 K=batch)。"""
        batch_emb = getattr(self, "_batch_text_emb", None)
        if batch_emb is not None:
            return int(batch_emb.shape[1])
        return int(self.text_emb.shape[0])

    @torch.no_grad()
    def set_text_embeddings(self, embeddings):
        """替换词表嵌入(开放词汇入口)。

        Args:
            embeddings (Tensor): [K, embed_dim],L2 归一化(K 可不同于训练词表)。
        """
        emb = embeddings.detach().float().cpu()
        assert emb.dim() == 2 and emb.shape[1] == self.embed_dim, (
            "expect [K, {}], got {}".format(self.embed_dim, tuple(emb.shape))
        )
        emb = F.normalize(emb, dim=-1)
        device = self.text_emb.device
        # 重新注册同名 buffer,允许 K 与训练词表不同
        self.register_buffer("text_emb", emb.to(device), persistent=True)

    def _clamp_logit_scale(self):
        with torch.no_grad():
            self.logit_scale.clamp_(0.0, self.logit_scale_max)

    def set_batch_text_embeddings(self, embeddings):
        """逐样本文本条件(RefCOCO 式指称训练)。

        Args:
            embeddings (Tensor): [B, K, embed_dim] L2 归一化;传 None 清除,
                恢复使用全局词表 self.text_emb。
        """
        self._batch_text_emb = embeddings

    def _similarity_from_embedding(self, cls_feat, text_emb):
        """cls_feat [B, C, H, W](未归一化)-> 相似度 logits [B, K, H, W]。

        text_emb 可为全局词表 [K, D](全 batch 共享)或逐样本 [B, K, D]。
        """
        cls_feat = F.normalize(cls_feat, dim=1)
        scale = self.logit_scale.exp().to(cls_feat.dtype)
        text_emb = text_emb.to(dtype=cls_feat.dtype)
        b, _, h, w = cls_feat.shape
        flat = cls_feat.reshape(b, cls_feat.shape[1], h * w)
        if text_emb.dim() == 2:
            logits = torch.matmul(text_emb.unsqueeze(0), flat)
        else:  # [B, K, D]:逐样本相似度(einsum)
            logits = torch.einsum("bkd,bdn->bkn", text_emb, flat)
        return (logits.reshape(b, -1, h, w)) * scale


class NanoDetTextHead(_TextHeadMixin, nn.Module):
    """文本条件版 NanoDetPlusPlusHead。

    Args:
        num_classes (int): 训练词表大小(推理可经 set_text_embeddings 换任意大小)。
        loss (dict): 与 NanoDetPlusPlusHead 相同的 loss 配置。
        input_channel (int): FPN 输出通道数。
        feat_channels (int): 头内特征通道数。
        embed_dim (int): 对齐嵌入维度(Chinese-CLIP 为 512)。
        其余参数与 NanoDetPlusPlusHead 一致。
    """

    def __init__(
        self,
        num_classes,
        loss,
        input_channel,
        feat_channels=96,
        stacked_convs=2,
        kernel_size=5,
        strides=[8, 16, 32],
        conv_type="DWConv",
        norm_cfg=dict(type="BN"),
        reg_max=7,
        activation="LeakyReLU",
        assigner_cfg=dict(topk=13),
        embed_dim=512,
        logit_scale_init=DEFAULT_LOGIT_SCALE_INIT,
        logit_scale_max=DEFAULT_LOGIT_SCALE_MAX,
        loss_align_weight=0.0,
        **kwargs
    ):
        super(NanoDetTextHead, self).__init__()
        self.num_classes = num_classes  # 训练词表大小(与 cfg.class_names 断言对应)
        self.in_channels = input_channel
        self.feat_channels = feat_channels
        self.stacked_convs = stacked_convs
        self.kernel_size = kernel_size
        self.strides = strides
        self.reg_max = reg_max
        self.activation = activation
        self.embed_dim = embed_dim
        self.logit_scale_max = logit_scale_max
        # 区域-文本对齐损失权重(MDETR 式 batch 内 InfoNCE;0 = 关闭,向后兼容)。
        # 针对"逐样本文本条件"训练:QFL 之外直接拉近正样本区域嵌入与该样本文本。
        self.loss_align_weight = float(loss_align_weight)
        self.ConvModule = (
            DepthwiseConvModule  # 文本版不引入 Rep 分支,保持与 s 基线一致的 DWConv
        )

        self.loss_cfg = loss
        self.norm_cfg = norm_cfg

        self.assigner = DynamicSoftLabelAssigner(**assigner_cfg)
        self.distribution_project = Integral(self.reg_max)

        self.loss_qfl = QualityFocalLoss(
            beta=self.loss_cfg.loss_qfl.beta,
            loss_weight=self.loss_cfg.loss_qfl.loss_weight,
        )
        self.loss_dfl = DistributionFocalLoss(
            loss_weight=self.loss_cfg.loss_dfl.loss_weight
        )
        self.loss_bbox = GIoULoss(loss_weight=self.loss_cfg.loss_bbox.loss_weight)

        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)))
        self.register_buffer(
            "text_emb", torch.zeros(num_classes, embed_dim), persistent=True
        )
        self._batch_text_emb = None  # 逐样本文本条件(RefCOCO 式),见 _TextHeadMixin
        self._stashed_emb = None     # 对齐损失用的区域嵌入缓存(仅训练期)

        self._init_layers()
        self.init_weights()

    def _init_layers(self):
        self.cls_convs = nn.ModuleList()
        for _ in self.strides:
            self.cls_convs.append(self._build_not_shared_head())

        self.gfl_cls = nn.ModuleList(
            [
                AsymmetricDecoupleConv(
                    self.feat_channels,
                    self.embed_dim,  # cls 支路输出对齐嵌入,而非类别 logits
                    4 * (self.reg_max + 1),
                    activation=activations[self.activation],
                )
                for _ in self.strides
            ]
        )

    def _build_not_shared_head(self):
        cls_convs = nn.ModuleList()
        for i in range(self.stacked_convs):
            chn = self.in_channels if i == 0 else self.feat_channels
            cls_convs.append(
                self.ConvModule(
                    chn,
                    self.feat_channels,
                    self.kernel_size,
                    stride=1,
                    padding=self.kernel_size // 2,
                    norm_cfg=self.norm_cfg,
                    bias=self.norm_cfg is None,
                    activation=self.activation,
                )
            )
        return cls_convs

    def init_weights(self):
        for m in self.cls_convs.modules():
            if isinstance(m, nn.Conv2d):
                normal_init(m, std=0.01)
        bias_cls = -4.595
        for i in range(len(self.strides)):
            for m in self.gfl_cls[i].modules():
                if isinstance(m, nn.Conv2d):
                    if m is self.gfl_cls[i].cls_conv:
                        # 嵌入支路:零偏置(L2 归一化后偏置即方向偏移)
                        normal_init(m, std=0.01, bias=0)
                    else:
                        # 回归支路:保持与 NanoDetPlusPlusHead 相同的初始化
                        normal_init(m, std=0.01, bias=bias_cls)
        print("Finish initialize NanoDet-Text Head.")

    def forward(self, feats):
        if torch.onnx.is_in_onnx_export():
            return self._forward_onnx(feats)
        self._clamp_logit_scale()
        collect = (
            self.training
            and self.loss_align_weight > 0
            and getattr(self, "_batch_text_emb", None) is not None
        )
        outputs, emb_list = [], []
        for feat, cls_convs, gfl_cls in zip(feats, self.cls_convs, self.gfl_cls):
            for conv in cls_convs:
                feat = conv(feat)
            output = gfl_cls(feat)
            cls_feat, reg_pred = output.split(
                [self.embed_dim, 4 * (self.reg_max + 1)], dim=1
            )
            if collect:  # 区域嵌入(L2 归一化),供对齐损失使用
                emb_list.append(F.normalize(cls_feat, dim=1).flatten(start_dim=2))
            logits = self._similarity_from_embedding(
                cls_feat,
                self._batch_text_emb
                if getattr(self, "_batch_text_emb", None) is not None
                else self.text_emb,
            )
            output = torch.cat([logits, reg_pred], dim=1)
            outputs.append(output.flatten(start_dim=2))
        self._stashed_emb = torch.cat(emb_list, dim=2) if collect else None  # [B, D, N]
        outputs = torch.cat(outputs, dim=2).permute(0, 2, 1)
        return outputs

    def loss(self, preds, gt_meta, aux_preds=None):
        """Compute losses.
        Args:
            preds (Tensor): Prediction output.
            gt_meta (dict): Ground truth information.
            aux_preds (tuple[Tensor], optional): Auxiliary head prediction output.

        Returns:
            loss (Tensor): Loss tensor.
            loss_states (dict): State dict of each loss.
        """
        gt_bboxes = gt_meta["gt_bboxes"]
        gt_labels = gt_meta["gt_labels"]
        # 可选软标签:伪标注的 CLIP 置信度(缺省 None = 纯 IoU 质量目标)
        gt_scores = gt_meta.get("gt_scores", None)
        batch_size = preds.shape[0]
        device = preds.device
        if gt_scores is None:
            gt_scores = [None] * batch_size
        input_height, input_width = gt_meta["img"].shape[2:]
        featmap_sizes = [
            (math.ceil(input_height / stride), math.ceil(input_width / stride))
            for stride in self.strides
        ]
        mlvl_center_priors = [
            self.get_single_level_center_priors(
                batch_size,
                featmap_sizes[i],
                stride,
                dtype=torch.float32,
                device=device,
            )
            for i, stride in enumerate(self.strides)
        ]
        center_priors = torch.cat(mlvl_center_priors, dim=1)

        cls_preds, reg_preds = preds.split(
            [self.num_prompts, 4 * (self.reg_max + 1)], dim=-1
        )
        dis_preds = self.distribution_project(reg_preds) * center_priors[..., 2, None]
        decoded_bboxes = distance2bbox(center_priors[..., :2], dis_preds)

        if aux_preds is not None:
            aux_cls_preds, aux_reg_preds = aux_preds.split(
                [self.num_prompts, 4 * (self.reg_max + 1)], dim=-1
            )
            aux_dis_preds = (
                self.distribution_project(aux_reg_preds) * center_priors[..., 2, None]
            )
            aux_decoded_bboxes = distance2bbox(center_priors[..., :2], aux_dis_preds)
            batch_assign_res = multi_apply(
                self.target_assign_single_img,
                aux_cls_preds.detach(),
                center_priors,
                aux_decoded_bboxes.detach(),
                gt_bboxes,
                gt_labels,
                gt_scores,
            )
        else:
            batch_assign_res = multi_apply(
                self.target_assign_single_img,
                cls_preds.detach(),
                center_priors,
                decoded_bboxes.detach(),
                gt_bboxes,
                gt_labels,
                gt_scores,
            )

        loss, loss_states = self._get_loss_from_assign(
            cls_preds, reg_preds, decoded_bboxes, batch_assign_res
        )

        # 逐正格跨句对比损失(v4):每个被分配为正样本的格嵌入与 batch 内全部
        # B 句做 InfoNCE(目标 = 本图句子),直接监督推理所用的量——
        # score(格 | 正确句) > score(格 | 其他句)。v3 的"质量加权池化 +
        # InfoNCE"可被单个支配格满足,逐格分数仍文本盲(诊断见
        # workspace/refcoco_experiment_log.md §5:正确/错误句配对分差仅 +0.003)。
        stashed = getattr(self, "_stashed_emb", None)
        if (
            self.loss_align_weight > 0
            and stashed is not None
            and getattr(self, "_batch_text_emb", None) is not None
        ):
            labels_list = batch_assign_res[0]
            texts = self._batch_text_emb[:, 0]  # [B, D],已归一化
            cell_v, cell_img = [], []
            for b in range(len(labels_list)):
                pos = (labels_list[b] >= 0) & (
                    labels_list[b] < self.num_prompts
                )
                if pos.any():
                    cell_v.append(stashed[b][:, pos].t())  # [P_b, D]
                    cell_img.append(
                        torch.full(
                            (int(pos.sum().item()),),
                            b,
                            device=stashed[b].device,
                            dtype=torch.long,
                        )
                    )
            if cell_v:
                V = F.normalize(torch.cat(cell_v, dim=0), dim=-1)  # [P, D]
                logits_a = self.logit_scale.exp() * (
                    V @ texts.t()
                )  # [P, B]
                loss_align = F.cross_entropy(
                    logits_a, torch.cat(cell_img, 0)
                )
            else:
                loss_align = preds.sum() * 0
            loss = loss + self.loss_align_weight * loss_align
            loss_states["loss_align"] = loss_align
            self._stashed_emb = None  # 释放引用(激活仍在计算图中)

        if aux_preds is not None:
            aux_loss, aux_loss_states = self._get_loss_from_assign(
                aux_cls_preds, aux_reg_preds, aux_decoded_bboxes, batch_assign_res
            )
            loss = loss + aux_loss
            for k, v in aux_loss_states.items():
                loss_states["aux_" + k] = v
        return loss, loss_states

    def _get_loss_from_assign(self, cls_preds, reg_preds, decoded_bboxes, assign):
        device = cls_preds.device
        labels, label_scores, bbox_targets, dist_targets, num_pos = assign
        num_total_samples = max(
            reduce_mean(torch.tensor(sum(num_pos)).to(device)).item(), 1.0
        )

        labels = torch.cat(labels, dim=0)
        label_scores = torch.cat(label_scores, dim=0)
        bbox_targets = torch.cat(bbox_targets, dim=0)
        cls_preds = cls_preds.reshape(-1, self.num_prompts)
        reg_preds = reg_preds.reshape(-1, 4 * (self.reg_max + 1))
        decoded_bboxes = decoded_bboxes.reshape(-1, 4)
        loss_qfl = self.loss_qfl(
            cls_preds, (labels, label_scores), avg_factor=num_total_samples
        )

        pos_inds = torch.nonzero(
            (labels >= 0) & (labels < self.num_prompts), as_tuple=False
        ).squeeze(1)

        if len(pos_inds) > 0:
            weight_targets = cls_preds[pos_inds].detach().sigmoid().max(dim=1)[0]
            bbox_avg_factor = max(reduce_mean(weight_targets.sum()).item(), 1.0)

            loss_bbox = self.loss_bbox(
                decoded_bboxes[pos_inds],
                bbox_targets[pos_inds],
                weight=weight_targets,
                avg_factor=bbox_avg_factor,
            )

            dist_targets = torch.cat(dist_targets, dim=0)
            loss_dfl = self.loss_dfl(
                reg_preds[pos_inds].reshape(-1, self.reg_max + 1),
                dist_targets[pos_inds].reshape(-1),
                weight=weight_targets[:, None].expand(-1, 4).reshape(-1),
                avg_factor=4.0 * bbox_avg_factor,
            )
        else:
            loss_bbox = reg_preds.sum() * 0
            loss_dfl = reg_preds.sum() * 0

        loss = loss_qfl + loss_bbox + loss_dfl
        loss_states = dict(loss_qfl=loss_qfl, loss_bbox=loss_bbox, loss_dfl=loss_dfl)
        return loss, loss_states

    @torch.no_grad()
    def target_assign_single_img(
        self, cls_preds, center_priors, decoded_bboxes, gt_bboxes, gt_labels,
        gt_scores=None
    ):
        """Compute classification, regression, and objectness targets for
        priors in a single image.

        Args:
            gt_scores (np.ndarray, optional): 每个GT框的软标签置信度(如伪标注
                的 CLIP 概率)。提供时 QFL 质量目标 = IoU × gt_score。
        """
        num_priors = center_priors.size(0)
        device = center_priors.device
        gt_bboxes = torch.from_numpy(gt_bboxes).to(device)
        gt_labels = torch.from_numpy(gt_labels).to(device)
        num_gts = gt_labels.size(0)
        gt_bboxes = gt_bboxes.to(decoded_bboxes.dtype)

        bbox_targets = torch.zeros_like(center_priors)
        dist_targets = torch.zeros_like(center_priors)
        labels = center_priors.new_full(
            (num_priors,), self.num_prompts, dtype=torch.long  # 背景类 = 词表行数
        )
        label_scores = center_priors.new_zeros(labels.shape, dtype=torch.float)
        if num_gts == 0:
            return labels, label_scores, bbox_targets, dist_targets, 0

        assign_result = self.assigner.assign(
            cls_preds.sigmoid(), center_priors, decoded_bboxes, gt_bboxes, gt_labels
        )
        pos_inds, neg_inds, pos_gt_bboxes, pos_assigned_gt_inds = self.sample(
            assign_result, gt_bboxes
        )
        num_pos_per_img = pos_inds.size(0)
        pos_ious = assign_result.max_overlaps[pos_inds]

        if len(pos_inds) > 0:
            bbox_targets[pos_inds, :] = pos_gt_bboxes
            dist_targets[pos_inds, :] = (
                bbox2distance(center_priors[pos_inds, :2], pos_gt_bboxes)
                / center_priors[pos_inds, None, 2]
            )
            dist_targets = dist_targets.clamp(min=0, max=self.reg_max - 0.1)
            labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
            if gt_scores is not None:
                scores = torch.from_numpy(
                    np.ascontiguousarray(gt_scores)
                ).to(device).to(pos_ious.dtype)
                label_scores[pos_inds] = pos_ious * scores[pos_assigned_gt_inds]
            else:
                label_scores[pos_inds] = pos_ious
        return (
            labels,
            label_scores,
            bbox_targets,
            dist_targets,
            num_pos_per_img,
        )

    def sample(self, assign_result, gt_bboxes):
        """Sample positive and negative bboxes."""
        pos_inds = (
            torch.nonzero(assign_result.gt_inds > 0, as_tuple=False)
            .squeeze(-1)
            .unique()
        )
        neg_inds = (
            torch.nonzero(assign_result.gt_inds == 0, as_tuple=False)
            .squeeze(-1)
            .unique()
        )
        pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1

        if gt_bboxes.numel() == 0:
            assert pos_assigned_gt_inds.numel() == 0
            pos_gt_bboxes = torch.empty_like(gt_bboxes).view(-1, 4)
        else:
            if len(gt_bboxes.shape) < 2:
                gt_bboxes = gt_bboxes.view(-1, 4)
            pos_gt_bboxes = gt_bboxes[pos_assigned_gt_inds, :]
        return pos_inds, neg_inds, pos_gt_bboxes, pos_assigned_gt_inds

    def post_process(self, preds, meta):
        """Prediction results post processing. Decode bboxes and rescale
        to original image size.
        """
        cls_scores, bbox_preds = preds.split(
            [self.num_prompts, 4 * (self.reg_max + 1)], dim=-1
        )
        result_list = self.get_bboxes(cls_scores, bbox_preds, meta)
        det_results = {}
        warp_matrixes = (
            meta["warp_matrix"]
            if isinstance(meta["warp_matrix"], list)
            else meta["warp_matrix"]
        )
        img_heights = (
            meta["img_info"]["height"].cpu().numpy()
            if isinstance(meta["img_info"]["height"], torch.Tensor)
            else meta["img_info"]["height"]
        )
        img_widths = (
            meta["img_info"]["width"].cpu().numpy()
            if isinstance(meta["img_info"]["width"], torch.Tensor)
            else meta["img_info"]["width"]
        )
        img_ids = (
            meta["img_info"]["id"].cpu().numpy()
            if isinstance(meta["img_info"]["id"], torch.Tensor)
            else meta["img_info"]["id"]
        )

        for result, img_width, img_height, img_id, warp_matrix in zip(
            result_list, img_widths, img_heights, img_ids, warp_matrixes
        ):
            det_result = {}
            det_bboxes, det_labels = result
            det_bboxes = det_bboxes.detach().cpu().numpy()
            det_bboxes[:, :4] = warp_boxes(
                det_bboxes[:, :4], np.linalg.inv(warp_matrix), img_width, img_height
            )
            classes = det_labels.detach().cpu().numpy()
            for i in range(self.num_prompts):
                inds = classes == i
                det_result[i] = np.concatenate(
                    [
                        det_bboxes[inds, :4].astype(np.float32),
                        det_bboxes[inds, 4:5].astype(np.float32),
                    ],
                    axis=1,
                ).tolist()
            det_results[img_id] = det_result
        return det_results

    def show_result(
        self, img, dets, class_names, score_thres=0.3, show=True, save_path=None
    ):
        result = overlay_bbox_cv(img, dets, class_names, score_thresh=score_thres)
        if show:
            cv2.imshow("det", result)
        return result

    def get_bboxes(self, cls_preds, reg_preds, img_metas):
        """Decode the outputs to bboxes."""
        device = cls_preds.device
        b = cls_preds.shape[0]
        input_height, input_width = img_metas["img"].shape[2:]
        input_shape = (input_height, input_width)

        featmap_sizes = [
            (math.ceil(input_height / stride), math.ceil(input_width / stride))
            for stride in self.strides
        ]
        mlvl_center_priors = [
            self.get_single_level_center_priors(
                b,
                featmap_sizes[i],
                stride,
                dtype=torch.float32,
                device=device,
            )
            for i, stride in enumerate(self.strides)
        ]
        center_priors = torch.cat(mlvl_center_priors, dim=1)
        dis_preds = self.distribution_project(reg_preds) * center_priors[..., 2, None]
        bboxes = distance2bbox(center_priors[..., :2], dis_preds, max_shape=input_shape)
        scores = cls_preds.sigmoid()
        result_list = []
        for i in range(b):
            # add a dummy background class at the end of all labels
            # same with mmdetection2.0
            score, bbox = scores[i], bboxes[i]
            padding = score.new_zeros(score.shape[0], 1)
            score = torch.cat([score, padding], dim=1)
            results = multiclass_nms(
                bbox,
                score,
                score_thr=0.05,
                nms_cfg=dict(type="nms", iou_threshold=0.6),
                max_num=100,
            )
            result_list.append(results)
        return result_list

    def get_single_level_center_priors(
        self, batch_size, featmap_size, stride, dtype, device
    ):
        """Generate centers of a single stage feature map."""
        h, w = featmap_size
        x_range = (torch.arange(w, dtype=dtype, device=device)) * stride
        y_range = (torch.arange(h, dtype=dtype, device=device)) * stride
        y, x = torch.meshgrid(y_range, x_range)
        y = y.flatten()
        x = x.flatten()
        strides = x.new_full((x.shape[0],), stride)
        proiors = torch.stack([x, y, strides, strides], dim=-1)
        return proiors.unsqueeze(0).repeat(batch_size, 1, 1)

    def _forward_onnx(self, feats):
        """only used for onnx export"""
        outputs = []
        for feat, cls_convs, gfl_cls in zip(feats, self.cls_convs, self.gfl_cls):
            for conv in cls_convs:
                feat = conv(feat)
            output = gfl_cls(feat)
            cls_feat, reg_pred = output.split(
                [self.embed_dim, 4 * (self.reg_max + 1)], dim=1
            )
            cls_pred = self._similarity_from_embedding(
                cls_feat,
                self._batch_text_emb
                if getattr(self, "_batch_text_emb", None) is not None
                else self.text_emb,
            )
            out = torch.cat([cls_pred.sigmoid(), reg_pred], dim=1)
            outputs.append(out.flatten(start_dim=2))
        return torch.cat(outputs, dim=2).permute(0, 2, 1)


class SimpleConvTextHead(_TextHeadMixin, nn.Module):
    """文本版辅助头(镜像 SimpleConvHead):输出对齐嵌入的相似度 logits,
    为 NanoDetTextHead 的标签分配提供引导(与 NanoDet-Plus 的 aux 机制一致)。
    """

    def __init__(
        self,
        num_classes,
        input_channel,
        feat_channels=256,
        stacked_convs=4,
        strides=[8, 16, 32],
        conv_cfg=None,
        norm_cfg=dict(type="GN", num_groups=32, requires_grad=True),
        activation="LeakyReLU",
        reg_max=16,
        embed_dim=512,
        logit_scale_init=DEFAULT_LOGIT_SCALE_INIT,
        logit_scale_max=DEFAULT_LOGIT_SCALE_MAX,
        **kwargs
    ):
        super(SimpleConvTextHead, self).__init__()
        self.num_classes = num_classes
        self.in_channels = input_channel
        self.feat_channels = feat_channels
        self.stacked_convs = stacked_convs
        self.strides = strides
        self.reg_max = reg_max
        self.embed_dim = embed_dim
        self.logit_scale_max = logit_scale_max

        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.activation = activation
        self.cls_out_channels = embed_dim  # 分类支路输出对齐嵌入

        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)))
        self.register_buffer(
            "text_emb", torch.zeros(num_classes, embed_dim), persistent=True
        )
        self._batch_text_emb = None  # 逐样本文本条件(RefCOCO 式),见 _TextHeadMixin
        self._stashed_emb = None     # 对齐损失用的区域嵌入缓存(仅训练期)

        self._init_layers()
        self.init_weights()

    def _init_layers(self):
        self.relu = nn.ReLU(inplace=True)
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        for i in range(self.stacked_convs):
            chn = self.in_channels if i == 0 else self.feat_channels
            self.cls_convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    activation=self.activation,
                )
            )
            self.reg_convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    activation=self.activation,
                )
            )
        self.gfl_cls = nn.Conv2d(
            self.feat_channels, self.cls_out_channels, 3, padding=1
        )
        self.gfl_reg = nn.Conv2d(
            self.feat_channels, 4 * (self.reg_max + 1), 3, padding=1
        )
        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])

    def init_weights(self):
        for m in self.cls_convs:
            normal_init(m.conv, std=0.01)
        for m in self.reg_convs:
            normal_init(m.conv, std=0.01)
        # 嵌入支路零偏置(L2 归一化后偏置即方向偏移)
        normal_init(self.gfl_cls, std=0.01, bias=0)
        normal_init(self.gfl_reg, std=0.01)

    def forward(self, feats):
        self._clamp_logit_scale()
        outputs = []
        for x, scale in zip(feats, self.scales):
            cls_feat = x
            reg_feat = x
            for cls_conv in self.cls_convs:
                cls_feat = cls_conv(cls_feat)
            for reg_conv in self.reg_convs:
                reg_feat = reg_conv(reg_feat)
            cls_feat = self.gfl_cls(cls_feat)  # [B, embed_dim, H, W]
            logits = self._similarity_from_embedding(
                cls_feat,
                self._batch_text_emb
                if getattr(self, "_batch_text_emb", None) is not None
                else self.text_emb,
            )
            bbox_pred = scale(self.gfl_reg(reg_feat)).float()
            output = torch.cat([logits, bbox_pred], dim=1)
            outputs.append(output.flatten(start_dim=2))
        outputs = torch.cat(outputs, dim=2).permute(0, 2, 1)
        return outputs
