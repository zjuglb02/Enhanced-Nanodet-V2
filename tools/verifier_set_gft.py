# -*- coding: utf-8 -*-
"""Candidate-set verifier with masked text cross-attention and geometry bias.

This module deliberately has no dataset, detector, or text-encoder dependency. It
accepts the already extracted 1288-D candidate features and 768-D text tokens,
which also makes the complete forward/backward path testable on CPU.

Mask convention: ``True`` means a real candidate/token and ``False`` means
padding. Scores at padded candidate positions are exactly zero. In
``pair_geometry(boxes, W, H)[b, i, j]``, ``i`` is the query and ``j`` is the key;
center displacements and log-size ratios therefore describe key ``j`` relative
to query ``i``.
"""

from __future__ import annotations

from typing import Any, Dict

import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DIM_IN = 1288
TOKEN_DIM = 768
CONTEXT_LENGTH = 52


def _sentence_size(value: Any, batch_size: int, name: str,
                   device: torch.device) -> torch.Tensor:
    """Return a scalar-per-sentence image size as an fp32 ``[B]`` tensor."""
    size = torch.as_tensor(value, dtype=torch.float32, device=device)
    if size.ndim == 2 and size.shape[1] == 1:
        size = size[:, 0]
    if size.ndim == 0:
        size = size.expand(batch_size)
    if size.ndim != 1 or size.shape[0] != batch_size:
        raise ValueError("{} must be scalar or have shape [B] or [B, 1]".format(name))
    return size


def pair_geometry(boxes: torch.Tensor, W: Any, H: Any,
                  include_containment: bool = True) -> torch.Tensor:
    """Compute pairwise relative box geometry in fp32.

    Args:
        boxes: Absolute xyxy boxes with shape ``[B, K, 4]``.
        W: Image width per sentence, scalar or shape ``[B]``/``[B, 1]``.
        H: Image height per sentence, scalar or shape ``[B]``/``[B, 1]``.
        include_containment: Append the two directed containment features.

    Returns:
        A tensor of shape ``[B, K, K, 5]`` (or 7 with containment). For query
        ``i`` and key ``j``, channels are::

            (cx_j - cx_i) / W, (cy_j - cy_i) / H,
            log(w_j / w_i), log(h_j / h_i), IoU(i, j),
            intersection / area_i, intersection / area_j

        Degenerate boxes have zero area; their log ratios and area fractions
        use epsilon guards and all returned values remain finite.
    """
    if boxes.ndim != 3 or boxes.shape[-1] != 4:
        raise ValueError("boxes must have shape [B, K, 4]")
    b = boxes.to(dtype=torch.float32)
    batch_size, num_candidates = b.shape[:2]
    width = _sentence_size(W, batch_size, "W", b.device).clamp_min(1e-6)
    height = _sentence_size(H, batch_size, "H", b.device).clamp_min(1e-6)
    feature_dim = 7 if include_containment else 5
    if num_candidates == 0:
        return b.new_zeros((batch_size, 0, 0, feature_dim))

    x1, y1, x2, y2 = b.unbind(dim=-1)
    box_w = (x2 - x1).clamp_min(0.0)
    box_h = (y2 - y1).clamp_min(0.0)
    center_x = (x1 + x2) * 0.5
    center_y = (y1 + y2) * 0.5

    # First candidate index is the query (i), second is the key (j).
    dx = (center_x[:, None, :] - center_x[:, :, None]) / width[:, None, None]
    dy = (center_y[:, None, :] - center_y[:, :, None]) / height[:, None, None]
    log_w_ratio = (box_w.clamp_min(1e-6).log()[:, None, :]
                   - box_w.clamp_min(1e-6).log()[:, :, None])
    log_h_ratio = (box_h.clamp_min(1e-6).log()[:, None, :]
                   - box_h.clamp_min(1e-6).log()[:, :, None])

    inter_x1 = torch.maximum(x1[:, :, None], x1[:, None, :])
    inter_y1 = torch.maximum(y1[:, :, None], y1[:, None, :])
    inter_x2 = torch.minimum(x2[:, :, None], x2[:, None, :])
    inter_y2 = torch.minimum(y2[:, :, None], y2[:, None, :])
    inter = ((inter_x2 - inter_x1).clamp_min(0.0)
             * (inter_y2 - inter_y1).clamp_min(0.0))
    area = box_w * box_h
    area_i = area[:, :, None]
    area_j = area[:, None, :]
    union = area_i + area_j - inter
    zeros = torch.zeros_like(inter)
    iou = torch.where(union > 0.0, inter / union.clamp_min(1e-6), zeros)
    iou = iou.clamp(0.0, 1.0)
    features = [dx, dy, log_w_ratio, log_h_ratio, iou]

    if include_containment:
        contain_i = torch.where(area_i > 0.0,
                                inter / area_i.clamp_min(1e-6), zeros)
        contain_j = torch.where(area_j > 0.0,
                                inter / area_j.clamp_min(1e-6), zeros)
        features.extend([contain_i.clamp(0.0, 1.0),
                         contain_j.clamp(0.0, 1.0)])
    return torch.stack(features, dim=-1)


class CandidateSetVerifier(nn.Module):
    """Score a variable-size padded set of candidates for each sentence.

    The block order is candidate-to-text pre-norm cross-attention, candidate
    pre-norm self-attention with a learned per-head relative-geometry bias,
    then a pre-norm FFN residual and scalar score head. ``use_cross``,
    ``use_self`` and ``use_geometry`` independently enable the V1-V4 ablations.
    Modules are constructed regardless of flags so checkpoint tensor shapes do
    not change across ablations.
    """

    def __init__(self, dim_in: int = DIM_IN, token_dim: int = TOKEN_DIM,
                 context_length: int = CONTEXT_LENGTH, d_model: int = 128,
                 heads: int = 4, use_cross: bool = True,
                 use_self: bool = True, use_geometry: bool = True,
                 use_containment: bool = True, ffn_dim: int = 512,
                 dropout: float = 0.0):
        super().__init__()
        if d_model <= 0 or heads <= 0 or d_model % heads != 0:
            raise ValueError("d_model and heads must be positive and d_model divisible by heads")
        if dim_in <= 0 or token_dim <= 0 or context_length <= 0 or ffn_dim <= 0:
            raise ValueError("feature, context and FFN dimensions must be positive")

        self.dim_in = dim_in
        self.token_dim = token_dim
        self.context_length = context_length
        self.d_model = d_model
        self.heads = heads
        self.use_cross = bool(use_cross)
        self.use_self = bool(use_self)
        self.use_geometry = bool(use_geometry)
        self.use_containment = bool(use_containment)
        self.ffn_dim = ffn_dim
        self.dropout_p = float(dropout)

        self.register_buffer("mu", torch.zeros(dim_in))
        self.register_buffer("sd", torch.ones(dim_in))
        self.input_proj = nn.Linear(dim_in, d_model)
        self.text_proj = nn.Linear(token_dim, d_model)

        self.cross_query_norm = nn.LayerNorm(d_model)
        self.cross_text_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, heads, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(d_model)
        # Sequence-first self-attention uses PyTorch's generic implementation.
        # The 2.0 eval fast path rejects the 3-D additive geometry mask.
        self.self_attn = nn.MultiheadAttention(
            d_model, heads, dropout=dropout, batch_first=False)
        geometry_dim = 7 if use_containment else 5
        self.geometry_bias = nn.Linear(geometry_dim, heads)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model))
        self.residual_dropout = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(d_model)
        self.score = nn.Linear(d_model, 1)

    def arch_metadata(self) -> Dict[str, Any]:
        """Architecture fields needed to reconstruct this checkpoint."""
        return {
            "arch": "candidate_set",
            "dim_in": self.dim_in,
            "token_dim": self.token_dim,
            "context_length": self.context_length,
            "d_model": self.d_model,
            "heads": self.heads,
            "use_cross": self.use_cross,
            "use_self": self.use_self,
            "use_geometry": self.use_geometry,
            "use_containment": self.use_containment,
            "ffn_dim": self.ffn_dim,
            "dropout": self.dropout_p,
        }

    def _validate(self, x: torch.Tensor, boxes: torch.Tensor,
                  cand_mask: torch.Tensor, text_seq: torch.Tensor,
                  text_mask: torch.Tensor) -> None:
        if x.ndim != 3 or x.shape[-1] != self.dim_in:
            raise ValueError("x must have shape [B, K, {}]".format(self.dim_in))
        batch_size, num_candidates = x.shape[:2]
        if boxes.shape != (batch_size, num_candidates, 4):
            raise ValueError("boxes must have shape [B, K, 4] matching x")
        if cand_mask.shape != (batch_size, num_candidates):
            raise ValueError("cand_mask must have shape [B, K] matching x")
        if (text_seq.ndim != 3 or text_seq.shape[0] != batch_size
                or text_seq.shape[-1] != self.token_dim):
            raise ValueError("text_seq must have shape [B, L, {}]".format(self.token_dim))
        if text_mask.shape != text_seq.shape[:2]:
            raise ValueError("text_mask must have shape [B, L] matching text_seq")
        if text_seq.shape[1] > self.context_length:
            raise ValueError("text length exceeds context_length={}".format(
                self.context_length))

    def forward(self, x: torch.Tensor, boxes: torch.Tensor, W: Any, H: Any,
                cand_mask: torch.Tensor, text_seq: torch.Tensor,
                text_mask: torch.Tensor, return_hidden: bool = False):
        """Return scores, optionally with post-norm pre-score candidate features.

        The default return contract is unchanged. ``return_hidden=True`` returns
        ``(scores, hidden)`` where ``score(hidden)`` reproduces the unmasked
        scores and padded hidden rows are exactly zero.
        """
        self._validate(x, boxes, cand_mask, text_seq, text_mask)
        batch_size, num_candidates = x.shape[:2]
        cand_mask = cand_mask.to(device=x.device, dtype=torch.bool)
        text_mask = text_mask.to(device=text_seq.device, dtype=torch.bool)
        if num_candidates == 0:
            scores = x.new_zeros((batch_size, 0))
            if return_hidden:
                return scores, x.new_zeros((batch_size, 0, self.d_model))
            return scores

        candidate_valid = cand_mask.unsqueeze(-1)
        # Sanitize padding before linear layers as well as masking attention
        # keys. Thus even arbitrary/NaN padding cannot contaminate real rows.
        x = torch.where(candidate_valid, x, torch.zeros((), device=x.device, dtype=x.dtype))
        h = self.input_proj((x - self.mu) / self.sd.clamp_min(1e-6))
        h = torch.where(candidate_valid, h, torch.zeros_like(h))

        text_length = text_seq.shape[1]
        if self.use_cross and text_length > 0:
            text_valid = text_mask.unsqueeze(-1)
            text_seq = torch.where(
                text_valid, text_seq,
                torch.zeros((), device=text_seq.device, dtype=text_seq.dtype))
            text = self.text_proj(text_seq)
            text = self.cross_text_norm(text)
            text = torch.where(text_valid, text, torch.zeros_like(text))

            # MultiheadAttention produces NaNs when every key is masked. Give
            # empty-text rows a zero safe key, then remove their entire update.
            has_text = text_mask.any(dim=1)
            text_key_padding = ~text_mask
            text_key_padding = text_key_padding.clone()
            text_key_padding[~has_text, 0] = False
            cross, _ = self.cross_attn(
                self.cross_query_norm(h), text, text,
                key_padding_mask=text_key_padding, need_weights=False)
            cross = self.residual_dropout(cross)
            cross_valid = (cand_mask & has_text[:, None]).unsqueeze(-1)
            h = h + torch.where(cross_valid, cross, torch.zeros_like(cross))
            h = torch.where(candidate_valid, h, torch.zeros_like(h))

        if self.use_self:
            query = self.self_norm(h)
            has_candidates = cand_mask.any(dim=1)
            candidate_key_padding = ~cand_mask
            candidate_key_padding = candidate_key_padding.clone()
            candidate_key_padding[~has_candidates, 0] = False
            attn_mask = None
            if self.use_geometry:
                safe_boxes = torch.where(
                    candidate_valid, boxes,
                    torch.zeros((), device=boxes.device, dtype=boxes.dtype))
                geometry = pair_geometry(
                    safe_boxes, W, H, include_containment=self.use_containment)
                # [B, K, K, heads] -> merged [B*heads, K, K] additive bias.
                attn_mask = self.geometry_bias(geometry).permute(0, 3, 1, 2)
                attn_mask = attn_mask.contiguous().reshape(
                    batch_size, self.heads, num_candidates, num_candidates)
                attn_mask = attn_mask.to(dtype=query.dtype)
                # Keep mask dtypes consistent for MultiheadAttention: geometry
                # is additive/float, so masked keys get -inf in that same mask.
                attn_mask = attn_mask.masked_fill(
                    candidate_key_padding[:, None, None, :], float("-inf"))
                attn_mask = attn_mask.reshape(
                    batch_size * self.heads, num_candidates, num_candidates)
                candidate_key_padding = None
            query_seq = query.transpose(0, 1)
            self_update, _ = self.self_attn(
                query_seq, query_seq, query_seq, attn_mask=attn_mask,
                key_padding_mask=candidate_key_padding, need_weights=False)
            self_update = self.residual_dropout(self_update.transpose(0, 1))
            h = h + torch.where(candidate_valid, self_update,
                                torch.zeros_like(self_update))
            h = torch.where(candidate_valid, h, torch.zeros_like(h))

        h = h + self.residual_dropout(self.ffn(self.ffn_norm(h)))
        h = torch.where(candidate_valid, h, torch.zeros_like(h))
        hidden = self.final_norm(h)
        scores = self.score(hidden).squeeze(-1)
        scores = torch.where(cand_mask, scores, torch.zeros_like(scores))
        if return_hidden:
            hidden = torch.where(candidate_valid, hidden, torch.zeros_like(hidden))
            return scores, hidden
        return scores


def make_checkpoint(model: CandidateSetVerifier,
                    extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Build a portable checkpoint with architecture metadata and CPU tensors."""
    checkpoint = model.arch_metadata()
    checkpoint["format_version"] = 1
    checkpoint["state_dict"] = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    checkpoint["mu"] = model.mu.detach().cpu().clone()
    checkpoint["sd"] = model.sd.detach().cpu().clone()
    if extra:
        checkpoint.update(extra)
    return checkpoint


def _shard_files(out_dir: str, split: str, prefix: str, kind: str = "") -> list:
    pattern = os.path.join(
        out_dir, "{}{}_{}shard_*.pt".format(prefix, split, kind))
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError("未找到 {} 分片: {}".format(split, pattern))
    return files


def _shard_index(path: str) -> int:
    match = re.search(r"_(\d{4})\.pt$", os.path.basename(path))
    if not match:
        raise ValueError("无法解析 shard 编号: {}".format(path))
    return int(match.group(1))


def _map_by_sent_id(records) -> Dict[int, Any]:
    mapped = {}
    for record in records:
        sent_id = int(record["sent_id"])
        if sent_id in mapped:
            raise ValueError("侧车 sent_id 重复: {}".format(sent_id))
        mapped[sent_id] = record
    return mapped


def _clip_by_sent_id(records, values) -> Dict[int, np.ndarray]:
    if len(records) != len(values):
        raise ValueError("CLIP 侧车与 base 句数不一致: {} != {}".format(
            len(records), len(values)))
    return {int(record["sent_id"]): np.asarray(value)
            for record, value in zip(records, values)}


def pack_split(out_dir: str, split: str, shard_prefix: str = "",
               pack_prefix: str = "", max_candidates: int = 20) -> Dict[str, Any]:
    """Join base/CLIP/text shards into fixed-shape memory-mapped arrays.

    The pack preserves sorted base-shard order. Real candidate rows are used for
    exact train statistics; padded rows never enter the statistics. Text states
    remain fp16, candidate features remain fp32 (matching the online verifier
    construction after RoI/text fp16 mirrors).
    """
    base_files = _shard_files(out_dir, split, shard_prefix)
    clip_files = _shard_files(out_dir, split, shard_prefix, "clip_")
    text_files = _shard_files(out_dir, split, shard_prefix, "text_")
    if not (len(base_files) == len(clip_files) == len(text_files)):
        raise ValueError("base/CLIP/text shard 数不一致: {}/{}/{}".format(
            len(base_files), len(clip_files), len(text_files)))

    total = 0
    global_sent_ids = set()
    for fp in base_files:
        for record in torch.load(fp, map_location="cpu", weights_only=False):
            sent_id = int(record["sent_id"])
            if sent_id in global_sent_ids:
                raise ValueError("base sent_id 全局重复: {}".format(sent_id))
            global_sent_ids.add(sent_id)
            total += 1
    if total == 0:
        raise ValueError("空 pack: {}".format(split))

    first_text = torch.load(text_files[0], map_location="cpu", weights_only=False)
    text_length = int(np.asarray(first_text[0]["states"]).shape[0])
    token_dim = int(np.asarray(first_text[0]["states"]).shape[1])
    if token_dim != TOKEN_DIM:
        raise ValueError("文本侧车 token_dim={}, 期望 {}".format(token_dim, TOKEN_DIM))

    prefix = pack_prefix or split
    paths = {
        name: os.path.join(out_dir, "{}_set_{}.npy".format(prefix, name))
        for name in ("x", "boxes", "labels", "cand_mask", "wh",
                     "text", "text_mask", "sent_ids")
    }
    arrays = {
        "x": np.lib.format.open_memmap(paths["x"], mode="w+", dtype=np.float32,
                                       shape=(total, max_candidates, DIM_IN)),
        "boxes": np.lib.format.open_memmap(paths["boxes"], mode="w+", dtype=np.float32,
                                           shape=(total, max_candidates, 4)),
        "labels": np.lib.format.open_memmap(paths["labels"], mode="w+", dtype=np.uint8,
                                            shape=(total, max_candidates)),
        "cand_mask": np.lib.format.open_memmap(paths["cand_mask"], mode="w+", dtype=np.bool_,
                                               shape=(total, max_candidates)),
        "wh": np.lib.format.open_memmap(paths["wh"], mode="w+", dtype=np.float32,
                                        shape=(total, 2)),
        "text": np.lib.format.open_memmap(paths["text"], mode="w+", dtype=np.float16,
                                          shape=(total, text_length, TOKEN_DIM)),
        "text_mask": np.lib.format.open_memmap(paths["text_mask"], mode="w+", dtype=np.bool_,
                                               shape=(total, text_length)),
        "sent_ids": np.lib.format.open_memmap(paths["sent_ids"], mode="w+", dtype=np.int64,
                                               shape=(total,)),
    }

    feature_sum = np.zeros(DIM_IN, dtype=np.float64)
    feature_sum_sq = np.zeros(DIM_IN, dtype=np.float64)
    feature_count = 0
    cursor = 0
    seen_text_ids = set()
    for base_fp, clip_fp, text_fp in zip(base_files, clip_files, text_files):
        records = torch.load(base_fp, map_location="cpu", weights_only=False)
        clips = torch.load(clip_fp, map_location="cpu", weights_only=False)
        texts = torch.load(text_fp, map_location="cpu", weights_only=False)
        clip_map = _clip_by_sent_id(records, clips)
        text_map = _map_by_sent_id(texts)
        for record in records:
            sent_id = int(record["sent_id"])
            if sent_id not in text_map:
                raise ValueError("文本侧车缺 sent_id {}".format(sent_id))
            if sent_id in seen_text_ids:
                raise ValueError("文本侧车 sent_id 全局重复: {}".format(sent_id))
            seen_text_ids.add(sent_id)
            text_rec = text_map[sent_id]
            states = np.asarray(text_rec["states"], dtype=np.float16)
            text_mask = np.asarray(text_rec["mask"], dtype=np.bool_)
            if states.shape != (text_length, TOKEN_DIM):
                raise ValueError("sent_id {} 文本状态形状异常: {}".format(
                    sent_id, states.shape))
            if text_mask.shape != (text_length,):
                raise ValueError("sent_id {} 文本 mask 形状异常: {}".format(
                    sent_id, text_mask.shape))

            K = int(len(record["labels"]))
            if K > max_candidates:
                raise ValueError("sent_id {} 候选数 {} 超过 pack 上限 {}".format(
                    sent_id, K, max_candidates))
            W, H = float(record["W"]), float(record["H"])
            arrays["wh"][cursor] = (W, H)
            arrays["text"][cursor] = states
            arrays["text_mask"][cursor] = text_mask
            arrays["sent_ids"][cursor] = sent_id
            arrays["cand_mask"][cursor, :K] = True if K else False
            if K == 0:
                cursor += 1
                continue

            boxes = np.asarray(record["boxes"], dtype=np.float32).reshape(K, 4)
            roi = np.asarray(record["roi"], dtype=np.float32).reshape(K, 256)
            text = np.asarray(record["text"], dtype=np.float32).reshape(1024)
            det = np.asarray(record["det_s"], dtype=np.float32).reshape(K)
            clip = np.asarray(clip_map[sent_id], dtype=np.float32).reshape(K)
            geom = np.stack([
                boxes[:, 0] / W, boxes[:, 1] / H,
                boxes[:, 2] / W, boxes[:, 3] / H,
                (boxes[:, 2] - boxes[:, 0]) / W,
                (boxes[:, 3] - boxes[:, 1]) / H,
            ], axis=1).astype(np.float32)
            x = np.concatenate([
                roi, np.repeat(text[None, :], K, axis=0), geom,
                det[:, None], clip[:, None],
            ], axis=1).astype(np.float32)
            if x.shape != (K, DIM_IN):
                raise ValueError("sent_id {} 特征形状异常: {}".format(sent_id, x.shape))

            arrays["x"][cursor, :K] = x
            arrays["boxes"][cursor, :K] = boxes
            arrays["labels"][cursor, :K] = np.asarray(record["labels"], dtype=np.uint8)
            feature_sum += x.sum(axis=0, dtype=np.float64)
            feature_sum_sq += np.square(x, dtype=np.float64).sum(axis=0)
            feature_count += K
            cursor += 1
    if cursor != total:
        raise RuntimeError("pack 写入句数不完整: {}/{}".format(cursor, total))
    if feature_count < 2:
        raise ValueError("候选行数不足,无法计算样本统计")

    variance = ((feature_sum_sq - feature_sum * feature_sum / feature_count)
                / (feature_count - 1))
    mu = feature_sum / feature_count
    sd = np.sqrt(np.maximum(variance, 0.0)).astype(np.float32)
    sd = np.maximum(sd, 1e-6).astype(np.float32)
    stats_path = os.path.join(out_dir, "{}_set_stats.npz".format(prefix))
    np.savez(stats_path, mu=mu.astype(np.float32), sd=sd,
             count=np.int64(feature_count), text_length=np.int64(text_length))

    for array in arrays.values():
        array.flush()
    manifest = {
        "split": split, "num_sentences": total, "max_candidates": max_candidates,
        "text_length": text_length, "token_dim": token_dim,
        "feature_dim": DIM_IN, "base_shards": len(base_files),
        "files": paths, "stats": stats_path,
    }
    with open(os.path.join(out_dir, "{}_set_manifest.json".format(prefix)), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


class PackedSet(object):
    """Memory-mapped fixed-shape candidate/text arrays with exact train stats."""

    def __init__(self, out_dir: str, prefix: str):
        manifest_path = os.path.join(out_dir, "{}_set_manifest.json".format(prefix))
        with open(manifest_path) as f:
            self.manifest = json.load(f)
        self.paths = self.manifest["files"]
        self.x = np.load(self.paths["x"], mmap_mode="r")
        self.boxes = np.load(self.paths["boxes"], mmap_mode="r")
        self.labels = np.load(self.paths["labels"], mmap_mode="r")
        self.cand_mask = np.load(self.paths["cand_mask"], mmap_mode="r")
        self.wh = np.load(self.paths["wh"], mmap_mode="r")
        self.text = np.load(self.paths["text"], mmap_mode="r")
        self.text_mask = np.load(self.paths["text_mask"], mmap_mode="r")
        self.sent_ids = np.load(self.paths["sent_ids"], mmap_mode="r")
        stats = np.load(self.manifest["stats"])
        self.mu = stats["mu"].astype(np.float32)
        self.sd = stats["sd"].astype(np.float32)
        self.context_length = int(self.text.shape[1])
        if self.x.shape[-1] != DIM_IN or self.text.shape[-1] != TOKEN_DIM:
            raise ValueError("pack 维度与 verifier 不匹配")

    def __len__(self):
        return int(self.x.shape[0])

    def batch(self, indices, device: str, text_mode: str = "full") -> Dict[str, torch.Tensor]:
        indices = np.asarray(indices, dtype=np.int64)
        if text_mode not in ("full", "cls"):
            raise ValueError("未知 text_mode: {}".format(text_mode))
        states = self.text[indices]
        mask = self.text_mask[indices]
        if text_mode == "cls":
            states, mask = states[:, :1], mask[:, :1]
        return {
            "x": torch.from_numpy(np.asarray(self.x[indices])).to(device),
            "boxes": torch.from_numpy(np.asarray(self.boxes[indices])).to(device),
            "W": torch.from_numpy(np.asarray(self.wh[indices, 0])).to(device),
            "H": torch.from_numpy(np.asarray(self.wh[indices, 1])).to(device),
            "labels": torch.from_numpy(np.asarray(self.labels[indices])).to(device),
            "cand_mask": torch.from_numpy(np.asarray(self.cand_mask[indices])).to(device),
            # Token states are stored fp16 but consumed fp32, matching the online
            # half-mirror -> float verifier path.
            "text_seq": torch.from_numpy(np.asarray(states)).to(
                device=device, dtype=torch.float32),
            "text_mask": torch.from_numpy(np.asarray(mask)).to(device),
        }


VARIANTS = {
    "v1": dict(use_cross=False, use_self=False, use_geometry=False, text_mode="full"),
    "v2": dict(use_cross=True, use_self=False, use_geometry=False, text_mode="full"),
    "v3": dict(use_cross=False, use_self=True, use_geometry=True, text_mode="full"),
    "v4": dict(use_cross=True, use_self=True, use_geometry=True, text_mode="full"),
    "v4_cls": dict(use_cross=True, use_self=True, use_geometry=True, text_mode="cls"),
}

_ALLOWED_CKPT_CONFIG = {
    "dim_in", "token_dim", "context_length", "d_model", "heads",
    "use_cross", "use_self", "use_geometry", "use_containment",
    "ffn_dim", "dropout",
}


def build_variant(pack: PackedSet, args) -> CandidateSetVerifier:
    variant = VARIANTS[args.variant]
    model = CandidateSetVerifier(
        context_length=pack.context_length, d_model=args.d_model,
        heads=args.heads, ffn_dim=args.ffn_dim, dropout=args.dropout,
        use_cross=variant["use_cross"], use_self=variant["use_self"],
        use_geometry=variant["use_geometry"])
    with torch.no_grad():
        model.mu.copy_(torch.from_numpy(pack.mu).to(model.mu.device))
        model.sd.copy_(torch.from_numpy(pack.sd).to(model.sd.device))
    return model


def model_from_checkpoint(path: str, device: str) -> CandidateSetVerifier:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") != "candidate_set":
        raise ValueError("不是 candidate_set checkpoint: {}".format(path))
    config = {key: value for key, value in ckpt.items()
              if key in _ALLOWED_CKPT_CONFIG}
    model = CandidateSetVerifier(**config)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def listwise_loss(scores: torch.Tensor, labels: torch.Tensor,
                  cand_mask: torch.Tensor):
    """Mirror verifier_gft: uniform listwise CE + 0.3 BCE; no-candidate rows skip."""
    ce = scores.new_zeros(())
    bce = scores.new_zeros(())
    n_sentences = 0
    n_candidates = 0
    for index in range(scores.shape[0]):
        valid = cand_mask[index]
        if not bool(valid.any()):
            continue
        n_sentences += 1
        logits = scores[index][valid]
        target = labels[index][valid].to(dtype=scores.dtype)
        if bool((target > 0.5).any()):
            log_prob = F.log_softmax(logits, dim=0)
            positives = target > 0.5
            ce = ce - (log_prob[positives].logsumexp(0)
                       - torch.log(target.sum()))
        bce = bce + F.binary_cross_entropy_with_logits(
            logits, target, reduction="sum")
        n_candidates += int(valid.sum())
    if n_sentences == 0:
        return None, (0.0, 0.0, 0)
    return ce / n_sentences + 0.3 * bce / max(n_candidates, 1), (
        float(ce.detach()) / n_sentences,
        float(bce.detach()) / max(n_candidates, 1), n_candidates)


def _accuracy(fn, pack: PackedSet, indices, text_mode: str, model,
              device: str, batch_size: int) -> float:
    ok = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = pack.batch(indices[start:start + batch_size], device, text_mode)
            scores = model(batch["x"], batch["boxes"], batch["W"], batch["H"],
                           batch["cand_mask"], batch["text_seq"], batch["text_mask"])
            chosen = fn(batch, scores)
            labels = batch["labels"].cpu()
            mask = batch["cand_mask"].cpu()
            for row, column in enumerate(chosen.tolist()):
                if column < 0:
                    continue
                if float(labels[row, column]) > 0.5:
                    ok += 1
    return ok / max(len(indices), 1)


def evaluate_dev(pack: PackedSet, indices, model, text_mode: str,
                 device: str, batch_size: int):
    model.eval()

    def verifier_choice(batch, scores):
        scores = scores.masked_fill(~batch["cand_mask"], -1e30)
        return scores.argmax(dim=1).cpu()

    def det_choice(batch, _scores):
        det = batch["x"][..., DIM_IN - 2].masked_fill(~batch["cand_mask"], -1e30)
        return det.argmax(dim=1).cpu()

    a_det = _accuracy(det_choice, pack, indices, text_mode, model, device, batch_size)
    a_verifier = _accuracy(verifier_choice, pack, indices, text_mode,
                           model, device, batch_size)

    # Same alpha diagnostics as verifier_gft; model selection remains pure dev.
    best = (-1.0, None)
    rows = []
    for alpha_float in np.arange(0.0, 1.0001, 0.05):
        alpha = round(float(alpha_float), 2)

        def fused(batch, scores, alpha=alpha):
            det = batch["x"][..., DIM_IN - 2]
            for row in range(det.shape[0]):
                valid = batch["cand_mask"][row]
                d, v = det[row][valid], scores[row][valid]
                dz = (d - d.mean()) / (d.std() + 1e-8)
                vz = (v - v.mean()) / (v.std() + 1e-8)
                det[row, valid] = alpha * dz + (1.0 - alpha) * vz
            det = det.masked_fill(~batch["cand_mask"], -1e30)
            return det.argmax(dim=1).cpu()

        # _accuracy invokes fn once per batch; fused is deterministic.
        acc = _accuracy(fused, pack, indices, text_mode, model, device, batch_size)
        rows.append((alpha, acc))
        if acc > best[0]:
            best = (acc, alpha)
    return a_det, a_verifier, rows, best


def do_train(args):
    device = args.device
    pack = PackedSet(args.out_dir, args.pack_prefix)
    model = build_variant(pack, args).to(device)
    text_mode = VARIANTS[args.variant]["text_mode"]

    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(pack))
    if args.limit > 0:
        order = order[:args.limit]
    n_dev = max(1, int(len(order) * args.dev_fraction))
    dev_idx = np.sort(order[:n_dev])
    dev_set = set(dev_idx.tolist())
    train_idx = np.array([i for i in order.tolist() if i not in dev_set], dtype=np.int64)
    print("[set] {} | 候选 pack {} 句 | train {} | dev {}".format(
        args.variant, len(pack), len(train_idx), len(dev_idx)), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    iterations = (len(train_idx) // args.batch_size + 1) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=iterations, eta_min=1e-5)
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = rng.permutation(len(train_idx))
        totals = {"loss": 0.0, "ce": 0.0, "bce": 0.0, "batches": 0}
        for start in range(0, len(permutation), args.batch_size):
            indices = train_idx[permutation[start:start + args.batch_size]]
            batch = pack.batch(indices, device, text_mode)
            scores = model(batch["x"], batch["boxes"], batch["W"], batch["H"],
                           batch["cand_mask"], batch["text_seq"], batch["text_mask"])
            loss, (ce_value, bce_value, _count) = listwise_loss(
                scores, batch["labels"], batch["cand_mask"])
            if loss is None:
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            totals["loss"] += float(loss.detach())
            totals["ce"] += ce_value
            totals["bce"] += bce_value
            totals["batches"] += 1
        a_det, a_verifier, _rows, best = evaluate_dev(
            pack, dev_idx, model, text_mode, device, args.eval_batch_size)
        print("[set] ep {} loss={:.4f}(ce {:.4f} bce {:.4f}) | dev det={:.4f} "
              "verifier={:.4f} 融合={:.4f}(α={}) | {:.0f}s".format(
                  epoch, totals["loss"] / max(totals["batches"], 1),
                  totals["ce"] / max(totals["batches"], 1),
                  totals["bce"] / max(totals["batches"], 1),
                  a_det, a_verifier, best[0], best[1], time.time() - started),
              flush=True)
        if args.save_every:
            path = os.path.join(args.out_dir, "verifier_set_{}_ep{}.pt".format(
                args.variant, epoch))
            torch.save(make_checkpoint(model, {"text_mode": text_mode}), path)
    final = os.path.join(args.out_dir, args.out)
    torch.save(make_checkpoint(model, {"text_mode": text_mode}), final)
    print("[set] 保存 -> {}".format(final), flush=True)


def do_apply(args):
    device = args.device
    pack = PackedSet(args.out_dir, args.pack_prefix)
    ckpt = torch.load(os.path.join(args.out_dir, args.ckpt),
                      map_location="cpu", weights_only=False)
    model = model_from_checkpoint(os.path.join(args.out_dir, args.ckpt), device)
    # text_mode is checkpoint metadata, not an apply-time selection.
    text_mode = ckpt.get("text_mode", "full")
    indices = np.arange(len(pack))
    if args.limit > 0:
        indices = indices[:args.limit]
    a_det, a_v, rows, best = evaluate_dev(
        pack, indices, model, text_mode, device, args.eval_batch_size)
    lines = ["[set-apply] 纯 det = {:.4f}(对照 {:.4f})".format(a_det, args.base),
             "[set-apply] 纯 verifier = {:.4f}".format(a_v)]
    lines.extend("[set-apply] α={:.2f} acc={:.4f} ({:+.2f}pp)".format(
        alpha, acc, (acc - args.base) * 100) for alpha, acc in rows)
    output = "\n".join(lines)
    print(output)
    name = ("apply_results_set.txt" if args.ckpt == "verifier.pt"
            else "apply_results_set_{}.txt".format(os.path.splitext(args.ckpt)[0]))
    with open(os.path.join(args.out_dir, name), "w") as f:
        f.write(output + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--shard-prefix", default="", help="如 smoke_")
    parser.add_argument("--pack-prefix", default="", help="默认使用 split")
    parser.add_argument("--max-candidates", type=int, default=20)
    parser.add_argument("--variant", default="v4", choices=sorted(VARIANTS))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--dev-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="调试上限;0=全部")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--device", default="cuda", help="cuda / cuda:0 / cpu")
    parser.add_argument("--out", default="verifier_set_v4.pt")
    parser.add_argument("--ckpt", default="verifier_set_v4.pt")
    parser.add_argument("--save-every", action="store_true")
    parser.add_argument("--text-mode", choices=["full", "cls"], default="full",
                        help="仅用于显示/兼容;训练 text_mode 由 variant 决定")
    parser.add_argument("--base", type=float, default=0.6787,
                        help="挖掘口径纯 det K30 锚点")
    args = parser.parse_args()
    if not (args.pack or args.train or args.apply):
        parser.error("至少选择 --pack / --train / --apply 之一")
    if args.max_candidates <= 0 or args.batch_size <= 0 or args.eval_batch_size <= 0:
        parser.error("候选数和 batch 必须为正")
    if args.dev_fraction <= 0 or args.dev_fraction >= 1:
        parser.error("--dev-fraction 必须位于 (0,1)")
    return args


def main():
    args = parse_args()
    if args.pack:
        prefix = args.pack_prefix or args.split
        print("[set-pack] {}".format(pack_split(
            args.out_dir, args.split, args.shard_prefix, prefix,
            args.max_candidates)), flush=True)
    if args.train:
        do_train(args)
    if args.apply:
        do_apply(args)


if __name__ == "__main__":
    main()


__all__ = [
    "CONTEXT_LENGTH", "DIM_IN", "TOKEN_DIM", "CandidateSetVerifier",
    "PackedSet", "pair_geometry", "make_checkpoint", "pack_split",
]

