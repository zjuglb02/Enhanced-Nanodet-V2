# -*- coding: utf-8 -*-
"""Stage-2 spatial verifier: re-rank frozen V4's top-5 with 7x7 RoI tokens.

``SpatialCandidateVerifier`` wraps an untouched ``CandidateSetVerifier`` (V4)
and inserts one step after its input projection: each candidate's query
attends to its own 49 spatial tokens. The adapter output projection is
zero-initialised, so at load time the model reproduces V4's scores bit-for-bit.

Arms (fixed contract: 4 epochs, batch 256, AdamW lr 1e-4, seed 0, ep4 endpoint):
  A  train adapter only; V4 trunk frozen
  S  train everything with spatial tokens
  C  train everything without spatial tokens (continued-training control)
Dev selection rule is applied by ``do_decide``; official val runs at most once.
"""

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from verifier_set_gft import (  # noqa: E402
    DIM_IN, CandidateSetVerifier, PackedSet, listwise_loss, make_checkpoint,
    model_from_checkpoint,
)
from boxreg_set_gft import fixed_split, sha256_file, atomic_json, atomic_torch_save  # noqa: E402

ARCH = "spatial_candidate_set"
FORMAT_VERSION = 1
TOPM = 5
TOKENS_PER_MAP = 49
SHARD_ROWS = 5000
IOU_THRESHOLD = 0.5


def load_gt_xyxy(ref_json):
    """sent_id -> list of GT boxes in xywh (与评测/挖掘口径一致)。"""
    with open(ref_json) as handle:
        reference = json.load(handle)
    result = {}
    for annotation in reference["annotations"]:
        x, y, width, height = annotation["bbox"]
        result.setdefault(int(annotation["image_id"]), []).append(
            [float(x), float(y), float(width), float(height)])
    return result


def iou_xyxy(boxes, gt):
    boxes = boxes.float()
    gt = gt.float()
    ix1 = torch.maximum(boxes[..., 0], gt[..., 0])
    iy1 = torch.maximum(boxes[..., 1], gt[..., 1])
    ix2 = torch.minimum(boxes[..., 2], gt[..., 2])
    iy2 = torch.minimum(boxes[..., 3], gt[..., 3])
    inter = (ix2 - ix1).clamp_min(0) * (iy2 - iy1).clamp_min(0)
    area = (boxes[..., 2] - boxes[..., 0]).clamp_min(0) * (
        boxes[..., 3] - boxes[..., 1]).clamp_min(0)
    gt_area = (gt[..., 2] - gt[..., 0]).clamp_min(0) * (
        gt[..., 3] - gt[..., 1]).clamp_min(0)
    union = area + gt_area - inter
    return torch.where(union > 0, inter / union.clamp_min(1e-12),
                       torch.zeros_like(inter))


class SpatialAdapter(nn.Module):
    """Per-candidate attention over its own 7x7 RoI token grid."""

    def __init__(self, token_dim=256, d_model=128, heads=4, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.token_proj = nn.Linear(token_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, TOKENS_PER_MAP, d_model))
        self.query_norm = nn.LayerNorm(d_model)
        self.token_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, heads, dropout=dropout, batch_first=True)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.pos_embed)
        self.register_buffer("token_mu", torch.zeros(token_dim))
        self.register_buffer("token_sd", torch.ones(token_dim))

    def forward(self, queries, tokens, token_mask):
        """queries [B,K,d], tokens [B,K,T,C], token_mask [B,K] bool.

        Candidates without tokens receive an exact zero update.
        """
        has_map = token_mask.unsqueeze(-1).unsqueeze(-1)  # [B,K,1,1]
        tokens = torch.nan_to_num(tokens, nan=0.0, posinf=0.0, neginf=0.0)
        tokens = torch.where(has_map, tokens, torch.zeros((), device=tokens.device))
        token_emb = self.token_norm(self.token_proj(
            (tokens - self.token_mu) / self.token_sd.clamp_min(1e-6)))
        token_emb = self.out_norm(token_emb + self.pos_embed[:, None, :, :])
        token_emb = torch.where(has_map, token_emb, torch.zeros_like(token_emb))
        batch_size, num_candidates = token_mask.shape
        # 候选级掩码 -> 每 token key padding(无图候选的全部 49 键被屏蔽)。
        safe_keys = (~token_mask).unsqueeze(-1).expand(
            batch_size, num_candidates, TOKENS_PER_MAP).reshape(
            -1, TOKENS_PER_MAP).clone()
        safe_keys[~token_mask.reshape(-1), 0] = False  # 无图候选行:保留安全键
        query = self.query_norm(queries).unsqueeze(2)  # [B,K,1,d]
        attended, _ = self.attn(
            query.reshape(-1, 1, self.d_model),
            token_emb.reshape(-1, TOKENS_PER_MAP, self.d_model),
            token_emb.reshape(-1, TOKENS_PER_MAP, self.d_model),
            key_padding_mask=safe_keys, need_weights=False)
        attended = attended.reshape_as(queries)
        update = self.out_proj(attended)
        update = torch.where(token_mask.unsqueeze(-1), update, torch.zeros_like(update))
        return update


class SpatialCandidateVerifier(nn.Module):
    """V4 trunk (frozen or fine-tuned) + zero-init spatial adapter."""

    def __init__(self, verifier: CandidateSetVerifier, token_dim=256,
                 heads=4, dropout=0.0):
        super().__init__()
        self.verifier = verifier
        self.adapter = SpatialAdapter(token_dim, verifier.d_model, heads, dropout)

    def forward(self, x, boxes, W, H, cand_mask, text_seq, text_mask,
                tokens=None, token_mask=None, token_rows=None):
        candidate_valid = cand_mask.unsqueeze(-1)
        safe_x = torch.where(candidate_valid, x,
                             torch.zeros((), device=x.device, dtype=x.dtype))
        h = self.verifier.input_proj(
            (safe_x - self.verifier.mu) / self.verifier.sd.clamp_min(1e-6))
        h = torch.where(candidate_valid, h, torch.zeros_like(h))
        if tokens is not None and token_mask is not None and token_rows is not None:
            rows = token_rows.clamp_min(0).long()  # [B, TOPM] 候选下标
            width = h.shape[-1]
            gathered = h.gather(
                1, rows.unsqueeze(-1).expand(-1, -1, width))
            update = self.adapter(gathered, tokens, token_mask)  # [B,TOPM,d]
            # 无图槽位的 update 已精确为 0;scatter_add 不会污染其他候选。
            h = h.scatter_add(
                1, rows.unsqueeze(-1).expand(-1, -1, width), update)
            h = torch.where(candidate_valid, h, torch.zeros_like(h))
        # --- identical to CandidateSetVerifier.forward from here on ---
        text_length = text_seq.shape[1]
        if self.verifier.use_cross and text_length > 0:
            text_valid = text_mask.unsqueeze(-1)
            safe_text = torch.where(text_valid, text_seq,
                                    torch.zeros((), device=text_seq.device,
                                                dtype=text_seq.dtype))
            text = self.verifier.cross_text_norm(self.verifier.text_proj(safe_text))
            text = torch.where(text_valid, text, torch.zeros_like(text))
            has_text = text_mask.any(dim=1)
            key_padding = ~text_mask
            key_padding = key_padding.clone()
            key_padding[~has_text, 0] = False
            cross, _ = self.verifier.cross_attn(
                self.verifier.cross_query_norm(h), text, text,
                key_padding_mask=key_padding, need_weights=False)
            cross = self.verifier.residual_dropout(cross)
            cross_valid = (cand_mask & has_text[:, None]).unsqueeze(-1)
            h = h + torch.where(cross_valid, cross, torch.zeros_like(cross))
            h = torch.where(candidate_valid, h, torch.zeros_like(h))
        if self.verifier.use_self:
            query = self.verifier.self_norm(h)
            has_candidates = cand_mask.any(dim=1)
            cand_padding = ~cand_mask
            cand_padding = cand_padding.clone()
            cand_padding[~has_candidates, 0] = False
            attn_mask = None
            if self.verifier.use_geometry:
                safe_boxes = torch.where(candidate_valid, boxes,
                                         torch.zeros((), device=boxes.device,
                                                     dtype=boxes.dtype))
                from verifier_set_gft import pair_geometry
                geometry = pair_geometry(safe_boxes, W, H,
                                         include_containment=self.verifier.use_containment)
                attn_mask = self.verifier.geometry_bias(geometry).permute(0, 3, 1, 2)
                attn_mask = attn_mask.contiguous().reshape(
                    x.shape[0], self.verifier.heads, x.shape[1], x.shape[1])
                attn_mask = attn_mask.to(dtype=query.dtype)
                attn_mask = attn_mask.masked_fill(
                    cand_padding[:, None, None, :], float("-inf"))
                attn_mask = attn_mask.reshape(x.shape[0] * self.verifier.heads,
                                              x.shape[1], x.shape[1])
                cand_padding = None
            query_seq = query.transpose(0, 1)
            self_update, _ = self.verifier.self_attn(
                query_seq, query_seq, query_seq, attn_mask=attn_mask,
                key_padding_mask=cand_padding, need_weights=False)
            self_update = self.verifier.residual_dropout(self_update.transpose(0, 1))
            h = h + torch.where(candidate_valid, self_update,
                                torch.zeros_like(self_update))
            h = torch.where(candidate_valid, h, torch.zeros_like(h))
        h = h + self.verifier.residual_dropout(self.verifier.ffn(self.verifier.ffn_norm(h)))
        h = torch.where(candidate_valid, h, torch.zeros_like(h))
        scores = self.verifier.score(self.verifier.final_norm(h)).squeeze(-1)
        return torch.where(cand_mask, scores, torch.zeros_like(scores))


def make_spatial_checkpoint(model, extra=None):
    verifier = model.verifier
    checkpoint = {
        "arch": ARCH,
        "format_version": FORMAT_VERSION,
        "verifier_config": {
            "dim_in": verifier.dim_in,
            "token_dim": verifier.token_dim,
            "context_length": verifier.context_length,
            "d_model": verifier.d_model,
            "heads": verifier.heads,
            "use_cross": verifier.use_cross,
            "use_self": verifier.use_self,
            "use_geometry": verifier.use_geometry,
            "use_containment": verifier.use_containment,
            "ffn_dim": verifier.ffn_dim,
            "dropout": verifier.dropout_p,
        },
        "token_dim": model.adapter.token_proj.in_features,
        "heads_adapter": model.adapter.attn.num_heads,
        "state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
    }
    if extra:
        checkpoint.update(extra)
    return checkpoint


def load_spatial_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("arch") != ARCH:
        raise ValueError("不是 {} checkpoint".format(ARCH))
    verifier = CandidateSetVerifier(**checkpoint["verifier_config"])
    model = SpatialCandidateVerifier(
        verifier, token_dim=checkpoint["token_dim"],
        heads=checkpoint["heads_adapter"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


class TokenShards:
    """Read-only accessor over mined token memmaps (two files per shard)."""

    def __init__(self, tokens_dir, num_sentences, allow_partial=False):
        self.dir = tokens_dir
        self.count = (num_sentences + SHARD_ROWS - 1) // SHARD_ROWS
        self.tokens, self.valid = {}, {}
        for index in range(self.count):
            done = os.path.join(tokens_dir, ".done_{:04d}".format(index))
            if not os.path.exists(done):
                if allow_partial:
                    continue
                raise FileNotFoundError("token 分片未完成: {}".format(done))
            tokens_path = os.path.join(
                tokens_dir, "roi_maps_shard_{:04d}.npy".format(index))
            valid_path = os.path.join(
                tokens_dir, "roi_maps_shard_{:04d}.valid.npy".format(index))
            self.tokens[index] = np.load(tokens_path, mmap_mode="r")
            self.valid[index] = np.load(valid_path, mmap_mode="r")

    def batch(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        out = np.zeros((len(indices), TOPM, TOKENS_PER_MAP, 256), dtype=np.float16)
        mask = np.zeros((len(indices), TOPM), dtype=bool)
        for local, row in enumerate(indices):
            index = int(row) // SHARD_ROWS
            local_row = int(row) % SHARD_ROWS
            if index not in self.tokens:
                continue  # allow_partial: 未挖掘分片按无 token 处理
            valid_count = int(self.valid[index][local_row])
            mask[local, :valid_count] = True
            if valid_count:
                out[local, :valid_count] = self.tokens[index][local_row, :valid_count]
        return torch.from_numpy(out), torch.from_numpy(mask)


def top5_targets(pack, rows, top5_rows, counts_rows):
    labels = np.asarray(pack.labels[rows])
    out = torch.zeros(len(rows), TOPM)
    valid = torch.zeros(len(rows), TOPM, dtype=torch.bool)
    for local in range(len(rows)):
        count = min(int(counts_rows[local]), TOPM)
        for k in range(count):
            column = int(top5_rows[local, k])
            if column >= 0:
                valid[local, k] = True
                out[local, k] = float(labels[local, column])
    return out, valid


def do_train(args):
    pack = PackedSet(args.pack_dir, args.pack_prefix)
    total = len(pack)
    train_idx, dev_idx = fixed_split(total, args.dev_fraction, args.seed)
    if args.limit > 0:
        train_idx = train_idx[:args.limit]
    top5 = np.load(os.path.join(args.top5_dir, "v4_top5.npy"))
    counts = np.load(os.path.join(args.top5_dir, "v4_top5_counts.npy"))
    shards = TokenShards(args.tokens_dir, total, allow_partial=args.allow_partial_tokens)
    verifier = model_from_checkpoint(args.verifier, args.device)
    text_mode = torch.load(args.verifier, map_location="cpu",
                           weights_only=False).get("text_mode", "full")
    model = SpatialCandidateVerifier(copy.deepcopy(verifier)).to(args.device)
    with torch.no_grad():
        model.adapter.token_mu.copy_(model.verifier.mu[:256])
        model.adapter.token_sd.copy_(model.verifier.sd[:256])
    trunk_state = {"verifier." + key: value for key, value in verifier.state_dict().items()}
    missing, unexpected = model.load_state_dict(trunk_state, strict=False)
    adapter_keys = {key for key in model.state_dict() if key.startswith("adapter.")}
    if set(missing) != adapter_keys or unexpected:
        raise RuntimeError("V4 初始化不干净: missing={} unexpected={}".format(
            sorted(missing)[:5], sorted(unexpected)[:5]))
    if args.arm == "a":
        for name, parameter in model.verifier.named_parameters():
            parameter.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    iterations = (len(train_idx) // args.batch_size + 1) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=iterations, eta_min=1e-5)
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    started = time.time()
    history = []
    stopped = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.arm == "a":
            model.verifier.eval()
        permutation = rng.permutation(len(train_idx))
        totals = [0.0, 0]
        for start in range(0, len(permutation), args.batch_size):
            rows = train_idx[permutation[start:start + args.batch_size]]
            batch = pack.batch(rows, args.device, text_mode)
            if args.arm == "c":
                tokens = torch.zeros(len(rows), TOPM, TOKENS_PER_MAP, 256,
                                     dtype=torch.float16)
                token_mask = torch.zeros(len(rows), TOPM, dtype=torch.bool)
            else:
                tokens, token_mask = shards.batch(rows)
            tokens = tokens.to(args.device)
            token_mask = token_mask.to(args.device)
            scores = model(batch["x"], batch["boxes"], batch["W"], batch["H"],
                           batch["cand_mask"], batch["text_seq"], batch["text_mask"],
                           tokens=tokens, token_mask=token_mask,
                           token_rows=torch.from_numpy(top5[rows]).long().to(args.device))
            sub_labels, sub_valid = top5_targets(pack, rows, top5[rows], counts[rows])
            sub_labels = sub_labels.to(args.device)
            sub_valid = sub_valid.to(args.device)
            picks = torch.from_numpy(top5[rows]).clamp_min(0).long().to(args.device)
            picks = picks.clamp_max(scores.shape[1] - 1)
            picked = scores.gather(1, picks) * sub_valid
            loss, _parts = listwise_loss(picked, sub_labels, sub_valid)
            if loss is None:
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            totals[0] += float(loss.detach())
            totals[1] += 1
        metrics = evaluate_dev(model, pack, shards, top5, counts, dev_idx,
                               args, text_mode, args.arm)
        metrics["epoch"] = epoch
        metrics["loss"] = totals[0] / max(totals[1], 1)
        metrics["seconds"] = round(time.time() - started, 1)
        history.append(metrics)
        print("[spatial] {} ep {} | dev stage2={} base={} fixes={} regressions={} net={} | {:.0f}s".format(
            args.arm, epoch, metrics["stage2_correct"], metrics["base_correct"],
            metrics["fixes"], metrics["regressions"], metrics["net"],
            metrics["seconds"]), flush=True)
        if epoch == args.early_stop_epoch and metrics["stage2_correct"] < args.early_stop_floor:
            print("[spatial] {} 未达提前停止线 {},停止".format(
                args.arm, args.early_stop_floor), flush=True)
            stopped = True
            break
    output = os.path.join(args.work_dir, "{}_ep{}.pt".format(args.arm, len(history)))
    atomic_torch_save(output, make_spatial_checkpoint(model, {
        "arm": args.arm,
        "epochs_run": len(history),
        "early_stopped": stopped,
        "history": history,
        "verifier": os.path.abspath(args.verifier),
        "verifier_sha256": sha256_file(args.verifier),
        "pack_manifest_sha256": sha256_file(os.path.join(
            args.pack_dir, "{}_set_manifest.json".format(args.pack_prefix))),
        "top5_dir": os.path.abspath(args.top5_dir),
        "tokens_dir": os.path.abspath(args.tokens_dir),
        "seed": args.seed,
        "dev_sentences": int(len(dev_idx)),
        "dev_metrics": history[-1],
    }))
    atomic_json(os.path.join(args.work_dir, "{}_dev.json".format(args.arm)),
                {"arm": args.arm, "history": history,
                 "dev_sentences": int(len(dev_idx))})
    print("[spatial] 保存 -> {}".format(output), flush=True)


def evaluate_dev(model, pack, shards, top5, counts, dev_idx, args, text_mode,
                 arm, batch_size=384):
    model.eval()
    gt = load_gt_xyxy(args.ref_json)
    stage2 = base = fixes = regressions = 0
    with torch.inference_mode():
        for start in range(0, len(dev_idx), batch_size):
            rows = dev_idx[start:start + batch_size]
            batch = pack.batch(rows, args.device, text_mode)
            if arm == "c":
                tokens = torch.zeros(len(rows), TOPM, TOKENS_PER_MAP, 256,
                                     dtype=torch.float16)
                token_mask = torch.zeros(len(rows), TOPM, dtype=torch.bool)
            else:
                tokens, token_mask = shards.batch(rows)
            tokens = tokens.to(args.device)
            token_mask = token_mask.to(args.device)
            scores = model(batch["x"], batch["boxes"], batch["W"], batch["H"],
                           batch["cand_mask"], batch["text_seq"], batch["text_mask"],
                           tokens=tokens, token_mask=token_mask,
                           token_rows=torch.from_numpy(top5[rows]).long().to(args.device))
            picks = torch.from_numpy(top5[rows]).clamp_min(0).long().to(args.device)
            picked = scores.gather(1, picks.clamp_max(scores.shape[1] - 1))
            valid_slots = torch.from_numpy(top5[rows] >= 0).to(args.device)
            picked = picked.masked_fill(~valid_slots, float("-inf"))
            local = picked.argmax(dim=1).cpu().numpy()
            boxes = np.asarray(pack.boxes[rows], dtype=np.float32)
            sent_ids = np.asarray(pack.sent_ids[rows])
            for local_index, row in enumerate(rows):
                count = min(int(counts[row]), TOPM)
                if count == 0:
                    continue
                column = int(top5[row, int(local[local_index])])
                gt_boxes = gt.get(int(sent_ids[local_index]))
                if not gt_boxes:
                    continue
                box = boxes[local_index, column]
                best = 0.0
                for gx, gy, gw, gh in gt_boxes:
                    ix = max(0.0, min(box[2], gx + gw) - max(box[0], gx))
                    iy = max(0.0, min(box[3], gy + gh) - max(box[1], gy))
                    inter = ix * iy
                    union = (box[2] - box[0]) * (box[3] - box[1]) + gw * gh - inter
                    if union > 0:
                        best = max(best, inter / union)
                base_ok = best_of(boxes[local_index, int(top5[row, 0])], gt_boxes) >= IOU_THRESHOLD
                ok = best >= IOU_THRESHOLD
                stage2 += int(ok)
                base += int(base_ok)
                fixes += int(ok and not base_ok)
                regressions += int(base_ok and not ok)
    return {"stage2_correct": stage2, "base_correct": base,
            "fixes": fixes, "regressions": regressions,
            "net": fixes - regressions, "denominator": int(len(dev_idx))}


def best_of(box, gt_boxes):
    best = 0.0
    for gx, gy, gw, gh in gt_boxes:
        ix = max(0.0, min(box[2], gx + gw) - max(box[0], gx))
        iy = max(0.0, min(box[3], gy + gh) - max(box[1], gy))
        inter = ix * iy
        union = (box[2] - box[0]) * (box[3] - box[1]) + gw * gh - inter
        if union > 0:
            best = max(best, inter / union)
    return best


def do_decide(args):
    arms = {}
    for arm in ("a", "s", "c"):
        path = os.path.join(args.work_dir, "{}_dev.json".format(arm))
        if os.path.exists(path):
            with open(path) as handle:
                arms[arm] = json.load(handle)["history"][-1]
    required = ("a", "s", "c")
    if any(arm not in arms for arm in required):
        raise RuntimeError("缺少臂结果: {}".format([a for a in required if a not in arms]))
    threshold = arms["c"]["base_correct"] + args.min_sentences_gain
    a_ok = arms["a"]["stage2_correct"] >= threshold and arms["a"]["net"] > 0
    s_ok = (arms["s"]["stage2_correct"] >= threshold
            and arms["s"]["net"] > 0
            and arms["s"]["stage2_correct"] >= arms["c"]["stage2_correct"] + args.min_sentences_gain)
    candidates = [arm for arm, ok in (("a", a_ok), ("s", s_ok)) if ok]
    winner = max(candidates, key=lambda arm: arms[arm]["stage2_correct"]) if candidates else None
    decision = {
        "threshold": threshold,
        "arms": arms,
        "a_pass": a_ok,
        "s_pass": s_ok,
        "winner": winner,
        "go": winner is not None,
        "checkpoint": os.path.join(args.work_dir, "{}_ep{}.pt".format(
            winner, arms[winner]["epoch"])) if winner else None,
    }
    atomic_json(os.path.join(args.work_dir, "winner.json"), decision)
    print(json.dumps(decision, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--decide", action="store_true")
    parser.add_argument("--arm", choices=["a", "s", "c"], default="s")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--pack-dir", default="")
    parser.add_argument("--pack-prefix", default="train")
    parser.add_argument("--verifier", default="")
    parser.add_argument("--top5-dir", default="")
    parser.add_argument("--tokens-dir", default="")
    parser.add_argument("--ref-json", default="")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--early-stop-epoch", type=int, default=2)
    parser.add_argument("--early-stop-floor", type=int, default=5625)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="调试:训练行数上限")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dev-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-sentences-gain", type=int, default=13)
    parser.add_argument("--allow-partial-tokens", action="store_true",
                        help="仅冒烟:未完成分片按无 token 处理")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not (args.train or args.decide):
        parser.error("至少选择 --train / --decide")
    if args.train:
        required = ("pack_dir", "verifier", "top5_dir", "tokens_dir", "ref_json")
        missing = [name for name in required if not getattr(args, name)]
        if missing:
            parser.error("--train 缺少参数: {}".format(", ".join(missing)))
    return args


def main():
    args = parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    if args.train:
        do_train(args)
    if args.decide:
        do_decide(args)


if __name__ == "__main__":
    main()

