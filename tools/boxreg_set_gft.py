# -*- coding: utf-8 -*-
"""Selection-aware gated residual box regression for the frozen V4 verifier.

The cache is built only from the train pack. Model and gate-threshold selection
use the original fixed train-internal dev split; this module never builds a val
cache. R1 uses selected 1288-D features plus three selection scalars, and R2
adds the frozen V4 candidate hidden state.
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # Support both ``python tools/...`` and package imports in tests.
    from .verifier_set_gft import DIM_IN, PackedSet, model_from_checkpoint
except ImportError:  # pragma: no cover - exercised by the CLI
    from verifier_set_gft import DIM_IN, PackedSet, model_from_checkpoint


ARCH = "gated_residual_boxreg"
FORMAT_VERSION = 1
IOU_THRESHOLD = 0.5
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LEGACY_BOXREG = os.path.join(
    REPO_ROOT, "weights", "nanodet_text_rerank_boxreg.pth")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_torch_save(path, value):
    temporary = path + ".tmp"
    torch.save(value, temporary)
    os.replace(temporary, path)


def fixed_split(num_sentences, dev_fraction=0.02, seed=0):
    """Reproduce verifier_set_gft.do_train's sentence-level split exactly."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(num_sentences)
    n_dev = max(1, int(len(order) * dev_fraction))
    dev_idx = np.sort(order[:n_dev])
    dev_set = set(dev_idx.tolist())
    train_idx = np.array(
        [index for index in order.tolist() if index not in dev_set], dtype=np.int64)
    return train_idx, dev_idx


def load_gt_xyxy(ref_json):
    with open(ref_json) as handle:
        reference = json.load(handle)
    result = {}
    for annotation in reference["annotations"]:
        x, y, width, height = annotation["bbox"]
        box = np.array(
            [x, y, x + width, y + height], dtype=np.float32)
        result.setdefault(int(annotation["image_id"]), []).append(box)
    return {key: np.stack(value) for key, value in result.items()}


def iou_xyxy_numpy(box, gt_boxes):
    gt = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    if not len(gt):
        return 0.0, None
    ix1 = np.maximum(float(box[0]), gt[:, 0])
    iy1 = np.maximum(float(box[1]), gt[:, 1])
    ix2 = np.minimum(float(box[2]), gt[:, 2])
    iy2 = np.minimum(float(box[3]), gt[:, 3])
    inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
    area = max(float(box[2] - box[0]), 0.0) * max(float(box[3] - box[1]), 0.0)
    gt_area = np.maximum(gt[:, 2] - gt[:, 0], 0.0) * np.maximum(
        gt[:, 3] - gt[:, 1], 0.0)
    union = area + gt_area - inter
    values = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    best = int(np.argmax(values)) if len(values) else 0
    return float(values[best]), gt[best].copy()


def iou_xyxy_torch(boxes, gt_boxes):
    boxes = boxes.float()
    gt_boxes = gt_boxes.float()
    ix1 = torch.maximum(boxes[:, 0], gt_boxes[:, 0])
    iy1 = torch.maximum(boxes[:, 1], gt_boxes[:, 1])
    ix2 = torch.minimum(boxes[:, 2], gt_boxes[:, 2])
    iy2 = torch.minimum(boxes[:, 3], gt_boxes[:, 3])
    inter = (ix2 - ix1).clamp_min(0) * (iy2 - iy1).clamp_min(0)
    area = (boxes[:, 2] - boxes[:, 0]).clamp_min(0) * (
        boxes[:, 3] - boxes[:, 1]).clamp_min(0)
    gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp_min(0) * (
        gt_boxes[:, 3] - gt_boxes[:, 1]).clamp_min(0)
    union = area + gt_area - inter
    return torch.where(union > 0, inter / union.clamp_min(1e-12),
                       torch.zeros_like(inter))


def encode_residual(box, gt_box):
    box = np.asarray(box, dtype=np.float32)
    gt_box = np.asarray(gt_box, dtype=np.float32)
    width = max(float(box[2] - box[0]), 1e-3)
    height = max(float(box[3] - box[1]), 1e-3)
    delta = np.array([
        (gt_box[0] - box[0]) / width,
        (gt_box[1] - box[1]) / height,
        (gt_box[2] - box[2]) / width,
        (gt_box[3] - box[3]) / height,
    ], dtype=np.float32)
    return np.clip(delta, -1.0, 1.0)


def decode_residual_torch(boxes, deltas):
    boxes = boxes.float()
    deltas = deltas.float()
    width = (boxes[:, 2] - boxes[:, 0]).clamp_min(1e-3)
    height = (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-3)
    scale = torch.stack([width, height, width, height], dim=1)
    return boxes + deltas * scale


def refine_with_fallback_torch(boxes, deltas):
    """Reject non-finite/degenerate refinements only on the new V5 path."""
    refined = decode_residual_torch(boxes, deltas)
    valid = torch.isfinite(refined).all(dim=1)
    valid &= refined[:, 2] > refined[:, 0]
    valid &= refined[:, 3] > refined[:, 1]
    return torch.where(valid[:, None], refined, boxes.float()), valid


def apply_delta_to_candidate(candidate, delta, reject_invalid=False):
    """Apply one selected residual while preserving the original det score."""
    refined = list(candidate)
    width = max(float(candidate[2] - candidate[0]), 1e-3)
    height = max(float(candidate[3] - candidate[1]), 1e-3)
    values = [float(value) for value in delta]
    refined[:4] = [
        candidate[0] + values[0] * width,
        candidate[1] + values[1] * height,
        candidate[2] + values[2] * width,
        candidate[3] + values[3] * height,
    ]
    valid = np.isfinite(np.asarray(refined[:4], dtype=np.float64)).all()
    valid = bool(valid and refined[2] > refined[0] and refined[3] > refined[1])
    if reject_invalid and not valid:
        return list(candidate)
    return refined


def select_top2(scores, cand_mask):
    """Masked top-2 selection with safe empty/singleton sentinels."""
    batch_size, count = scores.shape
    if count == 0:
        empty_i = torch.full((batch_size,), -1, dtype=torch.long,
                             device=scores.device)
        empty_f = scores.new_zeros((batch_size,))
        empty_count = torch.zeros(batch_size, dtype=torch.long, device=scores.device)
        return (empty_i, empty_i.clone(), empty_f, empty_f.clone(),
                empty_f.clone(), empty_count)
    masked = scores.masked_fill(~cand_mask, float("-inf"))
    order = torch.argsort(masked, dim=1, descending=True)
    first = order[:, 0]
    second = order[:, 1] if count > 1 else first
    num_candidates = cand_mask.sum(dim=1)
    has_first = num_candidates >= 1
    has_second = num_candidates >= 2
    rows = torch.arange(batch_size, device=scores.device)
    first_score = masked[rows, first]
    second_score = masked[rows, second]
    margin = torch.where(has_second, first_score - second_score,
                         torch.zeros_like(first_score))
    first_score = torch.where(has_first, first_score, torch.zeros_like(first_score))
    second_score = torch.where(has_second, second_score, torch.zeros_like(second_score))
    first = torch.where(has_first, first, torch.full_like(first, -1))
    second = torch.where(has_second, second, torch.full_like(second, -1))
    return first, second, first_score, second_score, margin, num_candidates


class GatedResidualBoxReg(nn.Module):
    """Legacy-capacity MLP with bounded residual and a hard eval-time gate."""

    def __init__(self, dim_in=DIM_IN, width=512, context_dim=0,
                 dropout=0.1, gate_threshold=1.0):
        super().__init__()
        if context_dim < 0:
            raise ValueError("context_dim 必须非负")
        self.dim_in = int(dim_in)
        self.width = int(width)
        self.context_dim = int(context_dim)
        self.dropout = float(dropout)
        self.gate_threshold = float(gate_threshold)
        input_dim = self.dim_in + 3 + self.context_dim
        self.input_dim = input_dim
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))
        self.residual = nn.Linear(width, 4)
        self.gate = nn.Linear(width, 1)
        self.register_buffer("mu", torch.zeros(input_dim))
        self.register_buffer("sd", torch.ones(input_dim))

    def _features(self, x, selection, hidden=None):
        if x.ndim != 2 or x.shape[1] != self.dim_in:
            raise ValueError("x 形状必须为 [N,{}]".format(self.dim_in))
        if selection.shape != (len(x), 3):
            raise ValueError("selection 必须为 [N,3]: logit/margin/count")
        parts = [x, selection]
        if self.context_dim:
            if hidden is None or hidden.shape != (len(x), self.context_dim):
                raise ValueError("hidden 形状必须为 [N,{}]".format(self.context_dim))
            parts.append(hidden)
        elif hidden is not None and hidden.numel() > 0:
            raise ValueError("R1 不接受 hidden")
        features = torch.cat(parts, dim=1).float()
        return (features - self.mu) / self.sd.clamp_min(1e-6)

    def forward_with_gate(self, x, selection, hidden=None):
        embedding = self.trunk(self._features(x, selection, hidden))
        return torch.tanh(self.residual(embedding)), self.gate(embedding).squeeze(1)

    def forward(self, x, selection, hidden=None):
        delta, gate_logit = self.forward_with_gate(x, selection, hidden)
        apply = torch.sigmoid(gate_logit) > self.gate_threshold
        return torch.where(apply[:, None], delta, torch.zeros_like(delta))


def make_boxreg_checkpoint(model, extra=None):
    checkpoint = {
        "arch": ARCH,
        "format_version": FORMAT_VERSION,
        "dim_in": model.dim_in,
        "width": model.width,
        "context_dim": model.context_dim,
        "dropout": model.dropout,
        "gate_threshold": model.gate_threshold,
        "state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
    }
    if extra:
        checkpoint.update(extra)
    return checkpoint


def load_gated_boxreg(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("arch") != ARCH:
        raise ValueError("不是 {} checkpoint".format(ARCH))
    model = GatedResidualBoxReg(
        dim_in=checkpoint["dim_in"], width=checkpoint["width"],
        context_dim=checkpoint["context_dim"], dropout=checkpoint["dropout"],
        gate_threshold=checkpoint["gate_threshold"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def _cache_specs(num_sentences, hidden_dim):
    return {
        "selected_x": ((num_sentences, DIM_IN), np.float32),
        "selected_hidden": ((num_sentences, hidden_dim), np.float32),
        "selected_box": ((num_sentences, 4), np.float32),
        "gt_xyxy": ((num_sentences, 4), np.float32),
        "target_delta": ((num_sentences, 4), np.float32),
        "selected_col": ((num_sentences,), np.int16),
        "selected2_col": ((num_sentences,), np.int16),
        "top_logit": ((num_sentences,), np.float32),
        "top_margin": ((num_sentences,), np.float32),
        "num_candidates": ((num_sentences,), np.uint8),
        "initial_iou": ((num_sentences,), np.float32),
        "sent_ids": ((num_sentences,), np.int64),
        "target_valid": ((num_sentences,), np.bool_),
        "base_label": ((num_sentences,), np.uint8),
        "det_label": ((num_sentences,), np.uint8),
    }


def _allocate_cache(cache_dir, specs):
    os.makedirs(cache_dir, exist_ok=True)
    if os.path.exists(os.path.join(cache_dir, "manifest.json")):
        raise FileExistsError("cache 已完成;如需重建请使用新的空目录")
    arrays, temporaries, files = {}, {}, {}
    for name, (shape, dtype) in specs.items():
        final = os.path.join(cache_dir, name + ".npy")
        temporary = final + ".tmp"
        if os.path.exists(final) or os.path.exists(temporary):
            raise FileExistsError("cache 存在可能半写文件: {}".format(name))
        arrays[name] = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=dtype, shape=shape)
        temporaries[name] = temporary
        files[name] = name + ".npy"
    return arrays, temporaries, files


def _finalize_cache(arrays, temporaries):
    for name, array in arrays.items():
        array.flush()
        os.replace(temporaries[name], temporaries[name][:-4])


def _sent_id_fingerprint(sent_ids):
    values = np.asarray(sent_ids, dtype=np.int64)
    return {
        "sum": int(values.sum(dtype=np.int64)),
        "xor": int(np.bitwise_xor.reduce(values)) if len(values) else 0,
    }


def _cache_diagnostics(cache, split):
    output = {}
    for name in ("train", "dev"):
        indices = split[name]
        valid = cache["target_valid"][indices]
        initial = cache["initial_iou"][indices]
        output[name] = {
            "sentences": int(len(indices)),
            "valid": int(valid.sum()),
            "empty_or_missing_gt": int((~valid).sum()),
            "v4_packed_label_correct": int(cache["base_label"][indices].sum()),
            "det_packed_label_correct": int(cache["det_label"][indices].sum()),
            "v4_continuous_correct": int((valid & (initial >= IOU_THRESHOLD)).sum()),
            "v4_continuous_accuracy": float(
                (valid & (initial >= IOU_THRESHOLD)).sum() / max(len(indices), 1)),
            "initial_incorrect": int((valid & (initial < IOU_THRESHOLD)).sum()),
            "zero_iou": int((valid & (initial <= 0)).sum()),
            "iou_0_01_03": int((valid & (initial > 0) & (initial < 0.3)).sum()),
            "iou_03_05": int((valid & (initial >= 0.3) & (initial < 0.5)).sum()),
        }
    return output


class SelectedCache:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, "manifest.json")) as handle:
            self.manifest = json.load(handle)
        self.arrays = {
            name: np.load(os.path.join(cache_dir, filename), mmap_mode="r")
            for name, filename in self.manifest["files"].items()
        }
        split_path = os.path.join(cache_dir, "split_indices.npz")
        with np.load(split_path) as split:
            self.train_idx = split["train_idx"]
            self.dev_idx = split["dev_idx"]
        self.split = {"train": self.train_idx, "dev": self.dev_idx}
        expected = self.manifest["sent_id_fingerprint"]
        if _sent_id_fingerprint(self.arrays["sent_ids"]) != expected:
            raise ValueError("cache sent_id 指纹不匹配")

    def __getitem__(self, name):
        return self.arrays[name]

    def features(self, indices, variant, device):
        indices = np.asarray(indices, dtype=np.int64)
        x = torch.from_numpy(np.asarray(self["selected_x"][indices])).to(device)
        scalars = np.stack([
            self["top_logit"][indices], self["top_margin"][indices],
            self["num_candidates"][indices].astype(np.float32) / 20.0,
        ], axis=1).astype(np.float32)
        selection = torch.from_numpy(scalars).to(device)
        hidden = None
        if variant == "r2":
            hidden = torch.from_numpy(
                np.asarray(self["selected_hidden"][indices])).to(device)
        return x, selection, hidden


def build_cache(args):
    cache_dir = args.cache_dir
    manifest_path = os.path.join(cache_dir, "manifest.json")
    if os.path.exists(manifest_path):
        print("[v5-cache] 已完成: {}".format(cache_dir), flush=True)
        return
    pack = PackedSet(args.out_dir, args.pack_prefix)
    total = len(pack) if args.limit <= 0 else min(args.limit, len(pack))
    if total <= 1:
        raise ValueError("cache 至少需要两句")
    verifier_sha256 = sha256_file(args.verifier)
    verifier = model_from_checkpoint(args.verifier, args.device)
    verifier.requires_grad_(False)
    verifier_checkpoint = torch.load(
        args.verifier, map_location="cpu", weights_only=False)
    text_mode = verifier_checkpoint.get("text_mode", "full")
    gt_by_sent = load_gt_xyxy(args.ref_json)
    specs = _cache_specs(total, verifier.d_model)
    arrays, temporaries, files = _allocate_cache(cache_dir, specs)
    started = time.time()
    with torch.inference_mode():
        for start in range(0, total, args.eval_batch_size):
            indices = np.arange(start, min(start + args.eval_batch_size, total))
            batch = pack.batch(indices, args.device, text_mode)
            scores, hidden = verifier(
                batch["x"], batch["boxes"], batch["W"], batch["H"],
                batch["cand_mask"], batch["text_seq"], batch["text_mask"],
                return_hidden=True)
            first, second, first_score, _second_score, margin, count = select_top2(
                scores, batch["cand_mask"])
            valid = first >= 0
            safe = first.clamp_min(0)
            rows = torch.arange(len(indices), device=args.device)
            selected_x = batch["x"][rows, safe] * valid[:, None]
            selected_box = batch["boxes"][rows, safe] * valid[:, None]
            selected_hidden = hidden[rows, safe] * valid[:, None]
            selected_label = batch["labels"][rows, safe] * valid
            det_scores = batch["x"][..., DIM_IN - 2].masked_fill(
                ~batch["cand_mask"], float("-inf"))
            det_choice = det_scores.argmax(dim=1)
            det_label = batch["labels"][rows, det_choice] * valid
            stop = start + len(indices)
            arrays["selected_x"][start:stop] = selected_x.float().cpu().numpy()
            arrays["selected_hidden"][start:stop] = selected_hidden.float().cpu().numpy()
            arrays["selected_box"][start:stop] = selected_box.float().cpu().numpy()
            arrays["selected_col"][start:stop] = first.cpu().numpy().astype(np.int16)
            arrays["selected2_col"][start:stop] = second.cpu().numpy().astype(np.int16)
            arrays["top_logit"][start:stop] = first_score.float().cpu().numpy()
            arrays["top_margin"][start:stop] = margin.float().cpu().numpy()
            arrays["num_candidates"][start:stop] = count.cpu().numpy().astype(np.uint8)
            arrays["base_label"][start:stop] = selected_label.cpu().numpy().astype(np.uint8)
            arrays["det_label"][start:stop] = det_label.cpu().numpy().astype(np.uint8)
            arrays["sent_ids"][start:stop] = np.asarray(pack.sent_ids[indices])
            for local, row in enumerate(indices):
                if not bool(valid[local]):
                    continue
                sent_id = int(pack.sent_ids[row])
                gt_boxes = gt_by_sent.get(sent_id)
                if gt_boxes is None:
                    continue
                box = arrays["selected_box"][row]
                initial, gt = iou_xyxy_numpy(box, gt_boxes)
                if gt is None:
                    continue
                arrays["initial_iou"][row] = initial
                arrays["gt_xyxy"][row] = gt
                arrays["target_delta"][row] = encode_residual(box, gt)
                arrays["target_valid"][row] = True
            if stop % 20000 < args.eval_batch_size or stop == total:
                print("[v5-cache] {}/{} | {:.0f}s".format(
                    stop, total, time.time() - started), flush=True)
    _finalize_cache(arrays, temporaries)
    train_idx, dev_idx = fixed_split(total, args.dev_fraction, args.seed)
    split_path = os.path.join(cache_dir, "split_indices.npz")
    temporary = split_path + ".tmp.npz"
    np.savez(temporary, train_idx=train_idx, dev_idx=dev_idx)
    os.replace(temporary, split_path)
    manifest = {
        "format_version": FORMAT_VERSION,
        "num_sentences": total,
        "dim_in": DIM_IN,
        "hidden_dim": verifier.d_model,
        "text_mode": text_mode,
        "verifier": os.path.abspath(args.verifier),
        "verifier_sha256": verifier_sha256,
        "pack_dir": os.path.abspath(args.out_dir),
        "pack_prefix": args.pack_prefix,
        "ref_json": os.path.abspath(args.ref_json),
        "dev_fraction": args.dev_fraction,
        "seed": args.seed,
        "limit": args.limit,
        "sent_id_fingerprint": _sent_id_fingerprint(arrays["sent_ids"]),
        "files": files,
        "shapes": {name: list(shape) for name, (shape, _dtype) in specs.items()},
        "dtypes": {name: np.dtype(dtype).str for name, (_shape, dtype) in specs.items()},
    }
    atomic_json(manifest_path, manifest)
    cache = SelectedCache(cache_dir)
    diagnostics = _cache_diagnostics(cache, cache.split)
    atomic_json(os.path.join(cache_dir, "cache_diagnostics.json"), diagnostics)
    print(json.dumps(diagnostics, indent=2), flush=True)
    print("[v5-cache] 保存 -> {}".format(cache_dir), flush=True)


def _model_output_path(args, name):
    return name if os.path.isabs(name) else os.path.join(args.work_dir, name)


def do_train(args):
    cache = SelectedCache(args.cache_dir)
    train_idx = cache.train_idx
    train_idx = train_idx[cache["target_valid"][train_idx]]
    initial = torch.from_numpy(np.asarray(cache["initial_iou"][train_idx])).to(args.device)
    error_count = int((initial < IOU_THRESHOLD).sum())
    if error_count < args.min_errors:
        raise RuntimeError(
            "train 错误选框 {} < {};停止以避免 in-sample 偏差".format(
                error_count, args.min_errors))
    x, selection, hidden = cache.features(train_idx, args.variant, args.device)
    target_delta = torch.from_numpy(
        np.asarray(cache["target_delta"][train_idx])).to(args.device)
    context_dim = 0 if args.variant == "r1" else cache["selected_hidden"].shape[1]
    model = GatedResidualBoxReg(
        dim_in=DIM_IN, width=args.width, context_dim=context_dim,
        dropout=args.dropout, gate_threshold=1.0).to(args.device)
    raw_features = [x, selection]
    if hidden is not None:
        raw_features.append(hidden)
    raw_features = torch.cat(raw_features, dim=1).float()
    with torch.no_grad():
        model.mu.copy_(raw_features.mean(dim=0))
        model.sd.copy_(raw_features.std(dim=0).clamp_min(1e-6))
    correct = initial >= IOU_THRESHOLD
    regression_target = torch.where(
        correct[:, None], torch.zeros_like(target_delta), target_delta)
    regression_weight = torch.where(
        correct, torch.full_like(initial, 0.1),
        torch.where(initial > 0, torch.ones_like(initial), torch.zeros_like(initial)))
    gate_target = (~correct).float()
    n_incorrect = int((~correct).sum())
    n_correct = int(correct.sum())
    pos_weight_value = min(max(n_correct / max(n_incorrect, 1), 1.0), 10.0)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=args.device)
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    iterations = (len(train_idx) // args.batch_size + 1) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=iterations, eta_min=1e-5)
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = rng.permutation(len(train_idx))
        totals = np.zeros(4, dtype=np.float64)
        for start in range(0, len(permutation), args.batch_size):
            selected = torch.from_numpy(
                permutation[start:start + args.batch_size]).to(args.device)
            delta, gate_logit = model.forward_with_gate(
                x[selected], selection[selected],
                hidden[selected] if hidden is not None else None)
            per_row = F.smooth_l1_loss(
                delta, regression_target[selected], reduction="none").mean(dim=1)
            weights = regression_weight[selected]
            reg_loss = (per_row * weights).sum() / weights.sum().clamp_min(1e-12)
            gate_loss = F.binary_cross_entropy_with_logits(
                gate_logit, gate_target[selected], pos_weight=pos_weight)
            loss = reg_loss + 0.5 * gate_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            totals += [float(loss.detach()), float(reg_loss.detach()),
                       float(gate_loss.detach()), 1]
        print("[v5-train] {} ep {} loss={:.5f} reg={:.5f} gate={:.5f} | {:.0f}s".format(
            args.variant, epoch, totals[0] / totals[3], totals[1] / totals[3],
            totals[2] / totals[3], time.time() - started), flush=True)
    output = _model_output_path(args, args.out)
    checkpoint = make_boxreg_checkpoint(model, {
        "variant": args.variant,
        "threshold_selected": False,
        "verifier_sha256": cache.manifest["verifier_sha256"],
        "cache_manifest": os.path.join(args.cache_dir, "manifest.json"),
        "train_sentences": int(len(train_idx)),
        "dev_sentences": int(len(cache.dev_idx)),
        "dev_fraction": cache.manifest["dev_fraction"],
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "gate_pos_weight": pos_weight_value,
        "train_initial_incorrect": error_count,
    })
    atomic_torch_save(output, checkpoint)
    print("[v5-train] 保存 -> {}".format(output), flush=True)


def _metric_row(cache, indices, refined_iou, refined_ok, gate_probability,
                threshold):
    valid = torch.from_numpy(cache["target_valid"][indices])
    initial = torch.from_numpy(np.asarray(cache["initial_iou"][indices]))
    base_iou = torch.where(valid, initial, torch.zeros_like(initial))
    base_ok = valid & (base_iou >= IOU_THRESHOLD)
    apply = valid & (gate_probability > threshold)
    final_ok = torch.where(apply, refined_ok, base_ok)
    final_iou = torch.where(apply, refined_iou, base_iou)
    fixes = int((~base_ok & final_ok).sum())
    regressions = int((base_ok & ~final_ok).sum())
    return {
        "threshold": float(threshold),
        "correct": int(final_ok.sum()),
        "accuracy": float(final_ok.sum() / max(len(indices), 1)),
        "fixes": fixes,
        "regressions": regressions,
        "net": fixes - regressions,
        "gate_on": int(apply.sum()),
        "gate_on_initial_correct": int((apply & base_ok).sum()),
        "gate_on_initial_incorrect": int((apply & ~base_ok & valid).sum()),
        "mean_iou": float(final_iou.mean()) if len(indices) else 0.0,
        "denominator": int(len(indices)),
        "empty_or_missing_gt": int((~valid).sum()),
    }


def _new_predictions(cache, indices, model, variant, device):
    valid_np = cache["target_valid"][indices]
    valid_positions = np.nonzero(valid_np)[0]
    refined_iou = torch.zeros(len(indices))
    gate_probability = torch.zeros(len(indices))
    if len(valid_positions):
        selected_indices = np.asarray(indices)[valid_positions]
        x, selection, hidden = cache.features(selected_indices, variant, device)
        boxes = torch.from_numpy(np.asarray(cache["selected_box"][selected_indices])).to(device)
        gt = torch.from_numpy(np.asarray(cache["gt_xyxy"][selected_indices])).to(device)
        with torch.inference_mode():
            deltas, gate_logits = model.forward_with_gate(x, selection, hidden)
            refined, _valid_refined = refine_with_fallback_torch(boxes, deltas)
            values = iou_xyxy_torch(refined, gt).cpu()
        refined_iou[valid_positions] = values
        gate_probability[valid_positions] = torch.sigmoid(gate_logits).cpu()
    valid = torch.from_numpy(valid_np)
    return refined_iou, valid & (refined_iou >= IOU_THRESHOLD), gate_probability


def _legacy_predictions(cache, indices, path, device):
    try:
        from .boxreg_gft import BoxReg
    except ImportError:  # pragma: no cover
        from boxreg_gft import BoxReg
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = BoxReg(dim_in=DIM_IN)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).eval()
    valid_np = cache["target_valid"][indices]
    valid_positions = np.nonzero(valid_np)[0]
    refined_iou = torch.zeros(len(indices))
    if len(valid_positions):
        selected_indices = np.asarray(indices)[valid_positions]
        x = torch.from_numpy(np.asarray(cache["selected_x"][selected_indices])).to(device)
        boxes = torch.from_numpy(np.asarray(cache["selected_box"][selected_indices])).to(device)
        gt = torch.from_numpy(np.asarray(cache["gt_xyxy"][selected_indices])).to(device)
        with torch.inference_mode():
            refined = decode_residual_torch(boxes, model(x))
            values = iou_xyxy_torch(refined, gt).cpu()
        refined_iou[valid_positions] = values
    valid = torch.from_numpy(valid_np)
    return refined_iou, valid & (refined_iou >= IOU_THRESHOLD)


def do_apply(args):
    cache = SelectedCache(args.cache_dir)
    model, checkpoint = load_gated_boxreg(args.ckpt, args.device)
    indices = cache.dev_idx
    refined_iou, refined_ok, gate_probability = _new_predictions(
        cache, indices, model, args.variant, args.device)
    thresholds = [round(0.05 * value, 2) for value in range(1, 20)] + [0.99]
    rows = [_metric_row(cache, indices, refined_iou, refined_ok,
                        gate_probability, threshold) for threshold in thresholds]
    ungated = _metric_row(cache, indices, refined_iou, refined_ok,
                          gate_probability, 0.0)
    pure = _metric_row(cache, indices, refined_iou, refined_ok,
                       gate_probability, 1.0)
    legacy_iou, legacy_ok = _legacy_predictions(
        cache, indices, args.legacy_boxreg, args.device)
    legacy = _metric_row(cache, indices, legacy_iou, legacy_ok,
                         torch.ones(len(indices)), 0.5)
    selected = max(rows, key=lambda row: (row["correct"], row["threshold"]))
    result = {
        "variant": args.variant,
        "source_checkpoint": os.path.abspath(args.ckpt),
        "pure_v4": pure,
        "legacy_boxreg": legacy,
        "ungated": ungated,
        "thresholds": rows,
        "selected": selected,
    }
    output_json = os.path.join(args.work_dir, "{}_dev.json".format(args.variant))
    atomic_json(output_json, result)
    atomic_json(os.path.join(args.work_dir, "dev_baselines.json"), {
        "pure_v4": pure, "legacy_boxreg": legacy})
    selected_checkpoint = dict(checkpoint)
    selected_checkpoint["gate_threshold"] = selected["threshold"]
    selected_checkpoint["threshold_selected"] = True
    selected_checkpoint["dev_metrics"] = selected
    selected_output = os.path.join(
        args.work_dir, "{}_dev_selected.pt".format(args.variant))
    atomic_torch_save(selected_output, selected_checkpoint)
    print(json.dumps({
        "variant": args.variant, "pure_v4": pure, "legacy_boxreg": legacy,
        "ungated": ungated, "selected": selected,
    }, indent=2), flush=True)
    print("[v5-apply] 保存 -> {} / {}".format(
        output_json, selected_output), flush=True)


def do_decide(args):
    with open(os.path.join(args.work_dir, "r1_dev.json")) as handle:
        r1 = json.load(handle)
    with open(os.path.join(args.work_dir, "r2_dev.json")) as handle:
        r2 = json.load(handle)
    with open(os.path.join(args.work_dir, "dev_baselines.json")) as handle:
        baselines = json.load(handle)
    baseline_correct = max(
        baselines["pure_v4"]["correct"], baselines["legacy_boxreg"]["correct"])
    denominator = baselines["pure_v4"]["denominator"]
    best_correct = max(r1["selected"]["correct"], r2["selected"]["correct"])
    tied = r1["selected"]["correct"] == r2["selected"]["correct"]
    winner = None if tied else ("r1" if r1["selected"]["correct"] > r2["selected"]["correct"] else "r2")
    winner_metrics = None if tied else (r1 if winner == "r1" else r2)["selected"]
    gain = (best_correct - baseline_correct) / max(denominator, 1)
    go = bool(not tied and gain >= args.min_gain and winner_metrics["net"] > 0)
    if gain < args.min_gain:
        reason = "insufficient_gain"
    elif tied:
        reason = "tie"
    elif winner_metrics["net"] <= 0:
        reason = "non_positive_net"
    else:
        reason = "pass"
    decision = {
        "go": go,
        "winner": winner if go else None,
        "reason": reason,
        "baseline_correct": baseline_correct,
        "best_correct": best_correct,
        "gain": gain,
        "min_gain": args.min_gain,
        "denominator": denominator,
    }
    if go:
        decision["checkpoint"] = os.path.join(
            args.work_dir, "{}_dev_selected.pt".format(winner))
        decision["metrics"] = (r1 if winner == "r1" else r2)["selected"]
    atomic_json(os.path.join(args.work_dir, "winner.json"), decision)
    print(json.dumps(decision, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--decide", action="store_true")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--pack-prefix", default="train")
    parser.add_argument("--verifier", default="")
    parser.add_argument("--ref-json", default="")
    parser.add_argument("--legacy-boxreg", default=DEFAULT_LEGACY_BOXREG)
    parser.add_argument("--variant", choices=["r1", "r2"], default="r1")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--dev-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-errors", type=int, default=4096)
    parser.add_argument("--min-gain", type=float, default=0.002)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="")
    parser.add_argument("--ckpt", default="")
    args = parser.parse_args()
    if not (args.cache or args.train or args.apply or args.decide):
        parser.error("至少选择 --cache / --train / --apply / --decide")
    if not args.cache_dir:
        args.cache_dir = os.path.join(args.work_dir, "cache")
    if not args.out:
        args.out = "{}_ep8.pt".format(args.variant)
    if not args.ckpt:
        args.ckpt = _model_output_path(args, args.out)
    if args.cache and (not args.out_dir or not args.verifier or not args.ref_json):
        parser.error("--cache 需要 --out-dir / --verifier / --ref-json")
    if args.epochs <= 0 or args.batch_size <= 0 or args.eval_batch_size <= 0:
        parser.error("epoch 和 batch 必须为正")
    return args


def main():
    args = parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    if args.cache:
        build_cache(args)
    if args.train:
        do_train(args)
    if args.apply:
        do_apply(args)
    if args.decide:
        do_decide(args)


if __name__ == "__main__":
    main()


__all__ = [
    "ARCH", "GatedResidualBoxReg", "SelectedCache", "apply_delta_to_candidate",
    "decode_residual_torch", "encode_residual", "fixed_split", "iou_xyxy_numpy",
    "iou_xyxy_torch", "load_gated_boxreg", "make_boxreg_checkpoint",
    "refine_with_fallback_torch", "select_top2",
]

