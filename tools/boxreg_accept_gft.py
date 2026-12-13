# -*- coding: utf-8 -*-
"""Learn when to accept the frozen published boxreg's top-1 correction.

Two independent BCE heads estimate P(rescue) and P(regression). Neutral rows
have target [0, 0]. Acceptance uses the mapped expected-net score
``(1 + P(rescue) - P(regression)) / 2``. Only train-internal dev selects the
threshold; no new residual or detector/text/CLIP training is involved.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .boxreg_gft import BoxReg
    from .boxreg_set_gft import (
        DIM_IN, IOU_THRESHOLD, SelectedCache, _metric_row, atomic_json,
        atomic_torch_save, decode_residual_torch, iou_xyxy_torch, sha256_file,
    )
except ImportError:  # pragma: no cover - CLI imports from tools/
    from boxreg_gft import BoxReg
    from boxreg_set_gft import (
        DIM_IN, IOU_THRESHOLD, SelectedCache, _metric_row, atomic_json,
        atomic_torch_save, decode_residual_torch, iou_xyxy_torch, sha256_file,
    )


ARCH = "legacy_boxreg_gate"
FORMAT_VERSION = 1
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LEGACY = os.path.join(REPO_ROOT, "weights", "nanodet_text_rerank_boxreg.pth")


def outcome_targets(initial_iou, legacy_iou):
    """Return [rescue, regression] targets and both boolean outcome masks."""
    rescue = (initial_iou < IOU_THRESHOLD) & (legacy_iou >= IOU_THRESHOLD)
    regression = (initial_iou >= IOU_THRESHOLD) & (legacy_iou < IOU_THRESHOLD)
    target = torch.stack([rescue, regression], dim=1).float()
    return target, rescue, regression


def expected_net_score(logits):
    probabilities = torch.sigmoid(logits)
    return (1.0 + probabilities[:, 0] - probabilities[:, 1]) * 0.5


class LegacyAcceptanceGate(nn.Module):
    def __init__(self, dim_in=DIM_IN, width=512, dropout=0.1):
        super().__init__()
        self.dim_in = int(dim_in)
        self.width = int(width)
        self.dropout = float(dropout)
        self.input_dim = self.dim_in + 3 + 4
        self.trunk = nn.Sequential(
            nn.Linear(self.input_dim, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))
        self.outcomes = nn.Linear(width, 2)
        self.register_buffer("mu", torch.zeros(self.input_dim))
        self.register_buffer("sd", torch.ones(self.input_dim))

    def _features(self, x, selection, legacy_delta):
        if x.ndim != 2 or x.shape[1] != self.dim_in:
            raise ValueError("x 形状必须为 [N,{}]".format(self.dim_in))
        if selection.shape != (len(x), 3) or legacy_delta.shape != (len(x), 4):
            raise ValueError("selection/legacy_delta 形状必须为 [N,3]/[N,4]")
        features = torch.cat([x, selection, legacy_delta], dim=1).float()
        return (features - self.mu) / self.sd.clamp_min(1e-6)

    def forward_with_logits(self, x, selection, legacy_delta):
        return self.outcomes(self.trunk(self._features(x, selection, legacy_delta)))

    def forward(self, x, selection, legacy_delta):
        return expected_net_score(self.forward_with_logits(x, selection, legacy_delta))


class GatedLegacyBoxReg(nn.Module):
    """Self-contained frozen legacy residual plus the learned acceptance gate."""

    def __init__(self, dim_in=DIM_IN, width=512, dropout=0.1, gate_threshold=1.0):
        super().__init__()
        self.dim_in = int(dim_in)
        self.width = int(width)
        self.dropout = float(dropout)
        self.gate_threshold = float(gate_threshold)
        self.legacy = BoxReg(dim_in=dim_in)
        self.gate = LegacyAcceptanceGate(dim_in=dim_in, width=width, dropout=dropout)
        self.legacy.eval()
        for parameter in self.legacy.parameters():
            parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.legacy.eval()
        return self

    def forward(self, x, selection):
        with torch.no_grad():
            legacy_delta = self.legacy(x)
        logits = self.gate.forward_with_logits(x, selection, legacy_delta)
        apply = expected_net_score(logits) > self.gate_threshold
        return torch.where(apply[:, None], legacy_delta, torch.zeros_like(legacy_delta))


def make_accept_checkpoint(model, extra=None):
    checkpoint = {
        "arch": ARCH,
        "format_version": FORMAT_VERSION,
        "dim_in": model.dim_in,
        "width": model.width,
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


def load_accept_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("arch") != ARCH:
        raise ValueError("不是 {} checkpoint".format(ARCH))
    model = GatedLegacyBoxReg(
        dim_in=checkpoint["dim_in"], width=checkpoint["width"],
        dropout=checkpoint["dropout"], gate_threshold=checkpoint["gate_threshold"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def _load_legacy(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = BoxReg(dim_in=DIM_IN)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _outcome_counts(source, indices, legacy_iou):
    indices = np.asarray(indices, dtype=np.int64)
    valid = torch.from_numpy(source["target_valid"][indices])
    initial = torch.from_numpy(np.asarray(source["initial_iou"][indices]))
    refined = torch.as_tensor(legacy_iou).float().cpu()
    _target, rescue, regression = outcome_targets(initial, refined)
    rescue &= valid
    regression &= valid
    base_ok = valid & (initial >= IOU_THRESHOLD)
    legacy_ok = valid & (refined >= IOU_THRESHOLD)
    neutral = valid & ~rescue & ~regression
    pure = int(base_ok.sum())
    fixes = int(rescue.sum())
    regressions = int(regression.sum())
    return {
        "sentences": int(len(indices)),
        "valid": int(valid.sum()),
        "pure_correct": pure,
        "legacy_correct": pure + fixes - regressions,
        "rescue": fixes,
        "regression": regressions,
        "neutral": int(neutral.sum()),
        "oracle_correct": pure + fixes,
    }


def _dataset_groups(sent_ids):
    sent_ids = np.asarray(sent_ids)
    return {
        "refcoco": sent_ids < 1000000,
        "refcoco+": (sent_ids >= 1000000) & (sent_ids < 2000000),
        "refcocog": sent_ids >= 2000000,
    }


def build_legacy_cache(args):
    source = SelectedCache(args.source_cache)
    os.makedirs(args.legacy_cache_dir, exist_ok=True)
    manifest_path = os.path.join(args.legacy_cache_dir, "manifest.json")
    if os.path.exists(manifest_path):
        print("[accept-cache] 已完成: {}".format(args.legacy_cache_dir), flush=True)
        return
    total = len(source["sent_ids"])
    paths = {
        "legacy_delta": os.path.join(args.legacy_cache_dir, "legacy_delta.npy"),
        "legacy_iou": os.path.join(args.legacy_cache_dir, "legacy_iou.npy"),
    }
    arrays, temporaries = {}, {}
    for name, shape in (("legacy_delta", (total, 4)), ("legacy_iou", (total,))):
        final = paths[name]
        temporary = final + ".tmp"
        if os.path.exists(final) or os.path.exists(temporary):
            raise FileExistsError("存在可能半写 cache: {}".format(final))
        arrays[name] = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.float32, shape=shape)
        temporaries[name] = temporary
    legacy = _load_legacy(args.legacy_boxreg, args.device)
    started = time.time()
    with torch.inference_mode():
        for start in range(0, total, args.eval_batch_size):
            indices = np.arange(start, min(start + args.eval_batch_size, total))
            valid = source["target_valid"][indices]
            x = torch.from_numpy(np.asarray(source["selected_x"][indices])).to(args.device)
            boxes = torch.from_numpy(np.asarray(source["selected_box"][indices])).to(args.device)
            gt = torch.from_numpy(np.asarray(source["gt_xyxy"][indices])).to(args.device)
            delta = legacy(x) * torch.from_numpy(valid.astype(np.float32)).to(args.device)[:, None]
            refined = decode_residual_torch(boxes, delta)
            values = iou_xyxy_torch(refined, gt) * torch.from_numpy(
                valid.astype(np.float32)).to(args.device)
            stop = start + len(indices)
            arrays["legacy_delta"][start:stop] = delta.float().cpu().numpy()
            arrays["legacy_iou"][start:stop] = values.float().cpu().numpy()
            if stop % 50000 < args.eval_batch_size or stop == total:
                print("[accept-cache] {}/{} | {:.0f}s".format(
                    stop, total, time.time() - started), flush=True)
    for name, array in arrays.items():
        array.flush()
        os.replace(temporaries[name], paths[name])
    manifest = {
        "format_version": FORMAT_VERSION,
        "num_sentences": total,
        "source_cache": os.path.abspath(args.source_cache),
        "source_cache_manifest_sha256": sha256_file(
            os.path.join(args.source_cache, "manifest.json")),
        "source_split_sha256": sha256_file(
            os.path.join(args.source_cache, "split_indices.npz")),
        "verifier_sha256": source.manifest["verifier_sha256"],
        "legacy_boxreg": os.path.abspath(args.legacy_boxreg),
        "legacy_boxreg_sha256": sha256_file(args.legacy_boxreg),
        "files": {name: os.path.basename(path) for name, path in paths.items()},
    }
    atomic_json(manifest_path, manifest)
    outcomes = {}
    for split_name, indices in source.split.items():
        outcomes[split_name] = _outcome_counts(source, indices, arrays["legacy_iou"][indices])
        if split_name == "dev":
            sent_ids = source["sent_ids"][indices]
            outcomes["dev_by_dataset"] = {}
            for group, mask in _dataset_groups(sent_ids).items():
                outcomes["dev_by_dataset"][group] = _outcome_counts(
                    source, indices[mask], arrays["legacy_iou"][indices][mask])
    atomic_json(os.path.join(args.legacy_cache_dir, "outcomes.json"), outcomes)
    print(json.dumps(outcomes, indent=2), flush=True)
    if total == 321327:
        dev = outcomes["dev"]
        expected = (5638, 5667, 5681)
        actual = (dev["pure_correct"], dev["legacy_correct"], dev["oracle_correct"])
        if actual != expected:
            raise RuntimeError("dev 基线不复现: {} != {}".format(actual, expected))
    print("[accept-cache] 保存 -> {}".format(args.legacy_cache_dir), flush=True)


class LegacyOutcomeCache:
    def __init__(self, source_cache_dir, legacy_cache_dir):
        self.source = SelectedCache(source_cache_dir)
        with open(os.path.join(legacy_cache_dir, "manifest.json")) as handle:
            self.manifest = json.load(handle)
        expected = sha256_file(os.path.join(source_cache_dir, "manifest.json"))
        if self.manifest["source_cache_manifest_sha256"] != expected:
            raise ValueError("legacy outcome cache 与 source cache 不匹配")
        split_expected = sha256_file(os.path.join(source_cache_dir, "split_indices.npz"))
        if self.manifest["source_split_sha256"] != split_expected:
            raise ValueError("legacy outcome cache 与 source split 不匹配")
        self.delta = np.load(
            os.path.join(legacy_cache_dir, "legacy_delta.npy"), mmap_mode="r")
        self.iou = np.load(
            os.path.join(legacy_cache_dir, "legacy_iou.npy"), mmap_mode="r")
        if len(self.delta) != len(self.source["sent_ids"]):
            raise ValueError("legacy outcome cache 句数不匹配")

    def features(self, indices, device):
        x, selection, _hidden = self.source.features(indices, "r1", device)
        delta = torch.from_numpy(np.asarray(self.delta[indices])).to(device)
        return x, selection, delta


def do_train(args):
    data = LegacyOutcomeCache(args.source_cache, args.legacy_cache_dir)
    source = data.source
    train_idx = source.train_idx[source["target_valid"][source.train_idx]]
    initial = torch.from_numpy(np.asarray(source["initial_iou"][train_idx]))
    legacy_iou = torch.from_numpy(np.asarray(data.iou[train_idx]))
    targets, rescue, regression = outcome_targets(initial, legacy_iou)
    n_rescue, n_regression = int(rescue.sum()), int(regression.sum())
    if min(n_rescue, n_regression) < args.min_outcomes:
        raise RuntimeError("train 救援/回退样本不足: {}/{} < {}".format(
            n_rescue, n_regression, args.min_outcomes))
    targets = targets.to(args.device)
    x, selection, delta = data.features(train_idx, args.device)
    raw_features = torch.cat([x, selection, delta], dim=1).float()
    gate = LegacyAcceptanceGate(
        dim_in=DIM_IN, width=args.width, dropout=args.dropout).to(args.device)
    with torch.no_grad():
        gate.mu.copy_(raw_features.mean(dim=0))
        gate.sd.copy_(raw_features.std(dim=0).clamp_min(1e-6))
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=1e-4)
    iterations = (len(train_idx) // args.batch_size + 1) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=iterations, eta_min=1e-5)
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        gate.train()
        permutation = rng.permutation(len(train_idx))
        totals = [0.0, 0]
        for start in range(0, len(permutation), args.batch_size):
            selected = torch.from_numpy(
                permutation[start:start + args.batch_size]).to(args.device)
            logits = gate.forward_with_logits(x[selected], selection[selected], delta[selected])
            loss = F.binary_cross_entropy_with_logits(logits, targets[selected])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            totals[0] += float(loss.detach())
            totals[1] += 1
        print("[accept-train] ep {} bce={:.6f} | {:.0f}s".format(
            epoch, totals[0] / totals[1], time.time() - started), flush=True)
    legacy = _load_legacy(args.legacy_boxreg, args.device)
    model = GatedLegacyBoxReg(
        dim_in=DIM_IN, width=args.width, dropout=args.dropout, gate_threshold=1.0)
    model.gate.load_state_dict(gate.state_dict())
    model.legacy.load_state_dict(legacy.state_dict())
    model = model.to(args.device).eval()
    output = os.path.join(args.work_dir, "accept_gate_ep8.pt")
    atomic_torch_save(output, make_accept_checkpoint(model, {
        "threshold_selected": False,
        "verifier_sha256": source.manifest["verifier_sha256"],
        "legacy_boxreg_sha256": data.manifest["legacy_boxreg_sha256"],
        "source_cache_manifest_sha256": data.manifest["source_cache_manifest_sha256"],
        "source_split_sha256": data.manifest["source_split_sha256"],
        "train_sentences": int(len(train_idx)),
        "dev_sentences": int(len(source.dev_idx)),
        "train_rescue": n_rescue,
        "train_regression": n_regression,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
    }))
    print("[accept-train] 保存 -> {}".format(output), flush=True)


def do_apply(args):
    data = LegacyOutcomeCache(args.source_cache, args.legacy_cache_dir)
    source = data.source
    model, checkpoint = load_accept_checkpoint(args.ckpt, args.device)
    indices = source.dev_idx
    valid_np = source["target_valid"][indices]
    valid_positions = np.nonzero(valid_np)[0]
    scores = torch.zeros(len(indices))
    if len(valid_positions):
        selected_indices = indices[valid_positions]
        x, selection, delta = data.features(selected_indices, args.device)
        with torch.inference_mode():
            logits = model.gate.forward_with_logits(x, selection, delta)
            scores[valid_positions] = expected_net_score(logits).cpu()
    legacy_iou = torch.from_numpy(np.asarray(data.iou[indices]))
    valid = torch.from_numpy(valid_np)
    legacy_ok = valid & (legacy_iou >= IOU_THRESHOLD)
    thresholds = [round(0.05 * value, 2) for value in range(1, 20)] + [0.99]
    rows = [_metric_row(source, indices, legacy_iou, legacy_ok, scores, threshold)
            for threshold in thresholds]
    pure = _metric_row(source, indices, legacy_iou, legacy_ok,
                       torch.zeros(len(indices)), 0.0)
    legacy = _metric_row(source, indices, legacy_iou, legacy_ok,
                         torch.ones(len(indices)), 0.0)
    initial = torch.from_numpy(np.asarray(source["initial_iou"][indices]))
    _targets, rescue, _regression = outcome_targets(initial, legacy_iou)
    oracle_score = rescue.float()
    oracle = _metric_row(source, indices, legacy_iou, legacy_ok, oracle_score, 0.5)
    selected = max(rows, key=lambda row: (row["correct"], row["threshold"]))
    sent_ids = source["sent_ids"][indices]
    by_dataset = {}
    legacy_by_dataset = {}
    for group, mask in _dataset_groups(sent_ids).items():
        group_indices = indices[mask]
        by_dataset[group] = _metric_row(
            source, group_indices, legacy_iou[mask], legacy_ok[mask],
            scores[mask], selected["threshold"])
        legacy_by_dataset[group] = _metric_row(
            source, group_indices, legacy_iou[mask], legacy_ok[mask],
            torch.ones(int(mask.sum())), 0.0)
    refcoco_gain = by_dataset["refcoco"]["correct"] - legacy_by_dataset["refcoco"]["correct"]
    baseline_correct = max(pure["correct"], legacy["correct"])
    go = bool(selected["correct"] >= baseline_correct + args.min_sentences_gain
              and selected["net"] > 0 and refcoco_gain >= 0)
    decision = {
        "go": go,
        "reason": "pass" if go else "insufficient_gain_or_refcoco_regression",
        "baseline_correct": baseline_correct,
        "selected_correct": selected["correct"],
        "required_correct": baseline_correct + args.min_sentences_gain,
        "refcoco_gain_vs_legacy": refcoco_gain,
    }
    result = {
        "source_checkpoint": os.path.abspath(args.ckpt),
        "pure_v4": pure,
        "legacy_boxreg": legacy,
        "oracle_gate": oracle,
        "thresholds": rows,
        "selected": selected,
        "selected_by_dataset": by_dataset,
        "legacy_by_dataset": legacy_by_dataset,
        "decision": decision,
    }
    atomic_json(os.path.join(args.work_dir, "accept_gate_dev.json"), result)
    if go:
        decision["checkpoint"] = os.path.join(args.work_dir, "accept_gate_dev_selected.pt")
        decision["metrics"] = selected
    atomic_json(os.path.join(args.work_dir, "winner.json"), decision)
    selected_checkpoint = dict(checkpoint)
    selected_checkpoint["gate_threshold"] = selected["threshold"]
    selected_checkpoint["threshold_selected"] = True
    selected_checkpoint["dev_metrics"] = selected
    selected_checkpoint["dev_by_dataset"] = by_dataset
    atomic_torch_save(os.path.join(args.work_dir, "accept_gate_dev_selected.pt"),
                      selected_checkpoint)
    print(json.dumps({
        "pure_v4": pure, "legacy_boxreg": legacy, "oracle_gate": oracle,
        "selected": selected, "selected_by_dataset": by_dataset,
        "decision": decision,
    }, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--legacy-cache-dir", default="")
    parser.add_argument("--legacy-boxreg", default=DEFAULT_LEGACY)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-outcomes", type=int, default=128)
    parser.add_argument("--min-sentences-gain", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ckpt", default="")
    args = parser.parse_args()
    if not (args.cache or args.train or args.apply):
        parser.error("至少选择 --cache / --train / --apply")
    if not args.legacy_cache_dir:
        args.legacy_cache_dir = os.path.join(args.work_dir, "legacy_cache")
    if not args.ckpt:
        args.ckpt = os.path.join(args.work_dir, "accept_gate_ep8.pt")
    if args.epochs <= 0 or args.batch_size <= 0 or args.eval_batch_size <= 0:
        parser.error("epoch/batch 必须为正")
    return args


def main():
    args = parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    if args.cache:
        build_legacy_cache(args)
    if args.train:
        do_train(args)
    if args.apply:
        do_apply(args)


if __name__ == "__main__":
    main()


__all__ = [
    "ARCH", "GatedLegacyBoxReg", "LegacyAcceptanceGate", "LegacyOutcomeCache",
    "expected_net_score", "load_accept_checkpoint", "make_accept_checkpoint",
    "outcome_targets",
]

