# -*- coding: utf-8 -*-
"""Mine 7x7 RoI token maps for V4's top-5 candidates per train sentence.

Detector-independent: one ``backbone -> fpn`` pass per image (verified
bit-identical to full inference's FPN since text enters only at the head).
Tokens are fp16, ``[5, 49, 256]`` per sentence, sharded by fixed row ranges
of the train pack. A hard fidelity check compares the token mean against the
pack's stored mean-pooled RoI feature ``x[:, :256]``.
"""

import argparse
import collections
import copy
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.ops import roi_align

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nanodet_text  # noqa: E402,F401  必须先于 build_model 导入(注册补丁)
from nanodet.data.transform import Pipeline  # noqa: E402
from nanodet.model.arch import build_model  # noqa: E402
from nanodet.util import load_config, cfg  # noqa: E402
from test_refcoco import load_checkpoint_weights  # noqa: E402
from verifier_set_gft import PackedSet, model_from_checkpoint  # noqa: E402
from roi_tokens_gft import assign_levels, tokens_to_grid, warp_boxes  # noqa: E402

TOPM = 5
SHARD_ROWS = 5000


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--pack-dir", required=True)
    parser.add_argument("--pack-prefix", default="train")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--verifier", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--topm", type=int, default=TOPM)
    parser.add_argument("--max-images", type=int, default=0, help="调试:只处理前 N 张图")
    parser.add_argument("--range", default="", help="分片区间 lo:hi(左闭右开)")
    parser.add_argument("--recompute-top5", action="store_true")
    parser.add_argument("--fidelity-tol", type=float, default=0.05)
    return parser.parse_args()


def select_top5(args):
    """Score the pack with frozen V4 and store per-row top-5 candidate indices."""
    work = os.path.join(args.work_dir, "top5")
    os.makedirs(work, exist_ok=True)
    top5_path = os.path.join(work, "v4_top5.npy")
    manifest_path = os.path.join(work, "manifest.json")
    if os.path.exists(top5_path) and os.path.exists(manifest_path) and not args.recompute_top5:
        print("[roi] top5 已存在: {}".format(top5_path), flush=True)
        return top5_path
    if os.path.exists(top5_path) and not os.path.exists(manifest_path):
        raise FileExistsError("存在无 manifest 的半写 top5,请先移除: {}".format(top5_path))
    pack = PackedSet(args.pack_dir, args.pack_prefix)
    verifier = model_from_checkpoint(args.verifier, args.device)
    text_mode = torch.load(args.verifier, map_location="cpu",
                           weights_only=False).get("text_mode", "full")
    total = len(pack)
    order = np.random.RandomState(0).permutation(total)
    n_dev = max(1, int(total * 0.02))
    dev = np.sort(order[:n_dev])
    counts = np.zeros(total, dtype=np.int16)
    rows = np.full((total, args.topm), -1, dtype=np.int16)
    started = time.time()
    with torch.inference_mode():
        for start in range(0, total, 512):
            indices = np.arange(start, min(start + 512, total))
            batch = pack.batch(indices, args.device, text_mode)
            scores = verifier(
                batch["x"], batch["boxes"], batch["W"], batch["H"],
                batch["cand_mask"], batch["text_seq"], batch["text_mask"])
            masked = scores.masked_fill(~batch["cand_mask"], float("-inf"))
            top_values, top_cols = torch.topk(masked, k=args.topm, dim=1)
            for local, row in enumerate(indices):
                valid = int(torch.isfinite(top_values[local]).sum())
                counts[row] = valid
                rows[row, :valid] = top_cols[local, :valid].short().cpu().numpy()
            if (start // 512) % 100 == 0:
                print("[roi] top5 {}/{} | {:.0f}s".format(
                    start, total, time.time() - started), flush=True)
    temporary = top5_path + ".tmp.npy"  # np.save 会补全 .npy 后缀
    np.save(temporary, rows)
    os.replace(temporary, top5_path)
    np.save(os.path.join(work, "v4_top5_counts.npy"), counts)
    np.savez(os.path.join(work, "split.npz"), dev=dev)
    manifest = {
        "verifier": os.path.abspath(args.verifier),
        "verifier_sha256": sha256_file(args.verifier),
        "pack_dir": os.path.abspath(args.pack_dir),
        "pack_prefix": args.pack_prefix,
        "pack_manifest_sha256": sha256_file(os.path.join(
            args.pack_dir, "{}_set_manifest.json".format(args.pack_prefix))),
        "topm": args.topm,
        "num_sentences": total,
        "dev_count": int(n_dev),
    }
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print("[roi] top5 保存 -> {} (dev {} 句)".format(top5_path, n_dev), flush=True)
    return top5_path


def build_detector(args):
    # backbone 的预训练权重在配置中是仓库相对路径,与 mine_feats_gft.py 一致。
    os.chdir(REPO)
    load_config(cfg, args.config)
    model_cfg = copy.deepcopy(cfg.model)
    is_ft = model_cfg.arch.get("name") == "NanoDetTextFT"
    model_cfg.arch.pop("class_names", None)
    if not is_ft:
        model_cfg.arch.pop("text_encoder", None)
    elif True:  # 与正式挖掘一致:从 --model 严格恢复全部文本塔张量
        enc_cfg = model_cfg.arch.setdefault("text_encoder", {})
        enc_cfg["ckpt_path"] = None
        enc_cfg["allow_checkpoint_init"] = True
    model_cfg.arch.pop("templates", None)
    model = build_model(model_cfg)
    load_checkpoint_weights(model, args.model, "raw")
    return model.to(args.device).eval(), cfg.data.val


def main():
    args = parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    os.makedirs(args.work_dir, exist_ok=True)
    top5_path = select_top5(args)
    rows = np.load(top5_path, mmap_mode="r")
    counts = np.load(os.path.join(os.path.dirname(top5_path), "v4_top5_counts.npy"),
                     mmap_mode="r")

    pack = PackedSet(args.pack_dir, args.pack_prefix)
    pack_sent_ids = np.asarray(pack.sent_ids)
    pack_boxes, pack_x = pack.boxes, pack.x
    total = len(pack_sent_ids)
    pack_manifest_sha = sha256_file(os.path.join(
        args.pack_dir, "{}_set_manifest.json".format(args.pack_prefix)))
    with open(os.path.join(os.path.dirname(top5_path), "manifest.json")) as handle:
        top5_manifest = json.load(handle)
    if top5_manifest["pack_manifest_sha256"] != pack_manifest_sha:
        raise ValueError("top5 与 pack manifest 不匹配,禁止挖掘")

    with open(os.path.join(args.data_dir, "ref_train.json")) as handle:
        reference = json.load(handle)

    shard_count = (total + SHARD_ROWS - 1) // SHARD_ROWS
    lo, hi = 0, shard_count
    if args.range:
        lo, hi = (int(value) for value in args.range.split(":"))
    if not (0 <= lo < hi <= shard_count):
        raise ValueError("非法分片区间: [{},{})".format(lo, hi))
    row_lo, row_hi = lo * SHARD_ROWS, min(hi * SHARD_ROWS, total)

    # pack 行序与 ref images 顺序一致;每个 worker 只处理自己区间内的行。
    file_rows = collections.OrderedDict()
    for row, info in enumerate(reference["images"]):
        if int(info["id"]) != int(pack_sent_ids[row]):
            raise RuntimeError("pack 行序与 ref_train.json 不一致: 行 {}".format(row))
        if row_lo <= row < row_hi:
            file_rows.setdefault(info["file_name"], []).append(row)
    expected_rows = row_hi - row_lo
    actual_rows = sum(len(group) for group in file_rows.values())
    if actual_rows != expected_rows:
        raise RuntimeError("区间行覆盖不完整: {}/{}".format(actual_rows, expected_rows))
    file_names = list(file_rows)
    if args.max_images > 0:
        file_names = file_names[:args.max_images]

    shard_dir = os.path.join(args.work_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    print("[roi] 共 {} 行 / {} 分片;本次处理分片 [{},{}) = 行 [{},{}) / {} 张图".format(
        total, shard_count, lo, hi, row_lo, row_hi, len(file_names)), flush=True)

    print("[roi] 开始构建冻结检测器", flush=True)
    model, val_cfg = build_detector(args)
    print("[roi] 检测器构建完成", flush=True)
    pipeline = Pipeline(val_cfg.pipeline, val_cfg.keep_ratio)
    input_size = val_cfg.input_size

    shard_arrays, shard_dirty, shard_written, shard_size = {}, set(), {}, {}

    def shard_size_of(index):
        if index not in shard_size:
            base = index * SHARD_ROWS
            shard_size[index] = min(SHARD_ROWS, total - base)
        return shard_size[index]

    counters = {"images": 0, "sentences": 0, "candidates": 0,
                "fidelity_fail": 0, "degenerate": 0, "level_fixed": 0}

    def shard_for_row(row):
        index = row // SHARD_ROWS
        if not (lo <= index < hi):
            raise RuntimeError("行 {} 越出 worker 区间 [{},{})".format(row, lo, hi))
        if index in shard_arrays:
            return shard_arrays[index]
        size = shard_size_of(index)
        done = os.path.join(shard_dir, ".done_{:04d}".format(index))
        if os.path.exists(done):
            raise RuntimeError("分片 {} 已标记完成;行 {} 不应再次写入".format(index, row))
        tokens_final = os.path.join(shard_dir, "roi_maps_shard_{:04d}.npy".format(index))
        valid_final = os.path.join(shard_dir, "roi_maps_shard_{:04d}.valid.npy".format(index))
        for stale in (tokens_final, valid_final,
                      tokens_final + ".tokens.tmp", valid_final + ".valid.tmp"):
            if os.path.exists(stale):
                os.remove(stale)  # 无 .done 的残留文件一律重写
        arrays = {
            "tokens": np.lib.format.open_memmap(
                tokens_final + ".tokens.tmp", mode="w+", dtype=np.float16,
                shape=(size, args.topm, 49, 256)),
            "valid": np.lib.format.open_memmap(
                valid_final + ".valid.tmp", mode="w+", dtype=np.float16,
                shape=(size,)),
        }
        shard_arrays[index] = arrays
        shard_written[index] = 0
        return arrays

    def close_dirty():
        # 周期性 checkpoint:只 flush,不 finalize;分片写满后才落 .done。
        for index in sorted(shard_dirty):
            for array in shard_arrays[index].values():
                array.flush()
        shard_dirty.clear()

    def finalize_if_complete(index):
        if shard_written[index] != shard_size_of(index):
            return False
        arrays = shard_arrays.pop(index)
        for array in arrays.values():
            array.flush()
        final_names = {
            "tokens": "roi_maps_shard_{:04d}.npy".format(index),
            "valid": "roi_maps_shard_{:04d}.valid.npy".format(index),
        }
        for name, final_name in final_names.items():
            temporary = os.path.join(
                shard_dir, "{}.{}.tmp".format(final_name, name))
            os.replace(temporary, os.path.join(shard_dir, final_name))
        with open(os.path.join(shard_dir, ".done_{:04d}".format(index)), "w") as handle:
            handle.write(json.dumps({"rows": shard_size_of(index)}) + "\n")
        shard_dirty.discard(index)
        return True

    started = time.time()
    with torch.inference_mode():
        for file_index, file_name in enumerate(file_names):
            image_path = os.path.join(args.img_dir, file_name)
            image = cv2.imread(image_path)
            if image is None:
                raise RuntimeError("读图失败: {}".format(image_path))
            height, width = image.shape[:2]
            meta = dict(
                img_info=dict(file_name=file_name, height=height, width=width, id=0),
                raw_img=image, img=image,
            )
            meta = pipeline(None, meta, input_size)
            tensor = torch.from_numpy(
                meta["img"].transpose(2, 0, 1)).unsqueeze(0).to(args.device)
            matrix = np.asarray(meta["warp_matrix"], dtype=np.float64)
            input_h, input_w = tensor.shape[2:]
            fpn = list(model.fpn(model.backbone(tensor)))

            for row in file_rows[file_name]:
                valid_count = int(counts[row])
                if valid_count == 0:
                    index = row // SHARD_ROWS
                    shard_for_row(row)["valid"][row % SHARD_ROWS] = 0
                    shard_written[index] += 1
                    shard_dirty.add(index)
                    finalize_if_complete(index)
                    continue
                boxes = np.asarray(pack_boxes[row], dtype=np.float64).reshape(-1, 4)
                top_cols = rows[row, :valid_count].astype(np.int64)
                warped = warp_boxes(boxes[top_cols], matrix, input_w, input_h)
                assignments = assign_levels(warped)
                channels = int(fpn[0].shape[1])
                tokens = torch.zeros(valid_count, channels, 7, 7, dtype=torch.float32)
                for level in range(4):
                    chosen = [index for index, (lvl, _row) in enumerate(assignments)
                              if lvl == level]
                    if not chosen:
                        continue
                    grid_rows = [assignments[index][1] for index in chosen]
                    rois = torch.tensor(grid_rows, dtype=torch.float32, device=args.device)
                    rois = torch.cat([torch.zeros(len(chosen), 1, device=args.device), rois], dim=1)
                    tokens[chosen] = roi_align(
                        fpn[level], rois, output_size=(7, 7),
                        spatial_scale=1.0, aligned=True).float().cpu()

                # 保真检查:token 均值 vs pack 存的均值池化特征。
                stored = np.asarray(pack_x[row], dtype=np.float32)[top_cols, :256]
                means = tokens.mean(dim=(2, 3)).numpy()
                rel = np.linalg.norm(means - stored, axis=1) / np.maximum(
                    np.linalg.norm(stored, axis=1), 1e-6)
                if float(rel.max()) >= args.fidelity_tol:
                    # 层级边界恢复:逐层重算,取与 stored 最匹配的层。
                    fixed = 0
                    for index in np.nonzero(rel >= args.fidelity_tol)[0]:
                        wx1, wy1, wx2, wy2 = warped[index]
                        best_level, best_mean = None, None
                        for level in range(4):
                            stride = (8, 16, 32, 64)[level]
                            rois = torch.tensor(
                                [[0.0, wx1 / stride, wy1 / stride,
                                  wx2 / stride, wy2 / stride]],
                                dtype=torch.float32, device=args.device)
                            candidate = roi_align(
                                fpn[level], rois, output_size=(7, 7),
                                spatial_scale=1.0, aligned=True)[0].float().cpu()
                            candidate_mean = candidate.mean(dim=(1, 2)).numpy()
                            error = np.linalg.norm(
                                candidate_mean - stored[index]) / max(
                                np.linalg.norm(stored[index]), 1e-6)
                            if best_mean is None or error < best_mean:
                                best_level, best_mean, best_tokens = level, error, candidate
                        tokens[index] = best_tokens
                        rel[index] = best_mean
                        fixed += 1
                    counters["level_fixed"] += fixed
                    if float(rel.max()) >= args.fidelity_tol:
                        counters["fidelity_fail"] += 1

                local = row % SHARD_ROWS
                index = row // SHARD_ROWS
                arrays = shard_for_row(row)
                grid = tokens_to_grid(tokens).numpy().astype(np.float16)
                arrays["tokens"][local, :valid_count] = grid
                arrays["valid"][local] = valid_count
                shard_written[index] += 1
                shard_dirty.add(index)
                finalize_if_complete(index)
                counters["sentences"] += 1
                counters["candidates"] += valid_count
                counters["degenerate"] += int(args.topm - valid_count)

            counters["images"] += 1
            if (file_index + 1) % 200 == 0:
                close_dirty()
            if (file_index + 1) % 100 == 0:
                print("[roi] 图 {}/{} | 句 {} 候选 {} | 修复层级 {} 失败 {} | {:.0f}s".format(
                    file_index + 1, len(file_names), counters["sentences"],
                    counters["candidates"], counters["level_fixed"],
                    counters["fidelity_fail"], time.time() - started), flush=True)
    close_dirty()
    full_run = args.max_images <= 0 and actual_rows == expected_rows
    unfinished = [index for index in shard_arrays]
    if full_run and unfinished:
        raise RuntimeError(
            "存在未完成分片(文件行覆盖不完整?): {}".format(sorted(unfinished)))
    if not full_run and not os.environ.get("ROI_SMOKE_STRICT", ""):
        print("[roi] 冒烟运行:未 finalize 分片 {}(预期行为)".format(
            len(unfinished)), flush=True)

    summary = dict(counters)
    summary["elapsed_seconds"] = round(time.time() - started, 1)
    summary["shards"] = [index for index in range(lo, hi)]
    summary["pack_manifest_sha256"] = pack_manifest_sha
    summary["verifier_sha256"] = top5_manifest["verifier_sha256"]
    summary["fidelity_tol"] = args.fidelity_tol
    if counters["fidelity_fail"] > 0:
        raise RuntimeError("保真检查存在失败候选: {}".format(counters["fidelity_fail"]))
    summary_path = os.path.join(
        args.work_dir, "mine_summary_{:02d}_{:02d}.json".format(lo, hi))
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2), flush=True)
    print("[roi] 完成", flush=True)


if __name__ == "__main__":
    main()

