# -*- coding: utf-8 -*-
"""Verify all mined top-5 RoI token shards against the frozen train pack."""

import argparse
import glob
import json
import os
import time

import numpy as np

from boxreg_set_gft import atomic_json, sha256_file

SHARD_ROWS = 5000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--pack-dir", required=True)
    parser.add_argument("--pack-prefix", default="train")
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()
    shard_dir = os.path.join(args.work_dir, "shards")
    top5 = np.load(os.path.join(args.work_dir, "top5", "v4_top5.npy"), mmap_mode="r")
    expected_counts = np.load(os.path.join(
        args.work_dir, "top5", "v4_top5_counts.npy"), mmap_mode="r")
    x = np.load(os.path.join(args.pack_dir, args.pack_prefix + "_set_x.npy"), mmap_mode="r")
    total = len(top5)
    shard_count = (total + SHARD_ROWS - 1) // SHARD_ROWS
    done = sorted(glob.glob(os.path.join(shard_dir, ".done_*")))
    if len(done) != shard_count:
        raise RuntimeError("完整分片数 {}/{}".format(len(done), shard_count))
    started = time.time()
    with open(os.path.join(args.work_dir, "top5", "manifest.json")) as handle:
        top5_manifest = json.load(handle)
    result = {
        "sentences": 0, "candidates": 0, "empty_rows": 0,
        "valid_count_mismatch": 0, "fidelity_failures": 0,
        "max_relative_l2": 0.0, "max_abs_channel_diff": 0.0,
        "min_cosine": 1.0, "tolerance": args.tolerance,
        "shards": shard_count,
        "pack_manifest_sha256": sha256_file(os.path.join(
            args.pack_dir, args.pack_prefix + "_set_manifest.json")),
        "verifier_sha256": top5_manifest["verifier_sha256"],
        "examples": [],
    }
    for index in range(shard_count):
        base = index * SHARD_ROWS
        tokens = np.load(os.path.join(
            shard_dir, "roi_maps_shard_{:04d}.npy".format(index)), mmap_mode="r")
        valid = np.load(os.path.join(
            shard_dir, "roi_maps_shard_{:04d}.valid.npy".format(index)), mmap_mode="r")
        for start in range(0, len(valid), 500):
            stop = min(start + 500, len(valid))
            counts = np.asarray(valid[start:stop]).astype(np.int64)
            expected = np.asarray(expected_counts[base + start:base + stop]).astype(np.int64)
            result["valid_count_mismatch"] += int((counts != expected).sum())
            if not counts.any():
                continue
            means = np.asarray(tokens[start:stop], dtype=np.float32).mean(axis=2)
            for local in range(stop - start):
                count = int(counts[local])
                row = base + start + local
                result["sentences"] += 1
                if count == 0:
                    result["empty_rows"] += 1
                    continue
                result["candidates"] += count
                columns = np.asarray(top5[row, :count]).astype(np.int64)
                stored = np.asarray(x[row], dtype=np.float32)[columns, :256]
                fresh = means[local, :count]
                difference = fresh - stored
                fresh_norm = np.linalg.norm(fresh, axis=1)
                stored_norm = np.linalg.norm(stored, axis=1)
                relative = np.linalg.norm(difference, axis=1) / np.maximum(stored_norm, 1e-6)
                cosine = (fresh * stored).sum(axis=1) / np.maximum(
                    fresh_norm * stored_norm, 1e-9)
                absolute = np.abs(difference).max(axis=1)
                result["max_relative_l2"] = max(result["max_relative_l2"], float(relative.max()))
                result["max_abs_channel_diff"] = max(result["max_abs_channel_diff"], float(absolute.max()))
                result["min_cosine"] = min(result["min_cosine"], float(cosine.min()))
                for slot in np.nonzero(relative >= args.tolerance)[0]:
                    result["fidelity_failures"] += 1
                    if len(result["examples"]) < 20:
                        result["examples"].append({
                            "row": int(row), "slot": int(slot),
                            "candidate": int(columns[slot]),
                            "relative_l2": float(relative[slot]),
                            "cosine": float(cosine[slot]),
                            "max_abs": float(absolute[slot]),
                        })
        print("[verify] shard {}/{} | rows {} candidates {} failures {} | {:.0f}s".format(
            index + 1, shard_count, result["sentences"], result["candidates"],
            result["fidelity_failures"], time.time() - started), flush=True)
    result["elapsed_seconds"] = round(time.time() - started, 1)
    result["passed"] = bool(
        result["sentences"] == total and result["valid_count_mismatch"] == 0
        and result["fidelity_failures"] == 0)
    atomic_json(os.path.join(args.work_dir, "verification.json"), result)
    print(json.dumps({key: value for key, value in result.items() if key != "examples"},
                     indent=2), flush=True)
    if not result["passed"]:
        raise RuntimeError("token 全量校验失败")


if __name__ == "__main__":
    main()

