# -*- coding: utf-8 -*-
"""从 K30 soup 的 FT RBT3 提取 token contextual states,按候选 shard 对齐落盘。

只做文本前向,不跑图像/检测器。输出每条记录:
  {sent_id, states: fp16[L,768], mask: bool[L]}
默认输入 <split>_shard_XXXX.pt,输出 <split>_text_shard_XXXX.pt;分片幂等。
"""
import argparse
import copy
import glob
import json
import os
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanodet_text  # noqa: F401,E402 注册 build_model 补丁
from nanodet.model.arch import build_model  # noqa: E402
from nanodet.util import cfg, load_config  # noqa: E402
from test_refcoco import load_checkpoint_weights  # noqa: E402


def shard_index(path):
    match = re.search(r"_(\d{4})\.pt$", os.path.basename(path))
    if not match:
        raise ValueError("无法解析 shard 编号: {}".format(path))
    return int(match.group(1))


def build_encoder(args):
    load_config(cfg, args.config)
    model_cfg = copy.deepcopy(cfg.model)
    is_ft = model_cfg.arch.get("name") == "NanoDetTextFT"
    assert is_ft, "文本状态侧车必须使用 NanoDetTextFT + K30 soup"
    model_cfg.arch.pop("class_names", None)
    model_cfg.arch.pop("templates", None)
    if args.checkpoint_text_init:
        enc_cfg = model_cfg.arch.setdefault("text_encoder", {})
        enc_cfg["ckpt_path"] = None
        enc_cfg["allow_checkpoint_init"] = True
    model = build_model(model_cfg)
    load_checkpoint_weights(model, args.model, "raw")
    return model.to(args.device).eval().text_encoder


def mine(args):
    encoder = build_encoder(args)
    with open(os.path.join(args.data_dir, "texts.json")) as f:
        texts = json.load(f)
    pattern = os.path.join(
        args.shard_dir, "{}{}_shard_*.pt".format(args.prefix, args.split))
    files = sorted(glob.glob(pattern))
    assert files, "未找到候选分片: {}".format(pattern)
    lo, hi = (int(x) for x in args.range.split(":"))
    t0 = time.time()
    n_done = 0
    for fp in files:
        si = shard_index(fp)
        if not (lo <= si < hi):
            continue
        out = os.path.join(
            args.out_dir, "{}{}_text_shard_{:04d}.pt".format(
                args.prefix, args.split, si))
        if os.path.exists(out):
            print("[text] 跳过已存在 {}".format(out), flush=True)
            continue
        recs = torch.load(fp, map_location="cpu", weights_only=False)
        buf, max_pooled_diff = [], 0.0
        for start in range(0, len(recs), args.batch_size):
            chunk = recs[start:start + args.batch_size]
            sents = []
            for r in chunk:
                sid = str(r["sent_id"])
                assert sid in texts, "texts.json 缺 sent_id {}".format(sid)
                sents.append(texts[sid])
            with torch.no_grad():
                pooled, states, mask = encoder.embed_texts_with_states(sents)
            pooled = pooled.detach().float().cpu()
            states = states.detach().half().cpu()
            mask = mask.detach().bool().cpu()
            for j, r in enumerate(chunk):
                if "text" in r and r["text"] is not None:
                    old = torch.as_tensor(r["text"]).float().cpu()
                    diff = float((pooled[j] - old).abs().max())
                    max_pooled_diff = max(max_pooled_diff, diff)
                    assert diff <= args.pooled_atol, (
                        "pooled 文本向量与候选分片不一致: sent_id={} diff={}".format(
                            r["sent_id"], diff))
                assert int(mask[j].sum()) >= 2, "全 PAD 文本: {}".format(r["sent_id"])
                buf.append(dict(sent_id=r["sent_id"], states=states[j], mask=mask[j]))
            n_done += len(chunk)
            print("[text] shard {:04d} {}/{} | 累计 {} 句 | {:.0f}s".format(
                si, min(start + args.batch_size, len(recs)), len(recs),
                n_done, time.time() - t0), flush=True)
        assert len(buf) == len(recs)
        assert [r["sent_id"] for r in buf] == [r["sent_id"] for r in recs]
        torch.save(buf, out)
        print("[text] 落盘 {} | pooled max diff {:.6g}".format(
            out, max_pooled_diff), flush=True)
    print("[text] DONE: {} 句,耗时 {:.1f} min".format(
        n_done, (time.time() - t0) / 60), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="K30 soup detector checkpoint")
    ap.add_argument("--data-dir", required=True, help="含 texts.json 的数据目录")
    ap.add_argument("--shard-dir", required=True, help="候选 base shard 目录")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="", help="小样本分片前缀,如 smoke_")
    ap.add_argument("--range", default="0:9999", help="shard 区间 lo:hi")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda", help="cuda / cuda:0 / cpu")
    ap.add_argument("--checkpoint-text-init", action="store_true")
    ap.add_argument("--pooled-atol", type=float, default=0.02,
                    help="允许的设备/fp16 噪声;更大差异通常意味着权重或文本错位")
    args = ap.parse_args()
    assert args.batch_size > 0
    os.makedirs(args.out_dir, exist_ok=True)
    mine(args)


if __name__ == "__main__":
    main()

