# -*- coding: utf-8 -*-
"""E 线复现:为候选 shard 补冻结 Chinese-CLIP 裁框分(E1 信号入特征)。

逐字移植自他机 workspace/rerank_e2/mine_clip.py(见 /root/关键文件/关键脚本.txt),
仅换本机路径;--from-e1(从 E1 dump 对齐合并)删去 —— 本机无 E1 dump,val
直接 GPU 实挖(仅 1.08 万句,数分钟)。

对 <split>_shard_XXXX.pt 的每句每候选(原图坐标框)从原图裁剪 → 冻结 CLIP
视觉塔;原句 → 文本塔;逐框余弦 → <split>_clip_shard_XXXX.pt(逐句对齐的
fp16 [K],退化裁剪/缺图记 -1)。与他机 E2 同权重成对塔(ViT-B/16 + 12 层
rbt-base,同 preprocess),打分口径与 rerank_clip.py 一致。
分片幂等;--range lo:hi 为 shard 区间(左闭右开),多进程多卡分工。

用法:
  python tools/mine_clip_gft.py --split val
  python tools/mine_clip_gft.py --split train
"""
import argparse
import contextlib
import glob
import json
import os
import re
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
IMG_DIR = "/root/autodl-tmp/COCO2017/train2017"
CLIP_CKPT = os.path.join(REPO, "weights/chinese_clip_vitb16_full.bin")
MERGED = os.path.join(REPO, "workspace/refcoco_merged_rbt3")
TEXTS = os.path.join(MERGED, "texts.json")
REF_JSON = {"train": os.path.join(MERGED, "ref_train.json"),
            "val": os.path.join(MERGED, "ref_val.json")}
OUT_DIR = "/root/autodl-tmp/rerank_repro/e2"
BATCH = 512


def shard_idx(fp):
    return int(re.search(r"_(\d{4})\.pt$", os.path.basename(fp)).group(1))


def mine_split(args):
    from cn_clip import clip as cnclip
    from PIL import Image

    torch.set_num_threads(8)  # 默认全核会与 dataloader 等互相踩踏
    device = args.device

    def amp():
        if str(device).startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    model, preprocess = cnclip.load_from_name(
        args.clip_ckpt, device=device, vision_model_name="ViT-B-16",
        text_model_name="RoBERTa-wwm-ext-base-chinese", input_resolution=224)
    # 半精度用 autocast(权重保持 fp32):cn_clip 视觉塔 LayerNorm 硬编码
    # x.type(float32),model.half() 会 Float/Half 崩;autocast 下
    # LayerNorm/softmax 自动走 fp32、矩阵乘走 fp16 tensor core。
    model.eval()

    texts = json.load(open(os.path.join(args.data_dir, "texts.json")))
    fname = {}
    ref_json = os.path.join(args.data_dir, "ref_{}.json".format(args.split))
    with open(ref_json) as f:
        for im in json.load(f)["images"]:
            fname[im["id"]] = im["file_name"]

    lo, hi = (int(x) for x in args.range.split(":"))
    t0 = time.time()
    n_sent = n_crop = 0
    for fp in sorted(glob.glob(os.path.join(
            args.out_dir, "{}_shard_*.pt".format(args.split)))):
        si = shard_idx(fp)
        out = os.path.join(
            args.out_dir, "{}_clip_shard_{:04d}.pt".format(args.split, si))
        if not (lo <= si < hi) or os.path.exists(out):
            continue
        recs = torch.load(fp, weights_only=False)

        # 句文本塔嵌入:每句一次(shard 内按 256 句一批)
        temb = []
        with torch.no_grad(), amp():
            for i in range(0, len(recs), 256):
                sents = [texts[str(r["sent_id"])] for r in recs[i:i + 256]]
                toks = cnclip.tokenize(sents).to(device)
                temb.append(F.normalize(
                    model.encode_text(toks).float(), dim=-1).cpu())
        temb = torch.cat(temb)

        cache = {}  # file_name -> rgb;相邻句常同图,小 LRU 即可
        scores = [None] * len(recs)
        buf, pairs = [], []

        def flush():
            if not buf:
                return
            with torch.no_grad(), amp():
                x = torch.stack(buf).to(device)
                emb = model.encode_image(x)
            emb = F.normalize(emb.float(), dim=-1).cpu()
            for (ri, bi), e in zip(pairs, emb):
                scores[ri][bi] = float(e @ temb[ri])
            buf.clear()
            pairs.clear()

        for ri, r in enumerate(recs):
            K = len(r["labels"])
            scores[ri] = [-1.0] * K
            if K == 0:
                continue
            fn = fname[r["sent_id"]]
            rgb = cache.pop(fn, None)
            if rgb is None:
                img = cv2.imread(os.path.join(args.img_dir, fn))
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None
            if rgb is not None:
                cache[fn] = rgb
                if len(cache) > 8:
                    cache.pop(next(iter(cache)))
            if rgb is not None:
                ih, iw = rgb.shape[:2]
                W, H = float(r["W"]), float(r["H"])
                for bi, (x1, y1, x2, y2) in enumerate(
                        np.array(r["boxes"], dtype=np.float32).tolist()):
                    xa = int(max(0.0, np.floor(min(x1, W))))
                    ya = int(max(0.0, np.floor(min(y1, H))))
                    xb = int(min(iw, np.ceil(min(max(x2, 0.0), W))))
                    yb = int(min(ih, np.ceil(min(max(y2, 0.0), H))))
                    if xb - xa < 2 or yb - ya < 2:
                        continue  # 退化裁剪保持 -1
                    buf.append(preprocess(Image.fromarray(rgb[ya:yb, xa:xb])))
                    pairs.append((ri, bi))
            if len(buf) >= args.batch_size:
                flush()
            if (ri + 1) % 1000 == 0:
                print("[mc] p{} shard {:04d} 进度 {}/{} ({:.0f}s 累计)".format(
                    os.getpid(), si, ri + 1, len(recs), time.time() - t0),
                    flush=True)
        flush()
        torch.save([np.array(s, dtype=np.float16) for s in scores], out)
        n_sent += len(recs)
        n_crop += sum(len(s) for s in scores)
        print("[mc] {} 落盘({:.0f}s 累计)".format(out, time.time() - t0), flush=True)
    print("[mc] DONE: range {} | {} 句 {} 框,耗时 {:.1f} min".format(
        args.range, n_sent, n_crop, (time.time() - t0) / 60), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--range", default="0:9999")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--data-dir", default=MERGED,
                    help="含 ref_<split>.json 与 texts.json 的数据目录")
    ap.add_argument("--img-dir", default=IMG_DIR, help="COCO 图像目录或统一图池")
    ap.add_argument("--clip-ckpt", default=CLIP_CKPT)
    ap.add_argument("--device", default="cuda", help="cuda / cuda:0 / cpu(仅小规模冒烟)")
    ap.add_argument("--batch-size", type=int, default=BATCH)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mine_split(args)


if __name__ == "__main__":
    main()
