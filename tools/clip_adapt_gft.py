# -*- coding: utf-8 -*-
"""⑤ E1.5:冻结视觉塔缓存裁框嵌入,自适应文本塔(InfoNCE listwise)重排。

动机:理解类失败占 43.6%,MLP 吃指纹不如让 CLIP 直接比对句-裁框相似度;
全塔微调太贵,只训 RoBERTa 文本塔最后 1 层 + projection(lr 1e-5),
视觉侧冻结 → 裁框嵌入可一次性缓存,训练只动文本(分钟级)。

阶段:
  cache: <split> 候选裁框 -> 冻结 ViT-B/16 嵌入 [K,512] fp16,逐 shard 对齐落盘
  train: 句嵌入(自适应)vs 候选裁框嵌入 cos×100 句内 softmax,正例均匀 CE
  eval : val 挖掘口径 top-1 acc;另与 E2c verifier z 分集成

用法:
  python tools/clip_adapt_gft.py --stage cache --split val
  python tools/clip_adapt_gft.py --stage cache --split train
  python tools/clip_adapt_gft.py --stage train
  python tools/clip_adapt_gft.py --stage eval
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
E2 = "/root/autodl-tmp/rerank_repro/e2"
CLIP_CKPT = os.path.join(REPO, "weights/chinese_clip_vitb16_full.bin")
MERGED = os.path.join(REPO, "workspace/refcoco_merged_rbt3")
IMG_DIR = "/root/autodl-tmp/COCO2017/train2017"
TEXTS = os.path.join(MERGED, "texts.json")
BATCH = 512


def shard_idx(fp):
    return int(re.search(r"_(\d{4})\.pt$", os.path.basename(fp)).group(1))


def stage_cache(args):
    from cn_clip import clip as cnclip
    from PIL import Image
    torch.set_num_threads(8)
    model, pre = cnclip.load_from_name(
        CLIP_CKPT, device="cuda", vision_model_name="ViT-B-16",
        text_model_name="RoBERTa-wwm-ext-base-chinese", input_resolution=224)
    model.eval()
    texts = json.load(open(TEXTS))
    fname = {}
    with open(os.path.join(MERGED, "ref_{}.json".format(args.split))) as f:
        for im in json.load(f)["images"]:
            fname[im["id"]] = im["file_name"]
    t0 = time.time()
    for fp in sorted(glob.glob(os.path.join(
            E2, "{}_shard_*.pt".format(args.split)))):
        si = shard_idx(fp)
        out = os.path.join(
            E2, "{}_cropemb_shard_{:04d}.pt".format(args.split, si))
        if os.path.exists(out):
            continue
        recs = torch.load(fp, weights_only=False)
        cache = {}
        scores = [None] * len(recs)
        buf, pairs = [], []

        def flush():
            if not buf:
                return
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                emb = model.encode_image(torch.stack(buf).cuda())
            emb = F.normalize(emb.float(), dim=-1).cpu().half()
            for (ri, bi), e in zip(pairs, emb):
                scores[ri][bi] = e
            buf.clear(); pairs.clear()

        for ri, r in enumerate(recs):
            K = len(r["labels"])
            scores[ri] = [None] * K
            if K == 0:
                continue
            fn = fname[r["sent_id"]]
            rgb = cache.pop(fn, None)
            if rgb is None:
                img = cv2.imread(os.path.join(IMG_DIR, fn))
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None
            if rgb is not None:
                cache[fn] = rgb
                if len(cache) > 8:
                    cache.pop(next(iter(cache)))
            if rgb is None:
                continue
            ih, iw = rgb.shape[:2]
            W, H = float(r["W"]), float(r["H"])
            for bi, (x1, y1, x2, y2) in enumerate(
                    np.array(r["boxes"], dtype=np.float32).tolist()):
                xa = int(max(0.0, np.floor(min(x1, W))))
                ya = int(max(0.0, np.floor(min(y1, H))))
                xb = int(min(iw, np.ceil(min(max(x2, 0.0), W))))
                yb = int(min(ih, np.ceil(min(max(y2, 0.0), H))))
                if xb - xa < 2 or yb - ya < 2:
                    continue
                buf.append(pre(Image.fromarray(rgb[ya:yb, xa:xb])))
                pairs.append((ri, bi))
            if len(buf) >= BATCH:
                flush()
        flush()
        # 退化裁剪:零向量(cos 恒 0,与 -1 分开 —— 嵌入空间无 -1 分约定)
        emb_rows = []
        for s in scores:
            emb_rows.append(torch.stack([e if e is not None else torch.zeros(512, dtype=torch.float16)
                                         for e in s]) if s else torch.zeros(0, 512, dtype=torch.float16))
        torch.save(emb_rows, out)
        print("[ca] {} 落盘({:.0f}s 累计)".format(out, time.time() - t0), flush=True)
    print("[ca] cache DONE", flush=True)


def load_split(split):
    recs = []
    for fp in sorted(glob.glob(os.path.join(E2, "{}_shard_*.pt".format(split)))):
        recs.extend(torch.load(fp, weights_only=False))
    embs = []
    for fp in sorted(glob.glob(os.path.join(
            E2, "{}_cropemb_shard_*.pt".format(split)))):
        embs.extend(torch.load(fp, weights_only=False))
    assert len(embs) == len(recs), "{}: emb {} != rec {}".format(
        split, len(embs), len(recs))
    return recs, embs


class TextAdapt(torch.nn.Module):
    """cn_clip 文本塔(bert + text_projection);解冻最后 1 层与 projection。"""

    def __init__(self, clip_model):
        super().__init__()
        self.tower = clip_model
        for p in self.tower.parameters():
            p.requires_grad = False
        for lyr in self.tower.bert.encoder.layer[-1:]:  # 第 12 层
            for p in lyr.parameters():
                p.requires_grad = True
        self.tower.text_projection.requires_grad = True

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]


def encode_text(tower, cnclip, sents, device):
    toks = cnclip.tokenize(sents).to(device)
    # fp32 直跑(不用 autocast):bs64 BertLayer fp32 显存/速度可承受,
    # fp16 混合精度在本任务实测 loss->NaN(ep1/ep2 dev 恒等于候选0)
    e = tower.encode_text(toks)
    return F.normalize(e.float(), dim=-1)


def stage_train(args):
    from cn_clip import clip as cnclip
    torch.set_num_threads(8)
    base, _ = cnclip.load_from_name(
        CLIP_CKPT, device="cuda", vision_model_name="ViT-B-16",
        text_model_name="RoBERTa-wwm-ext-base-chinese", input_resolution=224)
    adapt = TextAdapt(base.float()).cuda()  # cn_clip cuda 默认 half,训练须 fp32
    print("[ca] 可训练参数 {:.1f}M".format(
        sum(p.numel() for p in adapt.trainable()) / 1e6), flush=True)
    recs, embs = load_split("train")
    texts = json.load(open(TEXTS))
    sents = [texts[str(r["sent_id"])] for r in recs]
    labs = [torch.from_numpy(np.asarray(r["labels"])).float() for r in recs]
    embs = [e.float() for e in embs]
    rng = np.random.RandomState(0)
    order = rng.permutation(len(recs))
    n_dev = max(1, int(len(recs) * 0.02))
    dev_idx = sorted(order[:n_dev].tolist())
    dev_set = set(dev_idx)
    tr_idx = [i for i in range(len(recs)) if i not in dev_set]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in adapt.tower.named_parameters()
                    if p.requires_grad and "layer.11" in n], "lr": 1e-5},
        {"params": [adapt.tower.text_projection], "lr": 1e-5},
    ], weight_decay=1e-4)
    BS = 64
    iters = (len(tr_idx) // BS + 1) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=iters, eta_min=1e-6)
    for ep in range(1, args.epochs + 1):
        adapt.train()
        # 冻结前缀 eval 化由 autocast+requires_grad 保证,dropout 只在解冻层
        perm = rng.permutation(len(tr_idx))
        tot = nb = 0
        for i in range(0, len(perm), BS):
            idx = [tr_idx[j] for j in perm[i:i + BS]]
            te = encode_text(adapt.tower, cnclip, [sents[s] for s in idx], "cuda")
            ce = 0.0
            for bi, s in enumerate(idx):
                e = embs[s]
                K = e.shape[0]
                if K == 0:
                    continue
                y = labs[s].cuda()
                if y.sum() <= 0:
                    continue
                logits = 100.0 * e.cuda() @ te[bi]
                logp = F.log_softmax(logits, dim=0)
                ce = ce - (logp[y > 0.5].logsumexp(0) - torch.log(y.sum()))
            loss = ce / max(len(idx), 1)
            if not torch.is_tensor(loss):  # 全批无正例:ce 为 python 0.0,无图
                nb += 1
                continue
            if not torch.isfinite(loss):
                nb += 1
                continue  # nan/inf 批直接跳过,不污染参数与统计
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss); nb += 1
        adapt.eval()
        with torch.no_grad():
            ok = n = 0
            for k in range(0, len(dev_idx), 256):
                sub = dev_idx[k:k + 256]
                te = encode_text(adapt.tower, cnclip, [sents[s] for s in sub], "cuda")
                for bi, s in enumerate(sub):
                    e = embs[s]
                    if e.shape[0] == 0 or labs[s].sum() <= 0:
                        continue
                    sc = e.cuda() @ te[bi]
                    if float(labs[s][int(sc.argmax())]) > 0.5:
                        ok += 1
                    n += 1
            print("[ca] ep {}: loss={:.4f} dev cropacc={:.4f}({})".format(
                ep, tot / max(nb, 1), ok / max(n, 1), n), flush=True)
    torch.save({"sd": {k: v for k, v in adapt.tower.state_dict().items()
                       if ("layer.11" in k or "text_projection" in k)}},
               os.path.join(E2, "clip_adapt.pt"))
    print("[ca] 保存 -> clip_adapt.pt", flush=True)


def stage_eval(args):
    from cn_clip import clip as cnclip
    torch.set_num_threads(8)
    base, _ = cnclip.load_from_name(
        CLIP_CKPT, device="cuda", vision_model_name="ViT-B-16",
        text_model_name="RoBERTa-wwm-ext-base-chinese", input_resolution=224)
    recs, embs = load_split("val")
    texts = json.load(open(TEXTS))
    ck = torch.load(os.path.join(E2, "clip_adapt.pt"), map_location="cpu",
                    weights_only=False)
    msg = base.load_state_dict(ck["sd"], strict=False)
    base = base.float().cuda().eval()
    n = ok_det = ok = n_pos = 0
    with torch.no_grad():
        for k in range(0, len(recs), 256):
            sub = list(range(k, min(k + 256, len(recs))))
            te = encode_text(base, cnclip, [texts[str(recs[s]["sent_id"])]
                                            for s in sub], "cuda")
            for bi, s in enumerate(sub):
                r = recs[s]
                K = len(r["labels"])
                if K == 0:
                    n += 1
                    continue
                e = embs[s]
                sc = (e.float().cuda() @ te[bi]).cpu()
                j = int(sc.argmax())
                ok += int(float(r["labels"][j]) > 0.5)
                jd = int(np.asarray(r["det_s"], dtype=np.float32).argmax())
                ok_det += int(float(r["labels"][jd]) > 0.5)
                n += 1
    print("[ca] eval: 纯 det={:.4f} | clip_adapt={:.4f} ({}/{})".format(
        ok_det / n, ok / n, ok, n), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cache", "train", "eval"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    if a.stage == "cache":
        stage_cache(a)
    elif a.stage == "train":
        stage_train(a)
    else:
        stage_eval(a)


if __name__ == "__main__":
    main()
