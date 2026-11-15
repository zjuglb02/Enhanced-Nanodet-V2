# -*- coding: utf-8 -*-
"""E 线复现:可学习二段校验头(候选重排 verifier)—— 训练 + 应用一体脚本。

逐字移植自他机 workspace/rerank_e2/verifier.py(见 /root/关键文件/关键脚本.txt),
仅换:shard/ckpt/result 全部落 --out-dir;锚点基数 0.6889(他机 ft12 soup)
→ 0.6752(我们 §20 soup ep10-12 全量 val acc@0.5),--base 可调。

特征(每候选,拼接顺序固定为 [RoI-256 | text-1024 | geom-6 | det-1] = 1289 维,
--clip 再拼 E1 CLIP 裁框余弦分为第 1290 维):
  RoI:  FPN P3-P6 分层 RoIAlign 7×7 均值池化(来自 mine_feats_gft.py)
  text: 检测器文本塔 pooled(句级,句内共享)
  geom: 原图归一化坐标 x1,y1,x2,y2,w,h(显式位置 —— 攻"左/右"方位词)
  det:  检测器 sigmoid 分
标签:IoU(box, GT)>=0.5(与评测口径一致)
损失:listwise CE(句内 softmax,多正例均匀目标)+ 0.3 × BCE(全候选,校准)
冻结检测器,只训本头(MLP ~0.8M);输入按 train 统计标准化。

用法:
  python tools/verifier_gft.py --train                 # train_shard_*.pt → verifier.pt
  python tools/verifier_gft.py --train --epochs 6 --lr 2e-4
  python tools/verifier_gft.py --apply                 # val_shard_*.pt + verifier.pt → α 扫描
  python tools/verifier_gft.py --train --clip --epochs 8 --out verifier_e2c_ep8.pt \
      --save-every           # E2c:加 epoch(新 --out,勿覆盖当前最佳 verifier.pt)
  python tools/verifier_gft.py --apply --ckpt verifier_e2c_ep8.pt
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = "/root/autodl-tmp/rerank_repro/e2"  # 默认产物目录(shard/ckpt/结果)
DIM_ROI, DIM_TEXT, DIM_GEOM, DIM_DET = 256, 1024, 6, 1
DIM_IN = DIM_ROI + DIM_TEXT + DIM_GEOM + DIM_DET
BASE = 0.6752  # 我们 soup ep10-12 全量 val acc@0.5(他机原版 0.6889)
USE_CLIP = False  # --clip:拼入 CLIP 裁框余弦分为第 1290 维(mine_clip_gft.py 产物)


def load_shards(split, out_dir):
    files = sorted(glob.glob(os.path.join(
        out_dir, "{}_shard_*.pt".format(split))))
    assert files, "未找到 {} 的 shard(先跑 mine_feats_gft.py --split {})".format(
        split, split)
    recs = []
    for fp in files:
        recs.extend(torch.load(fp, weights_only=False))
    print("[v] {}: {} shards, {} 句".format(split, len(files), len(recs)))
    if USE_CLIP:  # 拼裁框 CLIP 分(与 base shard 同编号同序,逐句对齐)
        cfiles = sorted(glob.glob(os.path.join(
            out_dir, "{}_clip_shard_*.pt".format(split))))
        assert len(cfiles) == len(files), \
            "clip shard({})与 base shard({})数不一致".format(len(cfiles), len(files))
        clists = []
        for fp in cfiles:
            clists.extend(torch.load(fp, weights_only=False))
        assert len(clists) == len(recs), "clip 句数({})与 base({})不一致".format(
            len(clists), len(recs))
        for r, c in zip(recs, clists):
            K = len(r["labels"])
            c = [float(v) for v in c[:K]]
            r["clip"] = np.array(c + [-1.0] * (K - len(c)), dtype=np.float16)
        print("[v] 已拼入 CLIP 分(第 {} 维)".format(DIM_IN + 1))
    return recs


def _t(x):
    """numpy/torch 统一为 torch(shard 里 boxes/det_s/labels 是 numpy)。"""
    return torch.from_numpy(x) if isinstance(x, np.ndarray) else x


def build_arrays(recs):
    """扁平化:每候选一行 roi/geom/det/lab;text 句级;spans 记句边界。"""
    roi, geom, det, lab = [], [], [], []
    clp = []
    text, spans = [], []
    n_cand = 0  # 候选行游标(base 增量维护,避免每句对 roi 全列重求和 O(n²))
    for r in recs:
        K = len(r["labels"])
        if K == 0 or r.get("roi") is None:
            spans.append((-1, -1))
            text.append(r["text"])
            continue
        b = _t(r["boxes"]).float()
        W, H = float(r["W"]), float(r["H"])
        g = torch.stack([b[:, 0] / W, b[:, 1] / H, b[:, 2] / W, b[:, 3] / H,
                         (b[:, 2] - b[:, 0]) / W, (b[:, 3] - b[:, 1]) / H], dim=1)
        base = n_cand
        n_cand += K
        roi.append(_t(r["roi"]).float())
        geom.append(g)
        det.append(_t(r["det_s"]).float())
        lab.append(_t(r["labels"]).float())
        if USE_CLIP:
            clp.append(_t(r["clip"]).float())
        text.append(r["text"])
        spans.append((base, base + K))
    roi = torch.cat(roi) if roi else torch.zeros(0, DIM_ROI)
    geom = torch.cat(geom) if geom else torch.zeros(0, DIM_GEOM)
    det = torch.cat(det) if det else torch.zeros(0)
    lab = torch.cat(lab) if lab else torch.zeros(0)
    clp = torch.cat(clp) if clp else torch.zeros(0)
    text = torch.stack(text)
    return roi, geom, det, lab, text, spans, clp


class Verifier(nn.Module):
    def __init__(self, dim_in=DIM_IN, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1))
        # 标准化缓冲,顺序同特征拼接:[roi | text | geom | det]
        self.register_buffer("mu", torch.zeros(dim_in))
        self.register_buffer("sd", torch.ones(dim_in))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd).squeeze(-1)


def batch_feats(idx_sent, roi, geom, det, text, spans, clp=None):
    """按句索引拼 batch 特征 [Ncand, DIM](CPU);返回 (xs, [(sent, a, b)])。"""
    xs, ns = [], []
    for s in idx_sent:
        a, b = spans[s]
        if a < 0:
            continue
        K = b - a
        f = torch.cat([roi[a:b], text[s].expand(K, DIM_TEXT),
                       geom[a:b], det[a:b].unsqueeze(1)], dim=1)
        if clp is not None and clp.numel() > 0:
            f = torch.cat([f, clp[a:b].unsqueeze(1)], dim=1)
        xs.append(f)
        ns.append((s, a, b))
    if not xs:
        return None, []
    return torch.cat(xs), ns


def score_all(model, idx, roi, geom, det, text, spans, clp=None):
    """逐句 verifier 分数 {sent: tensor[K]}。"""
    model.eval()
    vscores = {}
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            xs, ns = batch_feats(idx[i:i + 512], roi, geom, det, text, spans, clp)
            if not ns:
                continue
            logits = model(xs.cuda()).float().cpu()
            pos = 0
            for (s, a, b) in ns:
                vscores[s] = logits[pos:pos + (b - a)]
                pos += b - a
    return vscores


def sweep(det_lab_spans_n, vscores, base=BASE, idx=None):
    """纯 det / 纯 verifier / znorm α 融合 top-1 acc。idx 限定评估句域
    (训练期传开发句;默认全量 = apply)。分母 = len(idx),无候选句记失败
    (与评测口径一致)。"""
    det, lab, spans, n = det_lab_spans_n
    if idx is None:
        idx = range(n)

    def acc(fn):
        ok = 0
        for s in idx:
            a, b = spans[s]
            if a < 0:
                continue
            if float(lab[a + int(fn(s).argmax())]) > 0.5:
                ok += 1
        return ok / max(len(idx), 1)

    a_det = acc(lambda s: det[spans[s][0]:spans[s][1]])
    a_v = acc(lambda s: vscores[s])
    rows, best = [], (-1.0, None)
    for al in np.arange(0.0, 1.0001, 0.05):
        def fn(s, al=al):
            a, b = spans[s]
            d, v = det[a:b], vscores[s]
            dz = (d - d.mean()) / (d.std() + 1e-8)
            vz = (v - v.mean()) / (v.std() + 1e-8)
            return al * dz + (1 - al) * vz
        accv = acc(fn)
        rows.append((round(float(al), 2), accv))
        if accv > best[0]:
            best = (accv, round(float(al), 2))
    return a_det, a_v, rows, best


def do_train(args):
    dev = "cuda"
    recs = load_shards("train", args.out_dir)
    rng = np.random.RandomState(0)
    order = rng.permutation(len(recs))
    n_dev = max(1, int(len(recs) * 0.02))
    dev_idx = sorted(order[:n_dev].tolist())
    dev_set = set(dev_idx)
    tr_idx = [i for i in range(len(recs)) if i not in dev_set]

    roi, geom, det, lab, text, spans, clp = build_arrays(recs)
    print("[v] 候选总数 {} | 训练句 {} | 开发句 {}".format(
        len(lab), len(tr_idx), len(dev_idx)))

    model = Verifier(dim_in=DIM_IN + (1 if USE_CLIP else 0)).to(dev)
    with torch.no_grad():  # 标准化统计,顺序 [roi | text | geom | det(+)clip]
        mu = torch.cat([roi.mean(0), text.float().mean(0),
                        geom.mean(0), det.mean(())[None]])
        sd = torch.cat([roi.std(0), text.float().std(0),
                        geom.std(0), det.std(())[None]]).clamp_min(1e-6)
        if USE_CLIP:
            mu = torch.cat([mu, clp.mean(())[None]])
            sd = torch.cat([sd, clp.std(())[None]])
        model.mu.copy_(mu.to(dev))
        model.sd.copy_(sd.to(dev))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    iters = (len(tr_idx) // args.bs + 1) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_idx))
        tot = tot_ce = tot_bce = 0.0
        nb = 0
        for i in range(0, len(perm), args.bs):
            idx = [tr_idx[j] for j in perm[i:i + args.bs]]
            xs, ns = batch_feats(idx, roi, geom, det, text, spans, clp)
            if not ns:
                continue
            logits = model(xs.to(dev))
            ce, bce, cnt = 0.0, 0.0, 0
            pos = 0
            for (s, a, b) in ns:
                k = b - a
                lg = logits[pos:pos + k]
                y = lab[a:b].to(dev)
                if y.sum() > 0:  # listwise:正例均匀目标
                    logp = F.log_softmax(lg, dim=0)
                    ce = ce + -(logp[y > 0.5].logsumexp(0) - torch.log(y.sum()))
                bce = bce + F.binary_cross_entropy_with_logits(lg, y, reduction="sum")
                cnt += k
                pos += k
            loss = ce / len(ns) + 0.3 * bce / max(cnt, 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            tot_ce += float(ce) / max(len(ns), 1)
            tot_bce += float(bce) / max(cnt, 1)
            nb += 1
        vscores = score_all(model, dev_idx, roi, geom, det, text, spans, clp)
        a_det, a_v, rows, best = sweep((det, lab, spans, len(recs)), vscores,
                                       base=args.base, idx=dev_idx)
        print("[v] ep {}: loss={:.4f}(ce {:.4f} bce {:.4f}) | dev det={:.4f} "
              "verifier={:.4f} 融合={:.4f}(α={}) | {:.0f}s".format(
                  ep, tot / max(nb, 1), tot_ce / max(nb, 1), tot_bce / max(nb, 1),
                  a_det, a_v, best[0], best[1], time.time() - t0), flush=True)
        if args.save_every:  # 每 epoch 快照(dev 曲线选点用)
            torch.save({"state_dict": model.state_dict(),
                        "mu": model.mu.cpu(), "sd": model.sd.cpu()},
                       os.path.join(args.out_dir, "verifier_ep{}.pt".format(ep)))
    torch.save({"state_dict": model.state_dict(),
                "mu": model.mu.cpu(), "sd": model.sd.cpu()},
               os.path.join(args.out_dir, args.out))
    print("[v] 保存 -> {}".format(os.path.join(args.out_dir, args.out)))


def do_apply(args):
    recs = load_shards("val", args.out_dir)
    roi, geom, det, lab, text, spans, clp = build_arrays(recs)
    model = Verifier(dim_in=DIM_IN + (1 if USE_CLIP else 0)).cuda()
    ck = torch.load(os.path.join(args.out_dir, args.ckpt), weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    vscores = score_all(model, list(range(len(recs))),
                        roi, geom, det, text, spans, clp)
    a_det, a_v, rows, best = sweep((det, lab, spans, len(recs)), vscores,
                                   base=args.base)
    lines = ["[apply] 纯 det      = {:.4f}(挖掘口径,应复现 {:.4f})".format(
                 a_det, args.base),
             "[apply] 纯 verifier = {:.4f}".format(a_v)]
    for al, accv in rows:
        lines.append("[apply]   znorm α={:.2f} acc={:.4f} ({:+.2f}pp)".format(
            al, accv, (accv - args.base) * 100))
    lines.append("[apply] 最优 α={} → acc={:.4f} ({:+.2f}pp)".format(
        best[1], best[0], (best[0] - args.base) * 100))
    out = "\n".join(lines)
    print(out)
    res_name = "apply_results.txt" if args.ckpt == "verifier.pt" \
        else "apply_results_{}.txt".format(os.path.splitext(args.ckpt)[0])
    with open(os.path.join(args.out_dir, res_name), "w") as f:
        f.write(out + "\n")
    print("[apply] 结果 -> {}".format(res_name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--clip", action="store_true",
                    help="拼入 CLIP 裁框余弦分为第 1290 维;"
                         "需 mine_clip_gft.py 产物 <split>_clip_shard_*.pt")
    ap.add_argument("--out", default="verifier.pt",
                    help="训练保存路径(默认 verifier.pt;新扫描请换名,勿覆盖当前最佳)")
    ap.add_argument("--save-every", action="store_true",
                    help="每 epoch 额外存 verifier_ep<k>.pt(dev 曲线选点用)")
    ap.add_argument("--ckpt", default="verifier.pt",
                    help="--apply 加载的 checkpoint(默认 verifier.pt)")
    ap.add_argument("--base", type=float, default=BASE,
                    help="对照锚点(纯 det 全量 val acc@0.5)")
    ap.add_argument("--out-dir", default=HERE)
    args = ap.parse_args()
    global USE_CLIP
    USE_CLIP = args.clip
    os.makedirs(args.out_dir, exist_ok=True)
    if args.train:
        do_train(args)
    if args.apply:
        do_apply(args)


if __name__ == "__main__":
    main()
