# -*- coding: utf-8 -*-
"""E 线复现 · 二段校验头(自研,规格源自他机 ROADMAP/REPORT,本机同构重建)。

候选特征(每候选 2056 维):[roi 1024 | text 1024(句级复制)| geom 6 | det 1 | clip 1]
头:MLP 2056->512->512->1,Dropout 0.1,按 train 候选统计标准化。
损失:listwise CE(句内 softmax,多正例均匀目标;无正例句全均匀)+ 0.3×BCE。
协议:AdamW 2e-4 cosine 8ep bs≈256 候选,dev = train 内 2% 句(种子固定);
     正式口径 = 纯 verifier(α=0),零 val 选择;α 扫描仅作诊断输出。
内存策略:磁盘分部存储(text 仅句级),训练批内拼装,避免 6.4M×2056 fp32 全展开。

    python tools/verifier_repro.py --train \
        --train-dir workspace/rerank_repro/train --val-dir workspace/rerank_repro/val \
        --out workspace/rerank_repro/verifier_e8.pt --device cuda:2
    python tools/verifier_repro.py --eval --ckpt <pt> \
        --val-dir workspace/rerank_repro/val --device cuda:2
"""

import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GEO_N = 6
ROI_N = 1024
TXT_N = 1024
DIM = ROI_N + TXT_N + GEO_N + 2  # roi|text|geom|det|clip


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--train-dir")
    p.add_argument("--val-dir")
    p.add_argument("--ckpt")
    p.add_argument("--out", default="workspace/rerank_repro/verifier.pt")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-cand", type=int, default=256)
    p.add_argument("--dev-frac", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:2")
    return p.parse_args()


def load_parts(shard_dir):
    """读全部 shard -> 分部数组(dict,磁盘布局),全局句 id 跨 shard 连续。

    roi [C,1024] fp16 | text [S,1024] fp16 | geom [C,6] f32 | det/clip [C] f32
    labels [C] f32 | grow [C] int64(候选->全局句)| S 总句数 | nsent-group 索引数组
    """
    paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz")))
    assert paths, "无 shard: " + shard_dir
    t0 = time.time()
    roi, geom, det, clip, labels, grow = [], [], [], [], [], []
    text, sids = [], []
    base = 0
    for pth in paths:
        z = np.load(pth)
        C = len(z["sent_row"])
        roi.append(z["roi"])
        det.append(z["det"].astype(np.float32))
        clip.append(z["clip"].astype(np.float32))
        labels.append(z["labels"].astype(np.float32))
        grow.append(z["sent_row"].astype(np.int64) + base)
        # geom
        b = z["boxes"]
        sw = z["img_w"].astype(np.float32)[z["sent_row"]]
        sh = z["img_h"].astype(np.float32)[z["sent_row"]]
        g = np.stack([b[:, 0] / sw, b[:, 1] / sh, b[:, 2] / sw,
                      b[:, 3] / sh, (b[:, 2] - b[:, 0]) / sw,
                      (b[:, 3] - b[:, 1]) / sh], axis=1).astype(np.float32)
        geom.append(g)
        text.append(z["text_emb"])
        sids.append(z["sent_ids"])
        base += len(z["sent_ids"])
    out = dict(
        roi=np.concatenate(roi, 0), geom=np.concatenate(geom, 0),
        det=np.concatenate(det, 0), clip=np.concatenate(clip, 0),
        labels=np.concatenate(labels, 0), grow=np.concatenate(grow, 0),
        text=np.concatenate(text, 0), sids=np.concatenate(sids, 0))
    C = len(out["grow"])
    order = np.argsort(out["grow"], kind="stable")
    for k in ("roi", "geom", "det", "clip", "labels", "grow"):
        out[k] = out[k][order]
    uniq, gstart, gcount = np.unique(out["grow"], return_index=True,
                                     return_counts=True)
    # 分组按 grow 排序后连续;gstart 重排为句序索引句->候选段
    sent2grp = {int(u): i for i, u in enumerate(uniq)}
    out["gstart"] = gstart.astype(np.int64)
    out["gcount"] = gcount.astype(np.int64)
    out["sent2grp"] = [sent2grp.get(i, -1) for i in range(base)]
    print("[verifier] {} shards -> {} cands / {} sents ({:.0f}s)".format(
        len(paths), C, base, time.time() - t0), flush=True)
    return out


def col_stats(parts, sel=None):
    """分部列统计 -> mean/std [DIM](concat 各部分独立同列)。"""
    def ms(a):
        if sel is None:
            return a.mean(0), a.std(0) + 1e-6
        return a[sel].mean(0), a[sel].std(0) + 1e-6
    rm, rs = ms(parts["roi"].astype(np.float32))
    tm, ts = ms(parts["text"].astype(np.float32)[parts["grow"]])
    gm, gs = ms(parts["geom"])
    dm, ds = ms(parts["det"][:, None])
    cm, cs = ms(parts["clip"][:, None])
    return (np.concatenate([rm, tm, gm, dm, cm]),
            np.concatenate([rs, ts, gs, ds, cs]))


def assemble(parts, sel, mean, std, device):
    """sel 候选索引 -> [n,DIM] 标准化 fp32 张量(批内拼装)。"""
    x = np.concatenate([
        parts["roi"][sel].astype(np.float32),
        parts["text"][parts["grow"][sel]].astype(np.float32),
        parts["geom"][sel],
        parts["det"][sel][:, None],
        parts["clip"][sel][:, None],
    ], axis=1)
    x = (x - mean) / std
    return torch.from_numpy(x).to(device)


class Verifier(nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(512, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def listwise_loss(logits, labels, gstart, gcount):
    """logits/labels [C];句内 softmax CE(多正例均匀,无正例全均匀)+ 0.3×BCE。"""
    losses, bces = [], []
    for s, c in zip(gstart, gcount):
        lg = logits[s:s + c]
        lb = labels[s:s + c]
        logp = F.log_softmax(lg, dim=0)
        pos = lb > 0.5
        tgt = pos.float() if pos.sum() > 0 else torch.ones_like(lb)
        tgt = tgt / tgt.sum()
        losses.append(-(tgt * logp).sum())
        bces.append(F.binary_cross_entropy_with_logits(lg, lb, reduction="mean"))
    n = max(len(losses), 1)
    return sum(losses) / n, sum(bces) / n


def train(args):
    device = args.device
    parts = load_parts(args.train_dir)
    nsent = len(parts["sids"])
    mean, std = col_stats(parts)
    # dev 切分(句级,种子固定;只对有候选的句)
    has_c = [i for i in range(nsent) if parts["sent2grp"][i] >= 0]
    rng = np.random.RandomState(args.seed)
    dev_set = set(rng.choice(has_c, max(1, int(nsent * args.dev_frac)),
                             replace=False).tolist())
    tr_s = [i for i in has_c if i not in dev_set]
    print("[verifier] train {} sents / dev {} sents".format(
        len(tr_s), len(dev_set)), flush=True)

    model = Verifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_cand = int(sum(parts["gcount"][parts["sent2grp"][i]] for i in tr_s))
    steps_per_ep = max(1, n_cand // args.batch_cand)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.01)
    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)
    mean_t = torch.from_numpy(mean).to(device)
    std_t = torch.from_numpy(std).to(device)

    def group_of(i):
        g = parts["sent2grp"][i]
        return int(parts["gstart"][g]), int(parts["gcount"][g])

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_s)
        tot = n_step = 0.0
        t0 = time.time()
        k = 0
        while k < len(perm):
            picks, cc = [], 0
            while k < len(perm) and cc < args.batch_cand:
                picks.append(perm[k])
                cc += group_of(perm[k])[1]
                k += 1
            segs = [np.arange(s, s + c) for s, c in
                    (group_of(i) for i in picks)]
            sel = np.concatenate(segs)
            x = assemble(parts, sel, mean, std, device)
            y = torch.from_numpy(parts["labels"][sel]).to(device)
            logits = model(x)
            offs = np.cumsum([0] + [len(s) for s in segs])[:-1]
            lw, lb_ = listwise_loss(logits, y,
                                    torch.from_numpy(offs).to(device),
                                    torch.from_numpy(np.array([len(s) for s in segs])).to(device))
            loss = lw + 0.3 * lb_
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            n_step += 1
        # dev 评测
        model.eval()
        dv_ok = dv_n = 0
        with torch.no_grad():
            for i in dev_set:
                s, c = group_of(i)
                sc = model(assemble(parts, np.arange(s, s + c), mean, std, device))
                dv_ok += int(parts["labels"][s + int(sc.argmax())] > 0.5)
                dv_n += 1
        ck = dict(state_dict=model.state_dict(), epoch=ep, mean=mean, std=std, dim=DIM)
        torch.save(ck, args.out)
        torch.save(ck, os.path.join(out_dir, "verifier_ep{}.pt".format(ep)))
        print("[verifier] ep{} loss {:.4f} dev {}/{} = {:.4f} ({:.0f}s)".format(
            ep, tot / max(n_step, 1), dv_ok, dv_n, dv_ok / max(dv_n, 1),
            time.time() - t0), flush=True)


@torch.no_grad()
def run_eval(args):
    device = args.device
    parts = load_parts(args.val_dir)
    ck = torch.load(args.ckpt, map_location="cpu")
    model = Verifier(ck.get("dim", DIM)).to(device)
    model.load_state_dict(ck["state_dict"])
    mean, std = ck["mean"], ck["std"]
    nsent = len(parts["sids"])
    model.eval()
    # 逐候选 verifier 分(一遍算全)
    vscores = np.zeros(len(parts["grow"]), np.float32)
    hits = dict(a0=0, det=0, n=0, alpha={a: 0 for a in (0.05, 0.1, 0.2, 0.3, 0.5)})
    for i in range(nsent):
        g = parts["sent2grp"][i]
        if g < 0:
            continue
        s, c = int(parts["gstart"][g]), int(parts["gcount"][g])
        sc = model(assemble(parts, np.arange(s, s + c), mean, std, device)).cpu().numpy()
        vscores[s:s + c] = sc
        lb = parts["labels"][s:s + c]
        dv = parts["det"][s:s + c]
        hits["a0"] += int(lb[int(np.argmax(sc))] > 0.5)
        hits["det"] += int(lb[int(np.argmax(dv))] > 0.5)
        hits["n"] += 1
        for a in hits["alpha"]:
            zv = (sc - sc.mean()) / (sc.std() + 1e-6)
            zd = (dv - dv.mean()) / (dv.std() + 1e-6)
            hits["alpha"][a] += int(lb[int(np.argmax(a * zd + (1 - a) * zv))] > 0.5)
    n = max(hits["n"], 1)
    print("[rerank] det-only(保真锚): {}/{} = {:.4f}".format(
        hits["det"], hits["n"], hits["det"] / n))
    print("[rerank] 纯 verifier(α=0,正式口径): {}/{} = {:.4f}".format(
        hits["a0"], hits["n"], hits["a0"] / n))
    for a, ok_a in hits["alpha"].items():
        print("[rerank] alpha={:.2f}: {}/{} = {:.4f}".format(a, ok_a, hits["n"], ok_a / n))
    np.save(os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                         "val_ver_scores.npy"), vscores)


if __name__ == "__main__":
    args = parse_args()
    if args.train:
        train(args)
    elif args.eval:
        run_eval(args)
    else:
        print("用法: --train 或 --eval")
