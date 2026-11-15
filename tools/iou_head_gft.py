# -*- coding: utf-8 -*-
"""IoU 一致性 conf 头:pred-GT IoU 作连续监督,替代二值标签的信息截断。

思路(用户提出):框分数应与 IoU 一致 —— IoU-Net/GFL 谱系的候选级后处理版。
  特征:与 verifier 同源 [RoI-256|text-1024|geom-6|det-1|clip-1]=1288
  目标: A 头:t = IoU(候选框, 最大IoU GT) ∈ [0,1](sigmoid 回归)
        B 头:t' = IoU(boxreg 微调后框, GT)("给出货的框打分",叠 ②)
  损失:SmoothL1 + 0.3×BCE(软标签校准)
  选框:句内 argmax 头分数 → top-1;B 头选框后用微调框评 IoU

流式逐 shard(单片 ~500MB,cgroup 2GB 可活);CPU/GPU 自适应。
用法:
  python tools/iou_head_gft.py --train --shards 5     # train 前 5 片(CPU 子集)
  python tools/iou_head_gft.py --train                # 全量 65 片
  python tools/iou_head_gft.py --eval
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verifier_gft import DIM_ROI, DIM_TEXT, DIM_GEOM, DIM_DET  # noqa: E402
from boxreg_gft import BoxReg, iou  # noqa: E402

E2 = "/root/autodl-tmp/rerank_repro/e2"
MERGED = "workspace/refcoco_merged_rbt3"
DIM = DIM_ROI + DIM_TEXT + DIM_GEOM + DIM_DET + 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class IoUHead(nn.Module):
    def __init__(self, dim_in=DIM, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1))
        self.register_buffer("mu", torch.zeros(dim_in))
        self.register_buffer("sd", torch.ones(dim_in))

    def forward(self, x):
        return torch.sigmoid(self.net((x - self.mu) / self.sd)).squeeze(-1)


def gt_map(split):
    data = json.load(open(os.path.join(MERGED, "ref_{}.json".format(split))))
    gt = {}
    for a in data["annotations"]:
        gt.setdefault(a["image_id"], []).append(a["bbox"])
    return gt


def feats_targets(recs, clists, gt, brg=None):
    """逐句拼特征行(单份共享)+ 连续 IoU 目标(A: 原框;B: 微调框)。"""
    XA, TA, TB = [], [], []
    SI, SPAN = [], []
    row = 0
    for si, (r, c) in enumerate(zip(recs, clists)):
        K = len(r["labels"])
        if K == 0 or r.get("roi") is None:
            continue
        gts = gt.get(r["sent_id"], [])
        if not gts:
            continue
        bx = np.asarray(r["boxes"], np.float32).reshape(-1, 4)
        dsv = np.asarray(r["det_s"], np.float32)
        cc = np.asarray(list(c[:K]) + [-1.0] * (K - min(K, len(c))), np.float32)
        W, H = float(r["W"]), float(r["H"])
        g = np.stack([bx[:, 0] / W, bx[:, 1] / H, bx[:, 2] / W, bx[:, 3] / H,
                      (bx[:, 2] - bx[:, 0]) / W, (bx[:, 3] - bx[:, 1]) / H],
                     1).astype(np.float32)
        x = torch.cat([r["roi"].float(), r["text"].float().expand(K, DIM_TEXT),
                       torch.from_numpy(g), torch.from_numpy(dsv).unsqueeze(1),
                       torch.from_numpy(cc).unsqueeze(1)], 1).float()
        ref = None
        if brg is not None:
            with torch.no_grad():
                d = brg(x.to(DEV)).float().cpu().numpy()
            w = np.maximum(bx[:, 2] - bx[:, 0], 1e-3)
            h = np.maximum(bx[:, 3] - bx[:, 1], 1e-3)
            ref = np.stack([bx[:, 0] + d[:, 0] * w, bx[:, 1] + d[:, 1] * h,
                            bx[:, 2] + d[:, 2] * w, bx[:, 3] + d[:, 3] * h], 1)
        ta = np.zeros(K, np.float32)
        tb = np.zeros(K, np.float32) if ref is not None else None
        for j in range(K):
            best = bestb = 0.0
            bj = bx[j].tolist()
            rj = ref[j].tolist() if ref is not None else None
            for gx, gy, gw, gh in gts:
                best = max(best, iou(bj, [gx, gy, gx + gw, gy + gh]))
                if rj is not None:
                    bestb = max(bestb, iou(rj, [gx, gy, gx + gw, gy + gh]))
            ta[j] = best
            if tb is not None:
                tb[j] = bestb
        XA.append(x); TA.append(torch.from_numpy(ta))
        if tb is not None:
            TB.append(torch.from_numpy(tb))
        SI += [si] * K; SPAN += [(si, row, row + K)]; row += K
    if not XA:
        return None
    out = [torch.cat(XA), torch.cat(TA), SI, SPAN]
    if brg is not None:
        out += [torch.cat(TB)]
    return out


def shard_files(split, nmax=0):
    fs = sorted(glob.glob(os.path.join(E2, "{}_shard_*.pt".format(split))))
    cs = sorted(glob.glob(os.path.join(E2, "{}_clip_shard_*.pt".format(split))))
    assert len(fs) == len(cs)
    return (fs[:nmax], cs[:nmax]) if nmax else (fs, cs)


def do_train(args):
    gt = gt_map("train")
    brg = None
    if os.path.exists(os.path.join(E2, "boxreg.pt")):
        brg = BoxReg(dim_in=DIM)
        brg.load_state_dict(torch.load(os.path.join(E2, "boxreg.pt"),
                                       map_location="cpu", weights_only=False)["state_dict"])
        brg = brg.to(DEV).eval()
    heads = {"A": IoUHead().to(DEV), "B": IoUHead().to(DEV) if brg else None}
    opts = {k: torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-4)
            for k, h in heads.items() if h}
    fs, cs = shard_files("train", args.shards)
    print("[ih] train: {} shards, dev={} brg={}".format(len(fs), DEV, brg is not None),
          flush=True)
    stats = {"n": 0, "s": torch.zeros(DIM), "ss": torch.zeros(DIM)}  # 标准化统计
    start = (1, 0)
    ST = os.path.join(E2, "iou_head_state.pt")
    if os.path.exists(ST):  # 断点续训:会话清扫免疫,损失 <= 1 片
        st = torch.load(ST, map_location=DEV, weights_only=False)
        for k in heads:
            if heads[k] and k in st["heads"]:
                heads[k].load_state_dict(st["heads"][k])
                opts[k].load_state_dict(st["opts"][k])
        stats = st["stats"]; start = (st["ep"], st["fi"] + 1)
        if start[1] >= len(fs):
            start = (start[0] + 1, 0)
        print("[ih] resume from ep{} shard{}".format(*start), flush=True)
    for ep in range(start[0], args.epochs + 1):
        fi0 = start[1] if ep == start[0] else 0
        for fi in range(fi0, len(fs)):
            fp, fc = fs[fi], cs[fi]
            recs = torch.load(fp, weights_only=False)
            clists = torch.load(fc, weights_only=False)
            ft = feats_targets(recs, clists, gt, brg)
            del recs, clists
            print("[ih] ep{} shard{} feats done ({} 行)".format(
                ep, fi, 0 if ft is None else ft[0].shape[0]), flush=True)
            if ft is None:
                continue
            if ep == 1:  # 首轮攒 mu/sd(Welford 简化:累加)
                stats["n"] += ft[0].shape[0]
                stats["s"] += ft[0].sum(0)
                stats["ss"] += (ft[0] ** 2).sum(0)
                if stats["n"] >= 200000:  # 前 ~20 万行定标即可
                    mu = stats["s"] / stats["n"]
                    sd = ((stats["ss"] / stats["n"] - mu ** 2).clamp_min(0)).sqrt().clamp_min(1e-6)
                    for h in heads.values():
                        if h:
                            h.mu.copy_(mu); h.sd.copy_(sd)
            for key, h in heads.items():
                if h is None:
                    continue
                X, T = (ft[0], ft[1]) if key == "A" else (ft[0], ft[4])
                h.train()
                for i in range(0, len(X), 4096):
                    xb, tb = X[i:i + 4096].to(DEV), T[i:i + 4096].to(DEV)
                    p = h(xb)
                    loss = nn.functional.smooth_l1_loss(p, tb) \
                        + 0.3 * nn.functional.binary_cross_entropy(p, tb)
                    opts[key].zero_grad(); loss.backward(); opts[key].step()
                del X, T
            torch.save({  # 逐片断点:清扫/断电损失 <= 1 片(~13 min)
                "heads": {k: h.state_dict() for k, h in heads.items() if h},
                "opts": {k: o.state_dict() for k, o in opts.items()},
                "stats": stats, "ep": ep, "fi": fi}, ST)
            print("[ih] ep{} shard{} trained+ckpt".format(ep, fi), flush=True)
        print("[ih] ep {} done".format(ep), flush=True)
    for key, h in heads.items():
        if h:
            torch.save({"state_dict": h.state_dict()},
                       os.path.join(E2, "iou_head_{}.pt".format(key)))
            print("[ih] saved iou_head_{}.pt".format(key))


def do_eval(args):
    gt = gt_map("val")
    brg = None
    if os.path.exists(os.path.join(E2, "boxreg.pt")):
        brg = BoxReg(dim_in=DIM)
        brg.load_state_dict(torch.load(os.path.join(E2, "boxreg.pt"),
                                       map_location="cpu", weights_only=False)["state_dict"])
        brg = brg.to(DEV).eval()
    heads = {}
    for key in ("A", "B"):
        fp = os.path.join(E2, "iou_head_{}.pt".format(key))
        if os.path.exists(fp):
            h = IoUHead().to(DEV)
            h.load_state_dict(torch.load(fp, map_location="cpu",
                                         weights_only=False)["state_dict"])
            heads[key] = h.eval()
    ver = None
    try:
        from verifier_gft import Verifier
        ver = Verifier(dim_in=DIM)
        ver.load_state_dict(torch.load(os.path.join(E2, "verifier_e2c_ep8.pt"),
                                       map_location="cpu", weights_only=False)["state_dict"])
        ver = ver.to(DEV).eval()
    except Exception:
        pass
    fs, cs = shard_files("val")
    n = okA = okB = okV = okF = 0
    with torch.no_grad():
        for fp, fc in zip(fs, cs):
            recs = torch.load(fp, weights_only=False)
            clists = torch.load(fc, weights_only=False)
            ft = feats_targets(recs, clists, gt, brg)
            if ft is None:
                continue
            X, TA, SI, SPAN = ft[0], ft[1], ft[2], ft[3]
            TB = ft[4] if len(ft) > 4 else None
            def sent_argmax(scores):
                picks = {}
                for (si, a, b) in SPAN:
                    picks[si] = int(scores[a:b].argmax())
                return picks
            def acc_from(picks, T):
                ok = 0
                for (si, a, b) in SPAN:
                    if float(T[a + picks[si]]) >= 0.5:
                        ok += 1
                return ok
            n_spans = len({si for si, _, _ in SPAN})
            if ver is not None:
                pv = sent_argmax(ver(X.to(DEV)).float().cpu())
                okV += acc_from(pv, TA)
            if "A" in heads:
                pa = sent_argmax(heads["A"](X.to(DEV)).float().cpu())
                okA += acc_from(pa, TA)
            if "B" in heads and TB is not None:
                pb = sent_argmax(heads["B"](X.to(DEV)).float().cpu())
                okB += acc_from(pb, TB)
                if ver is not None:  # 融合:z(ver) + z(iouB)
                    pf = {}
                    for (si, a, b) in SPAN:
                        v = ver(X[a:b].to(DEV)).float().cpu()
                        q = heads["B"](X[a:b].to(DEV)).float().cpu()
                        vz = (v - v.mean()) / (v.std() + 1e-8)
                        qz = (q - q.mean()) / (q.std() + 1e-8)
                        pf[si] = int((vz + qz).argmax())
                    okF += acc_from(pf, TB)
            n += n_spans
            del recs, clists, ft, X
    print("[ih] eval(句 {}): E2c基线 {:.4f} | A(IoU头选原框) {:.4f} | "
          "B(IoU头选微调框) {:.4f} | z融合(ver+B) {:.4f}".format(
              n, okV / n, okA / n, okB / n, okF / n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--shards", type=int, default=0, help="train 前 N 片(0=全量)")
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    if a.train:
        do_train(a)
    if a.eval:
        do_eval(a)
