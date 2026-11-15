# -*- coding: utf-8 -*-
"""② 框回归头:在已挖特征上训练 Δ(xywh) 微调,攻"定位类"失败桶(53.3%)。

verifier 只能选框不能修框;本头对 verifier 选中的 top-1 框做回归微调:
  特征:与 verifier 同源 [RoI-256 | text-1024 | geom-6 | det-1 | clip-1](必须 --clip
        与 E2c 对齐),标准化用正例子集自身统计
  目标:正例候选(label=1)对其最大 IoU GT 的 Δ 编码
        dx1=(gx1-x1)/w, dy1=(gy1-y1)/h, dx2=(gx2-x2)/w, dy2=(gy2-y2)/h(w/h=候选框宽高)
  损失:SmoothL1;推理对 top-1 无门限直接微调(消融可加 |Δ| 门限)

用法:
  python tools/boxreg_gft.py --train            # train shards + ref_train.json GT
  python tools/boxreg_gft.py --eval             # val:E2c 选框 -> 微调 -> IoU 重算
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
from verifier_gft import (DIM_ROI, DIM_TEXT, DIM_GEOM, DIM_DET, Verifier,
                          load_shards, build_arrays)  # noqa: E402

E2 = "/root/autodl-tmp/rerank_repro/e2"
MERGED = "workspace/refcoco_merged_rbt3"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_OUT = os.path.join(E2, "boxreg.pt")
DIM = DIM_ROI + DIM_TEXT + DIM_GEOM + DIM_DET + 1  # 含 clip,对齐 E2c


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_map(split):
    data = json.load(open(os.path.join(REPO, MERGED,
                                       "ref_{}.json".format(split))))
    gt = {}
    for a in data["annotations"]:
        gt.setdefault(a["image_id"], []).append(a["bbox"])  # xywh
    return gt


class BoxReg(nn.Module):
    def __init__(self, dim_in=DIM, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, 4), nn.Tanh())  # Δ 限幅 ±1(相对框宽高)
        self.register_buffer("mu", torch.zeros(dim_in))
        self.register_buffer("sd", torch.ones(dim_in))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


def build_xy(recs, gt_by_img, spans, feats, use_clip=True):
    """正例行特征 X 与 Δ 目标 Y(找不到 GT 的正例跳过)。"""
    X, Y = [], []
    for si, r in enumerate(recs):
        a, b = spans[si]
        if a < 0:
            continue
        lab = r["labels"]
        pos = np.nonzero(lab > 0.5)[0]
        if not len(pos):
            continue
        gts = gt_by_img.get(r["sent_id"], [])
        if not gts:
            continue
        bx = np.array(r["boxes"], dtype=np.float32)
        for j in pos:
            c = bx[j]
            best, bg = 0.0, None
            for gx, gy, gw, gh in gts:
                v = iou(c.tolist(), [gx, gy, gx + gw, gy + gh])
                if v > best:
                    best, bg = v, [gx, gy, gx + gw, gy + gh]
            if bg is None or best < 0.5:
                continue
            w, h = max(c[2] - c[0], 1e-3), max(c[3] - c[1], 1e-3)
            Y.append([(bg[0] - c[0]) / w, (bg[1] - c[1]) / h,
                      (bg[2] - c[2]) / w, (bg[3] - c[3]) / h])
            X.append(feats[si][j] if isinstance(feats, list) else None)
    return X, Y


def batch_feats_all(recs, spans, roi, geom, det, text, clp):
    """全候选特征行(与 verifier.batch_feats 同拼法,直接展平)。"""
    rows = []
    for si in range(len(recs)):
        a, b = spans[si]
        if a < 0:
            continue
        K = b - a
        f = torch.cat([roi[a:b], text[si].expand(K, DIM_TEXT),
                       geom[a:b], det[a:b].unsqueeze(1),
                       clp[a:b].unsqueeze(1)], dim=1)
        rows.append(f)
    return torch.cat(rows)


def do_train(args):
    import verifier_gft as V
    V.USE_CLIP = True
    recs = load_shards("train", E2)
    roi, geom, det, lab, text, spans, clp = build_arrays(recs)
    print("[br] 拼 {} 候选特征行...".format(len(lab)), flush=True)
    feats = batch_feats_all(recs, spans, roi, geom, det, text, clp)

    # 行号 -> (句, 框) 映射:复刻 build_arrays 的游标
    row_map = []
    for si in range(len(recs)):
        a, b = spans[si]
        if a < 0:
            continue
        for j in range(b - a):
            row_map.append((si, j))
    gt = gt_map("train")
    X, Y = [], []
    for ri, (si, j) in enumerate(row_map):
        if float(lab[ri]) < 0.5:
            continue
        r = recs[si]
        gts = gt.get(r["sent_id"], [])
        if not gts:
            continue
        c = np.array(r["boxes"], dtype=np.float32)[j]
        best, bg = 0.0, None
        for gx, gy, gw, gh in gts:
            v = iou(c.tolist(), [gx, gy, gx + gw, gy + gh])
            if v > best:
                best, bg = v, [gx, gy, gx + gw, gy + gh]
        if bg is None or best < 0.5:
            continue
        w, h = max(c[2] - c[0], 1e-3), max(c[3] - c[1], 1e-3)
        Y.append([(bg[0] - c[0]) / w, (bg[1] - c[1]) / h,
                  (bg[2] - c[2]) / w, (bg[3] - c[3]) / h])
        X.append(ri)
    X = feats[torch.tensor(X)]
    Y = torch.tensor(Y, dtype=torch.float32)
    print("[br] 正例 {} 行 / 候选 {}".format(len(Y), len(lab)), flush=True)
    del feats, recs, roi, geom, det, text, clp

    dev = "cuda"
    model = BoxReg().to(dev)
    with torch.no_grad():
        model.mu.copy_(X.mean(0).to(dev))
        model.sd.copy_(X.std(0).clamp_min(1e-6).to(dev))
    rng = np.random.RandomState(0)
    n_dev = max(1, int(len(Y) * 0.02))
    dev_rows = set(rng.permutation(len(Y))[:n_dev].tolist())
    tr_rows = [i for i in range(len(Y)) if i not in dev_rows]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    iters = (len(tr_rows) // 4096 + 1) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=iters, eta_min=1e-5)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_rows))
        tot = nb = 0
        for i in range(0, len(perm), 4096):
            idx = [tr_rows[j] for j in perm[i:i + 4096]]
            xb, yb = X[idx].to(dev), Y[idx].to(dev)
            loss = nn.functional.smooth_l1_loss(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss); nb += 1
        model.eval()
        with torch.no_grad():
            dv = [i for i in dev_rows]
            sm = 0.0
            for k in range(0, len(dv), 8192):
                sm += float(nn.functional.smooth_l1_loss(
                    model(X[dv[k:k + 8192]].to(dev)), Y[dv[k:k + 8192]].to(dev),
                    reduction="sum"))
            print("[br] ep {}: train l1={:.4f} dev l1={:.4f}".format(
                ep, tot / max(nb, 1), sm / len(dv)), flush=True)
    torch.save({"state_dict": model.state_dict()}, CKPT_OUT)
    print("[br] 保存 ->", CKPT_OUT)


def do_eval(args):
    import verifier_gft as V
    V.USE_CLIP = True
    recs = load_shards("val", E2)
    roi, geom, det, lab, text, spans, clp = build_arrays(recs)
    ver = Verifier(dim_in=DIM)
    ck = torch.load(os.path.join(E2, "verifier_e2c_ep8.pt"),
                    map_location="cpu", weights_only=False)
    ver.load_state_dict(ck["state_dict"]); ver = ver.cuda().eval()
    brg = BoxReg()
    bck = torch.load(CKPT_OUT, map_location="cpu", weights_only=False)
    brg.load_state_dict(bck["state_dict"]); brg = brg.cuda().eval()
    gt = gt_map("val")
    n_sent = ok_sel = ok_ref = n_cand = moved_up = moved_dn = 0
    with torch.no_grad():
        for si in range(0, len(recs), 512):
            xs, ns = [], []
            for s in range(si, min(si + 512, len(recs))):
                a, b = spans[s]
                if a < 0:
                    continue
                K = b - a
                xs.append(torch.cat([roi[a:b], text[s].expand(K, DIM_TEXT),
                                     geom[a:b], det[a:b].unsqueeze(1),
                                     clp[a:b].unsqueeze(1)], dim=1))
                ns.append((s, a, b))
            if not ns:
                continue
            xb = torch.cat(xs)
            logits = ver(xb.cuda()).float().cpu()
            deltas = brg(xb.cuda()).float().cpu()
            pos = 0
            for (s, a, b) in ns:
                r = recs[s]
                k = b - a
                base = pos
                j = base + int(logits[base:base + k].argmax())
                pos += k
                n_sent += 1
                gts = gt.get(r["sent_id"], [])
                if not gts:
                    continue
                n_cand += 1
                c = np.array(r["boxes"], dtype=np.float32)[j - base]
                w, h = max(c[2] - c[0], 1e-3), max(c[3] - c[1], 1e-3)
                d = deltas[j].numpy()
                ref = [c[0] + d[0] * w, c[1] + d[1] * h,
                       c[2] + d[2] * w, c[3] + d[3] * h]

                def best_iou(box):
                    v = 0.0
                    for gx, gy, gw, gh in gts:
                        v = max(v, iou(box, [gx, gy, gx + gw, gy + gh]))
                    return v

                i0, i1 = best_iou(c.tolist()), best_iou(ref)
                ok_sel += int(i0 >= 0.5)
                ok_ref += int(i1 >= 0.5)
                moved_up += int(i0 < 0.5 and i1 >= 0.5)
                moved_dn += int(i0 >= 0.5 and i1 < 0.5)
    print("[br] eval: 句 {}(有候选 {})| 选框 acc {:.4f} -> 微调后 {:.4f} "
          "(+{} -{} 净{:+d}句,{:+.2f}pp)".format(
              n_sent, n_cand, ok_sel / max(n_sent, 1), ok_ref / max(n_sent, 1),
              moved_up, moved_dn, moved_up - moved_dn,
              (moved_up - moved_dn) / max(n_sent, 1) * 100))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--e2", default=E2,
                    help="shard/ckpt 目录(默认 run1 e2;K30 底座传 k30 e2 目录)")
    a = ap.parse_args()
    globals()["E2"] = a.e2
    globals()["CKPT_OUT"] = os.path.join(a.e2, "boxreg.pt")
    if a.train:
        do_train(a)
    if a.eval:
        do_eval(a)
