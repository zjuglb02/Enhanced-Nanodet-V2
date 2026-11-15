# -*- coding: utf-8 -*-
"""③ E2b/E2c verifier 集成 + epoch 快照选择(dev 上选,不碰 val)。

dev 切分复刻训练脚本:RandomState(0).permutation(len(recs)) 前 2%(因此
shard 顺序必须与训练时一致 —— 同一 glob sort,保证)。

用法:
  python tools/ensemble_probe.py --stage cache   # 挖 train dev 子集缓存(一次)
  python tools/ensemble_probe.py --stage dev     # dev 上扫快照/集成
  python tools/ensemble_probe.py --stage val     # 选定配置落 val(最终确认一次)
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verifier_gft import (DIM_ROI, DIM_TEXT, DIM_GEOM, DIM_DET, Verifier,
                          build_arrays, batch_feats, load_shards)  # noqa: E402

E2 = "/root/autodl-tmp/rerank_repro/e2"
DEV_CACHE = os.path.join(E2, "dev_cache.pt")


def dev_split(n):
    rng = np.random.RandomState(0)
    order = rng.permutation(n)
    return sorted(order[:max(1, int(n * 0.02))].tolist())


@torch.no_grad()
def score(model, roi, geom, det, text, spans, clp, idx):
    vs = {}
    for i in range(0, len(idx), 512):
        xs, ns = batch_feats(idx[i:i + 512], roi, geom, det, text, spans, clp)
        if not ns:
            continue
        logits = model(xs.cuda()).float().cpu()
        pos = 0
        for (s, a, b) in ns:
            vs[s] = logits[pos:pos + (b - a)]
            pos += b - a
    return vs


def acc_of(lab, spans, vs, idx):
    ok = 0
    for s in idx:
        a, b = spans[s]
        if a < 0:
            continue
        if float(lab[a + int(vs[s].argmax())]) > 0.5:
            ok += 1
    return ok / max(len(idx), 1)


def znorm(v):
    return (v - v.mean()) / (v.std() + 1e-8)


def stage_cache():
    """train 全量 build_arrays 后切 dev 子集落盘(行号映射到子集)。"""
    import verifier_gft as V
    V.USE_CLIP = True
    recs = load_shards("train", E2)
    dev_idx = dev_split(len(recs))
    dset = set(dev_idx)
    keep = [r for i, r in enumerate(recs) if i in dset]
    roi, geom, det, lab, text, spans, clp = build_arrays(keep)
    torch.save(dict(roi=roi, geom=geom, det=det, lab=lab, text=text,
                    spans=spans, clp=clp, n=len(keep)), DEV_CACHE)
    print("[ens] dev cache: {} 句 {} 候选 -> {}".format(
        len(keep), len(lab), DEV_CACHE))


def load_dev():
    d = torch.load(DEV_CACHE, weights_only=False)
    return d["roi"], d["geom"], d["det"], d["lab"], d["text"], d["spans"], \
        d["clp"], list(range(d["n"]))


def load_verifier(name, clip):
    m = Verifier(dim_in=DIM_ROI + DIM_TEXT + DIM_GEOM + DIM_DET + (1 if clip else 0))
    ck = torch.load(os.path.join(E2, name), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"])
    return m.cuda().eval()


def stage_dev():
    roi, geom, det, lab, text, spans, clp, idx = load_dev()
    cands = []
    for ep in range(1, 9):
        fp = os.path.join(E2, "verifier_ep{}.pt".format(ep))
        if os.path.exists(fp):
            cands.append(("e2c_ep{}".format(ep), fp, True))
    cands.append(("e2b_final", "verifier.pt", False))
    named = {}
    for nm, fp, clip in cands:
        m = load_verifier(os.path.basename(fp), clip)
        clp_in = clp if clip else None
        named[nm] = score(m, roi, geom, det, text, spans, clp_in, idx)
        print("[ens] dev acc {}: {:.4f}".format(
            nm, acc_of(lab, spans, named[nm], idx)), flush=True)
        del m
    # 集成:E2b z + E2c z 加权(w 属 E2c)
    best = (-1, None)
    for w in np.arange(0.0, 1.01, 0.1):
        fused = {s: (1 - w) * znorm(named["e2b_final"][s]) + w * znorm(named["e2c_ep8"][s])
                 for s in idx}
        a = acc_of(lab, spans, fused, idx)
        if a > best[0]:
            best = (a, round(float(w), 1))
        print("[ens] dev w(e2c)={:.1f} acc={:.4f}".format(w, a))
    print("[ens] DEV 最优集成: w={} acc={:.4f}(det 锚 {:.4f})".format(
        best[1], best[0], acc_of(lab, spans, det_score(lab, spans, det), idx)))


def det_score(lab, spans, det):
    return {s: det[spans[s][0]:spans[s][1]] for s in range(len(spans))
            if spans[s][0] >= 0}


def stage_val():
    import verifier_gft as V
    V.USE_CLIP = True
    recs = load_shards("val", E2)
    roi, geom, det, lab, text, spans, clp = build_arrays(recs)
    idx = list(range(len(recs)))
    mb = load_verifier("verifier.pt", False)
    vb = score(mb, roi, geom, det, text, spans, None, idx)
    mc = load_verifier("verifier_e2c_ep8.pt", True)
    vc = score(mc, roi, geom, det, text, spans, clp, idx)
    base = acc_of(lab, spans, det_score(lab, spans, det), idx)
    print("[ens] val 纯 det={:.4f} | e2b={:.4f} | e2c={:.4f}".format(
        base, acc_of(lab, spans, vb, idx), acc_of(lab, spans, vc, idx)))
    for w in np.arange(0.0, 1.01, 0.1):
        fused = {s: (1 - w) * znorm(vb[s]) + w * znorm(vc[s])
                 for s in idx if s in vb and s in vc}
        print("[ens] val w(e2c)={:.1f} acc={:.4f} ({:+.2f}pp)".format(
            w, acc_of(lab, spans, fused, idx),
            (acc_of(lab, spans, fused, idx) - base) * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cache", "dev", "val"])
    a = ap.parse_args()
    if a.stage == "cache":
        stage_cache()
    elif a.stage == "dev":
        stage_dev()
    else:
        stage_val()


if __name__ == "__main__":
    main()
