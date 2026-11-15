# -*- coding: utf-8 -*-
"""④ 候选池探测:TopK 20→32 有多少救回空间(val,oracle 上限 + 现有 verifier 实测)。

前置:tools/mine_feats_gft.py --split val --topk 32 --out-dir e2k32
     tools/mine_clip_gft.py  --split val --out-dir e2k32
输出:
  oracle-20/32:top-K 内含正例的句占比(K=20 已含 98.4%,K=32 的增量即上限)
  verifier-K32:E2c verifier 在 32 候选上的选框 acc(分布外推,低估性质)
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verifier_gft import (DIM_ROI, DIM_TEXT, DIM_GEOM, DIM_DET, Verifier,
                          load_shards, build_arrays)  # noqa: E402

K32 = "/root/autodl-tmp/rerank_repro/e2k32"
E2 = "/root/autodl-tmp/rerank_repro/e2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=K32)
    a = ap.parse_args()
    import verifier_gft as V
    V.USE_CLIP = True
    recs = load_shards("val", a.dir)
    n = len(recs)
    cov = {20: 0, 32: 0}
    for r in recs:
        K = len(r["labels"])
        for k in (20, 32):
            kk = min(k, K)
            if kk and r["labels"][:kk].any():
                cov[k] += 1
    print("[k32] 正例覆盖率: top20 {:.4f} | top32 {:.4f} | 增量 {:+.2f}pp"
          .format(cov[20] / n, cov[32] / n, (cov[32] - cov[20]) / n * 100))

    roi, geom, det, lab, text, spans, clp = build_arrays(recs)
    m = Verifier(dim_in=DIM_ROI + DIM_TEXT + DIM_GEOM + DIM_DET + 1)
    ck = torch.load(os.path.join(E2, "verifier_e2c_ep8.pt"),
                    map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"]); m = m.cuda().eval()
    ok = 0
    with torch.no_grad():
        for i in range(0, n, 512):
            xs, ns = [], []
            for s in range(i, min(i + 512, n)):
                aa, bb = spans[s]
                if aa < 0:
                    continue
                K = bb - aa
                xs.append(torch.cat([roi[aa:bb], text[s].expand(K, DIM_TEXT),
                                     geom[aa:bb], det[aa:bb].unsqueeze(1),
                                     clp[aa:bb].unsqueeze(1)], dim=1))
                ns.append((s, aa, bb))
            if not ns:
                continue
            logits = m(torch.cat(xs).cuda()).float().cpu()
            pos = 0
            for (s, aa, bb) in ns:
                jl = int(logits[pos:pos + (bb - aa)].argmax())
                pos += bb - aa
                ok += int(float(lab[aa + jl]) > 0.5)
    print("[k32] E2c verifier @K32 选框 acc = {:.4f}(K20 同款 {:.4f})".format(
        ok / n, 0.7067))


if __name__ == "__main__":
    main()
