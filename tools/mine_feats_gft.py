# -*- coding: utf-8 -*-
"""E 线复现:候选特征挖掘(冻结 soup,与 test_refcoco 评测完全同路的逐句推理)。

逐字移植自他机 workspace/rerank_e2/mine_feats.py(见 /root/关键文件/关键脚本.txt),
仅换本机路径与 FT 架构命名:
  - 他机 FT ckpt 文本塔键为 model.text_tower.*(NanoDetText + 外挂塔),
    我们 §20 实现为 NanoDetTextFT 子模块 model.text_encoder.* —— 编码路径等价,
    本脚本沿用我们 test_refcoco.py 的 FT 分支:不 pop text_encoder,
    encoder = model.text_encoder,emb = encoder.embed_texts([sent])。

对 split(默认 train)每句产出:
  - 候选框:NMS 后按 det 分降序截 top-K=20(原图坐标)+ det 分
  - RoI 特征:FPN P3-P6 按框面积分层 RoIAlign 7×7 → 均值池化 256-d(fp16)
  - 文本嵌入:检测器文本塔 pooled(与 head 同源,fp16)
  - 标签:IoU(box, 本句 GT)>=0.5
按 shard(每 5000 句)落盘 <out-dir>/<split>_shard_XXXX.pt,已存在即跳过 —— 幂等,
可断点续跑。--max-refs>0 时走 smoke_ 前缀,只落盘不用于正式训练。

用法:
  python tools/mine_feats_gft.py --split train [--max-refs 200]
  python tools/mine_feats_gft.py --split val
"""
import argparse
import contextlib
import copy
import io
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.ops import roi_align

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)  # config 内 backbone 预训练权重为相对路径 weights/..
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import nanodet_text  # noqa: E402,F401  必须先于 build_model 导入(注册补丁)
from nanodet.data.transform import Pipeline  # noqa: E402
from nanodet.model.arch import build_model  # noqa: E402
from nanodet.util import load_config, cfg  # noqa: E402
from test_refcoco import load_checkpoint_weights  # noqa: E402

CFG = os.path.join(REPO, "config/refcoco_text_640_g_merged_rbt3ft.yml")
CKPT = "/root/autodl-tmp/refcoco_text_640_g_rbt3ft/model_soup_ep10_12.ckpt"
IMG_DIR = "/root/autodl-tmp/COCO2017/train2017"
MERGED = os.path.join(REPO, "workspace/refcoco_merged_rbt3")
OUT_DIR = "/root/autodl-tmp/rerank_repro/e2"
TEXTS = os.path.join(MERGED, "texts.json")
SPLIT_JSON = {"train": "ref_train.json", "val": "ref_val.json"}
STRIDES = [8, 16, 32, 64]
TOPK = 20
SHARD = 5000


def iou_ok(box, gts):
    x1, y1, x2, y2 = box
    for gx, gy, gw, gh in gts:
        ix = max(0.0, min(x2, gx + gw) - max(x1, gx))
        iy = max(0.0, min(y2, gy + gh) - max(y1, gy))
        inter = ix * iy
        union = (x2 - x1) * (y2 - y1) + gw * gh - inter
        if union > 0 and inter / union >= 0.5:
            return True
    return False


def main():
    global CFG, CKPT, MERGED, TEXTS, IMG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--range", default="",
                    help="shard 区间 lo:hi(左闭右开),多卡分工用;默认全部")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--topk", type=int, default=20,
                    help="每句候选截取数(默认 20,与 verifier 训练口径一致;"
                         "④ 候选池探测用 32)")
    ap.add_argument("--config", default=CFG,
                    help="底座检测器配置(默认 run1 rbt3ft)")
    ap.add_argument("--model", default=CKPT,
                    help="底座检测器权重(默认 run1 soup;K30 底座传 k30 soup)")
    ap.add_argument("--data-dir", default=MERGED,
                    help="含 ref_<split>.json 与 texts.json 的数据目录")
    ap.add_argument("--img-dir", default=IMG_DIR, help="COCO 图像目录或统一图池")
    ap.add_argument("--device", default="cuda", help="cuda / cuda:0 / cpu(仅小规模冒烟)")
    ap.add_argument("--checkpoint-text-init", action="store_true",
                    help="不读基础 RBT3,从 --model 严格恢复全部文本塔张量")
    args = ap.parse_args()
    CFG, CKPT = args.config, args.model
    MERGED = args.data_dir
    TEXTS = os.path.join(MERGED, "texts.json")
    IMG_DIR = args.img_dir
    TOPK = args.topk
    rng = tuple(int(x) for x in args.range.split(":")) if args.range else None
    device = args.device
    os.makedirs(args.out_dir, exist_ok=True)

    load_config(cfg, CFG)
    model_cfg = copy.deepcopy(cfg.model)
    is_ft = model_cfg.arch.get("name") == "NanoDetTextFT"
    model_cfg.arch.pop("class_names", None)
    if not is_ft:  # 他机原版无条件 pop;我们 FT 版塔是子模块,必须保留
        model_cfg.arch.pop("text_encoder", None)
    elif args.checkpoint_text_init:
        enc_cfg = model_cfg.arch.setdefault("text_encoder", {})
        enc_cfg["ckpt_path"] = None
        enc_cfg["allow_checkpoint_init"] = True
    model_cfg.arch.pop("templates", None)
    model = build_model(model_cfg)
    load_checkpoint_weights(model, CKPT, "raw")
    model = model.to(device).eval()

    if is_ft:  # 与 test_refcoco.py FT 分支完全同路
        encoder = model.text_encoder.to(device)
        print("[mine] text encoder: {} (FT,权重随 ckpt)".format(
            type(encoder).__name__), flush=True)
    else:
        from nanodet_text.text_encoder import build_text_encoder
        enc_cfg = dict(cfg.model.arch.get("text_encoder", {}))
        enc_cfg.setdefault("ckpt_path",
                           os.path.join(REPO, "weights/chinese_clip_vitb16_full.bin"))
        enc_cfg["device"] = device
        encoder = build_text_encoder(enc_cfg)

    data = json.load(open(os.path.join(MERGED, SPLIT_JSON[args.split])))
    texts = json.load(open(TEXTS))
    gt = {}
    for a in data["annotations"]:
        gt.setdefault(a["image_id"], []).append(a["bbox"])
    imgs = data["images"] if args.max_refs <= 0 else data["images"][: args.max_refs]

    pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)
    fpn_cache = {}

    def hook(_mod, _inp, out):
        fpn_cache["x"] = out

    model.fpn.register_forward_hook(hook)

    prefix = "smoke_" if args.max_refs > 0 else ""
    t0 = time.time()
    buf, n_done, n_pos_sent = [], 0, 0
    skip_shard, shard_path = False, None
    for i, info in enumerate(imgs):
        if i % SHARD == 0:
            shard_idx = i // SHARD
            shard_path = os.path.join(args.out_dir, "{}{}_shard_{:04d}.pt".format(
                prefix, args.split, shard_idx))
            skip_shard = os.path.exists(shard_path) or (
                rng is not None and not (rng[0] <= shard_idx < rng[1]))
            buf = []
            if skip_shard and os.path.exists(shard_path):
                print("[mine] shard {} 已存在,跳过".format(shard_path), flush=True)
        if skip_shard:
            continue
        sent = texts.get(str(info["id"]))
        if not sent:
            continue
        img = cv2.imread(os.path.join(IMG_DIR, info["file_name"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        emb = encoder.embed_texts([sent])
        model.set_text_embeddings(emb, names=[sent])
        meta = dict(
            img_info=dict(file_name=info["file_name"], height=h, width=w, id=0),
            raw_img=img, img=img,
        )
        meta = pipeline(None, meta, cfg.data.val.input_size)
        meta["img"] = torch.from_numpy(
            meta["img"].transpose(2, 0, 1)).unsqueeze(0).to(device)
        meta["img_info"]["height"] = np.array([h])
        meta["img_info"]["width"] = np.array([w])
        meta["img_info"]["id"] = np.array([0])
        meta["raw_img"] = [img]
        meta["warp_matrix"] = [meta["warp_matrix"]]
        with contextlib.redirect_stdout(io.StringIO()):
            results = model.inference(meta)
        det = sorted(results[0].get(0, []), key=lambda v: -v[-1])[:TOPK]

        gts = gt.get(info["id"], [])
        labels = [1 if iou_ok(d[:4], gts) else 0 for d in det]
        if any(labels):
            n_pos_sent += 1

        roi = None
        if det:
            M = np.array(meta["warp_matrix"][0], dtype=np.float64)
            ih, iw = meta["img"].shape[2:]
            boxes_w, lvls = [], []
            for d in det:
                x1, y1, x2, y2 = map(float, d[:4])
                pts = np.array([[x1, y1], [x2, y2]], dtype=np.float64)
                ones = np.ones((2, 1))
                pts3 = np.concatenate([pts, ones], axis=1).T  # 3x2
                if M.shape[0] == 2:
                    wp = M @ pts3
                else:
                    wp = (M @ pts3)[:2]
                wx1 = float(np.clip(wp[0, 0], 0, iw))
                wy1 = float(np.clip(wp[1, 0], 0, ih))
                wx2 = float(np.clip(wp[0, 1], 0, iw))
                wy2 = float(np.clip(wp[1, 1], 0, ih))
                wx1, wx2 = min(wx1, wx2), max(wx1, wx2)
                wy1, wy2 = min(wy1, wy2), max(wy1, wy2)
                bw, bh = wx2 - wx1, wy2 - wy1
                if bw < 1 or bh < 1:
                    lvls.append(-1)
                    boxes_w.append(None)
                    continue
                lvl = int(np.clip(
                    np.floor(np.log2(np.sqrt(bw * bh) / 224.0) + 4.0) - 2, 0, 3))
                s = STRIDES[lvl]
                boxes_w.append([wx1 / s, wy1 / s, wx2 / s, wy2 / s])
                lvls.append(lvl)
            rois = []
            for lvl in range(4):
                idx = [j for j, l in enumerate(lvls) if l == lvl]
                if not idx:
                    continue
                bx = torch.tensor([boxes_w[j] for j in idx],
                                  dtype=torch.float32, device=device)
                bx = torch.cat([torch.zeros(len(bx), 1, device=device), bx], dim=1)
                f = roi_align(fpn_cache["x"][lvl], bx, output_size=(7, 7),
                              spatial_scale=1.0, aligned=True).mean(dim=(2, 3))
                for j, ft in zip(idx, f):
                    rois.append((j, ft))
            rois.sort(key=lambda t: t[0])
            out_roi = torch.zeros(len(det), fpn_cache["x"][0].shape[1],
                                  dtype=torch.float16)
            for j, ft in rois:
                out_roi[j] = ft.half().cpu()
            roi = out_roi

        buf.append(dict(
            sent_id=info["id"], W=w, H=h,
            boxes=np.array([d[:4] for d in det], dtype=np.float16).reshape(-1, 4),
            det_s=np.array([d[4] for d in det], dtype=np.float16),
            labels=np.array(labels, dtype=np.uint8),
            roi=roi,
            text=emb[0].half().cpu(),
        ))
        n_done += 1

        if (i + 1) % SHARD == 0:
            torch.save(buf, shard_path)
            print("[mine] shard {} 落盘,累计 {}/{} ({:.1f} ref/s)".format(
                shard_path, n_done, len(imgs),
                n_done / max(time.time() - t0, 1e-9)), flush=True)
        if (i + 1) % 1000 == 0:
            print("[mine] {}/{} ({:.1f} ref/s, {} 句含正例)".format(
                i + 1, len(imgs), (i + 1) / max(time.time() - t0, 1e-9), n_pos_sent),
                flush=True)

    if buf:
        torch.save(buf, shard_path)
        print("[mine] 尾 shard {} 落盘".format(shard_path), flush=True)
    print("[mine] DONE: {} 句,含正例 {} ({:.1f}%),总耗时 {:.1f} min".format(
        n_done, n_pos_sent, n_pos_sent / max(n_done, 1) * 100,
        (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
