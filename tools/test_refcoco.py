# -*- coding: utf-8 -*-
"""RefCOCO REC(指称表达定位)评测:每条指称取 top-1 框,IoU>=0.5 记对。

    python tools/test_refcoco.py \
        --config config/refcoco_text_416_s_smoke.yml \
        --model workspace/smoke_refcoco/model_last.ckpt \
        --ref-json workspace/refcoco/ref_val.json \
        --texts workspace/refcoco/texts.json \
        --max-refs 1000
"""

import argparse
import copy
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
for p in (REPO_ROOT, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanodet_text  # noqa: F401  注册 build_model 补丁

from nanodet.data.transform import Pipeline  # noqa: E402
from nanodet.model.arch import build_model  # noqa: E402
from nanodet.util import load_config, cfg, load_model_weight  # noqa: E402
from nanodet_text.text_encoder import build_text_encoder  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="RefCOCO REC eval (Acc@0.5)")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--ref-json", type=str, required=True)
    p.add_argument("--texts", type=str, required=True, help="sent_id -> 句子 json")
    p.add_argument("--img-dir", type=str,
                   default="/root/autodl-tmp/COCO2017/train2017")
    p.add_argument("--max-refs", type=int, default=0, help="0 = 全部")
    p.add_argument("--weights", type=str, default="raw", choices=["raw", "ema"],
                   help="raw = checkpoint 里 model.* 的训练权重(默认);"
                        "ema = avg_model.* 权重平均模型。注意:热启动训练时 EMA"
                        " deepcopy 自随机初始化、从未吃到 load_model 权重,评 EMA "
                        "会严重低估(train.py 只更新 task.model)。")
    p.add_argument("--device", type=str,
                   default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_checkpoint_weights(model, ckpt_path, mode):
    """按 raw/ema 选择加载方式;返回实际加载说明。

    load_model_weight 会把 avg_model.* 重命名覆盖到裸键上(优先 EMA);
    热启动实验里 EMA 初始化自随机权重,必须显式取 model.* 才是训练中的真权重。
    """
    ckpt = torch.load(ckpt_path, map_location=lambda s, loc: s)
    sd = ckpt.get("state_dict", ckpt)
    has_avg = any(k.startswith("avg_model.") for k in sd)
    if mode == "ema" or not has_avg:
        load_model_weight(model, ckpt, _PrintLogger())
        return "ema" if has_avg else "raw(ckpt 无 avg_model)"
    msd = model.state_dict()
    raw = {k[len("model."):]: v for k, v in sd.items()
           if k.startswith("model.") and k[len("model."):] in msd}
    n_shape_ok = sum(1 for k, v in raw.items() if msd[k].shape == v.shape)
    model.load_state_dict(raw, strict=False)
    return "raw ({}/{} 键 shape 兼容)".format(n_shape_ok, len(raw))


class _PrintLogger(object):
    def log(self, msg):
        pass

    def info(self, msg):
        pass


def main():
    args = parse_args()
    load_config(cfg, args.config)

    model_cfg = copy.deepcopy(cfg.model)
    is_ft = model_cfg.arch.get("name") == "NanoDetTextFT"
    model_cfg.arch.pop("class_names", None)
    if not is_ft:
        model_cfg.arch.pop("text_encoder", None)
    model_cfg.arch.pop("templates", None)
    model = build_model(model_cfg)
    mode = load_checkpoint_weights(model, args.model, args.weights)
    print("[rec] 权重模式: {} ({})".format(args.weights, mode), flush=True)
    model = model.to(args.device).eval()

    if is_ft:
        # FT 版:文本塔是模型子模块,微调后权重随 ckpt 恢复,直接用之
        encoder = model.text_encoder.to(args.device)
        print("[rec] text encoder: {} (FT,权重随 ckpt)".format(
            type(encoder).__name__), flush=True)
    else:
        encoder_cfg = dict(cfg.model.arch.get("text_encoder", {}))
        encoder_cfg.setdefault(
            "ckpt_path", os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin"))
        encoder_cfg["device"] = args.device
        encoder = build_text_encoder(encoder_cfg)
        print("[rec] text encoder: {} ({})".format(
            type(encoder).__name__, encoder_cfg.get("name", "chinese_clip")), flush=True)

    with open(args.ref_json) as f:
        data = json.load(f)
    with open(args.texts) as f:
        texts = json.load(f)
    gt_by_img = {}
    for a in data["annotations"]:
        gt_by_img.setdefault(a["image_id"], []).append(a["bbox"])  # xywh
    imgs = data["images"]
    if args.max_refs > 0:
        imgs = imgs[: args.max_refs]

    pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)
    n_ok = n_tot = 0
    t0 = time.time()
    for i, info in enumerate(imgs):
        sent = texts.get(str(info["id"]))
        if not sent:
            continue
        img = cv2.imread(os.path.join(args.img_dir, info["file_name"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        emb = encoder.embed_texts([sent])  # [1,512] 裸句,与训练一致
        model.set_text_embeddings(emb, names=[sent])

        meta = dict(
            img_info=dict(file_name=info["file_name"], height=h, width=w, id=0),
            raw_img=img, img=img,
        )
        meta = pipeline(None, meta, cfg.data.val.input_size)
        meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1)).unsqueeze(0).to(args.device)
        meta["img_info"]["height"] = np.array([h])
        meta["img_info"]["width"] = np.array([w])
        meta["img_info"]["id"] = np.array([0])
        meta["raw_img"] = [img]
        meta["warp_matrix"] = [meta["warp_matrix"]]
        with torch.no_grad():
            results = model.inference(meta)
        det = results[0].get(0, [])  # 单词表 -> 类 0:[N,5] xyxy + score
        n_tot += 1
        if det:
            top = max(det, key=lambda v: v[-1])
            px1, py1, px2, py2 = top[:4]
            for gx, gy, gw, gh in gt_by_img.get(info["id"], []):
                ix = max(0, min(px2, gx + gw) - max(px1, gx))
                iy = max(0, min(py2, gy + gh) - max(py1, gy))
                inter = ix * iy
                union = (px2 - px1) * (py2 - py1) + gw * gh - inter
                if union > 0 and inter / union >= 0.5:
                    n_ok += 1
                    break
        if (i + 1) % 200 == 0:
            print("[rec] {}/{} acc@0.5 = {:.4f} ({:.1f} ref/s)".format(
                i + 1, len(imgs), n_ok / max(n_tot, 1),
                (i + 1) / max(time.time() - t0, 1e-9)), flush=True)
    print("[rec] DONE: {}/{} = {:.4f} acc@0.5 (IoU>=0.5, top-1)".format(
        n_ok, n_tot, n_ok / max(n_tot, 1)))


if __name__ == "__main__":
    main()
