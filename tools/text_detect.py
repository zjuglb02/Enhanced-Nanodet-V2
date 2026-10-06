# -*- coding: utf-8 -*-
"""NanoDet-Text 开放词汇检测 demo。

文本查图:
    python tools/text_detect.py \
        --config config/enhanced_nanodet_cnclip_416_s.yml \
        --model  workspace/enhanced_nanodet_cnclip_416_s/model_best/model_best.ckpt \
        --image  demo.jpg --text "狗,猫,遥控器" --out det.jpg

图例查图(用一张参考图/裁块作为 query):
    python tools/text_detect.py ... --image scene.jpg \
        --exemplar crop.jpg --names "目标物" --out det.jpg
"""

import argparse
import copy
import os
import sys

import cv2
import numpy as np
import torch

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
for p in (REPO_ROOT, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanodet_text  # noqa: F401  注册 NanoDetText(build_model 补丁,必须先导入)

from nanodet.data.transform import Pipeline  # noqa: E402
from nanodet.model.arch import build_model  # noqa: E402  补丁后版本
from nanodet.util import load_config, cfg, load_model_weight  # noqa: E402
from nanodet_text.text_encoder import ChineseCLIPTextEncoder  # noqa: E402
from nanodet_text.visual_encoder import ChineseCLIPVisualEncoder  # noqa: E402

# 与 nanodet/util/visualization.py 一致的固定配色
try:
    from nanodet.util.visualization import _COLORS
except Exception:  # pragma: no cover
    _COLORS = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--image", type=str, required=True, help="待检测图片")
    parser.add_argument("--text", type=str, default=None,
                        help='逗号分隔的中文开放词表,如 "狗,猫,遥控器"')
    parser.add_argument("--exemplar", type=str, default=None,
                        help="图例查图:参考图/裁块路径")
    parser.add_argument("--names", type=str, default="目标",
                        help="图例查图时的显示名称(与 exemplar 配合)")
    parser.add_argument("--out", type=str, default="text_det_result.jpg")
    parser.add_argument("--score_thr", type=float, default=0.35)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    assert args.text or args.exemplar, "需要 --text 或 --exemplar 之一"
    return args


_COLORS_20 = None


def box_color(label):
    global _COLORS_20
    if _COLORS is not None:
        return (_COLORS[label % len(_COLORS)] * 255).astype(np.uint8).tolist()
    if _COLORS_20 is None:
        rng = np.random.RandomState(3)
        _COLORS_20 = rng.randint(60, 255, size=(20, 3)).tolist()
    return _COLORS_20[label % len(_COLORS)]


def draw(img, det_result, names, score_thr):
    all_box = []
    for label in det_result:
        for bbox in det_result[label]:
            if bbox[-1] > score_thr:
                x0, y0, x1, y1 = [int(v) for v in bbox[:4]]
                all_box.append([label, x0, y0, x1, y1, bbox[-1]])
    all_box.sort(key=lambda v: v[5])
    legend = []
    for label, x0, y0, x1, y1, score in all_box:
        color = box_color(label)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        legend.append("[{}] {} {:.1f}% @({},{},{},{})".format(
            label, names[label], score * 100, x0, y0, x1, y1))
    return img, legend


class _PrintLogger(object):
    def log(self, msg):
        print(msg)

    def info(self, msg):
        print(msg)


def main():
    args = parse_args()
    load_config(cfg, args.config)
    logger = _PrintLogger()

    # 构建模型:临时去掉 arch 里的 class_names/text_encoder,
    # 避免加载 cn_clip 权重两次;checkpoint 会写入训练词表嵌入
    model_cfg = copy.deepcopy(cfg.model)
    model_cfg.arch.pop("class_names", None)
    model_cfg.arch.pop("text_encoder", None)
    model_cfg.arch.pop("templates", None)
    model = build_model(model_cfg)
    ckpt = torch.load(args.model, map_location=lambda storage, loc: storage)
    load_model_weight(model, ckpt, logger)
    model = model.to(args.device).eval()
    print("[text_detect] model loaded:", args.model)

    # ---- 开放词汇:文本 ----
    if args.text:
        names = [w.strip() for w in args.text.split(",") if w.strip()]
        ckpt_path = cfg.model.arch.get("text_encoder", {}).get(
            "ckpt_path", os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin")
        )
        encoder = ChineseCLIPTextEncoder(ckpt_path, device=args.device)
        model.set_vocabulary(names, text_encoder=encoder)
        print("[text_detect] vocabulary:", names)
        del encoder
    # ---- 开放词汇:图例 ----
    else:
        names = [w.strip() for w in args.names.split(",") if w.strip()]
        ckpt_path = cfg.model.arch.get("text_encoder", {}).get(
            "ckpt_path", os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin")
        )
        visual = ChineseCLIPVisualEncoder(ckpt_path, device=args.device)
        ref = cv2.imread(args.exemplar)
        assert ref is not None, "cannot read exemplar: {}".format(args.exemplar)
        emb = visual.embed_crop(ref)  # [1, 512]
        if len(names) < emb.shape[0]:
            names = names + ["目标{}".format(i) for i in range(len(names), emb.shape[0])]
        model.set_text_embeddings(emb, names=names)
        print("[text_detect] exemplar vocabulary:", names)
        del visual

    # ---- 推理(与 tools/inference.py Predictor 一致的流程)----
    pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)
    img = cv2.imread(args.image)
    assert img is not None, "cannot read image: {}".format(args.image)
    height, width = img.shape[:2]
    meta = dict(
        img_info=dict(file_name=os.path.basename(args.image),
                      height=height, width=width, id=0),
        raw_img=img, img=img,
    )
    meta = pipeline(None, meta, cfg.data.val.input_size)  # 本仓库 Pipeline 签名含未使用的 dataset 参数
    meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1)).unsqueeze(0).to(args.device)
    # 与 naive_collate 批量格式对齐(post_process 依赖可迭代的 img_info/warp_matrix)
    meta["img_info"]["height"] = np.array([height])
    meta["img_info"]["width"] = np.array([width])
    meta["img_info"]["id"] = np.array([0])
    meta["raw_img"] = [img]
    meta["warp_matrix"] = [meta["warp_matrix"]]
    with torch.no_grad():
        results = model.inference(meta)
    det_result = results[0]

    img_draw, legend = draw(img.copy(), det_result, model.vocabulary or names, args.score_thr)
    cv2.imwrite(args.out, img_draw)
    print("[text_detect] {} boxes -> {}".format(len(legend), args.out))
    for line in legend:
        print("  " + line)
    if not legend:
        print("  (无超过 score_thr={:.2f} 的框;可尝试降低阈值或更换词表)".format(args.score_thr))


if __name__ == "__main__":
    main()
