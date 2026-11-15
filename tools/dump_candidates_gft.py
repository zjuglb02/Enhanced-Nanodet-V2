# -*- coding: utf-8 -*-
"""E 线复现 · 候选 dump + 特征挖掘一体工具(自研,规格源自他机 ROADMAP/REPORT)。

每句取检测头 NMS 后 det 分降序 top-20 候选(head 固定 score_thr=0.05/nms 0.6),
每候选特征:
  roi 1024(P3-P6 各 roi_align 7x7->1x1 concat,fp16)+ det 1 + label/IoU,
  句级 text_emb 1024(检测器微调塔)+ CLIP-RN50 裁框余弦分(批内合并)。
按图分组:每图 backbone/FPN 一次,图内逐句 head 前向(28k 图 vs 321k 句,省 10x)。
产出 shard(npz):sent_ids/img_ids/img_w/img_h/gt_xywh/text_emb + 候选
sent_row/boxes_xyxy(原图坐标)/det_scores/roi1024/labels/ious/clip_scores。

    python tools/dump_candidates_gft.py --split val \
        --config config/refcoco_text_640_g_merged_rbt3ft.yml \
        --model <ckpt> --out-dir workspace/rerank_repro/val \
        --device cuda:2 [--max-images 30]
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
for p in (REPO_ROOT, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanodet_text  # noqa: F401

from nanodet.data.transform import Pipeline  # noqa: E402
from nanodet.model.arch import build_model  # noqa: E402
from nanodet.util import load_config, cfg, load_model_weight  # noqa: E402
from nanodet_text.text_encoder import build_clip_struct  # noqa: E402

STRIDES = (8, 16, 32, 64)  # GhostPAN num_extra_level=1 -> P3-P6
TOPK = 20
POOL_CAP = 100
SHARD_SENTS = 5000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ref-json", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--img-dir", default="/root/autodl-tmp/COCO2017/train2017")
    p.add_argument("--clip-pt", default="/root/autodl-tmp/clip_cn_rn50.pt")
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--max-images", type=int, default=0, help="0 = 全部(调试用)")
    p.add_argument("--slice", default="", help="如 1/3:只处理第 1 片(共 3 片),多卡并行用")
    p.add_argument("--shard-sents", type=int, default=SHARD_SENTS)
    return p.parse_args()


def load_model_like_eval(cfg_path, ckpt, device):
    load_config(cfg, cfg_path)
    model_cfg = __import__("copy").deepcopy(cfg.model)
    is_ft = model_cfg.arch.get("name") == "NanoDetTextFT"
    model_cfg.arch.pop("class_names", None)
    if not is_ft:
        model_cfg.arch.pop("text_encoder", None)
    model_cfg.arch.pop("templates", None)
    model = build_model(model_cfg)
    ck = torch.load(ckpt, map_location=lambda s, loc: s)
    sd = ck.get("state_dict", ck)
    if any(k.startswith("avg_model.") for k in sd):
        msd = model.state_dict()
        raw = {k[len("model."):]: v for k, v in sd.items()
               if k.startswith("model.") and k[len("model."):] in msd}
        model.load_state_dict(raw, strict=False)
    else:
        load_model_weight(model, ck, type("L", (), {"log": lambda s, m: None,
                                                    "info": lambda s, m: None})())
    return model.to(device).eval()


class ClipCropScorer:
    """冻结 CN-CLIP RN50:裁框(原图)vs 句子 余弦分。半精度 autocast(禁 model.half)。"""

    def __init__(self, pt_path, device):
        import cn_clip
        from cn_clip.clip.utils import image_transform
        self.device = device
        self.model = build_clip_struct("RBT3-chinese", "RN50")
        sd = torch.load(pt_path, map_location="cpu")["state_dict"]
        sd = {(k[len("module."):] if k.startswith("module.") else k): v
              for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not [m for m in missing if not m.startswith(("logit_scale", "logit_bias"))], \
            "CLIP 权重缺失关键键: {}".format(missing[:5])
        self.model.to(device).eval()
        for p_ in self.model.parameters():
            p_.requires_grad_(False)
        self.transform = image_transform(224)  # RN50 输入 224(cn_clip 标准预处理)
        self.tok = lambda s: cn_clip.clip.tokenize(s, context_length=52).to(device)

    @torch.no_grad()
    def embed_texts(self, sents):
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.model.encode_text(self.tok(sents))
        return out.float()

    @torch.no_grad()
    def score_crops(self, crops, text_emb):
        """crops: list[BGR np] -> [N] 与 text_emb [1,1024] 的余弦(N 句同一句)。"""
        from PIL import Image
        imgs = torch.stack([
            self.transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
            for c in crops]).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            vf = self.model.encode_image(imgs)
            te = text_emb.to(vf.dtype).expand(vf.shape[0], -1)
            out = torch.nn.functional.cosine_similarity(vf.float(), te.float(), dim=-1)
        return out.cpu().numpy().astype(np.float32)


def group_by_image(ref_json, texts):
    """images[] 每条=一句;按 file_name 分组 -> [{file, w, h, sents:[(sent_id,gt_xywh)]}]"""
    with open(ref_json) as f:
        data = json.load(f)
    with open(texts) as f:
        texts = json.load(f)
    gt = {a["image_id"]: np.array(a["bbox"], dtype=np.float32) for a in data["annotations"]}
    groups = {}
    for info in data["images"]:
        sid = info["id"]
        sent = texts.get(str(sid))
        if not sent:
            continue
        g = groups.setdefault(info["file_name"], dict(file=info["file_name"], sents=[]))
        g["sents"].append((sid, sent, gt.get(sid)))
    return list(groups.values())


def roi_feats(fpn, boxes640, device):
    """[M,4] 640 坐标 xyxy -> [M,1024] fp16(P3-P6 roi_align 7x7 空间均值 concat)。"""
    if len(boxes640) == 0:
        return np.zeros((0, 1024), np.float16)
    rois = [torch.zeros((0, 5), device=device)] * len(fpn)
    b = torch.from_numpy(boxes640).float().to(device)
    rois = [torch.cat([torch.zeros((len(b), 1), device=device), b], dim=1)] * len(fpn)
    feats = []
    for lvl, (f, s) in enumerate(zip(fpn, STRIDES)):
        pooled = torchvision.ops.roi_align(
            f, rois[lvl], output_size=(7, 7), spatial_scale=1.0 / s, aligned=True)
        feats.append(pooled.mean(dim=(2, 3)))  # [M,256]
    return torch.cat(feats, dim=1).cpu().numpy().astype(np.float16)


def iou_xyxy(a, gt_xywh):
    gx, gy, gw, gh = gt_xywh
    ix = max(0.0, min(a[2], gx + gw) - max(a[0], gx))
    iy = max(0.0, min(a[3], gy + gh) - max(a[1], gy))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + gw * gh - inter
    return inter / union if union > 0 else 0.0


class ShardWriter:
    def __init__(self, out_dir, tag):
        self.dir, self.tag, self.idx = out_dir, tag, 0
        os.makedirs(out_dir, exist_ok=True)
        self.buf = dict(sent_ids=[], img_ids=[], img_w=[], img_h=[], gt=[],
                        text_emb=[], sent_row=[], boxes=[], det=[], roi=[],
                        labels=[], ious=[], clip=[])

    def add_sentence(self, sid, iid, w, h, gt, emb, cands):
        row = len(self.buf["sent_ids"])
        for c in cands:
            self.buf["sent_row"].append(row)
            self.buf["boxes"].append(c["box"])
            self.buf["det"].append(c["det"])
            self.buf["roi"].append(c["roi"])
            self.buf["labels"].append(c["label"])
            self.buf["ious"].append(c["iou"])
            self.buf["clip"].append(c["clip"])
        self.buf["sent_ids"].append(sid)
        self.buf["img_ids"].append(iid)
        self.buf["img_w"].append(w)
        self.buf["img_h"].append(h)
        self.buf["gt"].append(gt)
        self.buf["text_emb"].append(emb)

    def flush(self):
        if not self.buf["sent_ids"]:
            return None
        path = os.path.join(self.dir, "shard_{}.npz".format(self.idx))
        np.savez_compressed(
            path,
            sent_ids=np.array(self.buf["sent_ids"], np.int64),
            img_ids=np.array(self.buf["img_ids"], np.int64),
            img_w=np.array(self.buf["img_w"], np.float32),
            img_h=np.array(self.buf["img_h"], np.float32),
            gt=np.array(self.buf["gt"], np.float32),
            text_emb=np.array(self.buf["text_emb"], np.float16),
            sent_row=np.array(self.buf["sent_row"], np.int32),
            boxes=np.array(self.buf["boxes"], np.float32),
            det=np.array(self.buf["det"], np.float32),
            roi=np.array(self.buf["roi"], np.float16),
            labels=np.array(self.buf["labels"], np.uint8),
            ious=np.array(self.buf["ious"], np.float16),
            clip=np.array(self.buf["clip"], np.float32),
        )
        self.idx += 1
        self.buf = {k: [] for k in self.buf}
        return path


def main():
    args = parse_args()
    device = args.device
    model = load_model_like_eval(args.config, args.model, device)
    encoder = model.text_encoder  # FT:塔随 ckpt
    clip = ClipCropScorer(args.clip_pt, device)
    pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)

    groups = group_by_image(args.ref_json, args.texts)
    if args.slice:
        si, ns = map(int, args.slice.split("/"))
        groups = [g for k, g in enumerate(groups) if k % ns == si]
        args.out_dir = os.path.join(args.out_dir, "part{}".format(si))
    if args.max_images > 0:
        groups = groups[: args.max_images]
    n_imgs = len(groups)
    print("[dump] {} images / {} sents -> {}".format(
        n_imgs, sum(len(g["sents"]) for g in groups), args.out_dir), flush=True)

    writer = ShardWriter(args.out_dir, args.split)
    t0 = time.time()
    n_sent = n_cand = 0
    for gi, g in enumerate(groups):
        img = cv2.imread(os.path.join(args.img_dir, g["file"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        meta = dict(img_info=dict(file_name=g["file"], height=h, width=w, id=0),
                    raw_img=img, img=img)
        meta = pipeline(None, meta, cfg.data.val.input_size)
        meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1)).unsqueeze(0).to(device)
        meta["img_info"]["height"] = np.array([h])
        meta["img_info"]["width"] = np.array([w])
        meta["img_info"]["id"] = np.array([0])
        meta["raw_img"] = [img]
        meta["warp_matrix"] = [meta["warp_matrix"]]

        with torch.no_grad():
            fpn = model.fpn(model.backbone(meta["img"]))
        sx, sy = 640.0 / w, 640.0 / h
        per_sent = []
        for sid, sent, gt in g["sents"]:
            with torch.no_grad():
                emb = encoder.embed_texts([sent])
            model.set_text_embeddings(emb, names=[sent])
            with torch.no_grad():
                head_out = model.head(fpn)
                results = model.head.post_process(head_out, meta)
            cands = results[0].get(0, []) if results else []
            cands = [c for c in cands if c[-1] >= 0.05][:POOL_CAP]
            cands.sort(key=lambda v: v[-1], reverse=True)
            cands = cands[:TOPK]
            boxes = np.array([c[:4] for c in cands], np.float32).reshape(-1, 4)
            dets = np.array([c[4] for c in cands], np.float32)
            b640 = boxes * np.array([sx, sy, sx, sy], np.float32)
            roi = roi_feats(fpn, b640, device)
            labels = np.zeros(len(boxes), np.float32)
            ious = np.zeros(len(boxes), np.float32)
            if gt is not None and len(boxes):
                ious = np.array([iou_xyxy(b, gt) for b in boxes], np.float32)
                labels = (ious >= 0.5).astype(np.float32)
            crops = []
            for b in boxes:
                x1, y1, x2, y2 = [max(0.0, v) for v in b]
                crop = img[int(y1):int(y2) + 1, int(x1):int(x2) + 1]
                if crop.size == 0:
                    crop = img[:32, :32]
                crops.append(crop)
            emb_np = emb.squeeze(0).float().cpu().numpy().astype(np.float16)
            per_sent.append((sid, sent, boxes, dets, roi, labels, ious, crops, emb_np))
        # CLIP 裁框分:逐句(句向量不同),句内 crops 分批
        for sid, sent, boxes, dets, roi, labels, ious, crops, emb_np in per_sent:
            n = len(boxes)
            scores = np.zeros(n, np.float32)
            if n:
                te = clip.embed_texts([sent])
                for k in range(0, n, 128):
                    scores[k:k + 128] = clip.score_crops(crops[k:k + 128], te)
            cands = [dict(box=boxes[i], det=float(dets[i]), roi=roi[i],
                          label=int(labels[i]), iou=float(ious[i]),
                          clip=float(scores[i]))
                     for i in range(n)]
            writer.add_sentence(sid, gi, w, h,
                                gt if gt is not None else np.zeros(4, np.float32),
                                emb_np, cands)
            n_sent += 1
            n_cand += n
        if writer.buf["sent_ids"] and len(writer.buf["sent_ids"]) >= args.shard_sents:
            p = writer.flush()
            print("[dump] shard {} ({} sents, {:.0f}s)".format(
                p, args.shard_sents, time.time() - t0), flush=True)
        if (gi + 1) % 100 == 0:
            print("[dump] img {}/{} sent {} cand {} {:.1f} img/s".format(
                gi + 1, n_imgs, n_sent, n_cand, (gi + 1) / (time.time() - t0)),
                flush=True)
    p = writer.flush()
    print("[dump] DONE {} sents {} cands -> {} ({:.0f}s)".format(
        n_sent, n_cand, p, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
