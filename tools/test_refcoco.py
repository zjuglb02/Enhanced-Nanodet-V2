# -*- coding: utf-8 -*-
"""RefCOCO REC(指称表达定位)评测:每条指称取 top-1 框,IoU>=0.5 记对。

    python tools/test_refcoco.py \
        --config config/refcoco_text_416_s_smoke.yml \
        --model workspace/smoke_refcoco/model_last.ckpt \
        --ref-json workspace/refcoco/ref_val.json \
        --texts workspace/refcoco/texts.json \
        --max-refs 1000

E 线二段重排(正式口径,--rerank 指定 verifier ckpt;默认关,存量行为不变):

    python tools/test_refcoco.py \
        --config config/refcoco_text_640_g_merged_rbt3ft.yml \
        --model /root/autodl-tmp/refcoco_text_640_g_rbt3ft/model_soup_ep10_12.ckpt \
        --ref-json workspace/refcoco_merged_rbt3/ref_val.json \
        --texts workspace/refcoco_merged_rbt3/texts.json \
        --rerank /root/autodl-tmp/rerank_repro/e2/verifier.pt \
        --dump workspace/rerank_repro_official.jsonl
"""

import argparse
import contextlib
import copy
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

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
from refcoco_eval_common import IOU_THRESHOLD, iou_xyxy_xywh  # noqa: E402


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
    p.add_argument("--dump", type=str, default="",
                   help="可选:逐句结果 jsonl(sent_id/ok/iou/score/pred"
                        "[rerank 时另含 vscore/rerank_scores/rerank_boxes])写出路径")
    p.add_argument("--rerank", type=str, default="",
                   help="E 线二段重排:verifier ckpt 路径(架构从 "
                        "tools/verifier_gft.py 导入,单一来源)。启用后每句候选"
                        "现算特征重打分再取 top-1;默认空 = 存量 top-1 协议,行为不变")
    p.add_argument("--rerank-topk", type=int, default=20,
                   help="重排候选数:det 分降序截前 K(默认 20,与挖掘口径一致)")
    p.add_argument("--rerank-alpha", type=float, default=0.0,
                   help="句内 znorm det 分融合权重(E 线 train 内部最优 = 0 纯 "
                        "verifier,零 val 选择;默认 0)")
    p.add_argument("--rerank-boxreg", type=str, default="",
                   help="② 框回归头 ckpt:旧 BoxReg 或带 arch 元数据的 V5-Reg;"
                        "verifier 选出 top-1 后按四边 xyxy 残差微调再评 IoU")
    p.add_argument("--rerank-stage2", type=str, default="",
                   help="二段空间精校验 ckpt(verifier_spatial_gft):仅在 --rerank "
                        "为 candidate_set 且 α=0 时可用;V4 前 5 名用 7×7 RoI "
                        "token 重打分,取二段 top-1")
    p.add_argument("--checkpoint-text-init", action="store_true",
                   help="仅 FT 评测/挖掘:不读基础 RBT3,从 --model 完整恢复文本塔;"
                        "所有 text_encoder.* 键和形状必须覆盖,否则直接报错")
    return p.parse_args()


def _selected_checkpoint_state(sd, mode, has_avg):
    """生成与 load_model_weight/raw 分支语义一致的裸键 state_dict。"""
    if mode == "raw" and has_avg:
        return {k[len("model."):]: v for k, v in sd.items()
                if k.startswith("model.")}
    out = {}
    for key, value in sd.items():
        k = key
        if k.startswith("avg_model."):
            k = k[4:]
        if k.startswith("module."):
            k = k[7:]
        if k.startswith("model."):
            k = k[6:]
        out[k] = value
    return out


def _validate_checkpoint_text_init(model, sd, mode, has_avg):
    """checkpoint-only 构造必须完整覆盖文本塔,不允许随机参数残留。"""
    enc = getattr(model, "text_encoder", None)
    if enc is None or not getattr(enc, "requires_full_checkpoint", False):
        return
    expected = enc.state_dict()
    selected = _selected_checkpoint_state(sd, mode, has_avg)
    missing, bad_shape = [], []
    for name, tensor in expected.items():
        key = "text_encoder." + name
        if key not in selected:
            missing.append(key)
        elif selected[key].shape != tensor.shape:
            bad_shape.append((key, tuple(tensor.shape), tuple(selected[key].shape)))
    if missing or bad_shape:
        raise RuntimeError(
            "checkpoint-only 文本塔恢复不完整: missing={} bad_shape={}".format(
                missing[:5], bad_shape[:5]))


def _mark_checkpoint_text_restored(model):
    enc = getattr(model, "text_encoder", None)
    if enc is not None and getattr(enc, "requires_full_checkpoint", False):
        enc.mark_checkpoint_restored()


def load_checkpoint_weights(model, ckpt_path, mode):
    """按 raw/ema 选择加载方式;返回实际加载说明。

    load_model_weight 会把 avg_model.* 重命名覆盖到裸键上(优先 EMA);
    热启动实验里 EMA 初始化自随机权重,必须显式取 model.* 才是训练中的真权重。
    """
    ckpt = torch.load(ckpt_path, map_location=lambda s, loc: s)
    sd = ckpt.get("state_dict", ckpt)
    has_avg = any(k.startswith("avg_model.") for k in sd)
    _validate_checkpoint_text_init(model, sd, mode, has_avg)
    if mode == "ema" or not has_avg:
        load_model_weight(model, ckpt, _PrintLogger())
        _mark_checkpoint_text_restored(model)
        return "ema" if has_avg else "raw(ckpt 无 avg_model)"
    msd = model.state_dict()
    raw = {k[len("model."):]: v for k, v in sd.items()
           if k.startswith("model.") and k[len("model."):] in msd}
    n_shape_ok = sum(1 for k, v in raw.items() if msd[k].shape == v.shape)
    model.load_state_dict(raw, strict=False)
    _mark_checkpoint_text_restored(model)
    return "raw ({}/{} 键 shape 兼容)".format(n_shape_ok, len(raw))


class _PrintLogger(object):
    def log(self, msg):
        pass

    def info(self, msg):
        pass


def _load_boxreg_model(path, dim_in, verifier_arch, alpha, device):
    """Load legacy or V5 box regression without changing legacy checkpoints."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    arch = checkpoint.get("arch", "boxreg")
    if arch == "boxreg":
        from boxreg_gft import BoxReg  # noqa: 同特征 1288 维
        model = BoxReg(dim_in=dim_in)
    elif arch == "gated_residual_boxreg":
        if verifier_arch != "candidate_set":
            raise ValueError("V5-Reg 只允许 candidate_set verifier")
        if alpha != 0:
            raise ValueError("V5-Reg 固定 alpha=0")
        from boxreg_set_gft import GatedResidualBoxReg
        model = GatedResidualBoxReg(
            dim_in=checkpoint["dim_in"], width=checkpoint["width"],
            context_dim=checkpoint["context_dim"],
            dropout=checkpoint["dropout"],
            gate_threshold=checkpoint["gate_threshold"])
    elif arch == "legacy_boxreg_gate":
        if verifier_arch != "candidate_set":
            raise ValueError("legacy gate 只允许 candidate_set verifier")
        if alpha != 0:
            raise ValueError("legacy gate 固定 alpha=0")
        from boxreg_accept_gft import GatedLegacyBoxReg
        model = GatedLegacyBoxReg(
            dim_in=checkpoint["dim_in"], width=checkpoint["width"],
            dropout=checkpoint["dropout"],
            gate_threshold=checkpoint["gate_threshold"])
        model.expected_verifier_sha256 = checkpoint.get("verifier_sha256", "")
    else:
        raise ValueError("未知 boxreg arch: {}".format(arch))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval().to(device), arch


class CandidateReranker(object):
    """E 线二段重排:每句候选现算特征 → verifier 重打分排序。

    逐字移植自他机 test_refcoco.py 的 CandidateReranker(见
    /root/关键文件/关键脚本.txt),两处适配:Verifier 架构从
    tools/verifier_gft.py 导入(本仓库单一来源);CLIP 权重固定
    weights/chinese_clip_vitb16_full.bin(与他机同款 cn_clip 原生 ckpt)。
    特征与挖掘路径同协议(tools/mine_feats_gft.py + tools/mine_clip_gft.py),
    拼接顺序 [FPN RoI-256(P3-P6 按框面积分层 RoIAlign 7×7 均值池化)| 检测器
    文本塔 pooled-1024 | geom-6(原图归一化 x1,y1,x2,y2,w,h)| det 分-1 |
    冻结 CLIP 裁框余弦分-1] = 1288 维;候选 = det 分降序前 K(默认 20,同挖掘
    TopK);退化裁剪 CLIP 分记 -1(同口径)。FPN 输出经 forward hook 取自当句
    推理前向,与候选同源。
    """

    STRIDES = [8, 16, 32, 64]
    DIM_ROI, DIM_TEXT, DIM_GEOM, DIM_DET = 256, 1024, 6, 1

    def __init__(self, ckpt, model, device, topk=20, alpha=0.0, boxreg="",
                 stage2=""):
        from verifier_gft import Verifier  # noqa: 架构单一来源(tools/)
        from verifier_set_gft import CandidateSetVerifier  # noqa
        dim_in = self.DIM_ROI + self.DIM_TEXT + self.DIM_GEOM + self.DIM_DET + 1
        vck = torch.load(ckpt, map_location="cpu", weights_only=False)
        arch = vck.get("arch", "mlp")
        if arch == "candidate_set":
            allowed = {"dim_in", "token_dim", "context_length", "d_model",
                       "heads", "use_cross", "use_self", "use_geometry",
                       "use_containment", "ffn_dim", "dropout"}
            config = {key: value for key, value in vck.items()
                      if key in allowed}
            self.verifier = CandidateSetVerifier(**config)
            self.text_mode = vck.get("text_mode", "full")
            assert self.text_mode in ("full", "cls"), self.text_mode
        elif arch == "mlp":
            self.verifier = Verifier(dim_in=dim_in)
            self.text_mode = "pooled"
        else:
            raise ValueError("未知 verifier arch: {}".format(arch))
        self.verifier_arch = arch
        self.verifier.load_state_dict(vck["state_dict"])  # 键/形状不符即报错
        self.verifier.eval().to(device)
        self.boxreg = None
        self.boxreg_arch = ""
        if boxreg:
            self.boxreg, self.boxreg_arch = _load_boxreg_model(
                boxreg, dim_in, self.verifier_arch, alpha, device)
            if self.boxreg_arch == "legacy_boxreg_gate":
                from boxreg_set_gft import sha256_file
                expected = getattr(self.boxreg, "expected_verifier_sha256", "")
                if expected and sha256_file(ckpt) != expected:
                    raise ValueError("legacy gate 与 verifier SHA256 不匹配")
        self.stage2 = None
        if stage2:
            if self.verifier_arch != "candidate_set":
                raise ValueError("stage2 只允许 candidate_set verifier")
            if alpha != 0:
                raise ValueError("stage2 固定 alpha=0")
            from verifier_spatial_gft import load_spatial_model
            self.stage2, _sck = load_spatial_model(stage2, device)
        self.model = model
        self.device = device
        self.topk = topk
        self.alpha = alpha

        from cn_clip import clip as cnclip  # 延迟导入:存量评测不依赖 cn_clip
        self._cnclip = cnclip
        from PIL import Image
        self._Image = Image
        self._clip, self._clip_pre = cnclip.load_from_name(
            os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin"),
            device=device, vision_model_name="ViT-B-16",
            text_model_name="RoBERTa-wwm-ext-base-chinese",
            input_resolution=224)
        self._clip.eval()

        self._fpn_out = None  # 最近一次前向的 FPN 输出(P3-P6)
        model.fpn.register_forward_hook(self._grab_fpn)

    def _grab_fpn(self, _mod, _inp, out):
        self._fpn_out = out

    def _amp(self):
        """CLIP 半精度走 autocast(权重保持 fp32;model.half() 会踩 cn_clip
        视觉塔 LayerNorm 的 Float/Half 崩);CPU 冒烟退化为 fp32。"""
        if str(self.device).startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def _clip_text(self, sent):
        toks = self._cnclip.tokenize([sent]).to(self.device)
        with self._amp():
            e = self._clip.encode_text(toks)
        return F.normalize(e.float(), dim=-1)[0].cpu()

    @torch.no_grad()
    def _clip_crops(self, img_bgr, boxes, w, h, temb):
        """逐框原图裁剪 → CLIP 视觉塔 → 与句嵌入余弦;退化裁剪(<2px)记 -1。"""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        out = [-1.0] * len(boxes)
        buf, idxs = [], []
        for bi, (x1, y1, x2, y2) in enumerate(boxes.tolist()):
            xa = int(max(0.0, np.floor(min(x1, w))))
            ya = int(max(0.0, np.floor(min(y1, h))))
            xb = int(min(iw, np.ceil(min(max(x2, 0.0), w))))
            yb = int(min(ih, np.ceil(min(max(y2, 0.0), h))))
            if xb - xa < 2 or yb - ya < 2:
                continue
            buf.append(self._clip_pre(self._Image.fromarray(rgb[ya:yb, xa:xb])))
            idxs.append(bi)
        if not buf:
            return torch.tensor(out, dtype=torch.float32)
        with self._amp():
            x = torch.stack(buf).to(self.device)
            emb = self._clip.encode_image(x)
        emb = F.normalize(emb.float(), dim=-1).cpu()
        for bi, e in zip(idxs, emb):
            out[bi] = float(e @ temb)
        return torch.tensor(out, dtype=torch.float32)

    @torch.no_grad()
    def _roi_feats(self, meta, boxes):
        """FPN P3-P6 分层 RoIAlign 均值池化 → [K,256](镜像挖掘口径)。"""
        K = len(boxes)
        M = np.array(meta["warp_matrix"][0], dtype=np.float64)
        ih, iw = meta["img"].shape[2:]
        out = torch.zeros(K, self.DIM_ROI)
        boxes_w, lvls = [], []
        for (x1, y1, x2, y2) in boxes.tolist():
            pts3 = np.concatenate(
                [np.array([[x1, y1], [x2, y2]], dtype=np.float64),
                 np.ones((2, 1))], axis=1).T  # 3x2
            wp = (M @ pts3)[:2] if M.shape[0] > 2 else M @ pts3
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
            s = self.STRIDES[lvl]
            boxes_w.append([wx1 / s, wy1 / s, wx2 / s, wy2 / s])
            lvls.append(lvl)
        from torchvision.ops import roi_align
        for lvl in range(4):
            idx = [j for j, l in enumerate(lvls) if l == lvl]
            if not idx:
                continue
            bx = torch.tensor([boxes_w[j] for j in idx],
                              dtype=torch.float32, device=self.device)
            bx = torch.cat([torch.zeros(len(bx), 1, device=self.device), bx], dim=1)
            f = roi_align(self._fpn_out[lvl], bx, output_size=(7, 7),
                          spatial_scale=1.0, aligned=True).mean(dim=(2, 3))
            for j, ft in zip(idx, f):
                out[j] = ft.half().float().cpu()  # mirror: 挖掘 shard 按 fp16 存
        return out

    @torch.no_grad()
    def _roi_tokens(self, meta, boxes):
        """Un-pooled [K,49,256] token grids (shared module, fp16 mirror)."""
        from roi_tokens_gft import (
            assign_levels, roi_tokens_from_fpn, tokens_to_grid, warp_boxes)
        M = np.array(meta["warp_matrix"][0], dtype=np.float64)
        ih, iw = meta["img"].shape[2:]
        warped = warp_boxes(np.asarray(boxes, dtype=np.float64), M, iw, ih)
        assignments = assign_levels(warped)
        maps = roi_tokens_from_fpn(self._fpn_out, assignments, self.device)
        # 与挖掘口径一致:fp16 落盘后再进 fp32 模型。
        return tokens_to_grid(maps).half().float()

    @torch.no_grad()
    def score(self, sent, emb, img, meta, det, w, h,
              text_states=None, text_mask=None):
        """对单句候选重打分。det: [N,5] 原图坐标(任意序);返回
        (final_scores [K'], 候选列表),候选 = det 分降序前 topk(同挖掘)。"""
        cand = sorted(det, key=lambda v: -float(v[-1]))[: self.topk]
        boxes = np.array([c[:4] for c in cand],
                         dtype=np.float32).reshape(-1, 4)
        d_s = torch.tensor([c[4] for c in cand], dtype=torch.float32)
        roi = self._roi_feats(meta, boxes)
        text = emb[0].detach().half().float().cpu()  # mirror: shard 按 fp16 存
        g = torch.from_numpy(np.stack(
            [boxes[:, 0] / w, boxes[:, 1] / h, boxes[:, 2] / w, boxes[:, 3] / h,
             (boxes[:, 2] - boxes[:, 0]) / w, (boxes[:, 3] - boxes[:, 1]) / h],
            axis=1).astype(np.float32))
        temb = self._clip_text(sent)
        clp = self._clip_crops(img, boxes, float(w), float(h), temb)
        K = len(cand)
        x = torch.cat([roi, text.unsqueeze(0).expand(K, self.DIM_TEXT), g,
                       d_s.unsqueeze(1), clp.unsqueeze(1)], dim=1)
        if self.verifier_arch == "candidate_set":
            if text_states is None or text_mask is None:
                raise ValueError("candidate_set verifier 需要 text_states/text_mask")
            states = text_states.detach()
            if states.ndim == 2:
                states = states.unsqueeze(0)
            mask_t = text_mask.detach()
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)
            if self.text_mode == "cls":
                states, mask_t = states[:, :1], mask_t[:, :1]
            # 与挖掘侧车一致:token 状态先经 fp16 落盘口径,再进 fp32 模型。
            states = states.half().float()
            need_hidden = getattr(self, "boxreg_arch", "") == "gated_residual_boxreg"
            verifier_output = self.verifier(
                x.unsqueeze(0).to(self.device),
                torch.from_numpy(boxes).unsqueeze(0).to(self.device),
                torch.tensor([float(w)], device=self.device),
                torch.tensor([float(h)], device=self.device),
                torch.ones((1, K), dtype=torch.bool, device=self.device),
                states.to(self.device), mask_t.to(self.device),
                return_hidden=need_hidden,
            )
            if need_hidden:
                verifier_scores, hidden_set = verifier_output
                hidden_set = hidden_set[0]
            else:
                verifier_scores = verifier_output
                hidden_set = None
            v = verifier_scores[0].float().cpu()
        else:
            v = self.verifier(x.to(self.device)).float().cpu()
        if getattr(self, "stage2", None) is not None:
            # 二段精校验:冻结 V4 取前 5 名,在 token 图上重打分并回填。
            topm = min(5, K)
            order = torch.argsort(v, descending=True)[:topm]
            token_rows = torch.zeros(1, 5, dtype=torch.long)
            token_rows[0, :topm] = order.long()
            tokens = torch.zeros(1, 5, 49, 256, dtype=torch.float32)
            if topm:
                grids = self._roi_tokens(meta, boxes[order.numpy()])
                tokens[0, :topm] = grids
            token_mask = torch.zeros(1, 5, dtype=torch.bool)
            token_mask[0, :topm] = True
            s2 = self.stage2(
                x.unsqueeze(0).to(self.device),
                torch.from_numpy(boxes).unsqueeze(0).to(self.device),
                torch.tensor([float(w)], device=self.device),
                torch.tensor([float(h)], device=self.device),
                torch.ones((1, K), dtype=torch.bool, device=self.device),
                states.to(self.device), mask_t.to(self.device),
                tokens=tokens.to(self.device), token_mask=token_mask.to(self.device),
                token_rows=token_rows.to(self.device))
            v = torch.full((K,), -1e4, dtype=torch.float32)
            v[order] = s2[0, order].float().cpu()
        d = None
        if self.boxreg is not None:
            if getattr(self, "boxreg_arch", "") in (
                    "gated_residual_boxreg", "legacy_boxreg_gate"):
                # New heads strictly select first, then evaluate only that row.
                selected = int(torch.argmax(v))
                sorted_scores = torch.sort(v, descending=True).values
                margin = (float(sorted_scores[0] - sorted_scores[1])
                          if K > 1 else 0.0)
                selection = torch.tensor(
                    [[float(v[selected]), margin, K / 20.0]],
                    dtype=torch.float32, device=self.device)
                selected_hidden = None
                if getattr(self, "boxreg_arch", "") == "gated_residual_boxreg":
                    if self.boxreg.context_dim:
                        selected_hidden = hidden_set[selected:selected + 1]
                    selected_delta = self.boxreg(
                        x[selected:selected + 1].to(self.device), selection,
                        selected_hidden).float().cpu()
                else:
                    selected_delta = self.boxreg(
                        x[selected:selected + 1].to(self.device),
                        selection).float().cpu()
                d = torch.zeros((K, 4), dtype=torch.float32)
                d[selected] = selected_delta[0]
            else:
                d = self.boxreg(x.to(self.device)).float().cpu()
        if self.alpha > 0:  # 同 verifier_gft.sweep:句内 znorm 后线性融合
            dz = (d_s - d_s.mean()) / (d_s.std() + 1e-8)
            vz = (v - v.mean()) / (v.std() + 1e-8)
            return self.alpha * dz + (1 - self.alpha) * vz, cand, d
        return v, cand, d


def main():
    args = parse_args()
    load_config(cfg, args.config)

    model_cfg = copy.deepcopy(cfg.model)
    is_ft = model_cfg.arch.get("name") == "NanoDetTextFT"
    model_cfg.arch.pop("class_names", None)
    if not is_ft:
        model_cfg.arch.pop("text_encoder", None)
    elif args.checkpoint_text_init:
        enc_cfg = model_cfg.arch.setdefault("text_encoder", {})
        enc_cfg["ckpt_path"] = None
        enc_cfg["allow_checkpoint_init"] = True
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
    reranker = None
    if args.rerank:
        reranker = CandidateReranker(
            args.rerank, model, args.device,
            topk=args.rerank_topk, alpha=args.rerank_alpha,
            boxreg=args.rerank_boxreg, stage2=args.rerank_stage2)
        print("[rec] rerank: arch={} dim=1288 topk={} α={} boxreg={} stage2={}".format(
            reranker.verifier_arch, args.rerank_topk, args.rerank_alpha,
            "on" if reranker.boxreg is not None else "off",
            "on" if reranker.stage2 is not None else "off"), flush=True)
    n_ok = n_tot = 0
    recs = []
    t0 = time.time()
    for i, info in enumerate(imgs):
        sent = texts.get(str(info["id"]))
        if not sent:
            continue
        img = cv2.imread(os.path.join(args.img_dir, info["file_name"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        text_states = text_mask = None
        if reranker is not None and reranker.verifier_arch == "candidate_set":
            if not is_ft:
                raise ValueError("candidate_set verifier 需要 FT 文本塔 token 状态")
            # 一次前向同时取 pooled 句向量与 token 状态;pooled 仍供 1288 维特征。
            emb, text_states, text_mask = encoder.embed_texts_with_states([sent])
        else:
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
        ok, best_iou = 0, 0.0
        vscores = None  # 每句重置,防空候选句泄漏上一句的框
        cand = None
        if det:
            if reranker is not None:
                # E 线重排:候选 det 分降序截前 K → verifier 重打分;按重排后取 top-1
                vscores, cand, deltas = reranker.score(
                    sent, emb, img, meta, det, w, h,
                    text_states=text_states, text_mask=text_mask)
                j = int(torch.argsort(vscores, descending=True)[0])
                top = list(cand[j])
                if deltas is not None:  # ② 框回归微调 top-1
                    c = top[:4]
                    bw, bh = max(c[2] - c[0], 1e-3), max(c[3] - c[1], 1e-3)
                    d = deltas[j].tolist()
                    if getattr(reranker, "boxreg_arch", "") == "gated_residual_boxreg":
                        from boxreg_set_gft import apply_delta_to_candidate
                        top = apply_delta_to_candidate(
                            top, d, reject_invalid=True)
                    else:
                        top = [c[0] + d[0] * bw, c[1] + d[1] * bh,
                               c[2] + d[2] * bw, c[3] + d[3] * bh, top[4]]
            else:
                top = max(det, key=lambda v: v[-1])
            for gx, gy, gw, gh in gt_by_img.get(info["id"], []):
                iou = iou_xyxy_xywh(top[:4], (gx, gy, gw, gh))
                if iou > best_iou:
                    best_iou = iou
                if iou >= IOU_THRESHOLD:
                    ok = 1
                    n_ok += 1
                    break
        if args.dump:
            rec = dict(
                sent_id=info["id"], ok=ok, iou=round(best_iou, 4),
                score=round(float(top[-1]), 4) if det else None,
                pred=[round(float(v), 1) for v in top[:4]] if det else None,
            )
            if reranker is not None and vscores is not None:
                # rerank_scores/rerank_boxes 同 cand 序(det 分降序,与分数向量
                # 对齐);选出的 top-1 另见 pred/score
                rec.update(
                    vscore=round(float(vscores.max()), 4),
                    rerank_scores=[round(float(v), 4) for v in vscores],
                    rerank_boxes=[[round(float(v), 1) for v in c[:4]]
                                  for c in cand])
            recs.append(rec)
        if (i + 1) % 200 == 0:
            print("[rec] {}/{} acc@0.5 = {:.4f} ({:.1f} ref/s)".format(
                i + 1, len(imgs), n_ok / max(n_tot, 1),
                (i + 1) / max(time.time() - t0, 1e-9)), flush=True)
    print("[rec] DONE: {}/{} = {:.4f} acc@0.5 (IoU>=0.5, top-1)".format(
        n_ok, n_tot, n_ok / max(n_tot, 1)))
    if args.dump:
        with open(args.dump, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print("[rec] dumped {} per-sentence results -> {}".format(
            len(recs), args.dump))


if __name__ == "__main__":
    main()
