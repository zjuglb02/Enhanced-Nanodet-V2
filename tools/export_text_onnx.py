# -*- coding: utf-8 -*-
"""NanoDet-Text → ONNX 导出(文本条件版,新增文件,不改上游 export_onnx.py)。

导出图:
    输入  data     [B, 3, H, W]   归一化后的网络输入(与 val pipeline 一致)
    输入  text_emb [B, 512]       CLIP 句嵌入(L2 归一化在图内完成,喂裸嵌入即可)
    输出  output   [B, N, K + 4*(reg_max+1)]
          N = Σ ceil(H/s)·ceil(W/s)(s ∈ strides),K = 句子数(逐样本条件,K=1)
          cls 列已在图内过 sigmoid;reg 列需解码(见 tools/onnx_infer_text.py)

注意:
    - 文本编码器(Chinese-CLIP 文本塔)**不在 ONNX 图内**:句子 → 嵌入这一步
      仍用 PyTorch 编码器(nanodet_text.build_text_encoder)离线完成;
      嵌入空间与训练词表绑定,换编码器须换权重。
    - aux 头仅训练期使用,不导出。
    - 头的 ONNX 分支 _forward_onnx 含 einsum(bkd,bdn->bkn),opset ≥ 12。

用法(仓库根目录):
    python tools/export_text_onnx.py \
        --cfg_path config/refcoco_text_416_s_merged_ep12fin.yml \
        --model_path weights/enhanced_nanodet_416_text_refcoco_ep12fin.ckpt \
        --out_path onnx_weights/nanodet_text_416_refcoco_ep12fin.onnx
"""

import argparse
import copy
import os
import sys

sys.path.append(os.getcwd())

import numpy as np
import onnx
import torch
import torch.nn.functional as F

import nanodet_text  # noqa: F401  注册 NanoDetText(build_model 补丁,必须先导入)
from nanodet.model.arch import build_model
from nanodet.util import Logger, cfg, load_config, load_model_weight


class _PrintLogger(object):
    def log(self, msg):
        print(msg, flush=True)

    def info(self, msg):
        pass


def load_raw_weights(model, ckpt_path, logger):
    """永远取 raw 权重(与 test_refcoco.py --weights raw 同逻辑)。

    ckpt 若含 avg_model(EMA),其热启动从未同步,推理必须用 model.* 前缀键。
    """
    ckpt = torch.load(ckpt_path, map_location=lambda s, loc: s)
    sd = ckpt.get("state_dict", ckpt)
    has_avg = any(k.startswith("avg_model.") for k in sd)
    if not has_avg:
        load_model_weight(model, ckpt, logger)
        return "raw"
    msd = model.state_dict()
    raw = {k[len("model."):]: v for k, v in sd.items()
           if k.startswith("model.") and k[len("model."):] in msd}
    model.load_state_dict(raw, strict=False)
    return "raw (剔除 avg_model, {}/{} 键)".format(
        sum(1 for k in raw if k in msd), len(raw))


class TextCondWrapper(torch.nn.Module):
    """把逐样本文本条件包成 ONNX 输入。

    前向时将 text_emb [B,512] 归一化成 [B,1,512] 注入主头(与
    forward_train 的 batch_emb 路径一致),随后走 backbone→fpn→head;
    导出追踪期间 head.forward 自动进入 _forward_onnx 分支。
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data, text_emb):
        m = self.model
        emb = F.normalize(text_emb, dim=-1).unsqueeze(1)  # [B,1,D]
        m.head.set_batch_text_embeddings(emb)
        feat = m.backbone(data)
        fpn_feat = m.fpn(feat)
        return m.head(fpn_feat)


def main(cfg_path, model_path, out_path, input_shape=None, opset=12, simplify=True):
    load_config(cfg, cfg_path)

    model_cfg = copy.deepcopy(cfg.model)
    model_cfg.arch.pop("class_names", None)
    if model_cfg.arch.get("name") == "NanoDetTextFT":
        # FT 版:文本塔是模型子模块,构造需要配置段;ONNX 图绕过它
        # (TextCondWrapper 只走 backbone→fpn→head),指向仓库内权重即可构造
        _repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_cfg.arch["text_encoder"]["ckpt_path"] = os.path.join(
            _repo, "weights", "chinese_clip_rbt3_text.bin")
    else:
        model_cfg.arch.pop("text_encoder", None)
    model_cfg.arch.pop("templates", None)
    model = build_model(model_cfg)
    mode = load_raw_weights(model, model_path, _PrintLogger())
    print("[export] weights: {}".format(mode), flush=True)
    model.eval()

    if input_shape is None:
        input_shape = cfg.data.val.input_size  # [w, h]
    h, w = int(input_shape[1]), int(input_shape[0])
    dummy_img = torch.randn(1, 3, h, w)
    embed_dim = int(cfg.model.arch.head.get("embed_dim", 512))
    dummy_emb = torch.randn(1, embed_dim)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    wrapper = TextCondWrapper(model.cpu())
    torch.onnx.export(
        wrapper,
        (dummy_img, dummy_emb),
        out_path,
        verbose=False,
        keep_initializers_as_inputs=True,
        opset_version=opset,
        input_names=["data", "text_emb"],
        output_names=["output"],
        dynamic_axes={
            "data": {0: "batch"},
            "text_emb": {0: "batch"},
            "output": {0: "batch"},
        },
    )
    print("[export] finished exporting onnx -> {}".format(out_path), flush=True)

    if simplify:
        try:
            import onnxsim
            input_data = {
                "data": dummy_img.numpy(),
                "text_emb": dummy_emb.numpy(),
            }
            model_sim, flag = onnxsim.simplify(out_path, input_data=input_data)
            if flag:
                onnx.save(model_sim, out_path)
                print("[export] simplify onnx successfully")
            else:
                print("[export] simplify onnx failed (keep unsimplified)")
        except ImportError:
            print("[export] onnxsim 未安装,跳过 simplify")

    m = onnx.load(out_path)
    onnx.checker.check_model(m)
    ins = [(i.name, [d.dim_value if d.HasField("dim_value") else d.dim_param
                     for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
    outs = [(o.name, [d.dim_value if d.HasField("dim_value") else d.dim_param
                      for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
    print("[export] inputs: {}".format(ins))
    print("[export] output: {}".format(outs))
    print("[export] opset: {}".format(m.opset_import[0].version))


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Convert NanoDet-Text .ckpt to onnx (text emb as graph input).",
    )
    parser.add_argument("--cfg_path", type=str, required=True, help=".yml 配置")
    parser.add_argument("--model_path", type=str, required=True, help=".ckpt 权重")
    parser.add_argument("--out_path", type=str, required=True, help="onnx 输出路径")
    parser.add_argument("--input_shape", type=str, default=None,
                        help="覆盖输入尺寸,如 416,416(默认取 cfg val input_size)")
    parser.add_argument("--opset", type=int, default=12,
                        help="einsum 需 >= 12")
    parser.add_argument("--no-simplify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    shape = None
    if args.input_shape:
        shape = tuple(map(int, args.input_shape.split(",")))
        assert len(shape) == 2
    main(args.cfg_path, args.model_path, args.out_path, shape,
         opset=args.opset, simplify=not args.no_simplify)
