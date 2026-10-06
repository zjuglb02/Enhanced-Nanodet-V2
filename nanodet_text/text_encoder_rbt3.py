# -*- coding: utf-8 -*-
# 冻结的 CN-CLIP 最小文本塔:RBT3(3 层 RoBERTa-wwm,BERT-base 宽度,~38M 参数)。
# 权重: OFA-Sys/chinese-clip-rn50 的 cn_clip 原生 checkpoint(RN50 视觉塔的官方搭档)
#       (tools/prepare_rn50_rbt3.py 下载并抽出文本塔 -> weights/chinese_clip_rbt3_text.bin)。
# 与 12 层版同一条前向路径:tokenize(52) -> BERT -> [CLS] @ text_projection -> L2 归一化;
# 输出维度由 RN50 的官方投影决定 = 1024(RN50 对齐空间),检测头 embed_dim 须配 1024
# (见 config/refcoco_text_416_s_merged_rbt3.yml)。嵌入空间与 ViT-B/16 版互不相通,
# 切换必须重出 sent_emb.npy 并重训。

from .text_encoder import DEFAULT_CONTEXT_LENGTH, ChineseCLIPTextEncoder


class CLIPRbt3TextEncoder(ChineseCLIPTextEncoder):
    """CN-CLIP 最小文本塔 RBT3(3 层,~38M),输出 L2 归一化 1024 维嵌入。"""

    TEXT_CONFIG = "RBT3-chinese"
    VISION_CONFIG = "RN50"

    def __init__(self, ckpt_path, device=None, context_length=DEFAULT_CONTEXT_LENGTH):
        super(CLIPRbt3TextEncoder, self).__init__(
            ckpt_path, device=device, context_length=context_length,
            text_config=self.TEXT_CONFIG, vision_config=self.VISION_CONFIG,
        )
