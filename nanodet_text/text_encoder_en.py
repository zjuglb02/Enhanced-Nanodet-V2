# -*- coding: utf-8 -*-
# 冻结的英文 CLIP 文本编码器(OpenAI CLIP ViT-B/16 文本塔)。
# 权重: tools/prepare_english_clip.py 下载官方 jit 包并抽取文本塔
#       -> weights/clip_vitb16_en_text.bin(fp16,仅含文本侧张量)。
# 与 ChineseCLIPTextEncoder 同接口:tokenize / embed_ids / embed_texts /
# embed_class_names,输出 L2 归一化的 512 维嵌入(OpenAI CLIP 文本投影同为 512 维,
# 与 NanoDetTextHead embed_dim=512 兼容)。
# 注意:两种编码器的嵌入空间互不相通——切换编码器必须重新生成句嵌入(sent_emb.npy)
# 并重新训练/评测,不能在既有中文 CLIP 权重的模型上直接换英文嵌入。

import os
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_CONTEXT_LENGTH = 77
DEFAULT_TEMPLATES = ("{}",)

# ViT-B/16 文本塔常量(OpenAI CLIP)
EMBED_DIM = 512
CONTEXT_LENGTH = 77
VOCAB_SIZE = 49408
TRANSFORMER_WIDTH = 512
TRANSFORMER_HEADS = 8
TRANSFORMER_LAYERS = 12
VISION_WIDTH = 768
IMAGE_RESOLUTION = 224


def build_openai_clip_struct():
    """构建 OpenAI CLIP ViT-B/16 结构(不含权重,仅用其模块定义)。"""
    from clip.model import CLIP

    return CLIP(
        embed_dim=EMBED_DIM,
        image_resolution=IMAGE_RESOLUTION,
        vision_layers=12,
        vision_width=VISION_WIDTH,
        vision_patch_size=16,
        context_length=CONTEXT_LENGTH,
        vocab_size=VOCAB_SIZE,
        transformer_width=TRANSFORMER_WIDTH,
        transformer_heads=TRANSFORMER_HEADS,
        transformer_layers=TRANSFORMER_LAYERS,
    )


class CLIPEnTextEncoder(torch.nn.Module):
    """冻结的英文 CLIP 文本塔,接口与 ChineseCLIPTextEncoder 对齐。

    Args:
        ckpt_path (str): prepare_english_clip.py 产出的文本塔 checkpoint。
            文件缺失时可传 None,回退到 clip.load 现场下载/读缓存(需网络)。
        device (str): 编码设备,默认自动选择。
        context_length (int): 序列长度,OpenAI CLIP 为 77。
    """

    def __init__(self, ckpt_path=None, device=None, context_length=DEFAULT_CONTEXT_LENGTH):
        super(CLIPEnTextEncoder, self).__init__()
        clip = build_openai_clip_struct()
        sd = self._load_state_dict(ckpt_path)
        missing, unexpected = clip.load_state_dict(sd, strict=False)
        assert not unexpected, "unexpected keys: {}".format(unexpected[:5])
        bad = [k for k in missing
               if not (k.startswith("visual") or k in ("logit_scale",))]
        assert not bad, "missing non-visual keys: {}".format(bad[:5])

        import clip as openai_clip

        self._openai_clip = openai_clip
        self.token_embedding = clip.token_embedding
        self.positional_embedding = clip.positional_embedding
        self.transformer = clip.transformer
        self.ln_final = clip.ln_final
        self.text_projection = clip.text_projection
        self.context_length = context_length
        # 因果掩码已由 CLIP(**cfg) 构造时烘焙进 transformer 各 ResidualAttentionBlock
        # (clip 1.0 接口:attn_mask 走构造器,不走 forward),无需在此另建 buffer。
        del clip  # 丢弃视觉塔结构,不占用内存

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        # 统一 fp32:clip 1.0 的 LayerNorm/MultiheadAttention 为 fp32 语义,
        # fp16 权重会与内部 .type(torch.float32) 转换冲突;63M 参数 fp32 仅 254MB
        self.to(_default_device(device)).float()
        self._fp16 = False

    @staticmethod
    def _load_state_dict(ckpt_path):
        # 返回 fp16 张量即可:load_state_dict 拷入 fp32 模块时自动转型,
        # 避免 2GB cgroup 下的 fp32 全量复制
        if ckpt_path and Path(ckpt_path).exists():
            ckpt = torch.load(ckpt_path, map_location="cpu")
            sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            return sd
        # 回退:现场下载/读官方缓存(~/.cache/clip),jit 的 state_dict 键名一致
        import clip.clip as openai_clip

        path = openai_clip._download(
            openai_clip._MODELS["ViT-B/16"],
            os.path.expanduser("~/.cache/clip"))
        jit = torch.jit.load(path, map_location="cpu")
        sd = jit.state_dict()
        del jit
        return {k: v for k, v in sd.items()
                if not k.startswith("visual.") and k != "logit_scale"}

    @property
    def device(self):
        return self.token_embedding.weight.device

    def tokenize(self, texts):
        return self._openai_clip.tokenize(
            list(texts), context_length=self.context_length, truncate=True
        ).to(self.device)

    @torch.no_grad()
    def embed_ids(self, ids):
        """ids: LongTensor [n, 77] -> L2 归一化嵌入 [n, 512](复刻 clip.encode_text)。"""
        dtype = self.token_embedding.weight.dtype
        x = self.token_embedding(ids).type(dtype) + self.positional_embedding.type(dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(dtype)
        x = x[torch.arange(x.shape[0], device=x.device), ids.argmax(dim=-1)] @ self.text_projection
        return F.normalize(x.float(), dim=-1)

    @torch.no_grad()
    def embed_texts(self, texts):
        return self.embed_ids(self.tokenize(texts))

    @torch.no_grad()
    def embed_class_names(self, names, templates=DEFAULT_TEMPLATES):
        """对词表做模板化编码;多模板取均值后再归一化。"""
        if isinstance(templates, str):
            templates = [templates]
        embs = [self.embed_texts([t.format(n) for n in names]) for t in templates]
        emb = torch.stack(embs, dim=0).mean(dim=0)
        return F.normalize(emb, dim=-1)


def _default_device(device):
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"
