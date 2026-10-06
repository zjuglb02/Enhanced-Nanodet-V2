# -*- coding: utf-8 -*-
# 冻结的 Chinese-CLIP 文本编码器。
# 权重: OFA-Sys/chinese-clip-vit-base-patch16 的 cn_clip 原生 checkpoint
#       (tools/prepare_chinese_clip.py 下载到 weights/chinese_clip_vitb16_full.bin)。
# 只保留文本塔(BERT)+ text_projection,输出 L2 归一化的 512 维嵌入;
# 视觉塔在加载后被丢弃,不进入检测模型的 checkpoint。

import json
from pathlib import Path

import torch
import torch.nn.functional as F

VISION_CONFIG = "ViT-B-16"
TEXT_CONFIG = "RoBERTa-wwm-ext-base-chinese"
DEFAULT_CONTEXT_LENGTH = 52
DEFAULT_TEMPLATES = ("一张{}的照片",)


def _model_config_path(filename):
    import cn_clip

    return Path(cn_clip.__file__).resolve().parent / "clip" / "model_configs" / filename


def build_clip_struct(text_config=TEXT_CONFIG, vision_config=VISION_CONFIG):
    """按 cn_clip 自带配置构建 CLIP 结构(不含权重);配置对可换(如 RN50+RBT3)。"""
    from cn_clip.clip.model import CLIP

    cfg = {}
    for fname in ("{}.json".format(vision_config), "{}.json".format(text_config)):
        with open(_model_config_path(fname), "r") as f:
            cfg.update(json.load(f))
    if isinstance(cfg.get("vision_layers"), str):  # RN50 等存成 "[3,4,6,3]",同 cn_clip utils
        cfg["vision_layers"] = eval(cfg["vision_layers"])
    return CLIP(**cfg)


def build_text_encoder(cfg=None):
    """按配置构建文本编码器(训练配置与评测脚本共用的唯一分发点)。

    Args:
        cfg (dict, optional): {"name": "chinese_clip"|"clip_en", ...其余参数透传给对应类}。
            name 缺省为 "chinese_clip",既有配置行为不变。
            注意两种编码器嵌入空间互不相通:切换后必须用同一编码器重新生成
            sent_emb.npy,并重新训练/评测。

    Returns:
        ChineseCLIPTextEncoder 或 CLIPEnTextEncoder(接口一致,均输出 L2 归一化 512 维)。
    """
    cfg = dict(cfg or {})
    name = cfg.pop("name", "chinese_clip")
    if name in ("clip_en", "english_clip", "openai_clip"):
        from .text_encoder_en import CLIPEnTextEncoder

        return CLIPEnTextEncoder(**cfg)
    if name == "chinese_clip":
        return ChineseCLIPTextEncoder(**cfg)
    if name in ("chinese_clip_rbt3", "rbt3"):
        from .text_encoder_rbt3 import CLIPRbt3TextEncoder

        return CLIPRbt3TextEncoder(**cfg)
    raise ValueError(
        "unknown text encoder name: {} (expected chinese_clip / clip_en / "
        "chinese_clip_rbt3)".format(name)
    )


def load_clip_state_dict(ckpt_path):
    """读取 cn_clip 原生 checkpoint(兼容裸 state_dict / {'state_dict': ...} / module. 前缀)。"""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt
    keys = list(sd.keys())
    if keys and keys[0].startswith("module."):
        sd = {k[len("module."):]: v for k, v in sd.items() if "bert.pooler" not in k}
    return sd


def _default_device(device):
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class ChineseCLIPTextEncoder(torch.nn.Module):
    """冻结的中文 CLIP 文本塔,仅用于把词表编码成嵌入矩阵。

    Args:
        ckpt_path (str): cn_clip 原生 checkpoint 路径。
        device (str): 编码设备,默认自动选择。
        context_length (int): tokenize 的序列长度,与 cn_clip 一致(52)。
    """

    def __init__(self, ckpt_path, device=None, context_length=DEFAULT_CONTEXT_LENGTH,
                 text_config=TEXT_CONFIG, vision_config=VISION_CONFIG):
        super(ChineseCLIPTextEncoder, self).__init__()
        clip = build_clip_struct(text_config, vision_config)
        sd = load_clip_state_dict(ckpt_path)
        missing, unexpected = clip.load_state_dict(sd, strict=False)
        assert not unexpected, "unexpected keys: {}".format(unexpected[:5])
        # 允许权重文件只含文本塔;反之(全量)也允许
        bad = [k for k in missing if not (k.startswith("visual") or k == "logit_scale")]
        assert not bad, "missing non-visual keys: {}".format(bad[:5])

        from cn_clip.clip import _tokenizer

        self.tokenizer = _tokenizer
        self.bert = clip.bert
        self.text_projection = clip.text_projection
        self.context_length = context_length
        del clip  # 丢弃视觉塔结构,不占用显存

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.to(_default_device(device))

    @property
    def device(self):
        return self.bert.embeddings.word_embeddings.weight.device

    def tokenize(self, texts):
        from cn_clip.clip import tokenize

        return tokenize(list(texts), context_length=self.context_length).to(self.device)

    @torch.no_grad()
    def embed_ids(self, ids):
        """ids: LongTensor [n, L] -> L2 归一化嵌入 [n, 512]。"""
        pad_index = self.tokenizer.vocab["[PAD]"]
        attn_mask = ids.ne(pad_index).to(self.bert.embeddings.word_embeddings.weight.dtype)
        x = self.bert(ids, attention_mask=attn_mask)[0]
        x = x[:, 0, :] @ self.text_projection  # [CLS] 位置投影,同 cn_clip encode_text
        return F.normalize(x, dim=-1)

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
