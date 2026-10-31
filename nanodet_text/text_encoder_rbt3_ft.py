# -*- coding: utf-8 -*-
# RBT3 文本塔微调版。与冻结版(CLIPRbt3TextEncoder)结构完全一致,区别:
#   1) 只构建文本塔:直接 BertModel + text_projection,不经完整 CLIP
#      (视觉塔只是随机初始化后即被丢弃,白占内存);
#   2) 末两层 transformer(bert.encoder.layer.1/.2,共 3 层)与
#      text_projection [768,1024] 解冻参与训练。cn_clip 的 BertPooler 被官方
#      注释禁用,池化 = 纯 CLS 取位、无独立参数——"pooling 层微调"在本架构
#      下即 text_projection 的微调。
#   3) embed_ids 不带 @torch.no_grad,梯度可回传(端到端微调的关键);
#   4) 被 NanoDetTextFT 注册为子模块,随 .to(device) 与 ckpt 保存/恢复。
# 冻结前缀(bert.embeddings + encoder.layer.0)保持 eval:dropout 若在训练态
# 打开,会给无梯度补偿的前缀注入噪声。

import torch
import torch.nn.functional as F

from .text_encoder import DEFAULT_CONTEXT_LENGTH, load_clip_state_dict

# cn_clip/clip/model_configs/RBT3-chinese.json 的值(与 build_clip_struct 同源,
# 硬编码以免运行时读包内路径)
_BERT_CFG = dict(
    vocab_size_or_config_json_file=21128,
    hidden_size=768,
    num_hidden_layers=3,
    num_attention_heads=12,
    intermediate_size=3072,
    hidden_act="gelu",
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
    max_position_embeddings=512,
    type_vocab_size=2,
    initializer_range=0.02,
    layer_norm_eps=1e-12,
)


class CLIPRbt3TextEncoderFT(torch.nn.Module):
    """RBT3 文本塔,末两层 + text_projection 可微调,输出 L2 归一化 [n,1024]。

    Args:
        ckpt_path (str): tools/prepare_rbt3_lean.py 产出的文本塔权重
            (weights/chinese_clip_rbt3_text.bin,键 bert.* + text_projection)。
        context_length (int): tokenize 定长,与 cn_clip 一致(52)。
        grad_checkpointing (bool): BertModel 梯度检查点(省显存换重算,默认关)。
    """

    def __init__(self, ckpt_path, context_length=DEFAULT_CONTEXT_LENGTH,
                 grad_checkpointing=False):
        super(CLIPRbt3TextEncoderFT, self).__init__()
        from cn_clip.clip.configuration_bert import BertConfig
        from cn_clip.clip.modeling_bert import BertModel
        from cn_clip.clip import _tokenizer

        self.tokenizer = _tokenizer
        self.context_length = context_length
        bert = BertModel(BertConfig(**_BERT_CFG))
        sd = load_clip_state_dict(ckpt_path)
        bert_sd = {k[len("bert."):]: v for k, v in sd.items() if k.startswith("bert.")}
        proj = sd.get("text_projection")
        assert proj is not None, "ckpt 缺 text_projection: {}".format(ckpt_path)
        missing, unexpected = bert.load_state_dict(bert_sd, strict=False)
        bad = [k for k in missing if "pooler" not in k]
        assert not bad and not unexpected, (
            "RBT3 权重加载异常: missing={} unexpected={}".format(bad[:3], unexpected[:3])
        )
        self.bert = bert
        self.text_projection = torch.nn.Parameter(proj.clone())
        self.embed_dim = int(self.text_projection.shape[1])
        if grad_checkpointing and hasattr(self.bert, "set_grad_checkpointing"):
            self.bert.set_grad_checkpointing(True)
        self._freeze_prefix()
        self.eval()

    @property
    def device(self):
        return self.bert.embeddings.word_embeddings.weight.device

    def _freeze_prefix(self):
        for p in self.bert.embeddings.parameters():
            p.requires_grad_(False)
        for p in self.bert.encoder.layer[0].parameters():
            p.requires_grad_(False)
        for layer in self.bert.encoder.layer[1:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        self.text_projection.requires_grad_(True)

    def train(self, mode=True):
        super(CLIPRbt3TextEncoderFT, self).train(mode)
        if mode:
            # 冻结前缀强制 eval:dropout 打开会给无梯度前缀注入噪声
            self.bert.embeddings.eval()
            self.bert.encoder.layer[0].eval()
        return self

    def trainable_parameters(self):
        """可训练参数(冒烟校验用:应为 layer.1/layer.2 + text_projection)。"""
        return [p for p in self.parameters() if p.requires_grad]

    def tokenize(self, texts):
        from cn_clip.clip import tokenize

        return tokenize(list(texts), context_length=self.context_length).to(self.device)

    def embed_ids(self, ids):
        """ids: LongTensor [n, L] -> L2 归一化嵌入 [n, D];**带梯度**。"""
        pad_index = self.tokenizer.vocab["[PAD]"]
        attn_mask = ids.ne(pad_index).to(self.bert.embeddings.word_embeddings.weight.dtype)
        x = self.bert(ids, attention_mask=attn_mask)[0]
        x = x[:, 0, :] @ self.text_projection  # [CLS] 位置投影,同 cn_clip encode_text
        return F.normalize(x, dim=-1)

    @torch.no_grad()
    def embed_texts(self, texts):
        return self.embed_ids(self.tokenize(texts))
