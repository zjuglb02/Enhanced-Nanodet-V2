# -*- coding: utf-8 -*-
# Chinese-CLIP 视觉编码器,用于"图例查图"(以一张参考图作为开放词汇 query)。
# 与文本塔共享同一个 512 维对齐空间,因此参考图裁块的嵌入可以直接
# 送入 NanoDetTextHead.set_text_embeddings 作为分类权重。

import torch
import torch.nn.functional as F

from .text_encoder import _default_device, build_clip_struct, load_clip_state_dict

INPUT_RESOLUTION = 224


class ChineseCLIPVisualEncoder(torch.nn.Module):
    """冻结的中文 CLIP 视觉塔(仅推理使用)。

    Args:
        ckpt_path (str): cn_clip 原生 checkpoint 路径。
        device (str): 推理设备,默认自动选择。
    """

    def __init__(self, ckpt_path, device=None):
        super(ChineseCLIPVisualEncoder, self).__init__()
        clip = build_clip_struct()
        sd = load_clip_state_dict(ckpt_path)
        missing, unexpected = clip.load_state_dict(sd, strict=False)
        assert not unexpected, "unexpected keys: {}".format(unexpected[:5])
        bad = [k for k in missing if not (k == "logit_scale")]
        assert not bad, "missing keys: {}".format(bad[:5])

        from cn_clip.clip import image_transform

        self.clip = clip
        self.transform = image_transform(INPUT_RESOLUTION)

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.to(_default_device(device))

    @property
    def device(self):
        return self.clip.visual.conv1.weight.device

    @torch.no_grad()
    def convert_to_fp16(self):
        """按 cn_clip 官方方式转半精度:只转 Conv/Linear/投影,LayerNorm 保持
        fp32(cn_clip 的 LayerNorm 前向会把输入升回 fp32,整体 .half() 会破坏
        该约定并报 dtype 不匹配)。"""
        from cn_clip.clip.model import convert_weights

        convert_weights(self.clip.visual)

    @torch.no_grad()
    def embed_tensor(self, batched_img):
        """已预处理的图块张量 [n, 3, 224, 224] -> L2 归一化嵌入 [n, 512]。"""
        # 不走 clip.encode_image:它的输入 dtype 跟随 logit_scale(常驻 fp32),
        # 这里直接按视觉塔权重 dtype 送入,fp16 模型也能正确运行
        dtype = self.clip.visual.conv1.weight.dtype
        feat = self.clip.visual(batched_img.to(self.device, dtype=dtype))
        return F.normalize(feat.float(), dim=-1)

    @torch.no_grad()
    def embed_pil(self, pil_imgs):
        """PIL Image 或其列表 -> [n, 512]。"""
        from PIL import Image

        if isinstance(pil_imgs, Image.Image):
            pil_imgs = [pil_imgs]
        import torch as _torch

        batch = _torch.stack([self.transform(img) for img in pil_imgs], dim=0)
        return self.embed_tensor(batch)

    @torch.no_grad()
    def embed_crop(self, img_bgr, boxes=None):
        """OpenCV BGR 图(可带裁剪框列表) -> [n, 512]。

        Args:
            img_bgr (np.ndarray): BGR 图像。
            boxes (list[list[int]], optional): [x0, y0, x1, y1] 裁剪框;缺省用整图。
        """
        import cv2

        if boxes is None:
            crops = [img_bgr]
        else:
            h, w = img_bgr.shape[:2]
            crops = []
            for x0, y0, x1, y1 in boxes:
                x0, y0 = max(int(x0), 0), max(int(y0), 0)
                x1, y1 = min(int(x1), w), min(int(y1), h)
                crops.append(img_bgr[y0:y1, x0:x1])
        from PIL import Image

        pil_imgs = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
        return self.embed_pil(pil_imgs)
