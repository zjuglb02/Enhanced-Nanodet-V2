# -*- coding: utf-8 -*-
"""下载 OpenAI CLIP ViT-B/16 并抽取文本塔 -> weights/clip_vitb16_en_text.bin。

产物供 nanodet_text/text_encoder_en.py 的 CLIPEnTextEncoder 加载;
之后编码器初始化不再需要网络与 clip 包的下载缓存。

用法:
    python tools/prepare_english_clip.py [--out weights/clip_vitb16_en_text.bin]
内存占用峰值 ~1GB(jit state_dict + 模块结构),2GB cgroup 下可安全运行;
纯 CPU 即可,GPU 无关。
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402

TEXT_KEY_PREFIXES = ("token_embedding", "positional_embedding",
                     "transformer", "ln_final", "text_projection")


def main():
    p = argparse.ArgumentParser(description="Extract OpenAI CLIP ViT-B/16 text tower")
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "weights", "clip_vitb16_en_text.bin"))
    args = p.parse_args()

    import clip.clip as openai_clip

    print("[en-clip] 下载/读取官方 jit 包(首次 ~338MB,缓存于 ~/.cache/clip)...", flush=True)
    cache_root = os.path.expanduser("~/.cache/clip")
    path = openai_clip._download(openai_clip._MODELS["ViT-B/16"], cache_root)
    jit = torch.jit.load(path, map_location="cpu")
    sd = jit.state_dict()          # fp16 张量副本(官方发布即 fp16)
    del jit                        # 尽早释放 jit 模块本体(2GB cgroup 约束)
    text_sd = {k: v for k, v in sd.items()
               if k.startswith(TEXT_KEY_PREFIXES) and k != "logit_scale"}
    del sd
    n_params = sum(v.numel() for v in text_sd.values())
    print("[en-clip] 文本塔张量 {} 个,{}M 参数(fp16 直通,不转 fp32)".format(
        len(text_sd), n_params / 1e6), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state_dict": text_sd}, args.out)
    print("[en-clip] saved -> {} ({:.0f} MB)".format(
        args.out, os.path.getsize(args.out) / 1e6), flush=True)

    # 自验证:重建编码器,编码 3 句,检查形状/归一化/区分度
    from nanodet_text.text_encoder_en import CLIPEnTextEncoder

    enc = CLIPEnTextEncoder(args.out, device="cpu")
    texts = ["the lady with the blue shirt", "a white dog on the grass", "man riding a bike"]
    emb = enc.embed_texts(texts)
    assert emb.shape == (3, 512), emb.shape
    norm = emb.norm(dim=-1)
    assert torch.allclose(norm, torch.ones(3), atol=1e-3), norm
    sim = (emb @ emb.t()).fill_diagonal_(0)
    print("[en-clip] 验证通过: 形状 {} 归一化 ok;句间相似度(非对角)max={:.3f}".format(
        tuple(emb.shape), sim.max().item()))
    print("[en-clip] 样例:", [(texts[i], texts[j], round(sim[i, j].item(), 3))
                          for i in range(3) for j in range(3) if i < j])


if __name__ == "__main__":
    main()
