# -*- coding: utf-8 -*-
"""按 sent_ids.npy 顺序把全部句子预分词为定长 token 矩阵(文本塔微调用)。

产出: workspace/refcoco_merged_rbt3/tokens.npy int32 [332161, 52]
入口与冻结版嵌入完全一致(cn_clip.clip.tokenize, context_length=52),
保证在线编码的初始分布与冻结版 sent_emb 同源。
CPU 即可跑(~10 分钟);显存无关。

用法: python tools/build_merged_rbt3_tokens.py
"""

import argparse
import json
import os

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIR = os.path.join(REPO_ROOT, "workspace", "refcoco_merged_rbt3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DIR)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--context-length", type=int, default=52)
    args = ap.parse_args()

    ids = np.load(os.path.join(args.data_dir, "sent_ids.npy"))
    with open(os.path.join(args.data_dir, "texts.json")) as f:
        texts = json.load(f)
    missing = [int(i) for i in ids if str(int(i)) not in texts]
    assert not missing, "texts.json 缺 {} 句,如 {}".format(len(missing), missing[:3])

    from cn_clip.clip import tokenize

    n = len(ids)
    out = np.zeros((n, args.context_length), dtype=np.int32)
    pad_total = 0
    for s in range(0, n, args.batch_size):
        chunk_ids = [str(int(i)) for i in ids[s: s + args.batch_size]]
        toks = tokenize([texts[c] for c in chunk_ids],
                        context_length=args.context_length)
        arr = toks.numpy().astype(np.int32)
        out[s: s + arr.shape[0]] = arr
        pad_total += int((arr == 0).sum())  # [PAD] id = 0,统计填充占比用
        done = min(s + arr.shape[0], n)
        print("[tokens] {}/{}".format(done, n), flush=True)

    # 校验:每行至少 [CLS]+[SEP] 两个非 PAD;抽样按词表反解回 token 串
    row_nonpad = (out != 0).sum(axis=1)
    assert (row_nonpad >= 2).all(), "存在全 PAD 行"
    from cn_clip.clip import _tokenizer

    inv_vocab = {v: k for k, v in _tokenizer.vocab.items()}
    for r in (0, 1, n // 2, n - 1):
        toks = [inv_vocab.get(int(t), "?") for t in out[r] if t != 0]
        print("[check] sent {} -> {}".format(int(ids[r]), " ".join(toks)))
    print("[check] pad 占比 {:.1f}%(52 定长)".format(
        100.0 * pad_total / (n * args.context_length)))

    out_path = os.path.join(args.data_dir, "tokens.npy")
    np.save(out_path, out)
    print("[done] {} shape={} {:.1f} MB".format(
        out_path, out.shape, os.path.getsize(out_path) / 1024 / 1024))


if __name__ == "__main__":
    main()
