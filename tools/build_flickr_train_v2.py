# -*- coding: utf-8 -*-
"""修复 merged+Flickr 组合训练集的 sent_id 冲突 bug → v2。

v1 bug(tools/build_flickr_train.py,SID0=800000):merged train sent_id 上限
2,104,559,与 Flickr 段重叠 120,191 个 → LUT 后写覆盖,37% merged 样本训练时
拿错文本嵌入(评测不受影响,val id 零重叠)。

v2 方案:Flickr 样本 sent_id 整体 +2,200,000(800000→3,000,000,>
merged 上限 2,104,559)。全部素材取自干净源:
    merged 段:workspace/refcoco_merged/(ref_train.json/texts/sent_emb/sent_ids,
               含 10,834 val 行,共 332,161 emb 行)
    flickr 段:v1 组合集 workspace/refcoco_flickr_train/ 的**尾部 565,392 条**
               (位置切分,规避 v1 的 id 冲突;嵌入向量与 sid 无关,直接搬)
纯 CPU 重映射,无解析无编码,分钟级。

产出 workspace/refcoco_flickr_train_v2/(结构同 v1):
    ref_train.json / sent_emb.npy / sent_ids.npy / texts.json / stats.json
"""

import json
import os

import numpy as np

MERGED = os.path.join("workspace", "refcoco_merged")
V1 = os.path.join("workspace", "refcoco_flickr_train")
V2 = os.path.join("workspace", "refcoco_flickr_train_v2")
N_FLK = 565392       # v1 flickr 样本数(尾部)
SID_SHIFT = 2200000  # 800000 -> 3000000


def main():
    os.makedirs(V2, exist_ok=True)
    mg = json.load(open(os.path.join(MERGED, "ref_train.json")))
    mg_texts = json.load(open(os.path.join(MERGED, "texts.json")))
    mg_embs = np.load(os.path.join(MERGED, "sent_emb.npy"))
    mg_ids = np.load(os.path.join(MERGED, "sent_ids.npy"))
    v1 = json.load(open(os.path.join(V1, "ref_train.json")))
    v1_embs = np.load(os.path.join(V1, "sent_emb.npy"))
    v1_ids = np.load(os.path.join(V1, "sent_ids.npy"))
    v1_texts = json.load(open(os.path.join(V1, "texts.json")))

    assert len(mg_embs) == len(mg_ids) == 332161, \
        "merged emb 行数异常: {}".format(len(mg_embs))
    mg_idset = {int(i) for i in mg_ids}

    # ---- flickr 段:v1 尾部位置切分(名字回验)----
    flk_imgs = v1["images"][-N_FLK:]
    flk_anns = v1["annotations"][-N_FLK:]
    flk_embs = v1_embs[-N_FLK:]
    flk_ids = v1_ids[-N_FLK:]
    assert all(len(os.path.splitext(im["file_name"])[0]) != 12 for im in flk_imgs), \
        "v1 尾部名字切分失败"
    assert int(flk_ids[0]) == int(flk_imgs[0]["id"]) == 800000, \
        "v1 flickr 尾部起点异常: {}".format(flk_ids[0])

    # ---- 重映射 sent_id ----
    new_ids = flk_ids.astype(np.int64) + SID_SHIFT
    assert int(new_ids[0]) == 3000000
    assert not (mg_idset & {int(i) for i in new_ids}), "v2 仍有 id 冲突!"
    assert int(new_ids.max()) > 2104559, "仍低于 merged 上限"
    img_id_map = {int(old): int(new)
                  for old, new in zip(flk_ids, new_ids)}
    for im in flk_imgs:
        im["id"] = img_id_map[int(im["id"])]
    for i, a in enumerate(flk_anns):
        a["image_id"] = img_id_map[int(a["image_id"])]
        a["id"] = 5000000 + i  # ann id 单独重排,顺带修掉 v1 的 ann id 撞号

    # ---- v1 texts.json 有覆盖损伤,flk 文本按 key 从 v1 取(flk key 未被改写),
    #      merged 文本取自干净源 refcoco_merged/texts.json ----
    flk_texts = {}
    for old_id in img_id_map:                      # 只遍历 flk 自己的 id
        t = v1_texts.get(str(old_id))
        assert t is not None, "v1 texts 缺 flk key {}".format(old_id)
        flk_texts[str(img_id_map[old_id])] = t

    out_imgs = mg["images"] + flk_imgs
    out_anns = mg["annotations"] + flk_anns
    out = dict(info=mg.get("info", {}), licenses=mg.get("licenses", []),
               categories=mg["categories"], images=out_imgs, annotations=out_anns)
    json.dump(out, open(os.path.join(V2, "ref_train.json"), "w"))
    emb2 = np.concatenate([mg_embs, flk_embs], 0).astype(np.float16)
    ids2 = np.concatenate([mg_ids, new_ids], 0)
    np.save(os.path.join(V2, "sent_emb.npy"), emb2)
    np.save(os.path.join(V2, "sent_ids.npy"), ids2)
    texts2 = dict(mg_texts)
    texts2.update(flk_texts)
    json.dump(texts2, open(os.path.join(V2, "texts.json"), "w"))
    json.dump(dict(samples=len(out_imgs), emb_rows=len(emb2),
                   flickr_samples=N_FLK, sid_shift=SID_SHIFT,
                   iters_per_epoch_b24=len(out_imgs) // 24),
              open(os.path.join(V2, "stats.json"), "w"), indent=1)
    print("[v2] DONE: train {} (merged {} + flk {}) | emb {} | id 零冲突 | iters/ep(b24) ~{}".format(
        len(out_imgs), len(mg["images"]), N_FLK, len(emb2), len(out_imgs) // 24))


if __name__ == "__main__":
    main()
