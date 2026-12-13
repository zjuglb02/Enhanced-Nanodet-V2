# -*- coding: utf-8 -*-
"""Prepare a 300-sentence dev subset and its offline stage-2 selections."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("REPRO_REPO", "/root/Enhanced-Nanodet-V2-main"))
WORK = Path(os.environ.get(
    "REPRO_SPATIAL_DIR",
    "/root/autodl-tmp/refcoco_v6_repro_20261128/refcoco_plus5_spatial_20261125"))
DATA = Path(os.environ.get(
    "REPRO_V4_DIR",
    "/root/autodl-tmp/refcoco_v6_repro_20261128/refcoco_plus5_20261124"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.boxreg_set_gft import fixed_split  # noqa: E402
from tools.verifier_set_gft import PackedSet  # noqa: E402
from tools.verifier_spatial_gft import TokenShards, load_spatial_model  # noqa: E402

OUT = WORK / "parity"
OUT.mkdir(parents=True, exist_ok=True)
SHARDS = DATA / "shards"
with open(DATA / "data/refcoco_merged_rbt3/ref_train.json") as handle:
    reference = json.load(handle)
with open(DATA / "data/refcoco_merged_rbt3/texts.json") as handle:
    all_texts = json.load(handle)
_pack_ids = np.load(SHARDS / "train_set_sent_ids.npy", mmap_mode="r")
_train, dev = fixed_split(len(_pack_ids), 0.02, 0)
rows = dev[:300]
sent_ids = {int(_pack_ids[row]) for row in rows}
subset = {
    "info": reference.get("info", {}),
    "licenses": reference.get("licenses", []),
    "images": [reference["images"][int(row)] for row in rows],
    "annotations": [ann for ann in reference["annotations"]
                    if int(ann["image_id"]) in sent_ids],
    "categories": reference.get("categories", []),
}
with open(OUT / "ref_dev300.json", "w") as handle:
    json.dump(subset, handle)
texts = {str(sent_id): all_texts[str(sent_id)] for sent_id in sent_ids}
with open(OUT / "texts.json", "w") as handle:
    json.dump(texts, handle)

pack = PackedSet(str(SHARDS), "train")
top5 = np.load(WORK / "top5/v4_top5.npy")
counts = np.load(WORK / "top5/v4_top5_counts.npy")
tokens = TokenShards(str(WORK / "shards"), len(pack))
model, _checkpoint = load_spatial_model(str(WORK / "a_ep4.pt"), "cuda:0")
records = []
with torch.inference_mode():
    for start in range(0, len(rows), 60):
        batch_rows = rows[start:start + 60]
        batch = pack.batch(batch_rows, "cuda:0", "full")
        token_values, token_mask = tokens.batch(batch_rows)
        token_values = token_values.to("cuda:0")
        token_mask = token_mask.to("cuda:0")
        token_rows = torch.from_numpy(top5[batch_rows]).long().to("cuda:0")
        scores = model(
            batch["x"], batch["boxes"], batch["W"], batch["H"],
            batch["cand_mask"], batch["text_seq"], batch["text_mask"],
            tokens=token_values, token_mask=token_mask, token_rows=token_rows)
        picks = torch.from_numpy(top5[batch_rows]).clamp_min(0).long().to("cuda:0")
        picked = scores.gather(1, picks.clamp_max(scores.shape[1] - 1))
        picked = picked.masked_fill(
            ~torch.from_numpy(top5[batch_rows] >= 0).to("cuda:0"), float("-inf"))
        choices = picked.argmax(dim=1).cpu().numpy()
        for local, row in enumerate(batch_rows):
            if int(counts[row]) == 0:
                column = -1
                pred = None
            else:
                column = int(top5[row, int(choices[local])])
                pred = [float(value) for value in pack.boxes[row, column]]
            records.append({
                "sent_id": int(pack.sent_ids[row]), "row": int(row),
                "selected_col": column, "pred": pred,
                "top5_cols": top5[row].tolist(),
                "stage2_scores": picked[local].cpu().tolist(),
            })
with open(OUT / "offline300.jsonl", "w") as handle:
    for record in records:
        handle.write(json.dumps(record) + "\n")
print("prepared {} refs and {} offline predictions in {}".format(
    len(subset["images"]), len(records), OUT))

