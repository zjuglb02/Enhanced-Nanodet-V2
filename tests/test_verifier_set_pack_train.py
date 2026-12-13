# -*- coding: utf-8 -*-
"""CPU smoke for packing candidate/text shards and training a set verifier."""

from pathlib import Path
import json
import sys
import types
import unittest
from typing import Dict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import verifier_set_gft as vsg  # noqa: E402
from tools.test_refcoco import CandidateReranker  # noqa: E402


def _record(sent_id: int, k: int):
    rng = np.random.RandomState(sent_id)
    x1 = rng.uniform(0, 60, size=(k, 1))
    y1 = rng.uniform(0, 40, size=(k, 1))
    boxes = np.concatenate(
        [x1, y1, x1 + rng.uniform(2, 15, size=(k, 1)),
         y1 + rng.uniform(2, 15, size=(k, 1))], axis=1).astype(np.float16)
    labels = np.zeros(k, dtype=np.uint8)
    if k:
        labels[0] = 1
    return dict(
        sent_id=sent_id, W=100.0, H=80.0, boxes=boxes,
        det_s=rng.uniform(0.1, 0.9, size=k).astype(np.float16),
        labels=labels,
        roi=rng.normal(size=(k, 256)).astype(np.float16),
        text=rng.normal(size=1024).astype(np.float16),
    )


def _write_shards(root: Path, split: str, shard_prefix: str = ""):
    records = [_record(1, 3), _record(2, 0), _record(3, 5)]
    records2 = [_record(4, 1), _record(5, 4)]
    for index, shard_records in enumerate((records, records2)):
        base = root / "{}{}_shard_{:04d}.pt".format(shard_prefix, split, index)
        torch.save(shard_records, base)
        clips = [np.array([0.2 * j for j in range(len(r["labels"]))],
                          dtype=np.float16) for r in shard_records]
        torch.save(clips, root / "{}{}_clip_shard_{:04d}.pt".format(
            shard_prefix, split, index))
        sidecar = []
        for record in shard_records:
            states = np.random.RandomState(int(record["sent_id"])).normal(
                size=(5, 768)).astype(np.float16)
            mask = np.array([True, True, False, False, False], dtype=np.bool_)
            sidecar.append(dict(sent_id=record["sent_id"], states=states,
                                mask=mask))
        text_path = root / "{}{}_text_shard_{:04d}.pt".format(
            shard_prefix, split, index)
        torch.save(sidecar, text_path)


class VerifierSetPackTrainTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        _write_shards(self.root, "train")

    def tearDown(self):
        self.temp.cleanup()

    def test_pack_shape_stats_and_alignment(self):
        manifest = vsg.pack_split(
            str(self.root), "train", max_candidates=8, pack_prefix="train")
        self.assertEqual(manifest["num_sentences"], 5)
        self.assertEqual(manifest["text_length"], 5)
        pack = vsg.PackedSet(str(self.root), "train")
        self.assertEqual(tuple(pack.x.shape), (5, 8, 1288))
        self.assertEqual(tuple(pack.text.shape), (5, 5, 768))
        self.assertEqual(pack.sent_ids.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(pack.cand_mask.sum(), 13)
        self.assertFalse(bool(pack.cand_mask[1].any()))
        self.assertTrue(np.isfinite(pack.mu).all())
        self.assertTrue(np.isfinite(pack.sd).all())
        self.assertTrue((pack.sd > 0).all())
        batch = pack.batch([0, 1, 4], "cpu", "full")
        self.assertEqual(tuple(batch["x"].shape), (3, 8, 1288))
        self.assertTrue(bool(torch.isfinite(batch["x"]).all()))

        # A missing text sent_id must fail closed rather than silently misalign.
        sidecar = torch.load(self.root / "train_text_shard_0001.pt",
                             weights_only=False)
        sidecar[0]["sent_id"] = 999
        torch.save(sidecar, self.root / "train_text_shard_0001.pt")
        with self.assertRaisesRegex(ValueError, "文本侧车缺 sent_id"):
            vsg.pack_split(str(self.root), "train", max_candidates=8,
                           pack_prefix="train2")

    def test_one_cpu_training_epoch_and_checkpoint(self):
        vsg.pack_split(str(self.root), "train", max_candidates=8,
                       pack_prefix="train")
        args = types.SimpleNamespace(
            variant="v4", d_model=16, heads=4, ffn_dim=32, dropout=0.0,
            epochs=1, lr=3e-4, batch_size=2, eval_batch_size=5,
            dev_fraction=0.2, seed=0, limit=0, device="cpu",
            save_every=False, out="verifier_set_smoke.pt", out_dir=str(self.root),
            pack_prefix="train",
        )
        vsg.do_train(args)
        path = self.root / "verifier_set_smoke.pt"
        self.assertTrue(path.exists())
        model = vsg.model_from_checkpoint(str(path), "cpu")
        self.assertEqual(model.context_length, 5)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["arch"], "candidate_set")
        self.assertEqual(checkpoint["text_mode"], "full")
        self.assertTrue(torch.isfinite(model.mu).all())
        self.assertTrue(torch.isfinite(model.sd).all())

    def test_candidate_reranker_set_scoring_path(self):
        torch.manual_seed(9)
        model = vsg.CandidateSetVerifier(
            dim_in=1288, token_dim=768, context_length=5, d_model=16,
            heads=4, ffn_dim=32, dropout=0.0)
        reranker = object.__new__(CandidateReranker)
        reranker.verifier_arch = "candidate_set"
        reranker.text_mode = "full"
        reranker.verifier = model.eval()
        reranker.model = None
        reranker.device = "cpu"
        reranker.topk = 20
        reranker.alpha = 0.0
        reranker.boxreg = None
        reranker.DIM_TEXT = 1024
        reranker._roi_feats = lambda meta, boxes: torch.zeros(
            len(boxes), 256, dtype=torch.float32)
        reranker._clip_text = lambda sent: torch.zeros(512)
        reranker._clip_crops = lambda img, boxes, w, h, temb: torch.zeros(
            len(boxes), dtype=torch.float32)

        emb = torch.randn(1, 1024)
        states = torch.randn(1, 5, 768)
        text_mask = torch.tensor([[True, True, False, False, False]])
        det = [[5.0, 5.0, 30.0, 30.0, 0.8],
               [50.0, 40.0, 80.0, 70.0, 0.6]]
        scores, cand, deltas = reranker.score(
            "left person", emb, None, {}, det, 100.0, 80.0,
            text_states=states, text_mask=text_mask)
        self.assertEqual(tuple(scores.shape), (2,))
        self.assertEqual(len(cand), 2)
        self.assertIsNone(deltas)
        self.assertTrue(bool(torch.isfinite(scores).all()))


if __name__ == "__main__":
    unittest.main()

