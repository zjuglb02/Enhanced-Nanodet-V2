# -*- coding: utf-8 -*-
"""CPU tests for the stage-2 spatial verifier."""

import os
import sys
from pathlib import Path
import unittest

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for directory in (PROJECT_ROOT, TESTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from tools import verifier_spatial_gft as vsp  # noqa: E402
from tools.verifier_set_gft import CandidateSetVerifier  # noqa: E402


torch.set_num_threads(1)


def _inputs(batch_size=3, num_candidates=6, seed=11):
    torch.manual_seed(seed)
    x = torch.randn(batch_size, num_candidates, 1288)
    x1 = torch.rand(batch_size, num_candidates) * 60
    y1 = torch.rand(batch_size, num_candidates) * 40
    boxes = torch.stack([x1, y1, x1 + 5 + torch.rand(batch_size, num_candidates) * 15,
                         y1 + 5 + torch.rand(batch_size, num_candidates) * 15], dim=-1)
    W = torch.full((batch_size,), 100.0)
    H = torch.full((batch_size,), 80.0)
    text = torch.randn(batch_size, 5, 768)
    text_mask = torch.ones(batch_size, 5, dtype=torch.bool)
    cand_mask = torch.ones(batch_size, num_candidates, dtype=torch.bool)
    cand_mask[0, 4:] = False
    cand_mask[1, 5:] = False
    tokens = torch.randn(batch_size, 5, 49, 256)
    token_mask = torch.zeros(batch_size, 5, dtype=torch.bool)
    token_mask[0, :4] = True
    token_mask[1, :5] = True
    token_mask[2, :2] = True
    token_rows = torch.tensor([
        [0, 1, 2, 3, 5],
        [1, 0, 2, 3, 4],
        [2, 0, 1, 4, 5],
    ], dtype=torch.long)
    return (x, boxes, W, H, cand_mask, text, text_mask,
            tokens, token_mask, token_rows)


def _build(seed=5):
    torch.manual_seed(seed)
    verifier = CandidateSetVerifier(
        context_length=5, d_model=16, heads=4, ffn_dim=32, dropout=0.0)
    model = vsp.SpatialCandidateVerifier(verifier, token_dim=256, heads=4)
    return model.eval()


class SpatialVerifierTest(unittest.TestCase):
    def test_zero_init_reproduces_v4_scores_with_tokens(self):
        model = _build()
        x, boxes, W, H, cand_mask, text, text_mask, tokens, token_mask, token_rows = _inputs()
        with torch.no_grad():
            v4 = model.verifier(x, boxes, W, H, cand_mask, text, text_mask)
            spatial = model(x, boxes, W, H, cand_mask, text, text_mask,
                            tokens=tokens, token_mask=token_mask, token_rows=token_rows)
        torch.testing.assert_close(spatial, v4, rtol=0.0, atol=0.0)

    def test_trained_adapter_changes_only_mapped_candidates(self):
        model = _build()
        with torch.no_grad():
            model.adapter.out_proj.weight.normal_(0, 0.05)
            model.adapter.attn.in_proj_weight.normal_(0, 0.05)
        x, boxes, W, H, cand_mask, text, text_mask, tokens, token_mask, token_rows = _inputs()
        with torch.no_grad():
            v4 = model.verifier(x, boxes, W, H, cand_mask, text, text_mask)
            spatial = model(x, boxes, W, H, cand_mask, text, text_mask,
                            tokens=tokens, token_mask=token_mask, token_rows=token_rows)
        changed = (spatial - v4).abs()
        self.assertGreater(float(changed[0, 0]), 0)   # row0 slot0 -> cand 0
        self.assertGreater(float(changed[1, 3]), 0)   # row1 slot3 -> cand 3
        self.assertGreater(float(changed[2, 2]), 0)   # row2 slot0 -> cand 2
        # padding 候选:两路都精确为 0 分
        self.assertEqual(float(changed[0, 4]), 0.0)
        self.assertEqual(float(changed[0, 5]), 0.0)
        self.assertEqual(float(changed[1, 5]), 0.0)

    def test_poisoned_tokens_do_not_leak(self):
        model = _build()
        with torch.no_grad():
            model.adapter.out_proj.weight.normal_(0, 0.05)
            model.adapter.attn.in_proj_weight.normal_(0, 0.05)
        x, boxes, W, H, cand_mask, text, text_mask, tokens, token_mask, token_rows = _inputs()
        poisoned_tokens, poisoned_mask = tokens.clone(), token_mask.clone()
        poisoned_tokens[~token_mask] = float("nan")
        poisoned_mask[:, :] = True  # claim tokens everywhere but poison them
        with torch.no_grad():
            v4 = model.verifier(x, boxes, W, H, cand_mask, text, text_mask)
            poisoned = model(x, boxes, W, H, cand_mask, text, text_mask,
                             tokens=poisoned_tokens, token_mask=poisoned_mask,
                             token_rows=token_rows)
        self.assertTrue(bool(torch.isfinite(poisoned).all()))
        # padding 候选仍精确为 0;未被引用的候选允许经自注意力产生小幅上下文变化。
        self.assertEqual(float(poisoned[0, 4]), 0.0)
        self.assertEqual(float(poisoned[1, 5]), 0.0)
        self.assertLess(float((poisoned[2] - v4[2]).abs().max()), 0.5)

    def test_checkpoint_roundtrip_reproduces_scores(self):
        import tempfile
        model = _build()
        with torch.no_grad():
            model.adapter.out_proj.weight.normal_(0, 0.05)
        x, boxes, W, H, cand_mask, text, text_mask, tokens, token_mask, token_rows = _inputs()
        with torch.no_grad():
            expected = model(x, boxes, W, H, cand_mask, text, text_mask,
                             tokens=tokens, token_mask=token_mask, token_rows=token_rows)
        with tempfile.TemporaryDirectory() as temporary:
            path = os.path.join(temporary, "spatial.pt")
            checkpoint = vsp.make_spatial_checkpoint(model, {"arm": "s"})
            torch.save(checkpoint, path)
            restored, _meta = vsp.load_spatial_model(path, "cpu")
        with torch.no_grad():
            actual = restored(x, boxes, W, H, cand_mask, text, text_mask,
                              tokens=tokens, token_mask=token_mask, token_rows=token_rows)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        self.assertEqual(checkpoint["verifier_config"]["d_model"], 16)

    def test_token_shard_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            rows = 7
            tokens = torch.randn(rows, 5, 49, 256).half().numpy()
            valid = np.array([5, 3, 0, 1, 5, 2, 4], dtype=np.float16)
            np.save(os.path.join(temporary, "roi_maps_shard_0000.npy"), tokens)
            np.save(os.path.join(temporary, "roi_maps_shard_0000.valid.npy"), valid)
            with open(os.path.join(temporary, ".done_0000"), "w") as handle:
                handle.write("{}")
            shards = vsp.TokenShards(temporary, rows)
            batch_tokens, batch_mask = shards.batch(np.arange(rows))
            self.assertEqual(tuple(batch_tokens.shape), (7, 5, 49, 256))
            self.assertEqual(batch_mask.long().tolist(),
                             [[1] * 5, [1] * 3 + [0] * 2, [0] * 5,
                              [1] + [0] * 4, [1] * 5, [1] * 2 + [0] * 3, [1] * 4 + [0]])
            torch.testing.assert_close(
                batch_tokens[1, :3].float(), torch.from_numpy(tokens[1, :3]).float())

    def test_top5_targets_align_with_pack_labels(self):
        class FakePack:
            labels = np.array([[1, 0, 1, 0, 0, 0],
                               [0, 1, 0, 0, 0, 0],
                               [0, 0, 0, 0, 0, 0]], dtype=np.uint8)

        top5 = np.array([[0, 2, 1, -1, -1],
                         [1, 0, -1, -1, -1],
                         [-1, -1, -1, -1, -1]], dtype=np.int16)
        counts = np.array([3, 2, 0], dtype=np.int16)
        labels, valid = vsp.top5_targets(FakePack(), np.arange(3), top5, counts)
        self.assertEqual(labels[0].tolist(), [1.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(labels[1].tolist(), [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(valid.long().tolist(),
                         [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
    def test_online_stage2_zero_init_matches_v4_and_handles_singleton(self):
        import copy
        from tools.test_refcoco import CandidateReranker

        for count in (2, 1):
            with self.subTest(count=count):
                torch.manual_seed(17)
                verifier = CandidateSetVerifier(
                    dim_in=1288, token_dim=768, context_length=5,
                    d_model=16, heads=4, ffn_dim=32, dropout=0.0).eval()
                spatial = vsp.SpatialCandidateVerifier(copy.deepcopy(verifier)).eval()
                reranker = object.__new__(CandidateReranker)
                reranker.verifier_arch = "candidate_set"
                reranker.text_mode = "full"
                reranker.verifier = verifier
                reranker.stage2 = spatial
                reranker.model = None
                reranker.device = "cpu"
                reranker.topk = 20
                reranker.alpha = 0.0
                reranker.boxreg = None
                reranker.boxreg_arch = ""
                reranker.DIM_TEXT = 1024
                reranker._roi_feats = lambda meta, boxes: torch.zeros(len(boxes), 256)
                reranker._clip_text = lambda sent: torch.zeros(512)
                reranker._clip_crops = lambda img, boxes, w, h, temb: torch.zeros(len(boxes))
                reranker._roi_tokens = lambda meta, boxes: torch.zeros(len(boxes), 49, 256)
                det = [[5., 5., 30., 30., 0.8], [50., 40., 80., 70., 0.6]][:count]
                states = torch.randn(1, 5, 768)
                mask = torch.tensor([[True, True, False, False, False]])
                emb = torch.randn(1, 1024)
                with_stage2, _cand, _deltas = reranker.score(
                    "target", emb, None, {}, det, 100., 80.,
                    text_states=states, text_mask=mask)
                reranker.stage2 = None
                baseline, _cand, _deltas = reranker.score(
                    "target", emb, None, {}, det, 100., 80.,
                    text_states=states, text_mask=mask)
                torch.testing.assert_close(with_stage2, baseline, rtol=0.0, atol=0.0)

    def test_online_roi_tokens_have_token_grid_shape(self):
        from tools.test_refcoco import CandidateReranker

        reranker = object.__new__(CandidateReranker)
        reranker.device = "cpu"
        reranker._fpn_out = [
            torch.randn(1, 256, 80, 80), torch.randn(1, 256, 40, 40),
            torch.randn(1, 256, 20, 20), torch.randn(1, 256, 10, 10)]
        meta = {"warp_matrix": [np.eye(3, dtype=np.float64)],
                "img": torch.zeros(1, 3, 640, 640)}
        boxes = np.array([[100., 120., 400., 500.]])
        tokens = reranker._roi_tokens(meta, boxes)
        self.assertEqual(tuple(tokens.shape), (1, 49, 256))
        self.assertTrue(bool(torch.isfinite(tokens).all()))
        pooled = reranker._roi_feats(meta, torch.from_numpy(boxes))
        torch.testing.assert_close(tokens.mean(dim=1), pooled, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
