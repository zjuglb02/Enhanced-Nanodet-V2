# -*- coding: utf-8 -*-
"""CPU tests for selection-aware V5 residual box regression."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for directory in (PROJECT_ROOT, TESTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from tools import boxreg_set_gft as bsg  # noqa: E402
from tools import verifier_set_gft as vsg  # noqa: E402
from tools.test_refcoco import CandidateReranker, _load_boxreg_model  # noqa: E402
from tools.boxreg_gft import BoxReg  # noqa: E402
from test_verifier_set_pack_train import _write_shards  # noqa: E402


torch.set_num_threads(1)


def _small_verifier(pack, seed=9):
    torch.manual_seed(seed)
    model = vsg.CandidateSetVerifier(
        dim_in=1288, token_dim=768, context_length=pack.context_length,
        d_model=16, heads=4, ffn_dim=32, dropout=0.0)
    with torch.no_grad():
        model.mu.copy_(torch.from_numpy(pack.mu))
        model.sd.copy_(torch.from_numpy(pack.sd))
    return model.eval()


class V5UnitTest(unittest.TestCase):
    def test_return_hidden_preserves_scores_and_state(self):
        torch.manual_seed(3)
        model = vsg.CandidateSetVerifier(
            context_length=4, d_model=16, heads=4, ffn_dim=32, dropout=0.0).eval()
        x = torch.randn(2, 3, 1288)
        boxes = torch.tensor([[[0., 0., 4., 4.], [5., 5., 9., 9.], [1., 1., 3., 3.]],
                              [[0., 0., 4., 4.], [5., 5., 9., 9.], [1., 1., 3., 3.]]])
        mask = torch.tensor([[True, True, False], [True, False, False]])
        text = torch.randn(2, 4, 768)
        text_mask = torch.tensor([[True, True, False, False],
                                  [True, False, False, False]])
        before = model.state_dict()
        with torch.no_grad():
            scores = model(x, boxes, 10., 10., mask, text, text_mask)
            scores2, hidden = model(
                x, boxes, 10., 10., mask, text, text_mask, return_hidden=True)
            rescored = model.score(hidden).squeeze(-1)
            rescored = torch.where(mask, rescored, torch.zeros_like(rescored))
        torch.testing.assert_close(scores, scores2, rtol=0, atol=0)
        torch.testing.assert_close(scores, rescored, rtol=0, atol=0)
        self.assertTrue(bool((hidden[~mask] == 0).all()))
        self.assertEqual(set(before), set(model.state_dict()))
        for key in before:
            torch.testing.assert_close(before[key], model.state_dict()[key], rtol=0, atol=0)
        with torch.no_grad():
            empty_scores, empty_hidden = model(
                torch.randn(2, 0, 1288), torch.randn(2, 0, 4), 10., 10.,
                torch.zeros(2, 0, dtype=torch.bool), text, text_mask,
                return_hidden=True)
        self.assertEqual(tuple(empty_scores.shape), (2, 0))
        self.assertEqual(tuple(empty_hidden.shape), (2, 0, 16))

    def test_select_top2_masks_negative_scores_and_sentinels(self):
        scores = torch.tensor([[-5.0, -2.0, 0.0, 0.0],
                               [-7.0, 0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0, 0.0]])
        mask = torch.tensor([[True, True, False, False],
                             [True, False, False, False],
                             [False, False, False, False]])
        first, second, first_score, second_score, margin, count = bsg.select_top2(scores, mask)
        self.assertEqual(first.tolist(), [1, 0, -1])
        self.assertEqual(second.tolist(), [0, -1, -1])
        self.assertEqual(first_score.tolist(), [-2.0, -7.0, 0.0])
        self.assertEqual(second_score.tolist(), [-5.0, 0.0, 0.0])
        self.assertEqual(margin.tolist(), [3.0, 0.0, 0.0])
        self.assertEqual(count.tolist(), [2, 1, 0])

    def test_residual_roundtrip_gate_and_invalid_fallback(self):
        box = np.array([10, 10, 20, 20], dtype=np.float32)
        gt = np.array([12, 13, 22, 23], dtype=np.float32)
        delta = bsg.encode_residual(box, gt)
        restored = bsg.decode_residual_torch(
            torch.from_numpy(box[None]), torch.from_numpy(delta[None]))
        torch.testing.assert_close(restored[0], torch.from_numpy(gt))
        candidate = [10., 10., 20., 20., 0.7]
        invalid = bsg.apply_delta_to_candidate(
            candidate, [2.0, 0.0, -2.0, 0.0], reject_invalid=True)
        self.assertEqual(invalid, candidate)
        legacy = bsg.apply_delta_to_candidate(
            candidate, [2.0, 0.0, -2.0, 0.0], reject_invalid=False)
        self.assertEqual(legacy[-1], 0.7)
        self.assertLess(legacy[2], legacy[0])

    def test_gated_model_checkpoint_and_hard_gate(self):
        model = bsg.GatedResidualBoxReg(
            width=8, context_dim=4, dropout=0.0, gate_threshold=0.5).eval()
        for parameter in model.parameters():
            parameter.detach().zero_()
        with torch.no_grad():
            model.residual.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
            model.gate.bias.fill_(20.0)
        x = torch.randn(3, 1288)
        selection = torch.randn(3, 3)
        hidden = torch.randn(3, 4)
        raw, _ = model.forward_with_gate(x, selection, hidden)
        gated = model(x, selection, hidden)
        torch.testing.assert_close(raw, gated)
        model.gate_threshold = 1.0
        self.assertTrue(bool((model(x, selection, hidden) == 0).all()))
        with self.assertRaisesRegex(ValueError, "hidden"):
            model(x, selection, None)
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "v5.pt")
            model.gate_threshold = 0.7
            bsg.atomic_torch_save(path, bsg.make_boxreg_checkpoint(model))
            restored, checkpoint = bsg.load_gated_boxreg(path)
            self.assertEqual(checkpoint["arch"], bsg.ARCH)
            self.assertEqual(restored.gate_threshold, 0.7)
            torch.testing.assert_close(restored(x, selection, hidden), model(x, selection, hidden))

    def test_fixed_split_fingerprint(self):
        train, dev = bsg.fixed_split(321327)
        self.assertEqual(len(train), 314901)
        self.assertEqual(len(dev), 6426)
        self.assertEqual(dev[:10].tolist(), [47, 68, 89, 127, 214, 259, 295, 296, 342, 361])
        self.assertEqual(int(dev.sum()), 1026772237)
        self.assertFalse(set(train.tolist()) & set(dev.tolist()))

    def test_checkpoint_loader_legacy_v5_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy_path = root / "legacy.pt"
            torch.save({"state_dict": BoxReg().state_dict()}, legacy_path)
            legacy, arch = _load_boxreg_model(
                str(legacy_path), 1288, "mlp", 0.0, "cpu")
            self.assertEqual(legacy.__class__.__name__, "BoxReg")
            self.assertEqual(arch, "boxreg")
            v5_path = root / "v5.pt"
            model = bsg.GatedResidualBoxReg(width=8, context_dim=0)
            torch.save(bsg.make_boxreg_checkpoint(model), v5_path)
            loaded, arch = _load_boxreg_model(
                str(v5_path), 1288, "candidate_set", 0.0, "cpu")
            self.assertEqual(loaded.__class__.__name__, "GatedResidualBoxReg")
            self.assertEqual(arch, bsg.ARCH)
            with self.assertRaisesRegex(ValueError, "candidate_set"):
                _load_boxreg_model(str(v5_path), 1288, "mlp", 0.0, "cpu")
            with self.assertRaisesRegex(ValueError, "alpha=0"):
                _load_boxreg_model(str(v5_path), 1288, "candidate_set", 0.1, "cpu")
            torch.save({"arch": "unknown", "state_dict": {}}, root / "bad.pt")
            with self.assertRaisesRegex(ValueError, "未知 boxreg"):
                _load_boxreg_model(str(root / "bad.pt"), 1288, "mlp", 0.0, "cpu")

    def test_candidate_reranker_v5_selected_delta_only(self):
        model = vsg.CandidateSetVerifier(
            dim_in=1288, token_dim=768, context_length=5, d_model=16,
            heads=4, ffn_dim=32, dropout=0.0).eval()
        head = bsg.GatedResidualBoxReg(
            width=8, context_dim=16, dropout=0.0, gate_threshold=0.5).eval()
        for parameter in head.parameters():
            parameter.detach().zero_()
        with torch.no_grad():
            head.residual.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
            head.gate.bias.fill_(20.0)
        reranker = object.__new__(CandidateReranker)
        reranker.verifier_arch = "candidate_set"
        reranker.text_mode = "full"
        reranker.verifier = model
        reranker.model = None
        reranker.device = "cpu"
        reranker.topk = 20
        reranker.alpha = 0.0
        reranker.boxreg = head
        reranker.boxreg_arch = bsg.ARCH
        reranker.DIM_TEXT = 1024
        reranker._roi_feats = lambda meta, boxes: torch.zeros(len(boxes), 256)
        reranker._clip_text = lambda sent: torch.zeros(512)
        reranker._clip_crops = lambda img, boxes, w, h, temb: torch.zeros(len(boxes))
        states = torch.randn(1, 5, 768)
        text_mask = torch.tensor([[True, True, False, False, False]])
        det = [[5., 5., 30., 30., 0.8], [50., 40., 80., 70., 0.6]]
        scores, _cand, deltas = reranker.score(
            "left person", torch.randn(1, 1024), None, {}, det, 100., 80.,
            text_states=states, text_mask=text_mask)
        selected = int(scores.argmax())
        self.assertEqual(tuple(deltas.shape), (2, 4))
        self.assertGreater(float(deltas[selected].abs().sum()), 0)
        self.assertEqual(float(deltas[1 - selected].abs().sum()), 0.0)
        head.gate_threshold = 1.0
        _scores, _cand, gated_off = reranker.score(
            "left person", torch.randn(1, 1024), None, {}, det, 100., 80.,
            text_states=states, text_mask=text_mask)
        self.assertTrue(bool((gated_off == 0).all()))


class V5PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.pack_dir = self.root / "pack"
        self.pack_dir.mkdir()
        _write_shards(self.pack_dir, "train")
        vsg.pack_split(str(self.pack_dir), "train", max_candidates=8,
                       pack_prefix="train")
        pack = vsg.PackedSet(str(self.pack_dir), "train")
        verifier = _small_verifier(pack)
        self.verifier_path = self.root / "verifier.pt"
        torch.save(vsg.make_checkpoint(verifier, {"text_mode": "full"}),
                   self.verifier_path)
        annotations = []
        for row, sent_id in enumerate(pack.sent_ids.tolist()):
            if bool(pack.cand_mask[row].any()):
                box = np.asarray(pack.boxes[row, 0], dtype=np.float32)
                bbox = [float(box[0]), float(box[1]),
                        float(box[2] - box[0]), float(box[3] - box[1])]
            else:
                bbox = [0.0, 0.0, 1.0, 1.0]
            annotations.append({"image_id": int(sent_id), "bbox": bbox})
        self.ref_path = self.root / "ref_train.json"
        with open(self.ref_path, "w") as handle:
            json.dump({"annotations": annotations}, handle)
        self.legacy_path = self.root / "legacy.pt"
        torch.save({"state_dict": BoxReg().state_dict()}, self.legacy_path)
        self.work_dir = self.root / "work"
        cache_args = types.SimpleNamespace(
            cache_dir=str(self.work_dir / "cache"), out_dir=str(self.pack_dir),
            pack_prefix="train", limit=0, verifier=str(self.verifier_path),
            device="cpu", ref_json=str(self.ref_path), eval_batch_size=2,
            dev_fraction=0.2, seed=0)
        bsg.build_cache(cache_args)

    def tearDown(self):
        self.temporary.cleanup()

    def _args(self, variant):
        return types.SimpleNamespace(
            cache_dir=str(self.work_dir / "cache"), work_dir=str(self.work_dir),
            variant=variant, device="cpu", min_errors=0, width=8, dropout=0.0,
            seed=0, lr=1e-3, batch_size=2, epochs=1,
            out="{}_ep8.pt".format(variant),
            ckpt=str(self.work_dir / "{}_ep8.pt".format(variant)),
            legacy_boxreg=str(self.legacy_path))

    def test_cache_alignment_and_empty_sentinel(self):
        cache = bsg.SelectedCache(str(self.work_dir / "cache"))
        self.assertEqual(len(cache["sent_ids"]), 5)
        self.assertEqual(cache["sent_ids"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(int(cache["selected_col"][1]), -1)
        self.assertFalse(bool(cache["target_valid"][1]))
        self.assertEqual(float(cache["top_margin"][3]), 0.0)
        self.assertEqual(int(cache["selected2_col"][3]), -1)
        self.assertEqual(set(cache.train_idx.tolist()) & set(cache.dev_idx.tolist()), set())
        self.assertTrue((self.work_dir / "cache" / "cache_diagnostics.json").exists())

    def test_train_apply_decide_and_train_only_stats(self):
        for variant in ("r1", "r2"):
            args = self._args(variant)
            bsg.do_train(args)
            bsg.do_apply(args)
            self.assertTrue((self.work_dir / "{}_dev.json".format(variant)).exists())
            checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            self.assertFalse(checkpoint["threshold_selected"])
            selected = torch.load(
                self.work_dir / "{}_dev_selected.pt".format(variant),
                map_location="cpu", weights_only=False)
            self.assertTrue(selected["threshold_selected"])
            self.assertGreaterEqual(selected["gate_threshold"], 0.05)
            self.assertLessEqual(selected["gate_threshold"], 0.99)
        r1_checkpoint = torch.load(
            self.work_dir / "r1_ep8.pt", map_location="cpu", weights_only=False)
        cache = bsg.SelectedCache(str(self.work_dir / "cache"))
        rows = cache.train_idx[cache["target_valid"][cache.train_idx]]
        x, selection, _ = cache.features(rows, "r1", "cpu")
        raw = torch.cat([x, selection], dim=1)
        torch.testing.assert_close(
            r1_checkpoint["state_dict"]["mu"], raw.mean(dim=0), rtol=1e-5, atol=1e-5)
        bsg.do_decide(types.SimpleNamespace(work_dir=str(self.work_dir), min_gain=0.0))
        self.assertTrue((self.work_dir / "winner.json").exists())


if __name__ == "__main__":
    unittest.main()

