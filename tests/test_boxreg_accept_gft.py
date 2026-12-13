# -*- coding: utf-8 -*-
"""CPU tests for the frozen legacy-boxreg acceptance gate."""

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

from tools import boxreg_accept_gft as bag  # noqa: E402
from tools import boxreg_set_gft as bsg  # noqa: E402
from tools import verifier_set_gft as vsg  # noqa: E402
from tools.boxreg_gft import BoxReg  # noqa: E402
from tools.test_refcoco import CandidateReranker, _load_boxreg_model  # noqa: E402
from test_verifier_set_pack_train import _write_shards  # noqa: E402


torch.set_num_threads(1)


def _zero_parameters(model):
    for parameter in model.parameters():
        parameter.detach().zero_()


class AcceptanceGateUnitTest(unittest.TestCase):
    def test_outcomes_and_expected_net_score(self):
        initial = torch.tensor([0.4, 0.6, 0.4, 0.6, 0.2])
        legacy = torch.tensor([0.5, 0.4, 0.3, 0.7, 0.1])
        target, rescue, regression = bag.outcome_targets(initial, legacy)
        self.assertEqual(rescue.tolist(), [True, False, False, False, False])
        self.assertEqual(regression.tolist(), [False, True, False, False, False])
        torch.testing.assert_close(target, torch.tensor([
            [1., 0.], [0., 1.], [0., 0.], [0., 0.], [0., 0.]]))
        logits = torch.tensor([[20., -20.], [-20., 20.], [0., 0.]])
        scores = bag.expected_net_score(logits)
        torch.testing.assert_close(scores, torch.tensor([1., 0., 0.5]))

    def test_composite_accept_reject_and_legacy_stays_eval(self):
        torch.manual_seed(4)
        model = bag.GatedLegacyBoxReg(width=8, dropout=0.1, gate_threshold=0.5)
        _zero_parameters(model.gate)
        x = torch.randn(3, 1288)
        selection = torch.randn(3, 3)
        with torch.no_grad():
            model.gate.outcomes.bias.copy_(torch.tensor([20., -20.]))
            expected = model.legacy(x)
            accepted = model(x, selection)
        torch.testing.assert_close(accepted, expected)
        with torch.no_grad():
            model.gate.outcomes.bias.copy_(torch.tensor([-20., 20.]))
        self.assertTrue(bool((model(x, selection) == 0).all()))
        with torch.no_grad():
            model.gate.outcomes.bias.copy_(torch.tensor([20., -20.]))
        model.gate_threshold = 1.0
        self.assertTrue(bool((model(x, selection) == 0).all()))
        model.train()
        self.assertTrue(model.gate.training)
        self.assertFalse(model.legacy.training)
        self.assertTrue(all(not p.requires_grad for p in model.legacy.parameters()))

    def test_checkpoint_roundtrip_and_loader_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "accept.pt")
            model = bag.GatedLegacyBoxReg(width=8, gate_threshold=0.7)
            bag.atomic_torch_save(path, bag.make_accept_checkpoint(model))
            restored, checkpoint = bag.load_accept_checkpoint(path)
            self.assertEqual(checkpoint["arch"], bag.ARCH)
            self.assertEqual(restored.gate_threshold, 0.7)
            loaded, arch = _load_boxreg_model(path, 1288, "candidate_set", 0.0, "cpu")
            self.assertEqual(loaded.__class__.__name__, "GatedLegacyBoxReg")
            self.assertEqual(arch, bag.ARCH)
            with self.assertRaisesRegex(ValueError, "candidate_set"):
                _load_boxreg_model(path, 1288, "mlp", 0.0, "cpu")
            with self.assertRaisesRegex(ValueError, "alpha=0"):
                _load_boxreg_model(path, 1288, "candidate_set", 0.1, "cpu")

    def test_candidate_reranker_selected_legacy_delta(self):
        verifier = vsg.CandidateSetVerifier(
            dim_in=1288, token_dim=768, context_length=5, d_model=16,
            heads=4, ffn_dim=32, dropout=0.0).eval()
        head = bag.GatedLegacyBoxReg(width=8, dropout=0.0, gate_threshold=0.5).eval()
        _zero_parameters(head.gate)
        with torch.no_grad():
            head.gate.outcomes.bias.copy_(torch.tensor([20., -20.]))
        reranker = object.__new__(CandidateReranker)
        reranker.verifier_arch = "candidate_set"
        reranker.text_mode = "full"
        reranker.verifier = verifier
        reranker.model = None
        reranker.device = "cpu"
        reranker.topk = 20
        reranker.alpha = 0.0
        reranker.boxreg = head
        reranker.boxreg_arch = bag.ARCH
        reranker.DIM_TEXT = 1024
        reranker._roi_feats = lambda meta, boxes: torch.zeros(len(boxes), 256)
        reranker._clip_text = lambda sent: torch.zeros(512)
        reranker._clip_crops = lambda img, boxes, w, h, temb: torch.zeros(len(boxes))
        states = torch.randn(1, 5, 768)
        mask = torch.tensor([[True, True, False, False, False]])
        det = [[5., 5., 30., 30., 0.8], [50., 40., 80., 70., 0.6]]
        scores, _cand, deltas = reranker.score(
            "left person", torch.randn(1, 1024), None, {}, det, 100., 80.,
            text_states=states, text_mask=mask)
        selected = int(scores.argmax())
        self.assertEqual(tuple(deltas.shape), (2, 4))
        self.assertGreater(float(deltas[selected].abs().sum()), 0)
        self.assertEqual(float(deltas[1 - selected].abs().sum()), 0.0)
        head.gate_threshold = 1.0
        _scores, _cand, rejected = reranker.score(
            "left person", torch.randn(1, 1024), None, {}, det, 100., 80.,
            text_states=states, text_mask=mask)
        self.assertTrue(bool((rejected == 0).all()))


class AcceptancePipelineTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.pack_dir = self.root / "pack"
        self.pack_dir.mkdir()
        _write_shards(self.pack_dir, "train")
        vsg.pack_split(str(self.pack_dir), "train", max_candidates=8,
                       pack_prefix="train")
        pack = vsg.PackedSet(str(self.pack_dir), "train")
        torch.manual_seed(9)
        verifier = vsg.CandidateSetVerifier(
            dim_in=1288, token_dim=768, context_length=pack.context_length,
            d_model=16, heads=4, ffn_dim=32, dropout=0.0)
        with torch.no_grad():
            verifier.mu.copy_(torch.from_numpy(pack.mu))
            verifier.sd.copy_(torch.from_numpy(pack.sd))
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
        self.source_cache = self.root / "source"
        bsg.build_cache(types.SimpleNamespace(
            cache_dir=str(self.source_cache), out_dir=str(self.pack_dir),
            pack_prefix="train", limit=0, verifier=str(self.verifier_path),
            device="cpu", ref_json=str(self.ref_path), eval_batch_size=2,
            dev_fraction=0.2, seed=0))
        self.work_dir = self.root / "work"
        bag.build_legacy_cache(types.SimpleNamespace(
            source_cache=str(self.source_cache),
            legacy_cache_dir=str(self.work_dir / "legacy_cache"),
            legacy_boxreg=str(self.legacy_path), device="cpu", eval_batch_size=2))

    def tearDown(self):
        self.temporary.cleanup()

    def test_legacy_cache_alignment_and_outcomes(self):
        data = bag.LegacyOutcomeCache(
            str(self.source_cache), str(self.work_dir / "legacy_cache"))
        self.assertEqual(len(data.delta), 5)
        self.assertTrue(bool((data.delta[1] == 0).all()))
        self.assertEqual(float(data.iou[1]), 0.0)
        counts = bag._outcome_counts(data.source, data.source.dev_idx, data.iou[data.source.dev_idx])
        self.assertEqual(counts["legacy_correct"],
                         counts["pure_correct"] + counts["rescue"] - counts["regression"])
        self.assertEqual(counts["oracle_correct"], counts["pure_correct"] + counts["rescue"])

    def test_train_apply_and_train_only_normalization(self):
        args = types.SimpleNamespace(
            source_cache=str(self.source_cache),
            legacy_cache_dir=str(self.work_dir / "legacy_cache"),
            legacy_boxreg=str(self.legacy_path), device="cpu", min_outcomes=0,
            width=8, dropout=0.0, seed=0, lr=1e-3, batch_size=2, epochs=1,
            work_dir=str(self.work_dir), ckpt=str(self.work_dir / "accept_gate_ep8.pt"),
            min_sentences_gain=0)
        bag.do_train(args)
        bag.do_apply(args)
        self.assertTrue((self.work_dir / "accept_gate_dev.json").exists())
        self.assertTrue((self.work_dir / "accept_gate_dev_selected.pt").exists())
        self.assertTrue((self.work_dir / "winner.json").exists())
        checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["arch"], bag.ARCH)
        data = bag.LegacyOutcomeCache(
            str(self.source_cache), str(self.work_dir / "legacy_cache"))
        rows = data.source.train_idx[data.source["target_valid"][data.source.train_idx]]
        x, selection, delta = data.features(rows, "cpu")
        raw = torch.cat([x, selection, delta], dim=1)
        torch.testing.assert_close(
            checkpoint["state_dict"]["gate.mu"], raw.mean(dim=0), rtol=1e-5, atol=1e-5)
        with open(self.work_dir / "accept_gate_dev.json") as handle:
            result = json.load(handle)
        self.assertIn("refcoco", result["selected_by_dataset"])
        self.assertEqual(result["pure_v4"]["correct"] + result["pure_v4"]["fixes"],
                         result["pure_v4"]["correct"])


if __name__ == "__main__":
    unittest.main()

