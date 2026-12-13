# -*- coding: utf-8 -*-
"""CPU-only synthetic tests for tools.verifier_set_gft."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.verifier_set_gft import (  # noqa: E402
    CandidateSetVerifier,
    make_checkpoint,
    pair_geometry,
)


# Small attention matrices are faster and more deterministic with one CPU thread.
torch.set_num_threads(1)


def _inputs(batch_size=3, num_candidates=4, text_length=5, seed=7):
    torch.manual_seed(seed)
    shape = (batch_size, num_candidates)
    x = torch.randn(batch_size, num_candidates, 1288)
    x1 = torch.rand(shape) * 60.0
    y1 = torch.rand(shape) * 40.0
    boxes = torch.stack([
        x1, y1, x1 + 1.0 + torch.rand(shape) * 20.0,
        y1 + 1.0 + torch.rand(shape) * 20.0,
    ], dim=-1)
    W = torch.full((batch_size,), 100.0)
    H = torch.full((batch_size,), 80.0)
    text_seq = torch.randn(batch_size, text_length, 768)
    text_mask = torch.ones(batch_size, text_length, dtype=torch.bool)
    cand_mask = torch.ones(shape, dtype=torch.bool)
    return x, boxes, W, H, cand_mask, text_seq, text_mask


def _small_model(**overrides):
    kwargs = dict(d_model=16, heads=4, ffn_dim=32, dropout=0.0)
    kwargs.update(overrides)
    return CandidateSetVerifier(**kwargs)


class CandidateSetVerifierTest(unittest.TestCase):

    def assertFinite(self, tensor):
        self.assertTrue(bool(torch.isfinite(tensor).all()),
                        "tensor contains NaN or infinity")

    def test_pair_geometry_signed_displacement(self):
        boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0],
                               [20.0, 0.0, 30.0, 10.0]]])
        geometry = pair_geometry(boxes, W=torch.tensor([40.0]),
                                 H=torch.tensor([20.0]),
                                 include_containment=False)
        self.assertEqual(tuple(geometry.shape), (1, 2, 2, 5))
        self.assertEqual(geometry.dtype, torch.float32)
        # Key 1 is to the right of query 0: +0.5 image widths.
        self.assertAlmostEqual(float(geometry[0, 0, 1, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(geometry[0, 1, 0, 0]), -0.5, places=6)
        self.assertAlmostEqual(float(geometry[0, 0, 1, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(geometry[0, 0, 1, 4]), 0.0, places=6)
        self.assertAlmostEqual(float(geometry[0, 0, 0, 4]), 1.0, places=6)

    def test_pair_geometry_iou_containment_and_degenerate(self):
        boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0],
                               [0.0, 0.0, 5.0, 10.0],
                               [1.0, 1.0, 1.0, 1.0]]], dtype=torch.float64)
        geometry = pair_geometry(boxes, W=0.0, H=0.0,
                                 include_containment=True)
        self.assertEqual(tuple(geometry.shape), (1, 3, 3, 7))
        self.assertEqual(geometry.dtype, torch.float32)
        self.assertFinite(geometry)
        self.assertAlmostEqual(float(geometry[0, 0, 1, 2]),
                               math.log(0.5), places=6)
        self.assertAlmostEqual(float(geometry[0, 0, 1, 4]), 0.5, places=6)
        # Half of query 0 is covered by key 1; all of key 1 is covered.
        self.assertAlmostEqual(float(geometry[0, 0, 1, 5]), 0.5, places=6)
        self.assertAlmostEqual(float(geometry[0, 0, 1, 6]), 1.0, places=6)
        self.assertAlmostEqual(float(geometry[0, 1, 0, 5]), 1.0, places=6)
        self.assertAlmostEqual(float(geometry[0, 1, 0, 6]), 0.5, places=6)
        self.assertTrue(bool((geometry[0, 2, 2, 4:] == 0).all()))

    def test_shapes_finite_all_flags_empty_single_variable(self):
        x, boxes, W, H, cand_mask, text_seq, text_mask = _inputs()
        # Empty set, singleton with fully masked text, and three real candidates.
        cand_mask[:] = torch.tensor([
            [False, False, False, False],
            [True, False, False, False],
            [True, True, False, True],
        ])
        text_mask[0] = False
        text_mask[1] = False
        text_mask[2, 3:] = False
        for use_cross, use_self, use_geometry in itertools.product(
                (False, True), repeat=3):
            with self.subTest(use_cross=use_cross, use_self=use_self,
                              use_geometry=use_geometry):
                torch.manual_seed(11)
                model = _small_model(use_cross=use_cross, use_self=use_self,
                                     use_geometry=use_geometry).eval()
                with torch.no_grad():
                    scores = model(x, boxes, W, H, cand_mask,
                                   text_seq, text_mask)
                self.assertEqual(tuple(scores.shape), (3, 4))
                self.assertFinite(scores)
                self.assertTrue(bool((scores[~cand_mask] == 0).all()))

    def test_zero_candidates_and_zero_text_tokens(self):
        model = _small_model().eval()
        x = torch.randn(2, 0, 1288)
        boxes = torch.randn(2, 0, 4)
        cand_mask = torch.zeros(2, 0, dtype=torch.bool)
        text_seq = torch.randn(2, 0, 768)
        text_mask = torch.zeros(2, 0, dtype=torch.bool)
        with torch.no_grad():
            scores = model(x, boxes, torch.tensor([10.0, 20.0]),
                           torch.tensor([10.0, 20.0]), cand_mask,
                           text_seq, text_mask)
        self.assertEqual(tuple(scores.shape), (2, 0))
        self.assertFinite(scores)

        # Zero text tokens also bypass cross-attention for non-empty candidates.
        x, boxes, W, H, cand_mask, _, _ = _inputs(batch_size=2,
                                                  num_candidates=3)
        with torch.no_grad():
            scores = model(x, boxes, W, H, cand_mask, text_seq, text_mask)
        self.assertEqual(tuple(scores.shape), (2, 3))
        self.assertFinite(scores)

    def test_default_legacy_shapes_and_cls_only(self):
        torch.manual_seed(3)
        model = CandidateSetVerifier().eval()
        self.assertEqual(model.dim_in, 1288)
        self.assertEqual(model.token_dim, 768)
        self.assertEqual(model.context_length, 52)
        self.assertEqual(model.d_model, 128)
        self.assertEqual(model.heads, 4)
        x, boxes, W, H, cand_mask, _, _ = _inputs(
            batch_size=2, num_candidates=3, text_length=1, seed=4)
        text_seq = torch.randn(2, 52, 768)
        text_mask = torch.ones(2, 52, dtype=torch.bool)
        text_mask[1, 2:] = False
        with torch.no_grad():
            full_scores = model(x, boxes, W, H, cand_mask,
                                text_seq, text_mask)
            cls_scores = model(x, boxes, W, H, cand_mask,
                               text_seq[:, :1], text_mask[:, :1])
        self.assertEqual(tuple(full_scores.shape), (2, 3))
        self.assertEqual(tuple(cls_scores.shape), (2, 3))
        self.assertFinite(full_scores)
        self.assertFinite(cls_scores)

    def test_joint_candidate_permutation_equivariance(self):
        x, boxes, W, H, cand_mask, text_seq, text_mask = _inputs(
            batch_size=2, num_candidates=5, seed=13)
        cand_mask[0, 4] = False
        cand_mask[1, 1:] = False
        text_mask[0, 4:] = False
        text_mask[1, 2:] = False
        model = _small_model(d_model=32, ffn_dim=48).eval()
        permutation = torch.tensor([2, 4, 0, 3, 1])
        with torch.no_grad():
            original = model(x, boxes, W, H, cand_mask, text_seq, text_mask)
            permuted = model(x[:, permutation], boxes[:, permutation], W, H,
                             cand_mask[:, permutation], text_seq, text_mask)
        torch.testing.assert_close(permuted, original[:, permutation],
                                   rtol=1e-5, atol=2e-5)

    def test_padded_candidates_do_not_influence_valid_scores(self):
        x, boxes, W, H, cand_mask, text_seq, text_mask = _inputs(
            batch_size=2, num_candidates=5, seed=19)
        cand_mask[0, 3:] = False
        cand_mask[1, 1:] = False
        model = _small_model(d_model=32, ffn_dim=48).eval()
        poisoned_x = x.clone()
        poisoned_boxes = boxes.clone()
        poisoned_x[~cand_mask] = float("nan")
        poisoned_boxes[~cand_mask] = float("nan")
        with torch.no_grad():
            original = model(x, boxes, W, H, cand_mask, text_seq, text_mask)
            poisoned = model(poisoned_x, poisoned_boxes, W, H, cand_mask,
                             text_seq, text_mask)
        self.assertFinite(poisoned)
        torch.testing.assert_close(poisoned[cand_mask], original[cand_mask],
                                   rtol=0.0, atol=0.0)

    def test_text_padding_invariance(self):
        x, boxes, W, H, cand_mask, _, _ = _inputs(
            batch_size=2, num_candidates=4, text_length=3, seed=23)
        torch.manual_seed(29)
        text = torch.randn(2, 3, 768)
        text_mask = torch.tensor([[True, True, False],
                                  [True, False, False]])
        extended = torch.randn(2, 7, 768)
        extended[:, :3] = text
        # Poison every padded token, including an already padded original slot.
        text[~text_mask] = float("nan")
        extended[:, :3] = text
        extended[:, 3:] = float("nan")
        extended_mask = torch.zeros(2, 7, dtype=torch.bool)
        extended_mask[:, :3] = text_mask
        model = _small_model(d_model=32, ffn_dim=48).eval()
        with torch.no_grad():
            original = model(x, boxes, W, H, cand_mask, text, text_mask)
            padded = model(x, boxes, W, H, cand_mask, extended, extended_mask)
        self.assertFinite(original)
        self.assertFinite(padded)
        torch.testing.assert_close(padded, original, rtol=1e-6, atol=1e-6)

    def test_text_content_changes_scores_only_with_cross(self):
        x, boxes, W, H, cand_mask, text_seq, text_mask = _inputs(
            batch_size=2, num_candidates=3, text_length=3, seed=31)
        changed_text = text_seq.clone()
        changed_text[:, 0] += 2.0
        changed_text[:, 1] -= 1.5
        for use_cross in (False, True):
            with self.subTest(use_cross=use_cross):
                torch.manual_seed(37)
                model = _small_model(use_cross=use_cross, use_self=False,
                                     use_geometry=False).eval()
                with torch.no_grad():
                    before = model(x, boxes, W, H, cand_mask,
                                   text_seq, text_mask)
                    after = model(x, boxes, W, H, cand_mask,
                                  changed_text, text_mask)
                if use_cross:
                    self.assertGreater(float((before - after).abs().max()), 1e-5)
                else:
                    torch.testing.assert_close(before, after, rtol=0.0, atol=0.0)

    def test_backward_finite_gradients_and_one_optimizer_step(self):
        torch.manual_seed(41)
        batch_size, num_candidates, text_length = 4, 4, 3
        x = 0.01 * torch.randn(batch_size, num_candidates, 1288)
        target = torch.tensor([0, 1, 2, 1])
        cand_mask = torch.tensor([
            [True, True, True, False],
            [True, True, True, False],
            [True, True, True, True],
            [True, True, True, False],
        ])
        # A simple separable listwise task: the target has a distinctive feature.
        x[:, :, 0] = -1.0
        x[torch.arange(batch_size), target, 0] = 1.0
        boxes = torch.tensor([[[0.0, 0.0, 5.0, 5.0],
                               [6.0, 0.0, 11.0, 5.0],
                               [12.0, 0.0, 17.0, 5.0],
                               [18.0, 0.0, 23.0, 5.0]]]).repeat(batch_size, 1, 1)
        W = torch.full((batch_size,), 24.0)
        H = torch.full((batch_size,), 8.0)
        text_seq = torch.randn(batch_size, text_length, 768)
        text_mask = torch.ones(batch_size, text_length, dtype=torch.bool)
        model = _small_model(d_model=16, ffn_dim=32)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

        def listwise_loss():
            scores = model(x, boxes, W, H, cand_mask, text_seq, text_mask)
            log_probs = F.log_softmax(scores.masked_fill(~cand_mask, -1e4), dim=1)
            one_hot = F.one_hot(target, num_candidates).to(log_probs.dtype)
            one_hot = one_hot * cand_mask.to(log_probs.dtype)
            return -(one_hot * log_probs).sum(dim=1).mean()

        optimizer.zero_grad()
        loss_before = listwise_loss()
        loss_before.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(gradients), 0)
        for gradient in gradients:
            self.assertFinite(gradient)
        optimizer.step()
        with torch.no_grad():
            loss_after = listwise_loss()
        self.assertFinite(loss_after)
        self.assertLess(float(loss_after.detach()), float(loss_before.detach()))

    def test_checkpoint_arch_metadata_and_state_dict(self):
        model = _small_model(use_cross=False, use_self=True,
                             use_geometry=False, use_containment=False,
                             dropout=0.1)
        checkpoint = make_checkpoint(model)
        expected = {
            "arch": "candidate_set",
            "dim_in": 1288,
            "token_dim": 768,
            "context_length": 52,
            "d_model": 16,
            "heads": 4,
            "use_cross": False,
            "use_self": True,
            "use_geometry": False,
            "use_containment": False,
            "ffn_dim": 32,
            "dropout": 0.1,
        }
        for key, value in expected.items():
            self.assertEqual(checkpoint[key], value)
        self.assertIn("state_dict", checkpoint)
        self.assertEqual(tuple(checkpoint["state_dict"]["mu"].shape), (1288,))
        self.assertEqual(tuple(checkpoint["state_dict"]["sd"].shape), (1288,))
        self.assertTrue(all(not tensor.is_cuda
                            for tensor in checkpoint["state_dict"].values()))
        config = {key: value for key, value in checkpoint.items()
                  if key not in ("arch", "state_dict", "format_version",
                                 "mu", "sd", "text_mode")}
        restored = CandidateSetVerifier(**config)
        restored.load_state_dict(checkpoint["state_dict"])
        torch.testing.assert_close(restored.mu, model.mu, rtol=0.0, atol=0.0)
        torch.testing.assert_close(restored.sd, model.sd, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()

