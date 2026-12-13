# -*- coding: utf-8 -*-
"""Unit tests for the shared, CPU-only RefCOCO prediction scorer."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.refcoco_eval_common import iou_xyxy_xywh, score_predictions  # noqa: E402


SCORE_OPTIONAL = object()


def make_ref(sent_ids=(1,), gt_by_sent=None):
    """Build a small reference using the project's sentence-per-image schema."""
    if gt_by_sent is None:
        gt_by_sent = {sent_id: [[0, 0, 2, 2]] for sent_id in sent_ids}
    annotations = []
    ann_id = 1
    for sent_id in sent_ids:
        for bbox in gt_by_sent.get(sent_id, []):
            annotations.append(dict(
                id=ann_id, image_id=sent_id, category_id=1, bbox=bbox))
            ann_id += 1
    return dict(
        images=[dict(id=sent_id, file_name="{}.jpg".format(sent_id),
                     width=640, height=480) for sent_id in sent_ids],
        annotations=annotations,
    )


def make_prediction(sent_id, pred, score=SCORE_OPTIONAL):
    record = dict(sent_id=sent_id, pred=pred)
    if score is not SCORE_OPTIONAL:
        record["score"] = score
    return record


class RefCOCOScoringTest(unittest.TestCase):

    def test_exact_threshold_above_and_below(self):
        ref = make_ref((1, 2, 3))
        # GT area is 4.  Prediction areas 8, 6, and 10 fully contain it,
        # giving IoU exactly 0.5, 2/3, and 0.4 respectively.
        predictions = [
            make_prediction(1, [0, 0, 4, 2]),
            make_prediction(2, [0, 0, 3, 2]),
            make_prediction(3, [0, 0, 5, 2]),
        ]
        n_ok, n_tot, accuracy, records = score_predictions(ref, predictions)
        self.assertEqual(n_ok, 2)
        self.assertEqual(n_tot, 3)
        self.assertAlmostEqual(accuracy, 2 / 3)
        self.assertEqual([record["ok"] for record in records], [1, 1, 0])
        self.assertEqual([record["iou"] for record in records],
                         [0.5, 0.6667, 0.4])
        self.assertEqual(iou_xyxy_xywh([0, 0, 4, 2], [0, 0, 2, 2]), 0.5)

    def test_any_of_multiple_gt_boxes_can_match(self):
        ref = make_ref((1,), {1: [[100, 100, 2, 2], [0, 0, 2, 2]]})
        n_ok, n_tot, _, records = score_predictions(
            ref, [make_prediction(1, [0, 0, 2, 2])])
        self.assertEqual((n_ok, n_tot), (1, 1))
        self.assertEqual(records[0]["ok"], 1)
        self.assertEqual(records[0]["iou"], 1.0)

    def test_explicit_empty_is_incorrect_and_score_is_optional(self):
        empty = score_predictions(make_ref((1,)), [make_prediction(1, None)])
        self.assertEqual(empty[:3], (0, 1, 0.0))
        self.assertEqual(empty[3][0]["status"], "empty")
        self.assertIsNone(empty[3][0]["pred"])
        self.assertIsNone(empty[3][0]["score"])

        hit_without_score = score_predictions(
            make_ref((1,)), [make_prediction(1, [0, 0, 2, 2])])
        self.assertEqual(hit_without_score[:3], (1, 1, 1.0))
        self.assertIsNone(hit_without_score[3][0]["score"])

        hit_with_null_score = score_predictions(
            make_ref((1,)), [make_prediction(1, [0, 0, 2, 2], None)])
        self.assertEqual(hit_with_null_score[:3], (1, 1, 1.0))

    def test_duplicate_missing_and_extra_sent_ids_are_rejected(self):
        ref = make_ref((1, 2))
        one = make_prediction(1, [0, 0, 2, 2])
        two = make_prediction(2, [0, 0, 2, 2])
        cases = {
            "duplicate": [one, dict(one)],
            "missing": [one],
            "extra": [one, two, make_prediction(999, [0, 0, 2, 2])],
        }
        for message, predictions in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    score_predictions(ref, predictions)

    def test_malformed_nonfinite_and_degenerate_boxes_are_incorrect(self):
        cases = [
            ([], "malformed"),
            ([0, 0, 1], "malformed"),
            ({"xyxy": [0, 0, 1, 1]}, "malformed"),
            (["0", 0, 1, 1], "malformed"),
            ([0, 0, float("nan"), 1], "malformed"),
            ([0, 0, float("inf"), 1], "malformed"),
            ([0, 0, 0, 1], "degenerate"),
            ([0, 0, -1, 1], "degenerate"),
            ([0, 0, 1, 0], "degenerate"),
        ]
        for pred, expected_status in cases:
            with self.subTest(pred=pred):
                n_ok, n_tot, accuracy, records = score_predictions(
                    make_ref((1,)), [make_prediction(1, pred, 0.9)])
                self.assertEqual((n_ok, n_tot, accuracy), (0, 1, 0.0))
                self.assertEqual(records[0]["ok"], 0)
                self.assertEqual(records[0]["status"], expected_status)
                self.assertTrue(records[0]["error"])

    def test_missing_pred_and_invalid_scores_are_incorrect(self):
        missing_pred = score_predictions(make_ref((1,)), [dict(sent_id=1)])
        self.assertEqual(missing_pred[:3], (0, 1, 0.0))
        self.assertEqual(missing_pred[3][0]["status"], "malformed")

        for bad_score in (float("nan"), float("inf"), float("-inf"),
                          "high", True):
            with self.subTest(score=bad_score):
                result = score_predictions(
                    make_ref((1,)),
                    [make_prediction(1, [0, 0, 2, 2], bad_score)])
                self.assertEqual(result[:3], (0, 1, 0.0))
                self.assertEqual(result[3][0]["status"], "malformed")
                self.assertIsNone(result[3][0]["score"])

    def test_fixed_denominator_counts_every_reference_sentence(self):
        """Small analogue of the 10834-sentence val denominator.

        Empty, malformed, and degenerate predictions must not reduce n_tot.
        """
        ref = make_ref((1, 2, 3, 4, 5))
        predictions = [
            make_prediction(1, [0, 0, 2, 2]),  # correct
            make_prediction(2, [0, 0, 4, 2]),  # exactly 0.5: correct
            make_prediction(3, None),           # explicit empty: incorrect
            make_prediction(4, []),             # malformed: incorrect
            make_prediction(5, [0, 0, 0, 2]),  # degenerate: incorrect
        ]
        n_ok, n_tot, accuracy, records = score_predictions(ref, predictions)
        self.assertEqual(n_ok, 2)
        self.assertEqual(n_tot, 5)
        self.assertEqual(accuracy, 0.4)
        self.assertEqual(len(records), len(ref["images"]))
        self.assertEqual([record["status"] for record in records],
                         ["valid", "valid", "empty", "malformed", "degenerate"])

    def test_zero_union_has_zero_iou(self):
        self.assertEqual(iou_xyxy_xywh([0, 0, 0, 0], [0, 0, 0, 0]), 0.0)
        self.assertEqual(iou_xyxy_xywh([1, 1, 1, 1], [0, 0, 0, 0]), 0.0)

    def test_records_follow_reference_order_not_prediction_order(self):
        ref = make_ref((1, 2, 3))
        predictions = [
            make_prediction(3, None),
            make_prediction(1, [0, 0, 2, 2]),
            make_prediction(2, [10, 10, 12, 12]),
        ]
        _, _, _, records = score_predictions(ref, predictions)
        self.assertEqual([record["sent_id"] for record in records], [1, 2, 3])
        self.assertEqual([record["ok"] for record in records], [1, 0, 0])

    def test_cli_prints_done_and_writes_comparable_dump(self):
        ref = make_ref((1, 2))
        predictions = [
            make_prediction(1, [0, 0, 2, 2], 0.875),
            make_prediction(2, None),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            ref_path = tmp / "ref.json"
            pred_path = tmp / "predictions.jsonl"
            dump_path = tmp / "scored.jsonl"
            ref_path.write_text(json.dumps(ref), encoding="utf-8")
            pred_path.write_text(
                "".join(json.dumps(record) + "\n" for record in predictions),
                encoding="utf-8")
            command = [
                sys.executable,
                str(REPO_ROOT / "tools" / "eval_refcoco_predictions.py"),
                "--ref-json", str(ref_path),
                "--predictions", str(pred_path),
                "--dump", str(dump_path),
            ]
            completed = subprocess.run(
                command, cwd=str(REPO_ROOT), text=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn(
                "[rec] DONE: 1/2 = 0.5000 acc@0.5 (IoU>=0.5, top-1)",
                completed.stdout)
            dumped = [json.loads(line) for line in
                      dump_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(dumped), 2)
            self.assertEqual(dumped[0]["sent_id"], 1)
            self.assertEqual(dumped[0]["ok"], 1)
            self.assertEqual(dumped[0]["score"], 0.875)
            self.assertEqual(dumped[1]["status"], "empty")
            self.assertIsNone(dumped[1]["pred"])


if __name__ == "__main__":
    unittest.main()

