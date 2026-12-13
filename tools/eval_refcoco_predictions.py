#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate precomputed sentence-level RefCOCO predictions on CPU.

Prediction JSONL contains exactly one object per ``ref_json.images`` entry::

    {"sent_id": 123, "pred": [10.0, 20.0, 110.0, 220.0], "score": 0.91}
    {"sent_id": 124, "pred": null}

``pred`` is absolute original-image xyxy.  ``score`` is optional.  A null
prediction is an explicit empty result and is counted incorrect; it is never
removed from the denominator.

Example (from the repository root)::

    python tools/eval_refcoco_predictions.py \
        --ref-json workspace/refcoco/ref_val.json \
        --predictions workspace/predictions.jsonl \
        --dump workspace/predictions_scored.jsonl
"""

import argparse
import json
import sys

if __package__:
    from .refcoco_eval_common import score_predictions
else:
    from refcoco_eval_common import score_predictions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="RefCOCO prediction eval (top-1, IoU>=0.5; CPU only)")
    parser.add_argument("--ref-json", required=True,
                        help="Project reference JSON (images[] and annotations[])")
    parser.add_argument("--predictions", required=True,
                        help="JSONL with exactly one prediction record per sent_id")
    parser.add_argument("--dump", default="",
                        help="Optional path for scored per-sentence JSONL")
    return parser.parse_args(argv)


def load_predictions(path):
    """Load JSONL with line-specific syntax errors; blank lines are ignored."""
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("{}:{}: invalid JSON: {}".format(
                    path, line_number, exc.msg)) from exc
            records.append(record)
    return records


def main(argv=None):
    args = parse_args(argv)
    try:
        with open(args.ref_json, "r", encoding="utf-8") as handle:
            ref_data = json.load(handle)
        predictions = load_predictions(args.predictions)
        n_ok, n_tot, accuracy, records = score_predictions(ref_data, predictions)
    except (OSError, ValueError) as exc:
        print("[rec] ERROR: {}".format(exc), file=sys.stderr)
        return 2

    print("[rec] DONE: {}/{} = {:.4f} acc@0.5 (IoU>=0.5, top-1)".format(
        n_ok, n_tot, accuracy))
    if args.dump:
        try:
            with open(args.dump, "w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(
                        record, ensure_ascii=False, allow_nan=False) + "\n")
        except OSError as exc:
            print("[rec] ERROR: {}".format(exc), file=sys.stderr)
            return 2
        print("[rec] dumped {} per-sentence results -> {}".format(
            len(records), args.dump))
    return 0


if __name__ == "__main__":
    sys.exit(main())

