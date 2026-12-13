# -*- coding: utf-8 -*-
"""CPU-only scoring primitives for sentence-level RefCOCO predictions.

The reference schema is the one produced by ``prepare_refcoco*.py``: every
entry in ``images`` represents one sentence (``id`` is the ``sent_id``), and
all annotations whose ``image_id`` equals that ID are valid GT boxes in xywh.
Predictions are absolute, original-image xyxy boxes.

Structural errors (duplicate, missing, or extra sentence IDs) raise
``ValueError``.  Once coverage is established, an empty, malformed, or
degenerate prediction is scored as incorrect and remains in the denominator.
"""

import math
from numbers import Real


IOU_THRESHOLD = 0.5
_MISSING = object()


def iou_xyxy_xywh(pred, gt):
    """Return IoU for one predicted xyxy box and one GT xywh box.

    This deliberately mirrors ``tools/test_refcoco.py``: coordinates are not
    clipped, intersection sides are clamped at zero, and a non-positive union
    yields 0.0.  In particular, two zero-area coincident boxes do not count as
    a match.
    """
    px1, py1, px2, py2 = pred
    gx, gy, gw, gh = gt
    ix = max(0, min(px2, gx + gw) - max(px1, gx))
    iy = max(0, min(py2, gy + gh) - max(py1, gy))
    inter = ix * iy
    union = (px2 - px1) * (py2 - py1) + gw * gh - inter
    return inter / union if union > 0 else 0.0


def _finite_float(value, description):
    """Convert a real JSON-style number to a finite float or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite number, got {!r}".format(
            description, value))
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("{} must be a finite number, got {!r}".format(
            description, value)) from exc
    if not math.isfinite(result):
        raise ValueError("{} must be a finite number, got {!r}".format(
            description, value))
    return result


def _require_hashable_id(value, description):
    if value is None:
        raise ValueError("{} must not be null".format(description))
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError("{} must be a scalar sentence ID, got {!r}".format(
            description, value)) from exc
    return value


def _read_reference(ref_data):
    """Validate the reference and return ordered IDs plus sentence-level GT."""
    if not isinstance(ref_data, dict):
        raise ValueError("ref_json must contain a JSON object")
    images = ref_data.get("images")
    annotations = ref_data.get("annotations")
    if not isinstance(images, list):
        raise ValueError("ref_json.images must be a list")
    if not isinstance(annotations, list):
        raise ValueError("ref_json.annotations must be a list")

    sent_ids = []
    gt_by_sent = {}
    for index, info in enumerate(images):
        if not isinstance(info, dict) or "id" not in info:
            raise ValueError("ref_json.images[{}] must be an object with id".format(
                index))
        sent_id = _require_hashable_id(
            info["id"], "ref_json.images[{}].id".format(index))
        if sent_id in gt_by_sent:
            raise ValueError("duplicate sent_id {!r} in ref_json.images".format(
                sent_id))
        sent_ids.append(sent_id)
        gt_by_sent[sent_id] = []

    for index, ann in enumerate(annotations):
        if not isinstance(ann, dict) or "image_id" not in ann:
            raise ValueError(
                "ref_json.annotations[{}] must be an object with image_id".format(
                    index))
        sent_id = _require_hashable_id(
            ann["image_id"], "ref_json.annotations[{}].image_id".format(index))
        if sent_id not in gt_by_sent:
            raise ValueError(
                "ref_json.annotations[{}] references unknown sent_id {!r}".format(
                    index, sent_id))
        bbox = ann.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(
                "ref_json.annotations[{}].bbox must contain four xywh numbers".format(
                    index))
        coords = [
            _finite_float(
                value, "ref_json.annotations[{}].bbox[{}]".format(index, axis))
            for axis, value in enumerate(bbox)
        ]
        gt_by_sent[sent_id].append(coords)
    return sent_ids, gt_by_sent


def _index_predictions(predictions):
    """Index prediction objects by sentence ID, reporting duplicate IDs later."""
    by_sent = {}
    duplicates = []
    for index, record in enumerate(predictions):
        if not isinstance(record, dict):
            raise ValueError("prediction record {} must be a JSON object".format(
                index))
        if "sent_id" not in record:
            raise ValueError("prediction record {} is missing sent_id".format(
                index))
        sent_id = _require_hashable_id(
            record["sent_id"], "prediction record {} sent_id".format(index))
        if sent_id in by_sent:
            duplicates.append(sent_id)
            continue
        by_sent[sent_id] = record
    return by_sent, duplicates


def _format_ids(values):
    shown = ", ".join(repr(value) for value in values[:5])
    if len(values) > 5:
        shown += ", ..."
    return shown


def _validate_prediction(record):
    """Return (status, error, canonical_pred, canonical_score).

    Canonical coordinates/scores are finite floats when their respective input
    fields are valid.  A malformed field never raises here: its sentence still
    receives a result and is counted incorrect by ``score_predictions``.
    """
    errors = []
    status = "valid"
    pred = None
    score = None
    degenerate = False

    raw_score = record.get("score", None)
    if raw_score is not None:
        try:
            score = _finite_float(raw_score, "score")
        except ValueError as exc:
            errors.append(str(exc))

    raw_pred = record.get("pred", _MISSING)
    if raw_pred is _MISSING:
        errors.append("missing pred; use pred:null for an explicit empty prediction")
    elif raw_pred is None:
        status = "empty"
    elif not isinstance(raw_pred, (list, tuple)) or len(raw_pred) != 4:
        errors.append("pred must be null or four absolute xyxy coordinates")
    else:
        try:
            pred = [
                _finite_float(value, "pred[{}]".format(axis))
                for axis, value in enumerate(raw_pred)
            ]
        except ValueError as exc:
            errors.append(str(exc))
            pred = None
        else:
            if pred[2] <= pred[0] or pred[3] <= pred[1]:
                degenerate = True
                errors.append("degenerate pred requires x2 > x1 and y2 > y1")

    if errors:
        # Keep a solely degenerate box distinguishable from other malformed
        # values; combined errors are malformed because more than one is present.
        status = "degenerate" if degenerate and len(errors) == 1 else "malformed"
    return status, "; ".join(errors) or None, pred, score


def score_predictions(ref_data, predictions):
    """Score top-1 RefCOCO predictions and return ``(n_ok, n_tot, accuracy, records)``.

    Args:
        ref_data: Parsed project ref_json object with ``images`` and
            ``annotations``.  Every image entry is one sentence/denominator item.
        predictions: Iterable of objects, exactly one per reference sentence.
            Each object has ``sent_id`` and ``pred`` (xyxy or null), with an
            optional finite numeric ``score``.

    Returns:
        n_ok: Number of valid predictions with IoU >= 0.5 against any sentence GT.
        n_tot: Number of reference sentences, including empty/invalid predictions.
        accuracy: ``n_ok / n_tot`` (0.0 for an empty reference).
        records: Per-sentence dictionaries in reference-image order.  The core
            fields match ``test_refcoco.py --dump``: sent_id, ok (0/1), iou,
            score, pred.  ``status`` (valid/empty/malformed/degenerate) and
            ``error`` make invalid handling explicit.

    Raises:
        ValueError: For invalid reference structure or duplicate/missing/extra
            prediction sentence IDs.  These errors prevent a misleading score;
            per-record box/score problems instead count as incorrect.
    """
    sent_ids, gt_by_sent = _read_reference(ref_data)
    by_sent, duplicates = _index_predictions(predictions)
    expected = set(sent_ids)

    missing = [sent_id for sent_id in sent_ids if sent_id not in by_sent]
    extras = [sent_id for sent_id in by_sent if sent_id not in expected]
    coverage_errors = []
    if duplicates:
        coverage_errors.append("duplicate prediction sent_id(s): {}".format(
            _format_ids(duplicates)))
    if missing:
        coverage_errors.append("missing prediction sent_id(s): {}".format(
            _format_ids(missing)))
    if extras:
        coverage_errors.append("extra prediction sent_id(s): {}".format(
            _format_ids(extras)))
    if coverage_errors:
        raise ValueError("; ".join(coverage_errors))

    records = []
    n_ok = 0
    for sent_id in sent_ids:
        status, error, pred, score = _validate_prediction(by_sent[sent_id])
        ok = 0
        best_iou = 0.0
        if status == "valid":
            for gt in gt_by_sent[sent_id]:
                iou = iou_xyxy_xywh(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                # Match the original evaluator's early exit on the first hit.
                if iou >= IOU_THRESHOLD:
                    ok = 1
                    break
        n_ok += ok
        records.append(dict(
            sent_id=sent_id,
            ok=ok,
            iou=round(best_iou, 4),
            score=round(score, 4) if score is not None else None,
            pred=[round(value, 1) for value in pred] if pred is not None else None,
            status=status,
            error=error,
        ))

    n_tot = len(sent_ids)
    accuracy = n_ok / max(n_tot, 1)
    return n_ok, n_tot, accuracy, records


# A descriptive alias for callers that prefer "evaluate" terminology.
evaluate_predictions = score_predictions

