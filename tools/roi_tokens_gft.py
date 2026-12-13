# -*- coding: utf-8 -*-
"""Shared warp / level assignment / RoIAlign tokens for mining and inference.

This mirrors ``CandidateReranker._roi_feats`` (tools/test_refcoco.py) and
tools/mine_feats_gft.py operation by operation. The mean over the returned
token grid is exactly the stored mean-pooled RoI feature ``x[:, :256]``.
"""

import numpy as np
import torch
from torchvision.ops import roi_align

STRIDES = (8, 16, 32, 64)
GRID = 7


def warp_boxes(boxes, warp_matrix, input_w, input_h):
    """Map original-image xyxy boxes into clipped network-input coordinates.

    Uses the same scalar ``M @ pts3`` arithmetic as the existing code so that
    results are bit-identical to the online reranker and the original miner.
    """
    matrix = np.asarray(warp_matrix, dtype=np.float64)
    out = []
    for box in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        x1, y1, x2, y2 = [float(value) for value in box]
        points = np.array([[x1, y1], [x2, y2]], dtype=np.float64)
        points = np.concatenate([points, np.ones((2, 1))], axis=1).T  # 3x2
        warped = (matrix @ points)[:2] if matrix.shape[0] > 2 else matrix @ points
        wx1 = float(np.clip(warped[0, 0], 0, input_w))
        wy1 = float(np.clip(warped[1, 0], 0, input_h))
        wx2 = float(np.clip(warped[0, 1], 0, input_w))
        wy2 = float(np.clip(warped[1, 1], 0, input_h))
        wx1, wx2 = min(wx1, wx2), max(wx1, wx2)
        wy1, wy2 = min(wy1, wy2), max(wy1, wy2)
        out.append([wx1, wy1, wx2, wy2])
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)


def assign_levels(warped):
    """Return ``[(level, roi_row_or_None), ...]`` for clipped input-space boxes.

    ``-1`` marks a degenerate box (width or height below one input pixel),
    whose RoI feature is zero, exactly as in the original miner.
    """
    assignments = []
    for wx1, wy1, wx2, wy2 in np.asarray(warped, dtype=np.float64).reshape(-1, 4):
        width, height = wx2 - wx1, wy2 - wy1
        if width < 1 or height < 1:
            assignments.append((-1, None))
            continue
        level = int(np.clip(np.floor(np.log2(np.sqrt(width * height) / 224.0) + 4.0) - 2, 0, 3))
        stride = STRIDES[level]
        assignments.append((level, [float(wx1 / stride), float(wy1 / stride),
                                    float(wx2 / stride), float(wy2 / stride)]))
    return assignments


def roi_tokens_from_fpn(fpn_out, assignments, device, levels=None):
    """RoIAlign a full ``GRID x GRID`` token grid for each box.

    Args:
        fpn_out: sequence of four FPN tensors (P3..P6) on ``device``.
        assignments: output of :func:`assign_levels` (length K).
        device: torch device of ``fpn_out``.
        levels: optional per-box level override (used for boundary recovery).

    Returns:
        ``[K, C, GRID, GRID]`` float32 on CPU; degenerate boxes stay zero.
    """
    count = len(assignments)
    channels = int(fpn_out[0].shape[1])
    out = torch.zeros(count, channels, GRID, GRID, dtype=torch.float32)
    chosen = [assignment[0] for assignment in assignments] if levels is None else list(levels)
    for level in range(len(STRIDES)):
        indices = [index for index in range(count) if chosen[index] == level]
        if not indices:
            continue
        rows = []
        for index in indices:
            _default, row = assignments[index]
            if row is None:
                row = assignments[index][1]
            if row is None:
                wx1, wy1, wx2, wy2 = [0.0, 0.0, 0.0, 0.0]
                stride = STRIDES[level]
                row = [wx1 / stride, wy1 / stride, wx2 / stride, wy2 / stride]
            stride = STRIDES[level]
            original = assignments[index][1]
            if original is not None and assignments[index][0] == level:
                rows.append(original)
            else:
                # Recover the un-divided clipped box from the default level row.
                default_level, default_row = assignments[index]
                if default_row is not None:
                    base = [value * STRIDES[default_level] for value in default_row]
                else:
                    base = [0.0, 0.0, 0.0, 0.0]
                rows.append([base[0] / stride, base[1] / stride,
                             base[2] / stride, base[3] / stride])
        boxes = torch.tensor(rows, dtype=torch.float32, device=device)
        boxes = torch.cat([torch.zeros(len(indices), 1, device=device), boxes], dim=1)
        out[indices] = roi_align(fpn_out[level], boxes, output_size=(GRID, GRID),
                                 spatial_scale=1.0, aligned=True).float().cpu()
    return out


def tokens_to_grid(tokens):
    """``[K, C, GRID, GRID]`` -> ``[K, GRID*GRID, C]`` (token index = y*GRID + x)."""
    return tokens.flatten(2).transpose(1, 2).contiguous()


def token_means(tokens):
    """Mean over token positions of ``[K, T, C]`` tokens -> ``[K, C]``."""
    return tokens.float().mean(dim=1)

