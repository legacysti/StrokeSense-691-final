"""Pose-quality measures: PCK against gold labels, and multi-estimator agreement.

Both are normalized by torso length so lab (640x480) and court (1080p) are comparable.
"""
from __future__ import annotations

import itertools

import numpy as np

from strokesense.constants import BODY13, J


def _torso(xy: np.ndarray) -> np.ndarray:
    """Per-frame torso length, xy[..., 17, 2] -> [...]."""
    mid_sh = (xy[..., J["l_shoulder"], :] + xy[..., J["r_shoulder"], :]) / 2
    mid_hip = (xy[..., J["l_hip"], :] + xy[..., J["r_hip"], :]) / 2
    return np.linalg.norm(mid_sh - mid_hip, axis=-1)


def pck(pred: np.ndarray, gold: np.ndarray, alpha: float = 0.1,
        joints: tuple[int, ...] = BODY13) -> np.ndarray:
    """Per-frame, per-joint correctness. pred, gold: [N, 17, 2] pixels.

    A joint is correct if within alpha x torso length (torso taken from the GOLD labels).
    Returns bool[N, len(joints)]; NaN gold joints come back False and should be masked by caller.
    """
    t = _torso(gold)[:, None]
    d = np.linalg.norm(pred[:, joints] - gold[:, joints], axis=-1)
    return d <= alpha * t


def disagreement(preds: dict[str, np.ndarray], joints: tuple[int, ...] = BODY13) -> np.ndarray:
    """Median pairwise distance between estimators, per frame and joint, in torso units.

    preds: {estimator: xy[T, 17, 2]} for the same clip. Torso from the per-frame median
    across estimators. Returns [T, len(joints)].
    """
    names = sorted(preds)
    if len(names) < 2:
        raise ValueError("need at least two estimators")
    stack = np.stack([preds[n][:, joints] for n in names])          # [E, T, Jsel, 2]
    torso = np.nanmedian(np.stack([_torso(preds[n]) for n in names]), axis=0)  # [T]
    dists = [np.linalg.norm(stack[a] - stack[b], axis=-1)
             for a, b in itertools.combinations(range(len(names)), 2)]
    return np.nanmedian(np.stack(dists), axis=0) / torso[:, None]


def clip_quality(dis: np.ndarray) -> float:
    """Single per-clip pose-quality score: 1 - mean disagreement, clipped to [0, 1]."""
    return float(np.clip(1.0 - np.nanmean(dis), 0.0, 1.0))
