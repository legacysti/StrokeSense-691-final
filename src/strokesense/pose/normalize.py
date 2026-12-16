"""Keypoint clean-up and normalization. Used identically by training, evaluation and the demo.

Input layout everywhere: kp[T, 17, 3] = (x_px, y_px, confidence), COCO-17 order.
"""
from __future__ import annotations

import numpy as np

from strokesense.constants import J, LR_PAIRS


def fill_gaps(kp: np.ndarray, conf_thr: float = 0.3) -> tuple[np.ndarray, float]:
    """Linearly interpolate low-confidence or missing points over time, per joint.

    Returns (xy[T, 17, 2], fraction of points that were filled). Joints never seen in
    the clip are left as NaN; callers decide (the encoder input zero-fills after normalizing).
    """
    xy = kp[..., :2].astype(np.float64).copy()
    bad = ~np.isfinite(xy).all(-1) | (kp[..., 2] < conf_thr)
    xy[bad] = np.nan
    t = np.arange(len(xy))
    for j in range(xy.shape[1]):
        good = ~bad[:, j]
        if good.sum() == 0 or good.all():
            continue
        for d in range(2):
            xy[~good, j, d] = np.interp(t[~good], t[good], xy[good, j, d])
    return xy, float(bad.mean())


def torso_length(xy: np.ndarray) -> float:
    """Median distance mid-shoulder -> mid-hip over the clip, in the input units."""
    mid_sh = (xy[:, J["l_shoulder"]] + xy[:, J["r_shoulder"]]) / 2
    mid_hip = (xy[:, J["l_hip"]] + xy[:, J["r_hip"]]) / 2
    d = np.linalg.norm(mid_sh - mid_hip, axis=-1)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        raise ValueError("no frame with valid shoulders and hips; cannot normalize")
    return float(np.median(d))


def normalize(xy: np.ndarray) -> np.ndarray:
    """Center on the per-frame mid-hip and scale by the clip's median torso length.

    Result is invariant to image translation and uniform scale (camera distance).
    """
    mid_hip = (xy[:, J["l_hip"]] + xy[:, J["r_hip"]]) / 2
    return (xy - mid_hip[:, None, :]) / torso_length(xy)


def resample(seq: np.ndarray, n: int = 64) -> np.ndarray:
    """Linear resample along time to n frames (handles 18 fps THETIS vs 60/120 fps court)."""
    T = seq.shape[0]
    if T == 1:
        return np.repeat(seq, n, axis=0)
    src = np.linspace(0, T - 1, n)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo).reshape((-1,) + (1,) * (seq.ndim - 1))
    return seq[lo] * (1 - w) + seq[hi] * w


def mirror(xy: np.ndarray) -> np.ndarray:
    """Mirror a normalized pose (x -> -x) and swap left/right joints. Used only to put
    left-handed THETIS subjects into right-handed form, never as random augmentation."""
    out = xy.copy()
    out[..., 0] *= -1
    for a, b in LR_PAIRS:
        out[:, [a, b]] = out[:, [b, a]]
    return out


def preprocess(kp: np.ndarray, n_frames: int = 64, conf_thr: float = 0.3) -> tuple[np.ndarray, dict]:
    """Raw keypoints -> encoder input [n_frames, 17, 2]. The one path shared by eval and demo."""
    xy, filled = fill_gaps(kp, conf_thr)
    z = normalize(xy)
    z = resample(z, n_frames)
    z = np.nan_to_num(z, nan=0.0).astype(np.float32)
    return z, {"filled_frac": filled, "n_raw_frames": int(kp.shape[0])}
