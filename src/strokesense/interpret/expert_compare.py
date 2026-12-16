"""Transparent swing diagnosis: compare a swing with THETIS expert swings of the same stroke.

Pre-registered in specs/prereg_expert_compare.md (locked 2026-11-29 12:12 HST). Every function here
implements a definition from that file; change one only as a declared deviation.

Input everywhere: x[T, 17, 2] from `preprocess` (gap-filled, mid-hip centred, torso-scaled), right-handed
form. Image y points down.
"""
from __future__ import annotations

import numpy as np

from strokesense.constants import BODY13, J
from strokesense.interpret.attribution import CUES, contact_index, cue_shares, phase_mask  # noqa: F401

BAND = 13            # Sakoe-Chiba band, frames (20% of 64)
SPREAD_FLOOR = 0.05  # torso lengths; keeps near-constant joints from blowing up the ratio


def dtw_paths(test: np.ndarray, refs: np.ndarray, band: int = BAND) -> list[np.ndarray]:
    """DTW of one sequence against K references at once.
    test[T, F], refs[K, T2, F] -> K warping paths, each int[L, 2] of (test frame, ref frame)."""
    K, T2 = refs.shape[:2]
    T = test.shape[0]
    if abs(T - T2) > band:
        raise ValueError("band too narrow for these lengths")
    C = np.linalg.norm(test[None, :, None, :] - refs[:, None, :, :], axis=-1)  # [K, T, T2]
    D = np.full((K, T + 1, T2 + 1), np.inf)
    D[:, 0, 0] = 0.0
    for i in range(1, T + 1):
        for j in range(max(1, i - band), min(T2, i + band) + 1):
            D[:, i, j] = C[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]),
                                                         D[:, i - 1, j - 1])
    paths = []
    for k in range(K):
        i, j, p = T, T2, []
        while i > 0 and j > 0:
            p.append((i - 1, j - 1))
            step = np.argmin([D[k, i - 1, j - 1], D[k, i - 1, j], D[k, i, j - 1]])
            i, j = (i - 1, j - 1) if step == 0 else (i - 1, j) if step == 1 else (i, j - 1)
        paths.append(np.array(p[::-1]))
    return paths


def align_references(x: np.ndarray, refs: np.ndarray, joints=BODY13, band: int = BAND) -> np.ndarray:
    """x[T, 17, 2], refs[K, T2, 17, 2] -> aligned[K, T, 17, 2]: for every test frame, the mean of the
    reference frames DTW matched to it (distance over `joints` only)."""
    T, K = x.shape[0], refs.shape[0]
    paths = dtw_paths(x[:, joints].reshape(T, -1), refs[:, :, joints].reshape(K, refs.shape[1], -1), band)
    out = np.zeros((K, T) + x.shape[1:])
    cnt = np.zeros((K, T))
    for k, p in enumerate(paths):
        np.add.at(out[k], p[:, 0], refs[k, p[:, 1]])
        np.add.at(cnt[k], p[:, 0], 1)
    return out / cnt[:, :, None, None]


def deviation(x: np.ndarray, aligned: np.ndarray, joints=BODY13, floor: float = SPREAD_FLOOR) -> np.ndarray:
    """x[T, 17, 2], aligned[K, T, 17, 2] -> D[T, 17]: distance to the expert centre (per-coordinate
    median over references) / expert spread (median distance of the references to that centre,
    floored). Joints outside `joints` are 0."""
    centre = np.median(aligned, axis=0)
    spread = np.median(np.linalg.norm(aligned - centre, axis=-1), axis=0)
    d = np.linalg.norm(x - centre, axis=-1) / np.maximum(spread, floor)
    out = np.zeros_like(d)
    out[:, list(joints)] = d[:, list(joints)]
    return out


def deviation_cue_shares(D: np.ndarray, x: np.ndarray, c: int | None = None) -> dict[str, float]:
    """Share of the clip's total deviation inside each coaching cue (joints x phase). Same cue and phase
    definitions as the attribution test (attribution.cue_shares on a sum-to-1 map). `c` overrides the
    contact frame (addendum 1: audio-validated detector D2); None = the prereg's contact_index."""
    A = D / max(D.sum(), 1e-12)
    if c is None:
        return cue_shares(A, x)
    m = phase_mask(len(A), c)
    return {name: float(A[m[ph]][:, joints].sum()) for name, (joints, ph) in CUES.items()}


def stroke_measures(x: np.ndarray, c: int | None = None) -> dict[str, float]:
    """Test B measures, torso units. shoulder_turn: min apparent shoulder width in prep (smaller = more
    turned). follow_through: racket-wrist path after contact until speed < 20% of contact speed.
    contact_height: mid-shoulder y - racket-wrist y at contact (positive = wrist above shoulders).
    `c` overrides the contact frame (see deviation_cue_shares)."""
    T = len(x)
    c = contact_index(x) if c is None else int(c)
    prep = np.arange(T) < c - 6
    width = np.abs(x[:, J["r_shoulder"], 0] - x[:, J["l_shoulder"], 0])
    v = np.linalg.norm(np.diff(x[:, J["r_wrist"]], axis=0), axis=-1)  # v[t]: frame t -> t+1
    peak = v[c - 1]
    ft = 0.0
    for t in range(c, len(v)):
        if v[t] < 0.2 * peak:
            break
        ft += v[t]
    mid_sh_y = (x[c, J["l_shoulder"], 1] + x[c, J["r_shoulder"], 1]) / 2
    signed = x[:, J["r_shoulder"], 0] - x[:, J["l_shoulder"], 0]  # < 0 square to camera, 0 side-on, > 0 past it
    return {"shoulder_turn": float(width[prep].min()) if prep.any() else float("nan"),
            "turn_past_side_on": float(signed[prep].max()) if prep.any() else float("nan"),  # addendum 2, exploratory
            "follow_through": float(ft),
            "contact_height": float(mid_sh_y - x[c, J["r_wrist"], 1]),
            "contact_frame": int(c)}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(random pos > random neg), ties = 0.5 (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def percentile_vs(value: float, reference: np.ndarray) -> float:
    """Share of reference values below `value` (0-100)."""
    ref = np.asarray(reference, float)
    ref = ref[np.isfinite(ref)]
    return float(100 * ((ref < value).mean() + 0.5 * (ref == value).mean()))
