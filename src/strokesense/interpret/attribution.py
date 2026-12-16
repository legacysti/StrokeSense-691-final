"""RQ4: integrated-gradients attribution over joints x time, and coaching-cue shares.

Attribution is computed on the model input x[T, 17, 2] (normalized, right-handed form) and
summed over (x, y) -> A[T, 17], then normalised so each clip's |A| sums to 1.
Baseline = all-zeros pose (every joint at the mid-hip), 32 interpolation steps.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from strokesense.constants import J

# body-joint groups (rows of the heatmaps)
GROUPS = {
    "head": [J["nose"]],
    "shoulders": [J["l_shoulder"], J["r_shoulder"]],
    "racket elbow": [J["r_elbow"]], "other elbow": [J["l_elbow"]],
    "racket wrist": [J["r_wrist"]], "other wrist": [J["l_wrist"]],
    "hips": [J["l_hip"], J["r_hip"]],
    "knees+ankles": [J["l_knee"], J["r_knee"], J["l_ankle"], J["r_ankle"]],
}

# the three coaching cues from the proposal, as joint sets x swing phase
CUES = {
    "unit turn (shoulders+hips, prep)": ([J["l_shoulder"], J["r_shoulder"], J["l_hip"], J["r_hip"]], "prep"),
    "contact point (racket arm, contact)": ([J["r_wrist"], J["r_elbow"]], "contact"),
    "follow-through (racket arm, follow)": ([J["r_wrist"], J["r_elbow"], J["r_shoulder"]], "follow"),
}
FAULT_CUE = {"no_unit_turn": "unit turn (shoulders+hips, prep)",
             "late_contact": "contact point (racket arm, contact)",
             "short_follow_through": "follow-through (racket arm, follow)"}


def integrated_gradients(model: torch.nn.Module, x: np.ndarray, target: Callable, steps: int = 32,
                         device: str = "cpu", batch: int = 32) -> np.ndarray:
    """x[N, T, 17, 2] -> |IG| summed over coords, [N, T, 17], each clip normalised to sum 1.
    target(stroke_logits, skill_logit, idx) -> [B] scalar to explain."""
    model.eval()
    out = []
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device)
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).to(device)
        idx = torch.arange(i, i + len(xb), device=device)
        grads = torch.zeros_like(xb)
        for a in alphas:
            xi = (a * xb).detach().requires_grad_(True)
            lo, sk, _ = model(xi)
            t = target(lo, sk, idx).sum()
            g, = torch.autograd.grad(t, xi)
            grads += g / steps
        att = (xb * grads).abs().sum(-1)  # baseline is zero, so (x - b) = x
        att = att / att.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        out.append(att.detach().cpu().numpy())
    return np.concatenate(out)


def contact_index(x: np.ndarray) -> int:
    """Frame of peak racket-wrist speed in a normalized right-handed clip (search middle 70%)."""
    w = x[:, J["r_wrist"]]
    sp = np.linalg.norm(np.diff(w, axis=0), axis=-1)
    T = len(sp)
    lo, hi = int(0.15 * T), int(0.85 * T)
    return lo + int(np.argmax(sp[lo:hi])) + 1


def phase_mask(T: int, c: int, half: int = 6) -> dict[str, np.ndarray]:
    t = np.arange(T)
    return {"prep": t < c - half, "contact": np.abs(t - c) <= half, "follow": t > c + half}


def cue_shares(att: np.ndarray, x: np.ndarray, contact: int | None = None) -> dict[str, float]:
    """att[T, 17], x[T, 17, 2] -> share of attribution inside each coaching cue (joints x phase).
    contact = annotated contact frame on the T grid; None falls back to peak racket-wrist speed (D0)."""
    m = phase_mask(len(att), contact_index(x) if contact is None else int(contact))
    return {name: float(att[m[ph]][:, joints].sum()) for name, (joints, ph) in CUES.items()}


def group_time_map(att: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """att[T, 17] -> [len(GROUPS), n_bins] mean attribution per joint (so groups of 1 and 4 joints
    are comparable), summed over the frames of each time bin."""
    T = len(att)
    edges = np.linspace(0, T, n_bins + 1).astype(int)
    return np.array([[att[edges[b]:edges[b + 1], js].sum() / len(js) for b in range(n_bins)] for js in GROUPS.values()])
