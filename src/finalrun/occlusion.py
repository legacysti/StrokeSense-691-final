"""Addendum A1 (PRD): a model-faithful heatmap by occlusion, a fair block control for the IG deletion test,
and the fault-localisation cue shares. numpy only; the model calls live in scripts/a1_occlusion.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from strokesense.constants import J

WIN = 8                                        # frames per occlusion window (64 / 8 = 8 windows)
CUES = {  # fault -> (joints, phase); same cue definitions as the earlier RQ4 / expert comparison
    "no_unit_turn": ([J["l_shoulder"], J["r_shoulder"], J["l_hip"], J["r_hip"]], "prep"),
    "late_contact": ([J["r_wrist"], J["r_elbow"]], "contact"),
    "short_follow_through": ([J["r_wrist"], J["r_elbow"], J["r_shoulder"]], "follow"),
}


def occlude_cell(x: np.ndarray, j: int, t0: int, t1: int) -> np.ndarray:
    """Copy of x[T, 17, 2] with joint j over frames t0..t1-1 replaced by the straight line between its
    nearest unhidden frames (t0-1 and t1); at a clip edge the one unhidden neighbour is held."""
    out = x.copy()
    T = len(x)
    left, right = t0 - 1, t1
    if left < 0 and right >= T:
        out[:, j] = x[:, j].mean(0)
    elif left < 0:
        out[t0:t1, j] = x[right, j]
    elif right >= T:
        out[t0:t1, j] = x[left, j]
    else:
        w = ((np.arange(t0, t1) - left) / (right - left))[:, None]
        out[t0:t1, j] = x[left, j] * (1 - w) + x[right, j] * w
    return out


def all_cells(x: np.ndarray, win: int = WIN) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Every single-cell occlusion of one clip: [n_cells, T, 17, 2] and the (joint, window) of each."""
    T, Jn = x.shape[:2]
    cells = [(j, w) for j in range(Jn) for w in range(T // win)]
    return np.stack([occlude_cell(x, j, w * win, (w + 1) * win) for j, w in cells]), cells


def to_map(drops: np.ndarray, cells: list[tuple[int, int]], T: int = 64, Jn: int = 17,
           win: int = WIN) -> np.ndarray:
    """Cell drops -> a [T, 17] map: each cell's drop is spread evenly over its frames."""
    m = np.zeros((T, Jn))
    for d, (j, w) in zip(drops, cells):
        m[w * win:(w + 1) * win, j] = d / win
    return m


def cell_mask(top_cells: list[tuple[int, int]], T: int = 64, Jn: int = 17, win: int = WIN) -> np.ndarray:
    m = np.zeros((T, Jn), bool)
    for j, w in top_cells:
        m[w * win:(w + 1) * win, j] = True
    return m


def spearman_ties(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman with average ranks for ties (occlusion maps have many near-equal cells)."""
    ra = pd.Series(np.ravel(a)).rank().to_numpy()
    rb = pd.Series(np.ravel(b)).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def runs(col: np.ndarray) -> list[int]:
    """Lengths of the consecutive True runs in a 1-D bool array."""
    out, n = [], 0
    for v in col:
        if v:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def block_random_mask(top: np.ndarray, rng: np.random.Generator, tries: int = 50) -> np.ndarray:
    """A1.1 fair control: the same run lengths as `top` (per joint), placed on random joints at random start
    frames, avoiding overlap when possible. top[T, 17] bool -> random[T, 17] bool."""
    T, Jn = top.shape
    out = np.zeros_like(top)
    for j in range(Jn):
        for L in runs(top[:, j]):
            for _ in range(tries):
                jj, s = int(rng.integers(Jn)), int(rng.integers(0, T - L + 1))
                if not out[s:s + L, jj].any():
                    break
            out[s:s + L, jj] = True
    return out


def phase_masks(T: int, contact: int, half: int = 6) -> dict[str, np.ndarray]:
    t = np.arange(T)
    return {"prep": t < contact - half, "contact": np.abs(t - contact) <= half, "follow": t > contact + half}


def cue_share(m: np.ndarray, fault: str, contact: int) -> float:
    """Share of the map's magnitude |m[T, 17]| that falls inside the fault's cue (joints x phase). Sign-agnostic:
    hiding a faulty part can RAISE the expert score (a negative drop), which is exactly the signal sought.
    (PRD A1.3 clarified before any A1 computation; the earlier |IG| shares were sign-agnostic too.)"""
    pos = np.abs(m)
    tot = pos.sum()
    if tot <= 0:
        return 0.0
    joints, phase = CUES[fault]
    return float(pos[phase_masks(len(m), contact)[phase]][:, joints].sum() / tot)


def fault_cases(rows: pd.DataFrame) -> dict:
    """rows: one per court clip with subject, stroke, condition, fault, and share_<fault> columns.
    Hit = the faulted cue's mean share is higher in that player's fault clips than in their normal ball clips
    of the same stroke. Bar (original Test A): >= 13 / 18 hits and >= 4 / 6 in 2 of the 3 fault types."""
    cases = []
    for (subj, stroke), g in rows.groupby(["subject", "stroke"]):
        normal = g[g.condition == "ball"]
        for fault in CUES:
            f = g[(g.condition == "fault") & (g.fault == fault)]
            if len(f) == 0 or len(normal) == 0:
                continue
            a, b = float(f[f"share_{fault}"].mean()), float(normal[f"share_{fault}"].mean())
            cases.append({"subject": subj, "stroke": stroke, "fault": fault, "n_fault": int(len(f)),
                          "n_normal": int(len(normal)), "share_fault": round(a, 4), "share_normal": round(b, 4),
                          "ratio": round(a / b, 3) if b > 0 else None, "hit": bool(a > b)})
    c = pd.DataFrame(cases)
    by_type = c.groupby("fault").hit.agg(["sum", "count"]) if len(c) else pd.DataFrame()
    hits = int(c.hit.sum()) if len(c) else 0
    types_ok = int(((by_type["sum"] >= 4) & (by_type["count"] == 6)).sum()) if len(c) else 0
    return {"cases": cases, "hits": hits, "n_cases": int(len(c)),
            "by_type": {k: f"{int(v['sum'])}/{int(v['count'])}" for k, v in by_type.iterrows()} if len(c) else {},
            "passes": bool(hits >= 13 and types_ok >= 2 and len(c) == 18)}
