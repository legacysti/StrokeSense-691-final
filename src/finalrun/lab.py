"""Stage 1 (lab phase) helpers: input variants, learning-curve subsampling and the pre-registered decision
rules (PRD §5 1a/1b, §6). numpy/pandas only, so the rules are unit-tested without torch."""
from __future__ import annotations

import numpy as np
import pandas as pd

from strokesense.constants import J

LEGS = [J[k] for k in ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")]
INPUTS = ("hip", "shoulder", "upper")

MIN_GAIN = 0.01          # ablation: switch only if mean LOSO accuracy gain >= 1 point ...
MIN_WIN_SHARE = 0.80     # ... and the candidate wins >= 80% of the seed x fold pairs (= 4 of 5 folds)
DATA_LIMITED_GAIN = 0.02 # learning curve: 75% -> 100% of players gains >= 2 points -> data-limited


def apply_input(X: np.ndarray, kind: str) -> np.ndarray:
    """X[N, T, 17, 2] (mid-hip centred, torso-scaled, right-handed) -> the requested input variant.

    hip      : unchanged (the current setup).
    shoulder : re-centred on the per-frame mid-shoulder (same torso scale).
    upper    : hips, knees and ankles set to 0 (legs removed; velocities of those joints are then 0 too).
    """
    if kind == "hip":
        return X
    if kind == "shoulder":
        mid = (X[:, :, J["l_shoulder"]] + X[:, :, J["r_shoulder"]]) / 2
        return (X - mid[:, :, None, :]).astype(X.dtype)
    if kind == "upper":
        out = X.copy()
        out[:, :, LEGS] = 0
        return out
    raise ValueError(f"unknown input {kind!r}; choose from {INPUTS}")


def subsample_subjects(meta: pd.DataFrame, fit_idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Keep `frac` of the training players in fit_idx (at least one per skill level), stratified by skill."""
    if frac >= 1:
        return fit_idx
    rng = np.random.default_rng(seed)
    sub = meta.iloc[fit_idx]
    keep = set()
    for _, g in sub.groupby("skill"):
        players = np.array(sorted(g.subject.unique()))
        n = max(1, int(round(frac * len(players))))
        keep |= set(rng.choice(players, size=n, replace=False))
    return fit_idx[sub.subject.isin(keep).to_numpy()]


def ablation_decision(runs: dict[str, pd.DataFrame], baseline: str, candidates: list[str],
                      min_gain: float = MIN_GAIN, min_win_share: float = MIN_WIN_SHARE) -> dict:
    """runs[name] has one row per (seed, fold) with column acc. Splits are identical across configs, so
    rows are paired by (seed, fold). A candidate replaces the baseline only if its mean gain >= min_gain AND
    it wins >= min_win_share of the pairs. Among passing candidates, the largest mean gain wins."""
    base = runs[baseline].set_index(["seed", "fold"]).acc
    out = {"baseline": baseline, "rule": {"min_gain": min_gain, "min_win_share": min_win_share},
           "candidates": {}}
    for c in candidates:
        cand = runs[c].set_index(["seed", "fold"]).acc
        pairs = pd.concat([base, cand], axis=1, keys=["base", "cand"]).dropna()
        diff = pairs.cand - pairs.base
        gain = float(pairs.cand.groupby(level="seed").mean().mean() - pairs.base.groupby(level="seed").mean().mean())
        wins = int((diff > 0).sum())
        out["candidates"][c] = {"mean_gain": round(gain, 4), "wins": wins, "pairs": int(len(diff)),
                                "win_share": round(wins / len(diff), 3),
                                "passes": bool(gain >= min_gain and wins / len(diff) >= min_win_share)}
    passing = [c for c, v in out["candidates"].items() if v["passes"]]
    out["chosen"] = max(passing, key=lambda c: out["candidates"][c]["mean_gain"]) if passing else baseline
    return out


def learning_curve_decision(acc_by_frac: dict[float, float], threshold: float = DATA_LIMITED_GAIN) -> dict:
    """acc_by_frac: mean LOSO accuracy at 0.25 / 0.5 / 0.75 / 1.0 of the training players."""
    last = round(acc_by_frac[1.0] - acc_by_frac[0.75], 6)   # avoid 0.70 - 0.68 = 0.01999...
    return {"acc_by_frac": {str(k): round(v, 4) for k, v in sorted(acc_by_frac.items())},
            "gain_75_to_100": round(last, 4), "threshold": threshold,
            "verdict": "data-limited" if last >= threshold else "model-limited"}
