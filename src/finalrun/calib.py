"""Stage 1e (style variance) and 1f (calibration) maths: numpy only (PRD §5, §6)."""
from __future__ import annotations

import numpy as np
import pandas as pd

T_GRID = np.exp(np.linspace(np.log(0.25), np.log(8.0), 400))


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax(logits, t)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray, grid: np.ndarray = T_GRID) -> float:
    """Temperature scaling: the T on a log grid (0.25-8) that minimises validation NLL."""
    return float(grid[int(np.argmin([nll(logits, y, t) for t in grid]))])


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error over equal-width confidence bins."""
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    return float(sum(abs(correct[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
                     for i in range(n_bins) if (b == i).any()))


def decile_table(conf: np.ndarray, correct: np.ndarray) -> pd.DataFrame:
    """Confidence deciles (low -> high) with their edges and accuracy."""
    q = pd.qcut(conf, 10, labels=False, duplicates="drop")
    d = pd.DataFrame({"conf": conf, "correct": correct.astype(float), "decile": q})
    return d.groupby("decile").agg(lo=("conf", "min"), hi=("conf", "max"), acc=("correct", "mean"),
                                   n=("conf", "size")).reset_index()


def decile_cutoff(conf: np.ndarray, correct: np.ndarray, below: float = 0.5) -> float | None:
    """Pre-registered rule (PRD §6): the upper edge of the highest-confidence decile whose accuracy is
    below `below`. None if no decile is below it."""
    t = decile_table(conf, correct)
    low = t[t.acc < below]
    return None if low.empty else float(low.sort_values("decile").iloc[-1].hi)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative), ties count half."""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def icc1(values: np.ndarray, groups: np.ndarray) -> float:
    """One-way random-effects ICC(1) for unbalanced groups (share of variance between groups)."""
    d = pd.DataFrame({"v": values, "g": groups})
    n_i = d.groupby("g").size()
    a, N = len(n_i), len(d)
    grand = d.v.mean()
    means = d.groupby("g").v.mean()
    msb = float((n_i * (means - grand) ** 2).sum() / (a - 1))
    msw = float(((d.v - d.g.map(means)) ** 2).sum() / (N - a))
    k0 = (N - (n_i ** 2).sum() / N) / (a - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def icc1_boot(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% CI by resampling whole groups (players)."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"v": values, "g": groups})
    gs = d.g.unique()
    by = {g: d.v[d.g == g].to_numpy() for g in gs}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(gs, size=len(gs), replace=True)
        v = np.concatenate([by[g] for g in pick])
        g = np.concatenate([[i] * len(by[p]) for i, p in enumerate(pick)])
        out.append(icc1(v, g))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
