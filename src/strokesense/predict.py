"""The single inference path shared by evaluation and the demo app.

Video -> pose (primary estimator) -> preprocess -> encoder -> Result.
The encoder is plugged in at step 4; until then `predict` returns pose + quality only,
which is enough to build and rehearse the demo UI against a stub.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from strokesense.constants import STROKES
from strokesense.pose.normalize import preprocess


class Encoder(Protocol):
    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray | None]:
        """x[n_frames, 17, 2] -> (stroke_probs[12], skill_prob, attribution[n_frames, 17] or None)"""


@dataclass
class Result:
    keypoints: np.ndarray                 # raw kp[T, 17, 3], pixels
    model_input: np.ndarray               # [n_frames, 17, 2], normalized
    fps: float
    filled_frac: float                    # share of points interpolated (pose-quality signal)
    stroke_probs: dict[str, float] = field(default_factory=dict)
    skill_score: float | None = None      # P(expert-like motion)
    attribution: np.ndarray | None = None  # [n_frames, 17]

    def top_strokes(self, k: int = 3) -> list[tuple[str, float]]:
        return sorted(self.stroke_probs.items(), key=lambda kv: -kv[1])[:k]


def stub_encoder(x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Deterministic placeholder so the demo can be built before the model exists."""
    rng = np.random.default_rng(int(abs(x).sum() * 1000) % (2**32))
    p = rng.dirichlet(np.ones(len(STROKES)))
    return p, float(rng.uniform(0.3, 0.9)), np.abs(x).sum(-1)


def predict(video_path: str | Path, pose_fn: Callable, encoder: Encoder | None = None,
            n_frames: int = 64) -> Result:
    """pose_fn(video_path) -> (kp[T,17,3], fps). Injected so tests and the app can swap it."""
    kp, fps = pose_fn(video_path)
    x, info = preprocess(kp, n_frames=n_frames)
    res = Result(keypoints=kp, model_input=x, fps=fps, filled_frac=info["filled_frac"])
    if encoder is not None:
        probs, skill, attr = encoder(x)
        res.stroke_probs = {s: float(p) for s, p in zip(STROKES, probs)}
        res.skill_score = float(skill)
        res.attribution = attr
    return res
