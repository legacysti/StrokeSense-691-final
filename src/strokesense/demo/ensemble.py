"""The 3-seed RTMPose ensemble behind predict()'s Encoder protocol.

Single models are seed-unstable on court (NOTES, Nov 25 12:45), so the demo uses the same
ensemble as eval_court.py: mean softmax over models, mean sigmoid for the skill head.
Attribution = integrated gradients (attribution.py, zero-pose baseline) of the ENSEMBLE's
top class logit, averaged over the models, so the heatmap explains the label on screen.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from strokesense.interpret.attribution import integrated_gradients
from strokesense.models.encoder import load_model, predict_arrays


class EnsembleEncoder:
    def __init__(self, paths: Sequence[str | Path], device: str | None = None,
                 ig_steps: int = 32, attribution: bool = True):
        self.paths = [Path(p) for p in paths]
        if not self.paths:
            raise ValueError("EnsembleEncoder needs at least one model path")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models = [load_model(p, self.device)[0] for p in self.paths]
        self.ig_steps = ig_steps
        self.attribution = attribution

    @classmethod
    def from_dir(cls, models_dir: str | Path = "models", estimator: str = "rtmpose", **kw) -> "EnsembleEncoder":
        paths = sorted(Path(models_dir).glob(f"encoder_{estimator}_s*.pt"))
        if not paths:
            raise FileNotFoundError(f"no {models_dir}/encoder_{estimator}_s*.pt")
        return cls(paths, **kw)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray | None]:
        """x[T, 17, 2] -> (stroke_probs[12], skill_prob, attribution[T, 17] summing to 1, or None)."""
        X = np.ascontiguousarray(x, dtype=np.float32)[None]
        outs = [predict_arrays(m, X, self.device) for m in self.models]
        probs = np.mean([o[0] for o in outs], 0)[0]
        skill = float(np.mean([o[1] for o in outs], 0)[0])
        att = None
        if self.attribution:
            k = int(probs.argmax())
            target = lambda lo, sk, idx: lo[:, k]  # noqa: E731
            att = np.mean([integrated_gradients(m, X, target, steps=self.ig_steps, device=self.device)
                           for m in self.models], 0)[0]
        return probs, skill, att
