"""Run 1 baseline: hand-built joint-angle features + random forest."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from strokesense.constants import J

# (a, b, c): angle at joint b between segments b->a and b->c
ANGLES = {
    "r_elbow": ("r_shoulder", "r_elbow", "r_wrist"),
    "l_elbow": ("l_shoulder", "l_elbow", "l_wrist"),
    "r_shoulder": ("r_hip", "r_shoulder", "r_elbow"),
    "l_shoulder": ("l_hip", "l_shoulder", "l_elbow"),
    "r_knee": ("r_hip", "r_knee", "r_ankle"),
    "l_knee": ("l_hip", "l_knee", "l_ankle"),
    "r_hip": ("r_shoulder", "r_hip", "r_knee"),
    "l_hip": ("l_shoulder", "l_hip", "l_knee"),
}


def _angle(x: np.ndarray, a: str, b: str, c: str) -> np.ndarray:
    u = x[..., J[a], :] - x[..., J[b], :]
    v = x[..., J[c], :] - x[..., J[b], :]
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def angle_series(X: np.ndarray) -> np.ndarray:
    """X[N, T, 17, 2] normalized -> [N, T, F] angles + trunk/shoulder-line tilt + wrist heights."""
    feats = [_angle(X, *abc) for abc in ANGLES.values()]
    sh = X[..., J["r_shoulder"], :] - X[..., J["l_shoulder"], :]
    hp = X[..., J["r_hip"], :] - X[..., J["l_hip"], :]
    feats.append(np.degrees(np.arctan2(sh[..., 1], sh[..., 0])))   # shoulder line tilt
    feats.append(np.degrees(np.arctan2(hp[..., 1], hp[..., 0])))   # hip line tilt
    feats.append(np.linalg.norm(sh, axis=-1) / (np.linalg.norm(hp, axis=-1) + 1e-6))  # turn proxy
    feats.append(X[..., J["r_wrist"], 1]); feats.append(X[..., J["l_wrist"], 1])     # wrist heights
    feats.append(X[..., J["r_wrist"], 0]); feats.append(X[..., J["l_wrist"], 0])     # wrist lateral
    return np.stack(feats, -1)


def summarize(S: np.ndarray) -> np.ndarray:
    """[N, T, F] -> [N, F*k]: stats of the series and of its velocity, plus 4 phase means."""
    d = np.diff(S, axis=1)
    T = S.shape[1]
    phases = [S[:, i * T // 4:(i + 1) * T // 4].mean(1) for i in range(4)]
    parts = [S.mean(1), S.std(1), S.min(1), S.max(1), S.argmax(1) / T, S.argmin(1) / T,
             np.abs(d).mean(1), d.max(1), d.min(1), *phases]
    return np.concatenate(parts, -1)


def features(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(summarize(angle_series(X)))


def make_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1,
                                  class_weight="balanced", random_state=seed)
