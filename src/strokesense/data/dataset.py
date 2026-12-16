"""Load keypoints for a manifest into model-ready arrays, canonicalised to right-handed form."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.pose.extract import load_npz
from strokesense.pose.handedness import subject_mirror_flags
from strokesense.pose.normalize import mirror, preprocess


def load_raw(manifest: pd.DataFrame, kp_root: Path, estimator: str) -> dict[str, np.ndarray]:
    return {cid: load_npz(Path(kp_root) / estimator / f"{cid}.npz")["kp"] for cid in manifest["clip_id"]}


def build_arrays(manifest: pd.DataFrame, kp_root: Path, estimator: str = "rtmpose",
                 n_frames: int = 64, mirror_flags: pd.DataFrame | None = None
                 ) -> tuple[np.ndarray, pd.DataFrame]:
    """Returns X[N, n_frames, 17, 2] and a meta frame (manifest + filled_frac + mirrored).

    Handedness: subjects whose racket wrist reads as left are mirrored (fixes the mirrored
    THETIS video and true left-handers). Flags are computed from `estimator`'s keypoints
    unless given.
    """
    raw = load_raw(manifest, kp_root, estimator)
    if mirror_flags is None:
        mirror_flags = subject_mirror_flags(manifest, raw)
    flip = dict(zip(mirror_flags["subject"], mirror_flags["mirror"]))
    X, filled, mirrored = [], [], []
    for r in manifest.itertuples():
        x, info = preprocess(raw[r.clip_id], n_frames=n_frames)
        m = bool(flip.get(r.subject, False))
        X.append(mirror(x) if m else x)
        filled.append(info["filled_frac"])
        mirrored.append(m)
    meta = manifest.reset_index(drop=True).copy()
    meta["filled_frac"], meta["mirrored"] = filled, mirrored
    return np.stack(X).astype(np.float32), meta
