"""Racket-hand detection and canonicalisation to right-handed form.

Finding (Nov 25): on THETIS, 45/55 subjects' fastest wrist in forehand/serve clips is the
estimator's LEFT wrist. ~10% of players are left-handed, so THETIS RGB is mirrored (Kinect
default); the 8 subjects that come out "right" are THETIS's real left-handers.
Rule used everywhere: if a subject's racket wrist reads as left, mirror all their clips.
This fixes the Kinect mirroring and the true left-handers in one step; court clips
(unmirrored phone video, right-handed players) come out right and are left as they are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strokesense.constants import J

# strokes where the racket arm is unambiguous (two-handed backhand and volleys excluded)
RACKET_STROKES = ("foreflat", "foreopen", "fslice", "serflat", "serkick", "serslice", "smash")


def left_wrist_faster(kp: np.ndarray, conf_thr: float = 0.3) -> bool | None:
    """True if the left wrist's 95th-percentile frame-to-frame speed beats the right's."""
    xy = kp[..., :2].astype(float).copy()
    xy[kp[..., 2] < conf_thr] = np.nan
    sp = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    lw, rw = sp[:, J["l_wrist"]], sp[:, J["r_wrist"]]
    if np.isnan(lw).all() or np.isnan(rw).all():
        return None
    return bool(np.nanpercentile(lw, 95) > np.nanpercentile(rw, 95))


def subject_mirror_flags(clips: pd.DataFrame, kps: dict[str, np.ndarray]) -> pd.DataFrame:
    """clips: manifest rows (clip_id, subject, stroke). kps: clip_id -> kp[T,17,3].

    Returns one row per subject: n clips voted, fraction with left wrist faster, mirror flag
    (majority vote, ties -> mirror, because ties lean towards the dataset-wide mirroring).
    """
    rows = []
    for r in clips[clips["stroke"].isin(RACKET_STROKES)].itertuples():
        v = left_wrist_faster(kps[r.clip_id])
        if v is not None:
            rows.append((r.subject, v))
    d = pd.DataFrame(rows, columns=["subject", "left_faster"])
    out = d.groupby("subject")["left_faster"].agg(n="size", frac_left="mean").reset_index()
    out["mirror"] = out["frac_left"] >= 0.5
    return out
