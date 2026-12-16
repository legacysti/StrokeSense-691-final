"""Contact-frame detectors for normalized right-handed clips x[64, 17, 2], and the audio reference.

D0  peak racket-wrist speed in the middle 70% (attribution.contact_index; the locked prereg's rule)
D1  D0 restricted to frames where the racket-wrist confidence is >= 0.5 at both ends of the step
D2  D1 on 3-frame smoothed speed (a single-frame keypoint jump can't win)
D3  peak racket-wrist speed AFTER the deepest shoulder turn (contact comes after the unit turn)
Audio reference (real-ball clips): the later of the two loudest clicks when they are 0.25-1.5 s apart and
within 10 dB (feeder's hit, then the hitter's), otherwise the loudest click.
See NOTES 2026-11-29 (14:27, 14:45): D0 fires on P2's forehand take-back (hidden wrist).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strokesense.constants import J
from strokesense.interpret.attribution import contact_index as d0


def _speed(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(x[:, J["r_wrist"]], axis=0), axis=-1)


def _masked_peak(v: np.ndarray, ok: np.ndarray, lo: int, hi: int) -> int | None:
    seg = np.where(ok[lo:hi], v[lo:hi], -1.0)
    return lo + int(np.argmax(seg)) + 1 if seg.max() > 0 else None


def d1(x: np.ndarray, conf: np.ndarray, thr: float = 0.5) -> int:
    v = _speed(x)
    ok = (conf[:-1] >= thr) & (conf[1:] >= thr)
    T = len(v)
    c = _masked_peak(v, ok, int(0.15 * T), int(0.85 * T))
    return d0(x) if c is None else c


def d2(x: np.ndarray, conf: np.ndarray, thr: float = 0.5) -> int:
    v = np.convolve(np.pad(_speed(x), 1, mode="edge"), np.ones(3) / 3, mode="valid")
    ok = (conf[:-1] >= thr) & (conf[1:] >= thr)
    T = len(v)
    c = _masked_peak(v, ok, int(0.15 * T), int(0.85 * T))
    return d0(x) if c is None else c


def d3(x: np.ndarray, conf: np.ndarray | None = None) -> int:
    v = _speed(x)
    T = len(v)
    lo, hi = int(0.15 * T), int(0.85 * T)
    width = np.abs(x[:, J["r_shoulder"], 0] - x[:, J["l_shoulder"], 0])
    turn = lo + int(np.argmin(width[lo:hi]))  # deepest turn inside the search window
    start = min(turn + 1, hi - 1)
    return start + int(np.argmax(v[start:hi])) + 1


DETECTORS = {"D0": lambda x, conf: d0(x), "D1": d1, "D2": d2, "D3": d3}


def audio_contact_time(t1: float, db1: float, dt2: float, db2: float) -> float:
    """t1/db1 = loudest click, dt2/db2 = second click (time relative to t1). Returns the contact time."""
    if np.isfinite(dt2) and 0.25 <= abs(dt2) <= 1.5 and db1 - db2 <= 10:
        return t1 + max(0.0, dt2)  # later of the two
    return t1


# --- annotated contact: the one contact definition used by every non-preregistered analysis ------------
# (the preregistered expert comparison keeps its own locked D0 / addendum runs; see specs/DATA_FACTS.md)
SERVE_LIKE = ("serflat", "serkick", "serslice", "smash")


def racket_conf64(raw_kp: np.ndarray, mirrored: bool, n_frames: int = 64) -> np.ndarray:
    """Racket-wrist confidence on the n_frames grid. Mirrored (left-handed-reading) clips hold the racket
    wrist in raw joint 9, because mirroring swaps left and right."""
    from strokesense.pose.normalize import resample
    c = np.nan_to_num(raw_kp[:, 9 if mirrored else 10, 2]).astype(float)
    return resample(c, n_frames)


def annotated_contacts(path="results/v1_v2/contact_v2.csv") -> pd.DataFrame:
    """Court contact per clip on the 64-frame grid (specs/DATA_FACTS.md section 4).
    reliable = False for serves: no detector and no sound rule locates serve contact."""
    d = pd.read_csv(path)
    d["reliable"] = ~d.stroke.isin(SERVE_LIKE)
    return d[["clip_id", "subject", "stroke", "condition", "c64", "source", "reliable"]]
