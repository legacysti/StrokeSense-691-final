"""Expert-defined coaching measures and mo's thresholds (exploratory; specs/DATA_FACTS.md, NOTES 11-29 16:29-22:15).

One code path for scripts/coach_measures.py (-> results/coach_measures.csv, the notebook) and the demo panel.
The three measure functions are moved here verbatim from scripts/coach_measures.py; do not change their
definitions or the thresholds to fit any clip.

  turn_deg           max shoulder rotation before contact, on the normalized right-handed 64-frame input.
                     0 = square to the camera, 90 = side-on, > 90 = back showing.
  serve_contact_raw  serve "contact" = highest, most extended point of the racket arm, on the RAW frames.
                     Returns (raw frame, elbow deg [180 = straight], reach [torso lengths], arm deg from vertical).
"""
from __future__ import annotations

import numpy as np

from strokesense.constants import J

# mo's thresholds (NOTES 11-29 16:46, 21:48, 21:51)
TURN_SIDE_ON, TURN_BACK = 90.0, 110.0
ELBOW_TOO_BENT, ARM_TOO_SIDEWAYS = 145.0, 45.0

GROUNDSTROKES = ("foreflat", "foreopen", "fslice", "backhand", "backhand2h", "bslice")
SERVES = ("serflat", "serkick", "serslice")


def turn_deg(x: np.ndarray, contact: int) -> tuple[float, int]:
    w = x[:, J["l_shoulder"], 0] - x[:, J["r_shoulder"], 0]   # > 0 when square to the camera
    breadth = np.percentile(np.abs(w), 95)
    if breadth <= 1e-6:
        return np.nan, -1
    ang = np.degrees(np.arccos(np.clip(w / breadth, -1, 1)))[: max(contact, 2)]
    return float(ang.max()), int(ang.argmax())


def elbow_angles(sh: np.ndarray, el: np.ndarray, wr: np.ndarray) -> np.ndarray:
    a, b = sh - el, wr - el
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def serve_contact_raw(kp: np.ndarray, mirrored: bool, conf: float = 0.5, window: float = 0.15):
    """kp[T,17,3] raw pixels. Racket arm = right (raw left joints for mirrored THETIS clips).
    Returns (raw frame, elbow deg, reach in torso lengths, arm deg from vertical) at the highest + most
    extended point."""
    sh_i, el_i, wr_i = (5, 7, 9) if mirrored else (6, 8, 10)
    sh, el, wr = kp[:, sh_i, :2], kp[:, el_i, :2], kp[:, wr_i, :2]
    ok = (kp[:, wr_i, 2] >= conf) & (kp[:, el_i, 2] >= conf) & (kp[:, sh_i, 2] >= conf)
    if ok.sum() < 3:
        return -1, np.nan, np.nan, np.nan
    torso = np.nanmedian(np.linalg.norm((kp[:, 5, :2] + kp[:, 6, :2]) / 2 - (kp[:, 11, :2] + kp[:, 12, :2]) / 2, axis=-1))
    sh_mid_y = (kp[:, 5, 1] + kp[:, 6, 1]) / 2
    height = np.where(ok, (sh_mid_y - wr[:, 1]) / torso, -np.inf)   # wrist above shoulders, torso units
    near_top = ok & (height >= height.max() - window)
    ang = np.where(near_top, elbow_angles(sh, el, wr), -1)
    t = int(np.argmax(ang))
    v = wr[t] - sh[t]                                    # image y grows downward; "up" = (0, -1)
    from_vertical = float(np.degrees(np.arccos(np.clip(-v[1] / (np.linalg.norm(v) + 1e-9), -1, 1))))
    return t, float(ang[t]), float(height[t]), from_vertical


# ---------- verdicts (mo's wording and thresholds)

def turn_verdict(deg: float) -> tuple[str, str]:
    """-> (mark, text). mark is one of '✔', '–', '✖'."""
    if not np.isfinite(deg):
        return "?", "turn could not be measured"
    if deg >= TURN_BACK:
        return "✔", "back showing"
    if deg >= TURN_SIDE_ON:
        return "–", "side-on, back not showing"
    return "✖", "didn't reach side-on"


def serve_verdict(elbow: float, arm_from_vertical: float) -> tuple[str, str]:
    if not (np.isfinite(elbow) and np.isfinite(arm_from_vertical)):
        return "?", "serve contact could not be measured"
    bent, sideways = elbow < ELBOW_TOO_BENT, arm_from_vertical >= ARM_TOO_SIDEWAYS
    if bent and sideways:
        return "✖", "poor contact: arm bent and to the side"
    if bent:
        return "✖", "poor contact: arm bent"
    if sideways:
        return "✖", "poor contact: arm to the side"
    return "✔", "good contact"


def panel_kind(stroke: str) -> str:
    """Which coaching check applies to a stroke: 'turn', 'serve' or 'none' (volleys, smash: not validated)."""
    return "turn" if stroke in GROUNDSTROKES else "serve" if stroke in SERVES else "none"
