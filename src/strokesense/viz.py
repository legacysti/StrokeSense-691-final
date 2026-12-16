"""Drawing helpers shared by scripts/render_overlay.py and the demo app (one skeleton style)."""
from __future__ import annotations

import cv2
import numpy as np

from strokesense.constants import SKELETON_EDGES

# reference palette (dataviz skill), same values as scripts/explain.py
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def draw_skeleton(frame: np.ndarray, pts: np.ndarray, color: tuple[int, int, int],
                  conf: float = 0.3, thickness: int = 2, scale: float = 1.0) -> np.ndarray:
    """Draw one pose (pts[17, 3] = x_px, y_px, conf) on a BGR frame in place.
    `scale` maps keypoint pixels to the frame (for a downscaled preview). Edges with a
    low-confidence or missing end are skipped."""
    for a, b in SKELETON_EDGES:
        if np.isfinite(pts[[a, b], :2]).all() and min(pts[a, 2], pts[b, 2]) >= conf:
            pa = tuple(int(round(v * scale)) for v in pts[a, :2])
            pb = tuple(int(round(v * scale)) for v in pts[b, :2])
            cv2.line(frame, pa, pb, color, thickness, cv2.LINE_AA)
    return frame


# Sided skeleton (moved from scripts/coach_review_sheets.py): player's RIGHT orange, LEFT blue, centre grey.
RIGHT, LEFT, MID = (48, 114, 244), (224, 125, 37), (235, 235, 235)  # BGR
RIGHT_J, LEFT_J = {6, 8, 10, 12, 14, 16}, {5, 7, 9, 11, 13, 15}       # COCO-17 player's right / left


def draw_sided(img: np.ndarray, pts: np.ndarray, s: float) -> None:
    """Player's RIGHT side orange, LEFT side blue, centre lines grey, R/L tags on the shoulders."""
    P = lambda j: tuple(int(round(v * s)) for v in pts[j, :2])  # noqa: E731
    ok = lambda j: np.isfinite(pts[j, :2]).all()  # noqa: E731
    for a, b in SKELETON_EDGES:
        if not (ok(a) and ok(b)):
            continue
        col = RIGHT if {a, b} <= RIGHT_J else LEFT if {a, b} <= LEFT_J else MID
        cv2.line(img, P(a), P(b), (0, 0, 0), 7, cv2.LINE_AA)
        cv2.line(img, P(a), P(b), col, 4, cv2.LINE_AA)
    for j, tag, col in ((6, "R", RIGHT), (5, "L", LEFT)):
        if ok(j):
            x, y = P(j)
            cv2.circle(img, (x, y), 13, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 11, col, -1, cv2.LINE_AA)
            cv2.putText(img, tag, (x - 7, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
