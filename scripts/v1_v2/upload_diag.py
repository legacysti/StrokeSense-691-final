"""Diagnose a demo upload from its saved keypoints (numbers only, no video): left/right swap, mirror, or neither?

    python scripts/upload_diag.py --latest                                  # newest upload
    python scripts/upload_diag.py results/demo_cache/uploads/20261130-001512 # a specific one

The demo saves kp.npz (RTMPose keypoints of the analysed window) in each upload's folder. This runs that swing through
the same predict() path and 3-model ensemble four ways:
  as uploaded      what the demo showed
  L/R swapped      left and right joint labels exchanged, positions kept   -> tests "pose model swapped the sides"
  mirrored         image flipped left-right, labels kept                   -> tests "camera behind the player"
  mirror + swap    both                                                    -> = reading a left-hander / mirrored file
and reports which wrist the pose model thinks moves fastest (the racket arm; P1 and P2 are right-handed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from strokesense.constants import J, LR_PAIRS
from strokesense.pose.extract import load_npz
from strokesense.predict import predict

ROOT = Path(__file__).resolve().parents[1]


def swap_lr(kp: np.ndarray) -> np.ndarray:
    out = kp.copy()
    for a, b in LR_PAIRS:
        out[:, [a, b]] = kp[:, [b, a]]
    return out


def mirror(kp: np.ndarray) -> np.ndarray:
    out = kp.copy()
    cx = np.nanmean((kp[:, J["l_hip"], 0] + kp[:, J["r_hip"], 0]) / 2)
    out[..., 0] = 2 * cx - kp[..., 0]
    return out


def wrist_speed(x: np.ndarray, joint: int) -> float:
    """95th-percentile frame-to-frame speed of a wrist on the normalized model input (torso lengths / frame)."""
    v = np.linalg.norm(np.diff(x[:, joint], axis=0), axis=-1)
    return float(np.nanpercentile(v, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", type=Path)
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    args = ap.parse_args()
    if args.latest or args.folder is None:
        ups = sorted((ROOT / "results" / "demo_cache" / "uploads").glob("*/kp.npz"))
        if not ups:
            raise SystemExit("no saved upload keypoints yet: analyse a clip in the demo's Upload tab first")
        folder = ups[-1].parent
    else:
        folder = args.folder
    z = load_npz(folder / "kp.npz")
    kp, fps = z["kp"], float(z["fps"])
    print(f"upload: {z['name']}  window {float(z['start_s']):.2f}-{float(z['end_s']) or float('nan'):.2f} s  "
          f"{len(kp)} frames at {fps:.0f} fps  ({folder.name})")

    import torch
    from strokesense.demo.ensemble import EnsembleEncoder
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc = EnsembleEncoder.from_dir(ROOT / "models", "rtmpose", device=device, attribution=False)

    base = predict("upload", pose_fn=lambda _: (kp, fps))
    l, r = wrist_speed(base.model_input, J["l_wrist"]), wrist_speed(base.model_input, J["r_wrist"])
    conf_r, conf_l = np.nanmean(kp[:, J["r_wrist"], 2]), np.nanmean(kp[:, J["l_wrist"], 2])
    print(f"fastest wrist as labelled by the pose model: {'RIGHT' if r >= l else 'LEFT'} "
          f"(right {r:.3f} vs left {l:.3f} torso/frame; mean confidence right {conf_r:.2f}, left {conf_l:.2f})")
    print("  -> for a right-hander, LEFT here means the pose model swapped the sides\n")
    for name, k in (("as uploaded", kp), ("L/R swapped", swap_lr(kp)), ("mirrored", mirror(kp)),
                    ("mirror + swap", swap_lr(mirror(kp)))):
        res = predict("upload", pose_fn=lambda _, kk=k: (kk, fps), encoder=enc)
        top = ", ".join(f"{s} {100 * p:.0f}%" for s, p in res.top_strokes(3))
        print(f"  {name:14s} {top}")


if __name__ == "__main__":
    main()
