"""Draw every estimator's skeleton on one clip, for visual inspection (PRD Layer 1).

    python scripts/render_overlay.py --clip thetis/p12_foreflat_s2
Colours: rtmpose = green, vitpose = blue, mediapipe = red. Writes data/overlays/<clip>.mp4.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd

from strokesense.pose.extract import load_npz, read_video
from strokesense.viz import draw_skeleton

COLORS = {"rtmpose": (0, 200, 0), "vitpose": (255, 120, 0), "mediapipe": (0, 0, 230)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_thetis.csv"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--out", type=Path, default=Path("data/overlays"))
    ap.add_argument("--conf", type=float, default=0.3)
    args = ap.parse_args()

    row = pd.read_csv(args.manifest).set_index("clip_id").loc[args.clip]
    video = read_video(args.data_root / row["path"])
    kps = {n: load_npz(p)["kp"] for n in COLORS
           if (p := args.kp / n / f"{args.clip}.npz").exists()}
    if not kps:
        raise SystemExit(f"no keypoints found for {args.clip}")

    out = args.out / f"{args.clip}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = video.fps if video.fps > 0 else 18.0
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (video.width, video.height))
    for t, frame in enumerate(video.frames):
        f = frame.copy()
        for name, kp in kps.items():
            draw_skeleton(f, kp[t], COLORS[name], conf=args.conf, thickness=2)
        y = 20
        for name in kps:
            cv2.putText(f, name, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[name], 2)
            y += 22
        cv2.putText(f, f"t={t}", (10, video.height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        wr.write(f)
    wr.release()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
