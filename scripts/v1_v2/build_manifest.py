"""Scan THETIS VIDEO_RGB and write data/manifest_thetis.csv.

    python scripts/build_manifest.py --rgb data/raw/thetis/VIDEO_RGB --probe
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

from strokesense.data.manifest import build_thetis_manifest, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", type=Path, default=Path("data/raw/thetis/VIDEO_RGB"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/manifest_thetis.csv"))
    ap.add_argument("--probe", action="store_true", help="read fps/size/frames of every clip")
    args = ap.parse_args()

    df, unparsed = build_thetis_manifest(args.rgb, args.data_root)
    if args.probe:
        fps, size, frames = [], [], []
        for rel in df["path"]:
            cap = cv2.VideoCapture(str(args.data_root / rel))
            fps.append(round(cap.get(cv2.CAP_PROP_FPS), 2))
            size.append(f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
            frames.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            cap.release()
        df["fps"], df["size"], df["n_frames"] = fps, size, frames
        print("fps:", dict(Counter(fps)))
        print("size:", dict(Counter(size)))
        print("frames: min", min(frames), "median", sorted(frames)[len(frames) // 2], "max", max(frames))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(summarize(df))
    print(f"wrote {args.out}")
    if unparsed:
        print(f"WARNING {len(unparsed)} files did not match the THETIS name pattern, first 10:")
        for u in unparsed[:10]:
            print("  ", u)


if __name__ == "__main__":
    main()
