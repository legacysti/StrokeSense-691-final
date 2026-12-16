"""Turn data/court_labels.csv into data/manifest_court.csv (discards dropped).

    python scripts/build_court_manifest.py
    python scripts/extract_pose.py --manifest data/manifest_court.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from strokesense.data.court import build_court_manifest, take_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("data/court_labels.csv"))
    ap.add_argument("--videos", type=Path, default=Path("videos"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/manifest_court.csv"))
    args = ap.parse_args()

    df = build_court_manifest(args.labels, args.videos, args.data_root)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 160)
    print(take_summary(df).to_string(index=False))
    print(f"\n{len(df)} swings ({(df.status == 'mishit').sum()} mishits kept, flagged) -> {args.out}")


if __name__ == "__main__":
    main()
