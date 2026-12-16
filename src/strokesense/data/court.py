"""Court clip manifest from the labelling app's CSV (one video = one swing).

Same columns as the THETIS manifest plus:
  status   good | mishit   (discards are dropped)
  level    pro | semipro   (P1 = friend, pro; P2 = mo, semi-pro)
  created  recording time (ISO)
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from strokesense.constants import CONDITIONS, FAULTS, STROKES
from strokesense.data.manifest import COLUMNS

LEVEL = {"P1": "pro", "P2": "semipro"}


def build_court_manifest(labels_csv: Path, videos_dir: Path, data_root: Path) -> pd.DataFrame:
    lab = pd.read_csv(labels_csv)
    bad = lab[~lab["stroke"].isin(STROKES) | ~lab["condition"].isin(CONDITIONS) | ~lab["fault"].isin(FAULTS)]
    if len(bad):
        raise ValueError(f"unknown label values in rows: {bad['file'].tolist()[:10]}")
    lab = lab[lab["status"] != "discard"].sort_values("idx").copy()

    rows = []
    for take, g in lab.groupby(["player", "stroke", "condition", "fault"], sort=False):
        for rep, r in enumerate(g.itertuples(), start=1):
            video = (Path(videos_dir) / r.file).resolve()
            rows.append({
                "clip_id": f"court/{Path(r.file).stem}",
                "domain": "court",
                "path": Path(os.path.relpath(video, Path(data_root).resolve())).as_posix(),
                "subject": r.player,
                "skill": float("nan"),  # THETIS-style per-subject label doesn't apply; see `level`
                "stroke": r.stroke,
                "rep": rep,
                "condition": r.condition,
                "fault": r.fault,
                "camera": "camA",
                "status": r.status,
                "level": LEVEL.get(r.player, "unknown"),
                "created": r.created,
            })
    df = pd.DataFrame(rows, columns=COLUMNS + ["status", "level", "created"])
    if not df["clip_id"].is_unique:
        raise ValueError("duplicate court clip ids")
    # rows were built in recording order (file numbers == recording order, checked Nov 24);
    # don't sort by `created`: clips labelled before the time cache existed have it blank.
    order = {Path(f).stem: i for i, f in enumerate(lab["file"])}
    return df.sort_values("clip_id", key=lambda s: s.str[6:].map(order)).reset_index(drop=True)


def take_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["subject", "stroke", "condition", "fault"]).size()
              .rename("swings").reset_index())
