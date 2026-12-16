"""Build the clip manifest: one row per clip, the single table everything downstream reads.

Columns
-------
clip_id    unique id, e.g. "thetis/p12_foreflat_s2"
domain     "thetis" | "court"
path       video path relative to the data root (forward slashes)
subject    "p12" (THETIS) or "P1" (court)
skill      1 = expert, 0 = beginner (THETIS, per subject); NaN for court
stroke     canonical code from constants.STROKES
rep        repetition index within subject x stroke
condition  "shadow" for all THETIS clips; shadow | ball | fault for court
fault      "none" unless condition == "fault"
camera     "kinect" | "camA" | "camB"
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from strokesense.constants import STROKE_ALIASES, STROKES, THETIS_EXPERT_MIN_SUBJECT

# THETIS README: file names are {actor}_{action}_{sequence}.avi, e.g. p12_foreflat_s2.avi
_THETIS_RE = re.compile(r"^[pP](?P<subj>\d+)_(?P<action>[A-Za-z0-9]+(?:_[A-Za-z]+)*)_[sS]?(?P<rep>\d+)$")

COLUMNS = ["clip_id", "domain", "path", "subject", "skill", "stroke", "rep",
           "condition", "fault", "camera"]


def canonical_stroke(name: str) -> str | None:
    n = name.strip().lower()
    if n in STROKES:
        return n
    return STROKE_ALIASES.get(n)


def parse_thetis_name(path: Path) -> dict | None:
    """Parse one THETIS RGB file path. Returns None if the name doesn't fit the documented pattern."""
    m = _THETIS_RE.match(path.stem)
    if not m:
        return None
    stroke = canonical_stroke(m["action"]) or canonical_stroke(path.parent.name)
    if stroke is None:
        return None
    subj = int(m["subj"])
    return {
        "subject": f"p{subj}",
        "skill": int(subj >= THETIS_EXPERT_MIN_SUBJECT),
        "stroke": stroke,
        "rep": int(m["rep"]),
    }


def build_thetis_manifest(rgb_root: Path, data_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """Scan THETIS VIDEO_RGB. Returns (manifest, unparsed file paths)."""
    rows, unparsed = [], []
    for p in sorted(Path(rgb_root).rglob("*")):
        if p.suffix.lower() != ".avi":
            continue
        info = parse_thetis_name(p)
        if info is None:
            unparsed.append(str(p))
            continue
        rel = p.resolve().relative_to(Path(data_root).resolve()).as_posix()
        rows.append({
            "clip_id": f"thetis/{p.stem}",
            "domain": "thetis",
            "path": rel,
            "condition": "shadow",
            "fault": "none",
            "camera": "kinect",
            **info,
        })
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df["clip_id"].duplicated().any():
        dups = df.loc[df["clip_id"].duplicated(keep=False), "clip_id"].tolist()
        raise ValueError(f"duplicate THETIS clip ids: {dups[:10]}")
    return df, unparsed


def summarize(df: pd.DataFrame) -> str:
    lines = [f"{len(df)} clips, {df['subject'].nunique()} subjects"]
    lines.append("skill counts (subjects): " + str(
        df.drop_duplicates("subject")["skill"].value_counts().to_dict()))
    lines.append("clips per stroke: " + str(df["stroke"].value_counts().sort_index().to_dict()))
    return "\n".join(lines)
