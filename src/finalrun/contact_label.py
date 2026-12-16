"""Queue, frame mapping and storage for the blind contact-labelling app (specs/prd_clean_run.md §11).

Kept free of Gradio and OpenCV so it can be unit-tested anywhere.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 691
THETIS_PER_SKILL = 5          # per stroke: 5 beginners + 5 experts = 10 clips
REPEAT_FRAC = 0.10            # hidden repeats, per domain
MIN_GAP = 50                  # a repeat comes at least this many items after its first showing

SERVE_STROKES = ("serflat", "serkick", "serslice", "smash")   # same as contact.SERVE_LIKE (no torch import here)
REVIEW_GAP = 6                # sound vs mo further apart than the +/- 6 contact window (frames of 64)
REVIEW_FIELDS = ["clip_id", "stroke", "condition", "frame_a", "frame_b", "a_is", "choice", "final_raw_frame",
                 "final_source", "n_frames", "fps", "reviewed_at", "seconds_spent"]

FIELDS = ["clip_id", "domain", "stroke", "condition", "is_repeat", "status", "raw_frame", "n_video_frames",
          "kp_frame", "n_frames", "fps", "time_s", "c64", "frame_mismatch", "labelled_at", "seconds_spent"]


def build_queue(court: pd.DataFrame, thetis: pd.DataFrame, seed: int = SEED,
                per_skill: int = THETIS_PER_SKILL, repeat_frac: float = REPEAT_FRAC,
                min_gap: int = MIN_GAP) -> pd.DataFrame:
    """The full labelling order: court (status == good) + a THETIS sample, shuffled, with hidden repeats.

    THETIS sample: per stroke, `per_skill` beginners (skill 0) and `per_skill` experts (skill 1), each from a
    different player. Repeats: round(repeat_frac * n) per domain, each placed >= min_gap items after its
    first showing. Deterministic for a given seed and input.
    """
    rng = np.random.default_rng(seed)
    c = court[court.status == "good"][["clip_id", "stroke", "condition"]].assign(domain="court")
    picks = []
    for stroke in sorted(thetis.stroke.unique()):
        for skill in (0, 1):
            g = thetis[(thetis.stroke == stroke) & (thetis.skill == skill)].sort_values("clip_id")
            subjects = sorted(g.subject.unique())
            chosen = rng.choice(subjects, size=min(per_skill, len(subjects)), replace=False)
            for s in sorted(chosen):
                rows = g[g.subject == s]
                picks.append(rows.iloc[int(rng.integers(len(rows)))])
    t = pd.DataFrame(picks)[["clip_id", "stroke", "condition"]].assign(domain="thetis")

    base = pd.concat([c, t], ignore_index=True)
    base = base.iloc[rng.permutation(len(base))].reset_index(drop=True).assign(is_repeat=False)

    reps = []
    for dom in ("court", "thetis"):
        idx = base.index[base.domain == dom].to_numpy()
        n = int(round(repeat_frac * len(idx)))
        eligible = idx[idx + min_gap < len(base)]          # room for a repeat >= min_gap later
        for i in sorted(rng.choice(eligible, size=min(n, len(eligible)), replace=False)):
            target = int(rng.integers(i + min_gap + 1, len(base) + 1))   # insert before base position `target`
            reps.append((target, i))
    out = base.to_dict("records")
    for target, i in sorted(reps, reverse=True):        # insert from the back so earlier positions stay valid
        out.insert(target, {**base.loc[i].to_dict(), "is_repeat": True})
    q = pd.DataFrame(out)
    q.insert(0, "pos", range(len(q)))
    return q


def item_key(clip_id: str, is_repeat: bool) -> str:
    return f"{clip_id}#repeat" if is_repeat else clip_id


def kp_index(raw_frame: int, n_video: int, n_kp: int) -> int:
    """Video frame -> keypoint frame. Identical when the counts match; otherwise mapped by relative time."""
    if n_video == n_kp or n_video <= 1:
        return int(raw_frame)
    return int(round(raw_frame * (n_kp - 1) / (n_video - 1)))


def to_c64(kp_frame: float, n_kp: int) -> float:
    """Keypoint frame -> position on the 64-frame grid. Same mapping as scripts/contact_v2.py."""
    return float(kp_frame) * 63 / (n_kp - 1)


def load_saved(path: Path) -> pd.DataFrame:
    if path.exists():
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        return d.reindex(columns=FIELDS, fill_value="")
    return pd.DataFrame(columns=FIELDS)


def saved_keys(d: pd.DataFrame) -> set[str]:
    return {item_key(c, r == "True") for c, r in zip(d.clip_id, d.is_repeat)}


def upsert(path: Path, row: dict) -> pd.DataFrame:
    """Add or replace one item's row and write the file atomically."""
    d = load_saved(path)
    key = item_key(row["clip_id"], bool(row["is_repeat"]))
    keep = [item_key(c, r == "True") != key for c, r in zip(d.clip_id, d.is_repeat)]
    new = pd.DataFrame([{k: str(row.get(k, "")) for k in FIELDS}])
    d = pd.concat([d[keep], new], ignore_index=True)[FIELDS]
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return d


def first_open(queue: pd.DataFrame, saved: set[str]) -> int | None:
    for p, c, r in zip(queue.pos, queue.clip_id, queue.is_repeat):
        if item_key(c, bool(r)) not in saved:
            return int(p)
    return None


def make_row(item: dict, status: str, raw_frame: int | None, n_video: int, n_kp: int, fps: float,
             seconds: float) -> dict:
    row = {"clip_id": item["clip_id"], "domain": item["domain"], "stroke": item["stroke"],
           "condition": item["condition"], "is_repeat": bool(item["is_repeat"]), "status": status,
           "n_video_frames": n_video, "n_frames": n_kp, "fps": round(fps, 3),
           "frame_mismatch": n_video != n_kp, "labelled_at": dt.datetime.now().isoformat(timespec="seconds"),
           "seconds_spent": round(seconds, 1)}
    if status == "ok" and raw_frame is not None:
        k = kp_index(raw_frame, n_video, n_kp)
        row.update(raw_frame=int(raw_frame), kp_frame=k, time_s=round(raw_frame / fps, 3),
                   c64=round(to_c64(k, n_kp), 2))
    return row


# ---- review mode (specs/prd_clean_run.md §11.1): mo's mark vs the sound click, shown blind as A / B ----

def build_review_queue(compare: pd.DataFrame, seed: int = SEED, gap: float = REVIEW_GAP) -> pd.DataFrame:
    """Court non-serve clips whose usable sound click sits more than `gap` frames of 64 from mo's mark.

    `compare` = results/clean/contact_gold_compare.csv. The two candidates (raw video frames) are shown as
    A and B in a random order; `a_is` records which one A is ("mo" or "sound"). Deterministic for a seed.
    """
    rng = np.random.default_rng(seed + 1)
    c = compare[(compare.domain == "court") & ~compare.stroke.isin(SERVE_STROKES)
                & compare.err_sound.notna() & (compare.err_sound.abs() > gap)]
    c = c.sort_values("clip_id").reset_index(drop=True)
    c = c.iloc[rng.permutation(len(c))].reset_index(drop=True)
    n = c.n_frames.astype(int)
    mo = c.raw_frame.astype(int)
    snd = np.clip(np.round(c.sound64 * (n - 1) / 63).astype(int), 0, n - 1)
    flip = rng.random(len(c)) < 0.5
    return pd.DataFrame({"pos": range(len(c)), "clip_id": c.clip_id, "stroke": c.stroke,
                         "condition": c.condition, "frame_a": np.where(flip, snd, mo),
                         "frame_b": np.where(flip, mo, snd), "a_is": np.where(flip, "sound", "mo")})


def load_review(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype=str, keep_default_na=False).reindex(columns=REVIEW_FIELDS, fill_value="")
    return pd.DataFrame(columns=REVIEW_FIELDS)


def upsert_review(path: Path, row: dict) -> pd.DataFrame:
    d = load_review(path)
    new = pd.DataFrame([{k: str(row.get(k, "")) for k in REVIEW_FIELDS}])
    d = pd.concat([d[d.clip_id != row["clip_id"]], new], ignore_index=True)[REVIEW_FIELDS]
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return d


def review_row(item: dict, choice: str, frame: int | None, n_frames: int, fps: float, seconds: float) -> dict:
    """choice: "A", "B", "other" (the frame mo is on) or "cant_tell"."""
    b_is = "sound" if item["a_is"] == "mo" else "mo"
    if choice == "A":
        final, src = int(item["frame_a"]), item["a_is"]
    elif choice == "B":
        final, src = int(item["frame_b"]), b_is
    elif choice == "other":
        final = int(frame)
        src = (item["a_is"] if final == int(item["frame_a"]) else b_is if final == int(item["frame_b"]) else "new")
    else:
        final, src = None, ""
    return {**{k: item[k] for k in ("clip_id", "stroke", "condition", "frame_a", "frame_b", "a_is")},
            "choice": choice, "final_raw_frame": "" if final is None else final, "final_source": src,
            "n_frames": n_frames, "fps": round(fps, 3),
            "reviewed_at": dt.datetime.now().isoformat(timespec="seconds"), "seconds_spent": round(seconds, 1)}


# ---- the clean-run contact file (specs/prd_clean_run.md §5 stage 0, §11.1) ----

CLEAN_FIELDS = ["clip_id", "domain", "stroke", "condition", "c64", "c64_exact", "source", "flag"]


def assemble_contacts(gold: pd.DataFrame, review: pd.DataFrame, thetis_d2: pd.DataFrame,
                      d2_shift: float) -> pd.DataFrame:
    """One contact per clip on the 64-frame grid.

    Court and the hand-marked THETIS clips: mo's first (non-repeat) mark, replaced by his review answer where
    one exists (source "mo_reviewed"; "can't tell" keeps the first mark, flagged). Other THETIS clips:
    D2 minus `d2_shift` (the measured median lateness), source "d2_shifted".
    gold = data/contact_gold.csv; review = data/contact_review.csv;
    thetis_d2 = clip_id, stroke, condition, d2 (int, 64 grid) for every THETIS clip.
    c64 = rounded and kept inside 1..62 like results/contact_v2.csv; c64_exact keeps the unrounded value.
    """
    g = gold[(gold.status == "ok") & ~gold.is_repeat.astype(str).eq("True")].copy()
    g["c64_exact"] = g.c64.astype(float)
    g["source"], g["flag"] = "mo", ""
    rv = review.set_index("clip_id") if len(review) else review
    for i, r in g.iterrows():
        if r.clip_id in getattr(rv, "index", []):
            a = rv.loc[r.clip_id]
            if str(a.choice) == "cant_tell" or str(a.final_raw_frame) == "":
                g.at[i, "flag"] = "review_cant_tell"
            else:
                g.at[i, "c64_exact"] = to_c64(int(float(a.final_raw_frame)), int(r.n_frames))
                g.at[i, "source"] = "mo_reviewed"
    marked = set(g.clip_id)
    t = thetis_d2[~thetis_d2.clip_id.isin(marked)].copy()
    t["domain"] = "thetis"
    t["c64_exact"] = t.d2.astype(float) - d2_shift
    t["source"], t["flag"] = "d2_shifted", ""
    out = pd.concat([g[["clip_id", "domain", "stroke", "condition", "c64_exact", "source", "flag"]],
                     t[["clip_id", "domain", "stroke", "condition", "c64_exact", "source", "flag"]]],
                    ignore_index=True)
    out["c64_exact"] = out.c64_exact.round(2)
    out["c64"] = np.clip(np.round(out.c64_exact), 1, 62).astype(int)
    return out[CLEAN_FIELDS].sort_values("clip_id").reset_index(drop=True)
