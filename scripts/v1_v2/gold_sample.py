"""Pick the gold-set frames and extract them as JPGs (PRD Layer 1, reduced to 100 frames).

50 THETIS + 50 court frames, stratified by stroke and swing phase, with extra court backhand
slices (the one stroke that breaks on court). Phase is located from the RTMPose racket wrist:
contact = frame of peak racket-wrist speed; preparation = 40% of the way from start to contact;
follow-through = halfway from contact to end. 10 frames are repeated at the end (shuffled,
unannounced) to measure the labeller's own consistency (intra-rater noise floor).

    python scripts/gold_sample.py
Writes data/gold/frames/<frame_id>.jpg and data/gold/frames.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from strokesense.constants import J, STROKES
from strokesense.pose.extract import load_npz

PHASES = ("prep", "contact", "follow")


def racket_wrist(kp: np.ndarray, mirrored: bool) -> int:
    # in the estimator's (appearance) labels, the racket wrist is the left one for mirrored subjects
    return J["l_wrist"] if mirrored else J["r_wrist"]


def phase_frames(kp: np.ndarray, wrist: int) -> dict[str, int]:
    xy = kp[:, wrist, :2].astype(float)
    xy[kp[:, wrist, 2] < 0.3] = np.nan
    sp = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    T = len(kp)
    lo, hi = int(0.15 * T), max(int(0.9 * T), int(0.15 * T) + 2)
    c = lo + int(np.nanargmax(sp[lo:hi])) if np.isfinite(sp[lo:hi]).any() else T // 2
    return {"prep": max(0, int(0.4 * c)), "contact": c, "follow": min(T - 1, c + (T - 1 - c) // 2)}


def read_frame(path: Path, t: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/gold"))
    ap.add_argument("--n-thetis", type=int, default=50)
    ap.add_argument("--n-court", type=int, default=50)
    ap.add_argument("--n-bslice-court", type=int, default=14)
    ap.add_argument("--n-repeat", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    th = pd.read_csv(args.data_root / "manifest_thetis.csv")
    hand = pd.read_csv(args.data_root / "thetis_handedness.csv")
    mirrored = set(hand.loc[hand["frac_left_faster"] >= 0.5, "subject"]) if "frac_left_faster" in hand \
        else set(hand.loc[hand["mirror"], "subject"])
    co = pd.read_csv(args.data_root / "manifest_court.csv")
    co = co[co["status"] == "good"]

    picks = []
    # THETIS: cycle strokes x phases, one clip per pick, distinct subjects where possible
    used = set()
    for k in range(args.n_thetis):
        s, ph = STROKES[k % 12], PHASES[k % 3]
        pool = th[(th.stroke == s) & ~th.subject.isin(used)]
        r = pool.iloc[rng.integers(len(pool))] if len(pool) else th[th.stroke == s].iloc[0]
        used.add(r.subject)
        if len(used) >= th.subject.nunique():
            used.clear()
        picks.append(("thetis", r, ph, r.subject in mirrored))
    # court: extra backhand slices (ball + shadow), the rest spread over the other strokes
    bs = co[co.stroke == "bslice"].sample(args.n_bslice_court, random_state=args.seed)
    for i, r in enumerate(bs.itertuples()):
        picks.append(("court", r, PHASES[i % 3], False))
    others = [s for s in co.stroke.unique() if s != "bslice"]
    for k in range(args.n_court - args.n_bslice_court):
        s, ph = others[k % len(others)], PHASES[k % 3]
        pool = co[(co.stroke == s) & (co.condition != "fault")]
        picks.append(("court", pool.iloc[rng.integers(len(pool))], ph, False))

    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (dom, r, ph, mir) in enumerate(picks):
        z = load_npz(args.data_root / "keypoints" / "rtmpose" / f"{r.clip_id}.npz")
        kp = z["kp"]
        t = phase_frames(kp, racket_wrist(kp, mir))[ph]
        img = read_frame(args.data_root / r.path, t)
        if img is None:
            continue
        # zoom box for the labelling app: detector box + 35% margin (crop only; nothing is prefilled)
        H, W = img.shape[:2]
        b = z["box"][t]
        if not np.isfinite(b).all():
            b = np.array([0, 0, W, H], float)
        mx, my = 0.35 * (b[2] - b[0]), 0.35 * (b[3] - b[1])
        crop = [int(max(0, b[0] - mx)), int(max(0, b[1] - my)), int(min(W, b[2] + mx)), int(min(H, b[3] + my))]
        fid = f"g{i:03d}"
        cv2.imwrite(str(args.out / "frames" / f"{fid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"frame_id": fid, "clip_id": r.clip_id, "domain": dom, "stroke": r.stroke,
                     "condition": getattr(r, "condition", "shadow"), "phase": ph, "t": t,
                     "width": img.shape[1], "height": img.shape[0],
                     "x0": crop[0], "y0": crop[1], "x1": crop[2], "y1": crop[3], "repeat_of": ""})
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)  # shuffle labelling order
    rep = df.sample(args.n_repeat, random_state=args.seed + 1).copy()
    rep["repeat_of"] = rep["frame_id"]
    rep["frame_id"] = [f"r{i:03d}" for i in range(len(rep))]
    for a, b in zip(rep["repeat_of"], rep["frame_id"]):
        (args.out / "frames" / f"{b}.jpg").write_bytes((args.out / "frames" / f"{a}.jpg").read_bytes())
    df = pd.concat([df, rep], ignore_index=True)
    df.to_csv(args.out / "frames.csv", index=False)
    print(df.groupby(["domain", "phase"]).size().to_string())
    print("court bslice frames:", int(((df.domain == "court") & (df.stroke == "bslice") & (df.repeat_of == "")).sum()))
    print(f"{len(df)} frames ({args.n_repeat} repeats) -> {args.out / 'frames.csv'}")


if __name__ == "__main__":
    main()
