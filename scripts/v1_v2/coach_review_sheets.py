"""Blind review sheets for mo's coaching readings of the expert-defined measures (runs on the laptop only).

    python scripts/coach_review_sheets.py

Writes, all on the laptop (video pixels never leave it):
  results/coach_review/item_XX.jpg   one frame per item: raw frame (left) + same frame with skeleton (right)
  results/coach_review/key.csv       hidden answer key (clip, condition, measured value) - do NOT open before reading
  data/coach_review_form.csv         the form mo fills in

Blind by design: the sheet shows no measured number, no player label and no condition.
  TURN items  = the frame of deepest shoulder turn before contact.
  SERVE items = the frame where the racket wrist is highest.
Item order is shuffled with a fixed seed.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from strokesense.pose.extract import load_npz
from strokesense.viz import draw_sided  # one drawing path with the demo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "coach_review"
FORM = ROOT / "data" / "coach_review_form.csv"
RNG = np.random.default_rng(691)

TURN_Q = ("TURN - how far are the shoulders turned in this frame? Category: A square (<45) / B partial (45-80) / "
          "C side-on (80-100) / D back starting to show (100-125) / E most of the back (>125). Also guess degrees.")
SERVE_Q = "SERVE - racket arm at the top: straight / slight bend / clearly bent. Also guess the elbow angle (180 = straight)."


def pick(d: pd.DataFrame, n: int) -> pd.DataFrame:
    return d.sample(min(n, len(d)), random_state=int(RNG.integers(1 << 31)))


def select(cm: pd.DataFrame) -> pd.DataFrame:
    c = cm[cm.domain == "court"]
    items = []
    for stroke in ("foreflat", "backhand2h", "backhand"):
        for p in ("P1", "P2"):
            g = c[(c.stroke == stroke) & (c.subject == p)]
            items.append(pick(g[g.condition == "ball"], 2).assign(kind="turn"))
            items.append(pick(g[g.fault == "no_unit_turn"], 2).assign(kind="turn"))
    chosen = pd.concat(items)
    hi = c[c.stroke != "serflat"].drop(chosen.index, errors="ignore").nlargest(4, "turn_deg").assign(kind="turn")
    serve = []
    for p in ("P1", "P2"):
        g = c[(c.stroke == "serflat") & (c.subject == p)]
        serve.append(pick(g[g.condition == "ball"], 2).assign(kind="serve"))
        serve.append(pick(g[g.fault == "late_contact"], 2).assign(kind="serve"))
    items = pd.concat([chosen, hi, *serve]).sample(frac=1, random_state=691).reset_index(drop=True)
    items["item"] = [f"{i + 1:02d}" for i in range(len(items))]
    return items


def grab(video: Path, t: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))  # same decoder the keypoints came from
    frame = None
    for _ in range(t + 1):
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()
    if frame is None:
        raise IOError(f"could not read frame {t} of {video}")
    return frame


def sheet(frame: np.ndarray, kp_t: np.ndarray, title: str) -> np.ndarray:
    s = 720 / frame.shape[0]
    raw = cv2.resize(frame, (int(frame.shape[1] * s), 720))
    ske = raw.copy()
    draw_sided(ske, kp_t, s)
    img = np.hstack([raw, np.full((720, 12, 3), 255, np.uint8), ske])
    bar = np.full((100, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(bar, "skeleton: ORANGE = player's RIGHT (racket arm)   BLUE = player's LEFT", (12, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main() -> None:
    import sys
    redraw = "--redraw" in sys.argv  # redraw the images only; keeps the items and the form untouched
    cm = pd.read_csv(ROOT / "results" / "coach_measures.csv")
    if redraw:
        key = pd.read_csv(OUT / "key.csv", dtype={"item": str})
        items = key[["item", "kind", "clip_id"]].merge(cm, on="clip_id", how="left")
    elif FORM.exists():
        raise SystemExit(f"{FORM} already exists - not overwriting your readings. "
                         "Use --redraw to redraw the images only.")
    else:
        items = select(cm)
    OUT.mkdir(parents=True, exist_ok=True)
    for r in items.itertuples():
        cid = r.clip_id.split("/")[-1]
        kp = load_npz(ROOT / "data" / "keypoints" / "rtmpose" / f"{r.clip_id}.npz")["kp"]
        if r.kind == "turn":
            t = int(round(r.turn_t64 * (len(kp) - 1) / 63))
        else:  # serve: highest + most extended point, found on every raw frame (mo's definition of contact)
            t = int(r.serve_contact_raw)
        img = sheet(grab(ROOT / "videos" / f"{cid}.mp4", t), kp[t],
                    f"item {r.item} - {'TURN: how far are the shoulders turned?' if r.kind == 'turn' else 'SERVE: racket arm at contact (highest point)'}")
        cv2.imwrite(str(OUT / f"item_{r.item}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if redraw:
        print(f"redrew {len(items)} sheets in {OUT}; items and order unchanged")
        if "--reset-serve" in sys.argv:  # serve answers given on the old (too early) frames are invalid
            form = pd.read_csv(FORM, dtype=str).fillna("")
            backup = FORM.with_name(f"coach_review_form.backup-{pd.Timestamp.now():%Y%m%d-%H%M%S}.csv")
            form.to_csv(backup, index=False)
            serve = form.kind == "serve"
            had = form.loc[serve & (form.mo_category != ""), "item"].tolist()
            form.loc[serve, ["mo_category", "mo_degrees", "left_right_swapped_in_skeleton", "notes"]] = ""
            form.to_csv(FORM, index=False)
            print(f"cleared serve answers for items {had or 'none'} (backup: {backup.name}); turn answers kept")
        return
    items[["item", "kind", "clip_id", "subject", "stroke", "condition", "fault", "turn_deg", "turn_t64", "elbow_deg", "reach",
         "serve_contact_raw"]].to_csv(OUT / "key.csv", index=False)
    form = pd.DataFrame({"item": items.item, "kind": items.kind,
                         "question": np.where(items.kind == "turn", TURN_Q, SERVE_Q),
                         "mo_category": "", "mo_degrees": "", "left_right_swapped_in_skeleton": "", "notes": ""})
    form.to_csv(FORM, index=False)
    print(f"{len(items)} sheets in {OUT} ({(items.kind == 'turn').sum()} turn, {(items.kind == 'serve').sum()} serve)")
    print(f"fill in {FORM} - do not open {OUT / 'key.csv'} until you're done")


if __name__ == "__main__":
    main()
