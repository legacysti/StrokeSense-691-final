"""Gold-set PCK by swing phase, with phases taken from the annotated contact (specs/DATA_FACTS.md section 4).

The gold frames were sampled at prep / contact / follow-through positions found by peak racket-wrist speed.
That detector fires on the take-back when the racket wrist is hidden, so some frames sampled as
"contact" are really preparation. Per-frame errors are unchanged; only the phase each frame is counted under
changes. Rule (same as RQ4): contact = within +/-6/63 of the clip of the annotated contact, prep = before, follow = after.
Court contact = results/contact_v2.csv (manual > lag-corrected sound > D2); THETIS = D2 (no audio).
Serves and smashes are excluded: their contact cannot be located (no detector, no usable sound rule).

    python scripts/gold_phase.py      # needs results/gold_frame_errors.csv (from score_gold.py)
Writes results/gold_phase.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.data.dataset import build_arrays
from strokesense.interpret.contact import SERVE_LIKE, annotated_contacts, d2, racket_conf64
from strokesense.pose.extract import load_npz

KP = Path("data/keypoints")


def main() -> None:
    frames = pd.read_csv("data/gold/frames.csv").fillna({"repeat_of": ""})
    frames = frames[frames.repeat_of == ""].copy()
    court_c = annotated_contacts().set_index("clip_id")
    hand = pd.read_csv("data/thetis_handedness.csv")
    flags = pd.DataFrame({"subject": hand.subject, "mirror": hand.hand != "R"})  # ties ("?") -> mirror

    th = frames[frames.domain == "thetis"][["clip_id", "stroke"]].drop_duplicates().reset_index(drop=True)
    th["subject"] = th.clip_id.str.extract(r"thetis/(p\d+)_")[0]
    Xt, mt = build_arrays(th, KP, "rtmpose", mirror_flags=flags)
    c64 = {}
    for i, r in mt.iterrows():
        raw = load_npz(KP / "rtmpose" / f"{r.clip_id}.npz")["kp"]
        c64[r.clip_id] = d2(Xt[i], racket_conf64(raw, bool(r.mirrored)))
    for cid in frames[frames.domain == "court"].clip_id.unique():
        c64[cid] = int(court_c.loc[cid, "c64"])

    new_phase = []
    for f in frames.itertuples():
        if f.stroke in SERVE_LIKE:
            new_phase.append("excluded (serve)")
            continue
        T = len(load_npz(KP / "rtmpose" / f"{f.clip_id}.npz")["kp"])
        c_raw, half = c64[f.clip_id] * (T - 1) / 63, 6 * (T - 1) / 63
        new_phase.append("contact" if abs(f.t - c_raw) <= half else ("prep" if f.t < c_raw else "follow"))
    frames["phase_annotated"] = new_phase

    err = pd.read_csv("results/gold_frame_errors.csv")
    err = err.merge(frames[["frame_id", "phase_annotated"]], on="frame_id")
    err = err[err.phase_annotated != "excluded (serve)"]

    def pck(x):
        return round(float(x["correct"].mean()), 3)

    moved = frames[frames.phase_annotated != "excluded (serve)"]
    out = {"rule": "contact = |t - annotated contact| <= 6/63 of the clip; serves/smash excluded",
           "n_frames": {d: int(g.shape[0]) for d, g in moved.groupby("domain")},
           "frames_by_phase": {d: g.phase_annotated.value_counts().to_dict() for d, g in moved.groupby("domain")},
           "frames_reassigned": {d: int((g.phase != g.phase_annotated).sum()) for d, g in moved.groupby("domain")},
           "reassignments": moved[moved.phase != moved.phase_annotated].groupby(
               ["domain", "phase", "phase_annotated"]).size().rename("n").reset_index().to_dict("records"),
           "pck_by_phase": {}, "pck_by_phase_wrists": {}}
    for e, de in err.groupby("estimator"):
        out["pck_by_phase"][e] = {d: {p: pck(gp) for p, gp in gd.groupby("phase_annotated")} for d, gd in de.groupby("domain")}
        w = de[de.joint.isin(["l_wrist", "r_wrist"])]
        out["pck_by_phase_wrists"][e] = {d: {p: pck(gp) for p, gp in gd.groupby("phase_annotated")} for d, gd in w.groupby("domain")}
    Path("results/gold_phase.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_frames", "frames_by_phase", "frames_reassigned", "reassignments")}, indent=1))
    print("PCK by annotated phase:", json.dumps(out["pck_by_phase"], indent=1))
    print("wrists:", json.dumps(out["pck_by_phase_wrists"]["rtmpose"]))


if __name__ == "__main__":
    main()
