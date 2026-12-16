"""Score the three pose estimators against the hand-labelled gold frames (PRD Layer 1).

PCK@0.1: a joint is correct if within 0.1 x torso length (torso from the gold labels) of the
gold click. Reported per estimator x domain, per joint group and per phase, plus court backhand
slices separately. Also:
  * intra-rater noise floor from the 10 hidden repeats,
  * left/right swap rate (estimator closer to gold with its left/right labels exchanged),
  * does estimator disagreement predict real error?  Spearman(disagreement, error) per domain,
  * per-joint error spread (torso units) for court vs THETIS -> input to A2 noise injection.

    python scripts/score_gold.py
Writes results/gold_scores.json and results/gold_frame_errors.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.constants import BODY13, COCO17, ESTIMATORS, LR_PAIRS
from strokesense.pose.extract import load_npz

GROUPS = {"head": ["nose"], "shoulders": ["l_shoulder", "r_shoulder"], "elbows": ["l_elbow", "r_elbow"],
          "wrists": ["l_wrist", "r_wrist"], "hips": ["l_hip", "r_hip"], "knees": ["l_knee", "r_knee"],
          "ankles": ["l_ankle", "r_ankle"]}


def gold_array(lab: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for fid, g in lab.groupby("frame_id"):
        a = np.full((17, 2), np.nan)
        for r in g.itertuples():
            if r.visible == 1 and pd.notna(r.x):
                a[COCO17.index(r.joint)] = (r.x, r.y)
        out[fid] = a
    return out


def torso(a: np.ndarray) -> float:
    sh, hp = (a[5] + a[6]) / 2, (a[11] + a[12]) / 2
    return float(np.linalg.norm(sh - hp))


def swap_lr(a: np.ndarray) -> np.ndarray:
    b = a.copy()
    for i, j in LR_PAIRS:
        b[[i, j]] = b[[j, i]]
    return b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=Path("data/gold"))
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()

    frames = pd.read_csv(args.gold / "frames.csv").fillna({"repeat_of": ""})
    gold = gold_array(pd.read_csv(args.gold / "gold_labels.csv"))
    rows = []
    for f in frames[frames.repeat_of == ""].itertuples():
        g = gold.get(f.frame_id)
        if g is None or not np.isfinite(torso(g)) or torso(g) <= 0:
            continue
        T = torso(g)
        ests = {e: load_npz(args.kp / e / f"{f.clip_id}.npz")["kp"][f.t, :, :2].astype(float) for e in ESTIMATORS}
        # disagreement between estimators at this frame (median pairwise, torso units)
        pair = [np.linalg.norm(ests[a] - ests[b], axis=-1) for a, b in
                [("rtmpose", "vitpose"), ("rtmpose", "mediapipe"), ("vitpose", "mediapipe")]]
        dis = np.nanmedian(np.stack(pair), 0) / T
        for e, p in ests.items():
            err = np.linalg.norm(p - g, axis=-1) / T
            err_sw = np.linalg.norm(swap_lr(p) - g, axis=-1) / T
            for j in BODY13:
                if np.isfinite(err[j]):
                    rows.append({"frame_id": f.frame_id, "domain": f.domain, "stroke": f.stroke,
                                 "phase": f.phase, "estimator": e, "joint": COCO17[j], "err": err[j],
                                 "correct": int(err[j] <= args.alpha), "disagree": dis[j],
                                 "lr_swapped": int(err_sw[j] + 0.05 < err[j] and err[j] > args.alpha)})
    d = pd.DataFrame(rows)
    d.to_csv(args.results / "gold_frame_errors.csv", index=False)

    def pck(x):
        return round(float(x["correct"].mean()), 3)

    out = {"alpha": args.alpha, "n_frames": int(d.frame_id.nunique()),
           "pck": {e: {dom: pck(g) for dom, g in d[d.estimator == e].groupby("domain")} for e in ESTIMATORS},
           "pck_by_group": {}, "pck_by_phase": {}, "court_bslice": {}, "lr_swap_rate": {},
           "median_err": {e: {dom: round(float(g["err"].median()), 3) for dom, g in d[d.estimator == e].groupby("domain")}
                          for e in ESTIMATORS}}
    for e in ESTIMATORS:
        de = d[d.estimator == e]
        out["pck_by_group"][e] = {dom: {gname: pck(gd[gd.joint.isin(js)]) for gname, js in GROUPS.items()}
                                  for dom, gd in de.groupby("domain")}
        out["pck_by_phase"][e] = {dom: {ph: pck(gp) for ph, gp in gd.groupby("phase")} for dom, gd in de.groupby("domain")}
        b = de[(de.domain == "court") & (de.stroke == "bslice")]
        o = de[(de.domain == "court") & (de.stroke != "bslice")]
        out["court_bslice"][e] = {"bslice": pck(b), "other_court": pck(o),
                                  "bslice_wrists": pck(b[b.joint.isin(GROUPS["wrists"])]),
                                  "other_wrists": pck(o[o.joint.isin(GROUPS["wrists"])])}
        out["lr_swap_rate"][e] = {dom: round(float(gd["lr_swapped"].mean()), 3) for dom, gd in de.groupby("domain")}

    # does disagreement predict error? (frame x joint level, primary estimator)
    prim = d[d.estimator == "rtmpose"]
    out["spearman_disagree_vs_err_rtmpose"] = {dom: round(float(g[["disagree", "err"]].corr("spearman").iloc[0, 1]), 3)
                                              for dom, g in prim.groupby("domain")}
    # per-joint error spread for A2 (rtmpose, torso units, 90th pct to keep outliers bounded)
    out["err_sd_by_joint_rtmpose"] = {dom: g.groupby("joint")["err"].apply(
        lambda s: float(np.sqrt(np.mean(np.clip(s, 0, s.quantile(0.9)) ** 2)))).round(4).to_dict()
        for dom, g in prim.groupby("domain")}

    # intra-rater: repeats vs originals
    rep = frames[frames.repeat_of != ""]
    intra = []
    for r in rep.itertuples():
        a, b = gold.get(r.repeat_of), gold.get(r.frame_id)
        if a is None or b is None or not np.isfinite(torso(a)):
            continue
        e = np.linalg.norm(a - b, axis=-1)[list(BODY13)] / torso(a)
        intra += [x for x in e if np.isfinite(x)]
    intra = np.array(intra)
    out["intra_rater"] = {"n_joints": int(len(intra)), "median_err": round(float(np.median(intra)), 3),
                          "pck_self": round(float((intra <= args.alpha).mean()), 3),
                          "p90_err": round(float(np.percentile(intra, 90)), 3)}
    (args.results / "gold_scores.json").write_text(json.dumps(out, indent=2))

    print(f"gold frames scored: {out['n_frames']}  (PCK@{args.alpha}, torso-normalized)")
    print("intra-rater (you vs you):", out["intra_rater"])
    print("\nPCK by estimator x domain:")
    for e in ESTIMATORS:
        print(f"  {e:9s} {out['pck'][e]}   median err {out['median_err'][e]}   L/R swaps {out['lr_swap_rate'][e]}")
    print("\nwrists PCK:", {e: {dom: v['wrists'] for dom, v in out['pck_by_group'][e].items()} for e in ESTIMATORS})
    print("court bslice vs other court:", out["court_bslice"])
    print("phase (rtmpose):", out["pck_by_phase"]["rtmpose"])
    print("does disagreement predict error (Spearman, rtmpose):", out["spearman_disagree_vs_err_rtmpose"])


if __name__ == "__main__":
    main()
