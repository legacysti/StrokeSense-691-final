"""A1: does court accuracy depend on pose quality? (PRD Layer 2, rules locked Nov 25 12:40)

Pose quality per clip = 1 - mean torso-normalized median pairwise disagreement between the three
estimators (quality/metrics.py), on the 13 body joints, after each estimator's keypoints are
gap-filled. Clips are split into terciles of that score; accuracy (ensemble predictions of the
chosen estimator's models) is reported per tercile, overall and per stroke, plus a logistic
regression  correct ~ quality + stroke.

    python scripts/attribution_a1.py                     # uses results/preds_court_rtmpose.csv
Writes results/a1_pose_quality.json and results/a1_clip_quality.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from strokesense.constants import ESTIMATORS
from strokesense.pose.extract import load_npz
from strokesense.pose.normalize import fill_gaps
from strokesense.quality.metrics import clip_quality, disagreement


def clip_scores(manifest: pd.DataFrame, kp_root: Path) -> pd.DataFrame:
    rows = []
    for r in manifest.itertuples():
        preds, T = {}, None
        for e in ESTIMATORS:
            kp = load_npz(kp_root / e / f"{r.clip_id}.npz")["kp"]
            xy, _ = fill_gaps(kp)
            T = len(xy) if T is None else min(T, len(xy))
            preds[e] = xy
        preds = {e: v[:T] for e, v in preds.items()}
        dis = disagreement(preds)
        rows.append({"clip_id": r.clip_id, "quality": clip_quality(dis),
                     "disagree_mean": float(np.nanmean(dis)),
                     "disagree_wrists": float(np.nanmean(dis[:, [5, 6]])),  # BODY13 idx of wrists
                     })
    return pd.DataFrame(rows)


def acc_ci(correct: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]
    return [float(np.mean(correct)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, default=Path("results/preds_court_rtmpose.csv"))
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--lab-acc", type=float, default=0.753,
                    help="lab accuracy on the same 9 strokes (single models, run 2)")
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()

    p = pd.read_csv(args.preds)
    q = clip_scores(p, args.kp)
    d = p.merge(q, on="clip_id")
    d["correct"] = (d["stroke"] == d["pred"]).astype(int)
    d.to_csv(args.results / "a1_clip_quality.csv", index=False)

    out = {"preds": str(args.preds), "n": int(len(d)), "by_condition": {}}
    for cond, g in d[d.condition != "fault"].groupby("condition"):
        g = g.copy()
        g["tercile"] = pd.qcut(g["quality"].rank(method="first"), 3, labels=["low", "mid", "high"])
        terc = {t: acc_ci(gg["correct"].to_numpy()) for t, gg in g.groupby("tercile", observed=True)}
        X = pd.get_dummies(g[["quality", "stroke"]], columns=["stroke"], drop_first=True).astype(float)
        lr = LogisticRegression(max_iter=2000, C=10).fit(X, g["correct"])
        out["by_condition"][cond] = {
            "n": int(len(g)),
            "quality_mean": float(g["quality"].mean()),
            "acc_by_tercile": terc,
            "quality_range_by_tercile": g.groupby("tercile", observed=True)["quality"].agg(["min", "max"]).round(3).to_dict("index"),
            "logreg_quality_coef": float(lr.coef_[0][list(X.columns).index("quality")]),
            "per_stroke_quality": g.groupby("stroke")["quality"].mean().round(3).to_dict(),
            "per_stroke_acc": g.groupby("stroke")["correct"].mean().round(3).to_dict(),
        }
    ball = out["by_condition"].get("ball")
    if ball:
        top = ball["acc_by_tercile"]["high"][0]
        out["rule_check_overall"] = {
            "lab_acc_9": args.lab_acc, "court_top_tercile_acc": top,
            "top_tercile_within_10pts_of_lab": bool(top >= args.lab_acc - 0.10)}
    (args.results / "a1_pose_quality.json").write_text(json.dumps(out, indent=2, default=str))

    for cond, b in out["by_condition"].items():
        print(f"\n{cond}: n={b['n']}, mean pose quality {b['quality_mean']:.3f}, logreg coef(quality) {b['logreg_quality_coef']:.2f}")
        for t, (a, lo, hi) in b["acc_by_tercile"].items():
            r = b["quality_range_by_tercile"][t]
            print(f"  {t:4s} quality [{r['min']:.3f}, {r['max']:.3f}]  acc {a:.3f} [{lo:.3f}, {hi:.3f}]")
        print("  per-stroke mean quality:", b["per_stroke_quality"])
    print("\nrule check:", out.get("rule_check_overall"))


if __name__ == "__main__":
    main()
