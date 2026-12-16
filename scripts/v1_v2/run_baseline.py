"""Run 1: joint-angle features + random forest, 5-fold leave-subjects-out on THETIS, 3 seeds.

    python scripts/run_baseline.py                  # rtmpose keypoints
    python scripts/run_baseline.py --estimator vitpose
Writes results/run1_baseline_<estimator>.json (metrics per fold/seed + confusion matrix).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from strokesense.constants import STROKES
from strokesense.data.dataset import build_arrays
from strokesense.data.splits import loso_folds
from strokesense.models.baseline_rf import features, make_rf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_thetis.csv"))
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--estimator", default="rtmpose")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    t0 = time.time()
    m = pd.read_csv(args.manifest)
    X, meta = build_arrays(m, args.kp, args.estimator)
    F = features(X)
    y = meta["stroke"].map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    skill = meta["skill"].astype(int).to_numpy()
    print(f"{len(meta)} clips, {F.shape[1]} features, mirrored subjects: "
          f"{meta.drop_duplicates('subject')['mirrored'].sum()} / {meta['subject'].nunique()}")

    runs, cm = [], np.zeros((len(STROKES), len(STROKES)), int)
    for seed in range(args.seeds):
        for k, (tr, te) in enumerate(loso_folds(meta, seed=seed)):
            clf = make_rf(seed).fit(F[tr], y[tr])
            pred = clf.predict(F[te])
            sk = make_rf(seed).fit(F[tr], skill[tr])
            sk_p = sk.predict_proba(F[te])[:, 1]
            runs.append({"seed": seed, "fold": k, "n_test": int(len(te)),
                         "acc": accuracy_score(y[te], pred),
                         "macro_f1": f1_score(y[te], pred, average="macro"),
                         "skill_auc": roc_auc_score(skill[te], sk_p)})
            cm += confusion_matrix(y[te], pred, labels=range(len(STROKES)))
            print(f"seed {seed} fold {k}: acc {runs[-1]['acc']:.3f}  macroF1 {runs[-1]['macro_f1']:.3f}  "
                  f"skillAUC {runs[-1]['skill_auc']:.3f}")

    df = pd.DataFrame(runs)
    seed_means = df.groupby("seed")[["acc", "macro_f1", "skill_auc"]].mean()
    summary = {k: {"mean": float(seed_means[k].mean()), "sd_over_seeds": float(seed_means[k].std()),
                   "sd_over_folds": float(df[k].std())} for k in ["acc", "macro_f1", "skill_auc"]}
    per_class = (cm.diagonal() / cm.sum(1)).round(3)
    out = {"run": "run1_baseline_rf", "estimator": args.estimator, "data": "THETIS, 5-fold LOSO",
           "summary": summary, "per_class_recall": dict(zip(STROKES, per_class.tolist())),
           "confusion": {"labels": list(STROKES), "matrix": cm.tolist()}, "runs": runs,
           "minutes": round((time.time() - t0) / 60, 1)}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"run1_baseline_{args.estimator}.json"
    path.write_text(json.dumps(out, indent=2))
    print("\nTHETIS held-out subjects (5-fold LOSO x %d seeds):" % args.seeds)
    for k, v in summary.items():
        print(f"  {k:10s} {v['mean']:.3f}  (sd over seeds {v['sd_over_seeds']:.3f}, over folds {v['sd_over_folds']:.3f})")
    print("per-class recall:", out["per_class_recall"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
