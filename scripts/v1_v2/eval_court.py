"""Run 3: the final THETIS-trained encoder, unchanged, on the court clips.

    python scripts/eval_court.py                       # rtmpose model + rtmpose court keypoints
    python scripts/eval_court.py --estimator vitpose   # A4

Court clips are never used for training or model selection. Reports, per condition
(shadow / ball / fault): accuracy and macro-F1 over the strokes actually filmed, per-class
recall, confusion (12 predicted classes, so confusions into unfilmed strokes stay visible),
and the skill score by player level and by fault. Writes results/run3_court_<est>.json and
results/preds_court_<est>.csv (one row per clip, for A1/A2/A3 and the demo gallery).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from strokesense.constants import STROKES
from strokesense.data.dataset import build_arrays
from strokesense.models.encoder import load_model, predict_arrays


def boot_ci(correct: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def block(df: pd.DataFrame) -> dict:
    present = sorted(df["stroke"].unique(), key=STROKES.index)
    correct = (df["stroke"] == df["pred"]).to_numpy()
    cm = pd.crosstab(pd.Categorical(df["stroke"], present), pd.Categorical(df["pred"], list(STROKES)),
                     dropna=False)
    return {"n": int(len(df)), "acc": float(correct.mean()), "acc_ci95": boot_ci(correct),
            "macro_f1": float(f1_score(df["stroke"], df["pred"], labels=present, average="macro")),
            "per_class_recall": {s: float((df[df.stroke == s].pred == s).mean()) for s in present},
            "confusion": {"rows": present, "cols": list(STROKES), "matrix": cm.values.tolist()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_court.csv"))
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--estimator", default="rtmpose")
    ap.add_argument("--models", type=Path, nargs="*",
                    help="default: every models/encoder_<estimator>_s*.pt (falls back to encoder_<estimator>.pt)")
    ap.add_argument("--include-mishits", action="store_true")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--tag", choices=["v2"])
    ap.add_argument("--models-dir", type=Path)
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    models_dir = args.models_dir or (Path("models") / (args.tag or ""))
    paths = args.models or sorted(models_dir.glob(f"encoder_{args.estimator}_s*.pt")) \
        or [models_dir / f"encoder_{args.estimator}.pt"]
    m = pd.read_csv(args.manifest)
    if not args.include_mishits:
        m = m[m["status"] == "good"].reset_index(drop=True)
    X, meta = build_arrays(m, args.kp, args.estimator)
    if meta["mirrored"].any():
        print("WARNING: some court subjects were mirrored; court players should be right-handed")
    # each final model separately (seed spread), then the ensemble (mean probabilities)
    per_model, P, S = [], [], []
    for path in paths:
        model, cfg, ck = load_model(path)
        pm, sm, _ = predict_arrays(model, X)
        P.append(pm); S.append(sm)
        ok = np.array([STROKES[i] for i in pm.argmax(1)]) == meta["stroke"].to_numpy()
        per_model.append({"model": str(path),
                          **{f"acc_{c}": float(ok[(meta.condition == c).to_numpy()].mean())
                             for c in sorted(meta.condition.unique())},
                          **{f"skill_{lv}_{c}": float(sm[((meta.level == lv) & (meta.condition == c)).to_numpy()].mean())
                             for lv in sorted(meta.level.unique()) for c in sorted(meta.condition.unique())}})
    p, s = np.mean(P, 0), np.mean(S, 0)
    meta["pred"] = [STROKES[i] for i in p.argmax(1)]
    meta["p_true"] = [p[i, STROKES.index(t)] for i, t in enumerate(meta["stroke"])]
    meta["skill_score"] = s
    for j, st in enumerate(STROKES):
        meta[f"p_{st}"] = p[:, j]

    spread = pd.DataFrame(per_model).drop(columns="model")
    out = {"run": "run3_court", "estimator": args.estimator, "models": [str(p_) for p_ in paths],
           "per_model": per_model,
           "per_model_mean_sd": {k: [float(spread[k].mean()), float(spread[k].std()) if len(spread) > 1 else None]
                                 for k in spread.columns},
           "n_clips": int(len(meta)), "mishits_included": bool(args.include_mishits),
           "by_condition": {c: block(g) for c, g in meta.groupby("condition")},
           "all_non_fault": block(meta[meta.condition != "fault"]),
           "skill_by_level_condition": meta.groupby(["level", "condition"])["skill_score"]
                                           .agg(["mean", "std", "count"]).round(3).reset_index()
                                           .to_dict("records"),
           "skill_by_fault": meta[meta.stroke.isin(["foreflat", "backhand2h", "serflat"])]
                                 .groupby(["stroke", "condition", "fault"])["skill_score"]
                                 .agg(["mean", "std", "count"]).round(3).reset_index().to_dict("records")}
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / f"run3_court_{args.estimator}{suffix}.json").write_text(json.dumps(out, indent=2))
    meta.to_csv(args.results / f"preds_court_{args.estimator}{suffix}.csv", index=False)

    print(f"Court clips ({len(meta)}, {args.estimator}), {len(paths)} model(s) trained on THETIS only")
    if len(paths) > 1:
        print("per-model accuracy, mean ± sd over seeds:")
        for k, (mu, sd) in out["per_model_mean_sd"].items():
            if k.startswith("acc_"):
                print(f"  {k[4:]:7s} {mu:.3f} ± {sd:.3f}")
    print("ENSEMBLE (mean of the models' probabilities):")
    for c, b in out["by_condition"].items():
        lo, hi = b["acc_ci95"]
        print(f"  {c:7s} n={b['n']:3d}  acc {b['acc']:.3f} [{lo:.3f}, {hi:.3f}]  macroF1 {b['macro_f1']:.3f}")
    print("  ball per-class recall:", {k: round(v, 2) for k, v in out["by_condition"].get("ball", {}).get("per_class_recall", {}).items()})
    print("\nskill score (mean P(expert)) by level x condition:")
    for r in out["skill_by_level_condition"]:
        print(f"  {r['level']:8s} {r['condition']:7s} {r['mean']:.3f} (n={r['count']})")
    print(f"\nwrote results/run3_court_{args.estimator}{suffix}.json and preds_court_{args.estimator}{suffix}.csv")


if __name__ == "__main__":
    main()
