"""Run 2 (stroke) + run 4 (skill): 1D-CNN encoder, 5-fold leave-subjects-out on THETIS, 3 seeds.
Then trains the FINAL model on all THETIS subjects (20% of subjects held out for early stopping)
for the court test and the demo.

    python scripts/train_encoder.py                      # rtmpose, default config
    python scripts/train_encoder.py --estimator vitpose  # A4: same pipeline, other estimator
Writes results/run2_encoder_<est>.json, results/preds_thetis_<est>.csv, models/encoder_<est>.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from strokesense.constants import STROKES
from strokesense.data.dataset import build_arrays
from strokesense.data.splits import loso_folds, val_split
from strokesense.models.encoder import EncoderConfig, predict_arrays, save_model
from strokesense.models.train import fit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_thetis.csv"))
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--estimator", default="rtmpose")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--config", type=Path, help="JSON with EncoderConfig overrides (e.g. from tuning)")
    ap.add_argument("--no-final", action="store_true", help="skip training the final all-THETIS models")
    ap.add_argument("--final-seeds", type=int, default=3,
                    help="train this many final models (seeds 0..N-1); the court test averages them")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--tag", choices=["v2"])
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    if args.tag:
        args.models = args.models / args.tag
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = EncoderConfig(**(json.loads(args.config.read_text()) if args.config else {}))
    t0 = time.time()
    m = pd.read_csv(args.manifest)
    X, meta = build_arrays(m, args.kp, args.estimator)
    y = meta["stroke"].map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    skill = meta["skill"].astype(int).to_numpy()
    print(f"device {device} | {len(X)} clips | config {cfg.to_dict()}")

    runs, cm, pred_rows = [], np.zeros((12, 12), int), []
    for seed in range(args.seeds):
        for k, (tr, te) in enumerate(loso_folds(meta, seed=seed)):
            fit_idx, val_idx = val_split(meta, tr, seed=seed)
            model, info = fit(X, y, skill, fit_idx, val_idx, cfg, seed, device)
            p, s, _ = predict_arrays(model, X[te], device)
            pred = p.argmax(1)
            runs.append({"seed": seed, "fold": k, "n_test": int(len(te)),
                         "acc": accuracy_score(y[te], pred),
                         "macro_f1": f1_score(y[te], pred, average="macro"),
                         "skill_auc": roc_auc_score(skill[te], s),
                         "epochs": info["epochs_run"], "val_macro_f1": info["best_val_macro_f1"]})
            cm += confusion_matrix(y[te], pred, labels=range(12))
            for i, row in enumerate(te):
                pred_rows.append({"clip_id": meta.clip_id[row], "seed": seed, "fold": k,
                                  "true": STROKES[y[row]], "pred": STROKES[pred[i]],
                                  "p_true": float(p[i, y[row]]), "skill": int(skill[row]),
                                  "skill_score": float(s[i])})
            r = runs[-1]
            print(f"seed {seed} fold {k}: acc {r['acc']:.3f}  macroF1 {r['macro_f1']:.3f}  "
                  f"skillAUC {r['skill_auc']:.3f}  ({r['epochs']} ep, {time.time() - t0:.0f}s)")

    df = pd.DataFrame(runs)
    seed_means = df.groupby("seed")[["acc", "macro_f1", "skill_auc"]].mean()
    summary = {k: {"mean": float(seed_means[k].mean()),
                   "sd_over_seeds": float(seed_means[k].std()) if args.seeds > 1 else None,
                   "sd_over_folds": float(df[k].std())} for k in ["acc", "macro_f1", "skill_auc"]}
    args.results.mkdir(parents=True, exist_ok=True)
    out = {"run": "run2_encoder", "estimator": args.estimator, "data": "THETIS, 5-fold LOSO",
           "config": cfg.to_dict(), "summary": summary,
           "per_class_recall": dict(zip(STROKES, (cm.diagonal() / cm.sum(1)).round(3).tolist())),
           "confusion": {"labels": list(STROKES), "matrix": cm.tolist()}, "runs": runs,
           "device": device, "minutes": round((time.time() - t0) / 60, 1)}
    (args.results / f"run2_encoder_{args.estimator}{suffix}.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(pred_rows).to_csv(args.results / f"preds_thetis_{args.estimator}{suffix}.csv", index=False)
    print(f"\nTHETIS held-out subjects (5-fold LOSO x {args.seeds} seeds), {args.estimator}:")
    for k, v in summary.items():
        print(f"  {k:10s} {v['mean']:.3f}  (sd over seeds {v['sd_over_seeds']}, over folds {v['sd_over_folds']:.3f})")
    print("per-class recall:", out["per_class_recall"])

    if not args.no_final:
        all_idx = np.arange(len(X))
        args.models.mkdir(parents=True, exist_ok=True)
        for fs in range(args.final_seeds):
            fit_idx, val_idx = val_split(meta, all_idx, seed=fs)
            model, info = fit(X, y, skill, fit_idx, val_idx, cfg, fs, device)
            path = args.models / f"encoder_{args.estimator}_s{fs}.pt"
            save_model(path, model.cpu(), cfg, {"estimator": args.estimator, "seed": fs,
                                                "trained_on": "THETIS all subjects",
                                                "val_macro_f1": info["best_val_macro_f1"]})
            print(f"final model seed {fs} -> {path} (val macro-F1 {info['best_val_macro_f1']:.3f})")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
