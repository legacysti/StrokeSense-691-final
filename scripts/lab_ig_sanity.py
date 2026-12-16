"""Stage 1d: heatmap trust checks on the chosen lab config's fold models (PRD §5 1d, §6). Needs the GPU.

    cd "D:\\UH\\691\\final run"
    python scripts\\lab_ig_sanity.py            # ~5-10 min on the GPU

Uses the seed-0 fold models of the config chosen by the ablation rule; each model explains only its own
held-out players (up to 60 clips per fold, fixed sample). The explained class is the model's prediction.
Gate (PRD §5 1d): if randomisation OR deletion fails, heatmap fault localisation (RQ4) is skipped in the
final run and the coach measures are used instead.
Writes results/lab/ig_sanity.json and figures/fig_ig_randomisation.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from finalrun.ig import HIPS, hide, ig_maps, prob, random_mask, randomised, spearman, stage_names, top_mask  # noqa: E402
from finalrun.lab import apply_input  # noqa: E402
from finalrun.paths import FIGURES, KP, MANIFEST_THETIS, MODELS, RESULTS  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.models.encoder import load_model  # noqa: E402

RAND_BAR, DEL_BAR, FRAC, PER_FOLD, N_RANDOM = 0.3, 2.0, 0.10, 60, 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per-fold", type=int, default=PER_FOLD)
    args = ap.parse_args()
    tag = "smoke" if args.smoke else "lab"
    out, mdir = RESULTS / tag, MODELS / tag
    dec = json.loads((out / "ablation_decision.json").read_text())
    chosen, kind = dec["chosen"], dec["chosen_input"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    X0, meta = build_arrays(pd.read_csv(MANIFEST_THETIS), KP, "rtmpose")
    X = apply_input(X0, kind)
    mean_pose = X.mean(0).astype(np.float32)
    z = np.load(out / f"{chosen}_logits.npz")
    rng = np.random.default_rng(0)

    rand_corr, rand_corr_nohip, drops_top, drops_rand, hip_zero, hip_mean, base_corr = [], [], [], [], [], [], []
    stages = None
    for k in range(5):
        model, _, _ = load_model(mdir / chosen / f"s0_f{k}.pt", device)
        stages = stage_names(model)
        te = z[f"s0_f{k}_test_idx"]
        idx = np.sort(rng.choice(te, size=min(args.per_fold, len(te)), replace=False))
        x = X[idx]
        cls = z[f"s0_f{k}_test_logits"][np.searchsorted(te, idx) if np.all(np.diff(te) > 0)
                                        else [int(np.where(te == i)[0][0]) for i in idx]].argmax(1)
        a0 = ig_maps(model, x, cls, None, device=device)
        # 1. cascading randomisation
        per_stage, per_stage_nh = [], []
        for s in range(1, len(stages) + 1):
            ar = ig_maps(randomised(model, s, seed=k), x, cls, None, device=device)
            per_stage.append([spearman(a0[i], ar[i]) for i in range(len(x))])
            keep = [j for j in range(17) if j not in HIPS]
            per_stage_nh.append([spearman(a0[i][:, keep], ar[i][:, keep]) for i in range(len(x))])
        rand_corr.append(np.array(per_stage))
        rand_corr_nohip.append(np.array(per_stage_nh))
        # 2. deletion
        p0 = prob(model, x, cls, device)
        xt = np.stack([hide(x[i], top_mask(a0[i], FRAC)) for i in range(len(x))]).astype(np.float32)
        drops_top.append(p0 - prob(model, xt, cls, device))
        dr = []
        for _ in range(N_RANDOM):
            xr = np.stack([hide(x[i], random_mask(a0[i].shape, FRAC, rng)) for i in range(len(x))]).astype(np.float32)
            dr.append(p0 - prob(model, xr, cls, device))
        drops_rand.append(np.mean(dr, 0))
        # 3. baseline
        am = ig_maps(model, x, cls, mean_pose, device=device)
        hip_zero.append(a0[:, :, HIPS].sum((1, 2)))
        hip_mean.append(am[:, :, HIPS].sum((1, 2)))
        base_corr.append([spearman(a0[i], am[i]) for i in range(len(x))])
        print(f"fold {k}: {len(x)} clips, {time.time() - t0:.0f}s", flush=True)

    rc, rcn = np.concatenate(rand_corr, 1), np.concatenate(rand_corr_nohip, 1)
    dt, drn = np.concatenate(drops_top), np.concatenate(drops_rand)
    full = float(np.median(rc[-1]))
    rand_pass = full < RAND_BAR
    del_ratio = float(dt.mean() / drn.mean()) if drn.mean() > 0 else float("inf")
    del_pass = bool(dt.mean() > 0 and dt.mean() >= DEL_BAR * max(drn.mean(), 0))
    boot = np.random.default_rng(1)
    diffs = [float((dt - drn)[ix].mean()) for ix in (boot.integers(0, len(dt), len(dt)) for _ in range(2000))]
    diff_ci = [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]
    res = {"config": chosen, "input": kind, "clips": int(rc.shape[1]), "models": "seed 0, folds 0-4 (held-out players)",
           "randomisation": {"bar": f"median Spearman(trained, fully randomised) < {RAND_BAR}",
                             "stages": stages,
                             "median_spearman_by_stage": [round(float(np.median(r)), 3) for r in rc],
                             "median_spearman_by_stage_without_hips": [round(float(np.median(r)), 3) for r in rcn],
                             "fully_randomised": round(full, 3), "passes": bool(rand_pass)},
           "deletion": {"bar": f"top-{int(FRAC * 100)}% drop >= {DEL_BAR}x random drop (hidden cells interpolated)",
                        "mean_drop_top": round(float(dt.mean()), 4), "mean_drop_random": round(float(drn.mean()), 4),
                        "ratio": round(del_ratio, 2) if np.isfinite(del_ratio) else None, "passes": del_pass,
                        "paired_difference_ci95": diff_ci,
                        "note": "a pass with a CI that touches 0, or a near-zero random drop, is a weak pass"},
           "baseline_descriptive": {"hip_share_zero_baseline": round(float(np.concatenate(hip_zero).mean()), 4),
                                    "hip_share_mean_pose_baseline": round(float(np.concatenate(hip_mean).mean()), 4),
                                    "hip_share_if_uniform": round(2 / 17, 4),
                                    "median_spearman_zero_vs_mean_pose": round(float(np.median(np.concatenate(base_corr))), 3)},
           "gate": "heatmap localisation RUNS" if rand_pass and del_pass else
                   "heatmap localisation SKIPPED: use the targeted coach measures",
           "device": device, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "ig_sanity.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(range(len(stages) + 1), [1.0] + res["randomisation"]["median_spearman_by_stage"], marker="o",
            color="#2A62C9", label="all joints")
    ax.plot(range(len(stages) + 1), [1.0] + res["randomisation"]["median_spearman_by_stage_without_hips"],
            marker="o", color="#AEB8C2", label="without hips")
    ax.axhline(RAND_BAR, ls=":", color="#13202E")
    ax.set_xticks(range(len(stages) + 1), ["trained"] + stages, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("median Spearman vs trained map")
    ax.set_title("Heatmap after randomising layers from the top", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    figs = FIGURES / ("smoke" if args.smoke else "")
    figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs / "fig_ig_randomisation.png", dpi=150, bbox_inches="tight")
    print(json.dumps({k: res[k] for k in ("randomisation", "deletion", "baseline_descriptive", "gate")}, indent=1))


if __name__ == "__main__":
    main()
