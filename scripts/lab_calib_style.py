"""Stage 1e (style-score variance) and 1f (calibration + the "uncertain" cut-off), PRD §5 / §6.

    cd "D:\\UH\\691\\final run"
    python scripts\\lab_calib_style.py          # needs results/lab/<chosen>_logits.npz and _preds.csv

numpy only: reads the saved lab outputs, trains nothing. Uses the config chosen by the ablation rule.

Calibration: for every seed x fold model, a temperature is fitted on its own VALIDATION players (never its
test players) and applied to its test predictions. Every THETIS clip is a test clip once per seed, each time
for a model that never saw that player, so averaging its 5 calibrated predictions gives a held-out
5-model ensemble, like the court ensemble. The "uncertain" cut-off is set on that ensemble by the
pre-registered decile rule.
Style variance: ICC(1) of the (5-seed mean) style score by player (bar: > 0.5 = player-level).
Writes results/lab/calibration.json, results/lab/style_variance.json, figures/fig_reliability.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from finalrun.calib import (auroc, decile_cutoff, decile_table, ece, fit_temperature, icc1,  # noqa: E402
                            icc1_boot, softmax)
from finalrun.paths import FIGURES, MANIFEST_THETIS, RESULTS  # noqa: E402
from strokesense.constants import STROKES  # noqa: E402

ICC_BAR = 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = RESULTS / ("smoke" if args.smoke else "lab")
    chosen = json.loads((out / "ablation_decision.json").read_text())["chosen"]
    y_all = pd.read_csv(MANIFEST_THETIS).stroke.map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    z = np.load(out / f"{chosen}_logits.npz")
    keys = sorted({k.rsplit("_test_idx", 1)[0] for k in z.files if k.endswith("_test_idx")})
    seeds = sorted({int(k.split("_")[0][1:]) for k in keys})

    n, K = len(y_all), len(STROKES)
    raw = np.full((len(seeds), n, K), np.nan)
    cal = np.full((len(seeds), n, K), np.nan)
    temps = []
    for key in keys:
        s = seeds.index(int(key.split("_")[0][1:]))
        te, vi = z[f"{key}_test_idx"], z[f"{key}_val_idx"]
        t = fit_temperature(z[f"{key}_val_logits"], y_all[vi])
        temps.append({"model": key, "temperature": round(t, 3)})
        raw[s, te] = softmax(z[f"{key}_test_logits"])
        cal[s, te] = softmax(z[f"{key}_test_logits"], t)
    assert not np.isnan(raw).any(), "every clip must be a test clip once per seed"

    def block(p: np.ndarray) -> dict:
        conf, correct = p.max(-1), p.argmax(-1) == y_all
        return {"acc": round(float(correct.mean()), 4), "ece": round(ece(conf, correct), 4),
                "mean_conf": round(float(conf.mean()), 4),
                "error_detection_auroc": round(auroc(conf, correct.astype(int)), 4)}

    single_raw = {k: float(np.mean([block(raw[s])[k] for s in range(len(seeds))])) for k in ("acc", "ece", "mean_conf")}
    single_cal = {k: float(np.mean([block(cal[s])[k] for s in range(len(seeds))])) for k in ("acc", "ece", "mean_conf")}
    ens_raw, ens_cal = raw.mean(0), cal.mean(0)
    conf, correct = ens_cal.max(-1), ens_cal.argmax(-1) == y_all
    cut = decile_cutoff(conf, correct)
    table = decile_table(conf, correct)
    res = {"config": chosen, "seeds": len(seeds), "clips": int(n),
           "temperatures": {"median": round(float(np.median([t["temperature"] for t in temps])), 3),
                            "min": min(t["temperature"] for t in temps), "max": max(t["temperature"] for t in temps),
                            "per_model": temps},
           "single_model_mean_over_seeds": {"raw": {k: round(v, 4) for k, v in single_raw.items()},
                                            "calibrated": {k: round(v, 4) for k, v in single_cal.items()}},
           "ensemble_5": {"raw": block(ens_raw), "calibrated": block(ens_cal)},
           "uncertain_cutoff": {"rule": "upper edge of the highest-confidence decile with accuracy < 0.5 "
                                        "(calibrated 5-model ensemble, THETIS held-out players)",
                                "value": None if cut is None else round(cut, 4),
                                "share_below": None if cut is None else round(float((conf <= cut).mean()), 4),
                                "acc_below": None if cut is None else round(float(correct[conf <= cut].mean()), 4),
                                "acc_above": None if cut is None or not (conf > cut).any()
                                else round(float(correct[conf > cut].mean()), 4)},
           "deciles": table.round(4).to_dict("records")}
    rc, rok = ens_raw.max(-1), ens_raw.argmax(-1) == y_all
    rcut = decile_cutoff(rc, rok)
    res["uncertain_cutoff_raw_ensemble"] = {
        "rule": "same decile rule on the raw (uncalibrated) 5-model ensemble",
        "status": "LOCKED choice (mo, 2026-12-01 09:57): declared deviation from PRD 1f",
        "value": None if rcut is None else round(rcut, 4),
        "share_below": None if rcut is None else round(float((rc <= rcut).mean()), 4),
        "acc_below": None if rcut is None else round(float(rok[rc <= rcut].mean()), 4),
        "acc_above": None if rcut is None or not (rc > rcut).any() else round(float(rok[rc > rcut].mean()), 4)}
    res["deciles_raw_ensemble"] = decile_table(rc, rok).round(4).to_dict("records")
    (out / "calibration.json").write_text(json.dumps(res, indent=2))

    # style variance (1e)
    p = pd.read_csv(out / f"{chosen}_preds.csv")
    per_clip = p.groupby(["clip_id", "subject"], as_index=False).agg(score=("skill_score", "mean"), skill=("skill", "first"))
    style = {"config": chosen, "clips": int(len(per_clip)), "players": int(per_clip.subject.nunique()),
             "bar": ICC_BAR, "score": "5-seed mean style score per clip (held-out players)",
             "icc_all": round(icc1(per_clip.score.to_numpy(), per_clip.subject.to_numpy()), 4),
             "icc_all_ci95": [round(v, 4) for v in icc1_boot(per_clip.score.to_numpy(), per_clip.subject.to_numpy())]}
    style["verdict"] = "player-level" if style["icc_all"] > ICC_BAR else "shot-level signal"
    for lvl, name in [(0, "beginners"), (1, "experts")]:
        g = per_clip[per_clip.skill == lvl]
        style[f"icc_within_{name}"] = round(icc1(g.score.to_numpy(), g.subject.to_numpy()), 4)
    style["note"] = ("Skill labels are per player, so some player-level consistency is built in. The within-group "
                     "ICCs (descriptive) ask whether the score separates players even inside one label.")
    (out / "style_variance.json").write_text(json.dumps(style, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for p_, lab, col in [(ens_raw, "raw", "#AEB8C2"), (ens_cal, "calibrated", "#2A62C9")]:
        c, ok = p_.max(-1), p_.argmax(-1) == y_all
        b = np.clip(np.digitize(c, np.linspace(0, 1, 11)[1:-1]), 0, 9)
        xs = [c[b == i].mean() for i in range(10) if (b == i).sum() >= 10]
        ys = [ok[b == i].mean() for i in range(10) if (b == i).sum() >= 10]
        ax.plot(xs, ys, marker="o", color=col, label=f"{lab} (ECE {ece(c, ok):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="#5A636E")
    if cut is not None:
        ax.axvline(cut, color="#13202E", lw=1)
        ax.text(cut + 0.01, 0.05, f"uncertain below {cut:.2f}", fontsize=8)
    ax.set_xlabel("ensemble top-1 confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("THETIS held-out players, 5-model ensemble", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    figs = FIGURES / ("smoke" if args.smoke else "")
    figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs / "fig_reliability.png", dpi=150, bbox_inches="tight")

    show = {k: res[k] for k in ("single_model_mean_over_seeds", "ensemble_5", "uncertain_cutoff",
                                "uncertain_cutoff_raw_ensemble")}
    show["temperatures"] = {k: v for k, v in res["temperatures"].items() if k != "per_model"}
    print(json.dumps(show, indent=1))
    print(json.dumps({k: v for k, v in style.items() if k != "note"}, indent=1))


if __name__ == "__main__":
    main()
