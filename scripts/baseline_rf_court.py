"""Baseline comparison for the final run: the v1 random forest, re-run on the final-run protocol and scored on court.

    cd "D:\\UH\\691\\final run"
    python scripts\\baseline_rf_court.py          # CPU only, ~5 min

Added 2026-12-07 for the submission (descriptive, Tier A: the court clips have been seen before; this never
replaces the encoder's 0.743). Nothing here was tuned: the RF is the v1 baseline unchanged
(strokesense.models.baseline_rf: 195 joint-angle summary features, 500 trees, min_samples_leaf 2, balanced).

Lab   THETIS 5-fold leave-players-out x the final run's 5 seeds (same folds as results/lab/A_hip.json),
      paired against the encoder run for run.
Court 5 RFs (seeds 0-4) trained on all 1,980 THETIS clips, probabilities averaged (same as the encoder
      ensemble), scored once on the 366 analysed court clips; plus the trivial baselines (uniform guess,
      most frequent court stroke) and a paired comparison with the encoder on the same clips.
Writes results/baseline/rf_baseline.json, results/baseline/preds_court_rf.csv, figures/fig_baseline_court.png.
Resumable: each fold / seed is cached under results/baseline/cache/; --max-seconds stops cleanly (exit 3) so a
time-limited shell can call it repeatedly. A normal run just finishes in one go.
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
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402

from finalrun.paths import FIGURES, KP, MANIFEST_COURT, MANIFEST_THETIS, RESULTS  # noqa: E402
from strokesense.constants import STROKES  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.data.splits import loso_folds  # noqa: E402
from strokesense.models.baseline_rf import features, make_rf  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 2000


def boot_ci(ok: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def mcnemar(a_ok: np.ndarray, b_ok: np.ndarray) -> dict:
    """Exact McNemar on paired correctness: a right/b wrong vs a wrong/b right."""
    a_only, b_only = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"encoder_only_right": a_only, "rf_only_right": b_only, "p_exact": round(float(p), 6)}


class OutOfTime(Exception):
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=0, help="stop cleanly after this long (0 = no limit)")
    args = ap.parse_args()
    t0 = time.time()
    out_dir = RESULTS / "baseline"
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    smap = {s: i for i, s in enumerate(STROKES)}

    def check_time() -> None:
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            raise OutOfTime

    # ---------- lab: THETIS 5-fold by player x 5 seeds, paired with the encoder ----------
    th = pd.read_csv(MANIFEST_THETIS)
    fcache = cache / "thetis_features.npz"
    if fcache.exists():
        Ft = np.load(fcache)["F"]
        mt = pd.read_csv(cache / "thetis_meta.csv")
    else:
        Xt, mt = build_arrays(th, KP, "rtmpose")
        Ft = features(Xt)
        np.savez_compressed(fcache, F=Ft)
        mt.to_csv(cache / "thetis_meta.csv", index=False)
    yt = mt["stroke"].map(smap).to_numpy()
    kt = mt["skill"].astype(int).to_numpy()
    enc = {(r["seed"], r["fold"]): r for r in json.loads((RESULTS / "lab" / "A_hip.json").read_text())["runs"]}

    runs = []
    for seed in SEEDS:
        for k, (tr, te) in enumerate(loso_folds(mt, seed=seed)):
            e = enc[(seed, k)]
            cf = cache / f"lab_s{seed}_f{k}.json"
            if cf.exists():
                runs.append(json.loads(cf.read_text()))
                continue
            check_time()
            pred = make_rf(seed).fit(Ft[tr], yt[tr]).predict(Ft[te])
            sk = make_rf(seed).fit(Ft[tr], kt[tr]).predict_proba(Ft[te])[:, 1]
            if e["n_test"] != len(te):
                raise AssertionError(f"fold mismatch with A_hip.json at seed {seed} fold {k}")
            runs.append({"seed": seed, "fold": k, "n_test": int(len(te)),
                         "acc": accuracy_score(yt[te], pred), "macro_f1": f1_score(yt[te], pred, average="macro"),
                         "skill_auc": roc_auc_score(kt[te], sk),
                         "encoder_acc": e["acc"], "encoder_macro_f1": e["macro_f1"], "encoder_skill_auc": e["skill_auc"]})
            cf.write_text(json.dumps(runs[-1]))
            print(f"lab seed {seed} fold {k}: RF {runs[-1]['acc']:.3f} vs encoder {e['acc']:.3f}", flush=True)
    df = pd.DataFrame(runs)
    lab = {}
    for m in ["acc", "macro_f1", "skill_auc"]:
        d = df[f"encoder_{m}"] - df[m]
        lab[m] = {"rf_mean": round(float(df[m].mean()), 4), "encoder_mean": round(float(df[f"encoder_{m}"].mean()), 4),
                  "encoder_minus_rf": round(float(d.mean()), 4), "encoder_wins": f"{int((d > 0).sum())}/{len(d)}"}

    # ---------- court: 5 RFs on all THETIS, averaged, one pass ----------
    cm = pd.read_csv(MANIFEST_COURT)
    cm = cm[cm.status == "good"].reset_index(drop=True)
    Xc, mc = build_arrays(cm, KP, "rtmpose")
    Fc = features(Xc)
    P = np.zeros((len(mc), len(STROKES)))
    S = np.zeros(len(mc))
    per_model = {}
    for seed in SEEDS:
        cs = cache / f"court_s{seed}.npz"
        if cs.exists():
            z = np.load(cs)
            p, s_ = z["p"], z["s"]
        else:
            check_time()
            clf = make_rf(seed).fit(Ft, yt)
            p = np.zeros((len(mc), len(STROKES)))
            p[:, clf.classes_] = clf.predict_proba(Fc)
            s_ = make_rf(seed).fit(Ft, kt).predict_proba(Fc)[:, 1]
            np.savez_compressed(cs, p=p, s=s_)
        P += p / len(SEEDS)
        S += s_ / len(SEEDS)
        pm = np.array([STROKES[i] for i in p.argmax(1)])
        per_model[seed] = {c: round(float((pm[mc.condition == c] == mc.stroke[mc.condition == c]).mean()), 4)
                           for c in ["ball", "shadow", "fault"]}
        print(f"court RF seed {seed}: {per_model[seed]}", flush=True)
    mc["rf_pred"] = [STROKES[i] for i in P.argmax(1)]
    mc["rf_top1"] = P.max(1)
    mc["rf_style"] = S

    encp = pd.read_csv(RESULTS / "court" / "preds_court_final.csv")[["clip_id", "pred", "style_score"]]
    mc = mc.merge(encp.rename(columns={"pred": "enc_pred", "style_score": "enc_style"}), on="clip_id", how="left")
    if mc.enc_pred.isna().any():
        raise AssertionError("court clips missing from preds_court_final.csv")

    court = {}
    for c in ["ball", "shadow", "fault"]:
        g = mc[mc.condition == c]
        labs = sorted(g.stroke.unique())  # macro-F1 over the strokes filmed in this condition (as court_final.py)
        rf_ok = (g.rf_pred == g.stroke).to_numpy()
        en_ok = (g.enc_pred == g.stroke).to_numpy()
        court[c] = {
            "n": int(len(g)),
            "uniform_guess_12": round(1 / 12, 4),
            "most_frequent_stroke": {"stroke": g.stroke.value_counts().index[0],
                                     "acc": round(float(g.stroke.value_counts().iloc[0] / len(g)), 4),
                                     "note": "chosen with the test labels, so an upper bound for a constant guess"},
            "rf_ensemble": {"acc": round(float(rf_ok.mean()), 4), "acc_ci95": boot_ci(rf_ok),
                            "macro_f1": round(float(f1_score(g.stroke, g.rf_pred, labels=labs, average="macro")), 4),
                            "per_model_mean_sd": [round(float(np.mean([per_model[s][c] for s in SEEDS])), 4),
                                                  round(float(np.std([per_model[s][c] for s in SEEDS], ddof=1)), 4)],
                            "per_class_recall": {s: round(float((gg.rf_pred == s).mean()), 3)
                                                 for s, gg in g.groupby("stroke")}},
            "encoder_ensemble": {"acc": round(float(en_ok.mean()), 4), "acc_ci95": boot_ci(en_ok),
                                 "macro_f1": round(float(f1_score(g.stroke, g.enc_pred, labels=labs, average="macro")), 4)},
            "paired": mcnemar(en_ok, rf_ok),
        }
        print(f"court {c}: RF {court[c]['rf_ensemble']['acc']:.3f}  encoder {court[c]['encoder_ensemble']['acc']:.3f}  "
              f"{court[c]['paired']}", flush=True)

    def style_aurocs(col: str) -> dict:
        pb = mc[(mc.level == "pro") & (mc.condition == "ball")][col]
        sb = mc[(mc.level == "semipro") & (mc.condition == "ball")][col]
        fa = mc[mc.condition == "fault"][col]
        lab_ = lambda a, b: round(float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])), 4)
        return {"pro_ball_vs_faults": lab_(pb, fa), "pro_vs_semipro_ball": lab_(pb, sb)}

    style = {"rf": style_aurocs("rf_style"), "encoder": style_aurocs("enc_style")}

    out = {"script": "scripts/baseline_rf_court.py", "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "tier": "A (descriptive; court clips seen before; does not replace the locked encoder result)",
           "rf": "strokesense.models.baseline_rf (v1 baseline, unchanged, untuned)", "seeds": SEEDS,
           "lab_thetis_5fold_by_player": lab, "lab_runs": runs,
           "court": court, "court_rf_per_model": per_model, "style_auroc": style,
           "minutes_last_call": round((time.time() - t0) / 60, 1)}
    (out_dir / "rf_baseline.json").write_text(json.dumps(out, indent=2))
    mc[["clip_id", "subject", "level", "condition", "fault", "stroke", "rf_pred", "rf_top1", "rf_style",
        "enc_pred", "enc_style"]].to_csv(out_dir / "preds_court_rf.csv", index=False)

    # ---------- figure ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = ["ball", "shadow", "fault"]
    series = [("Uniform guess (1/12)", [court[c]["uniform_guess_12"] for c in conds], "#c9c9c9"),
              ("Most frequent stroke", [court[c]["most_frequent_stroke"]["acc"] for c in conds], "#9a9a9a"),
              ("Random forest (5 seeds)", [court[c]["rf_ensemble"]["acc"] for c in conds], "#f47230"),
              ("1D-CNN encoder (5 seeds)", [court[c]["encoder_ensemble"]["acc"] for c in conds], "#257de0")]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    w = 0.2
    x = np.arange(len(conds))
    for i, (name, vals, col) in enumerate(series):
        b = ax.bar(x + (i - 1.5) * w, vals, w, label=name, color=col)
        ax.bar_label(b, fmt="%.2f", fontsize=7, color="#191919", padding=1)
    for i, c in enumerate(conds):
        for j, key in [(2, "rf_ensemble"), (3, "encoder_ensemble")]:
            lo, hi = court[c][key]["acc_ci95"]
            ax.errorbar(x[i] + (j - 1.5) * w, court[c][key]["acc"], yerr=[[court[c][key]["acc"] - lo], [hi - court[c][key]["acc"]]],
                        fmt="none", ecolor="#191919", elinewidth=0.8, capsize=2)
    ax.set_xticks(x, [f"Court {c}\n(n = {court[c]['n']})" for c in conds])
    ax.set_ylabel("stroke accuracy", color="#666666")
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color="#e7e7e7")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title("Court stroke accuracy: encoder vs baselines (trained on THETIS only)", fontsize=10, color="#191919")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig_baseline_court.png")
    print(f"wrote {out_dir / 'rf_baseline.json'} (last call {out['minutes_last_call']} min)")


if __name__ == "__main__":
    try:
        main()
    except OutOfTime:
        print("time budget reached; run again to continue (progress is cached)")
        sys.exit(3)
