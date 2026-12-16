"""Apply the pre-registered Stage 1 rules to finished lab runs (PRD §6). No torch needed.

    python scripts\\lab_decide.py ablation         # -> results/lab/ablation_decision.json
    python scripts\\lab_decide.py learning_curve   # -> results/lab/learning_curve.json + figures/fig_learning_curve.png
Add --smoke to read results/smoke instead.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import pandas as pd  # noqa: E402

from finalrun.lab import ablation_decision, learning_curve_decision  # noqa: E402
from finalrun.paths import FIGURES, RESULTS  # noqa: E402

INPUT_OF = {"A_hip": "hip", "B_shoulder": "shoulder", "C_upper": "upper"}


def load(out: Path, name: str) -> dict:
    p = out / f"{name}.json"
    if not p.exists():
        sys.exit(f"missing {p}: run `python scripts/lab_runs.py ...` first")
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ablation", "learning_curve"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = RESULTS / ("smoke" if args.smoke else "lab")

    if args.stage == "ablation":
        res = {n: load(out, n) for n in ["A_hip", "B_shoulder", "C_upper", "A_hip_noaug"]}
        runs = {n: pd.DataFrame(r["runs"]) for n, r in res.items()}
        d = ablation_decision(runs, "A_hip", ["B_shoulder", "C_upper"])
        d["chosen_input"] = INPUT_OF[d["chosen"]]
        d["summaries"] = {n: r["summary"] for n, r in res.items()}
        aug = ablation_decision(runs, "A_hip_noaug", ["A_hip"])["candidates"]["A_hip"]
        d["augmentation_vs_none"] = {"descriptive_only": True, **aug,
                                     "skill_auc_change": round(res["A_hip"]["summary"]["skill_auc"]["mean"]
                                                               - res["A_hip_noaug"]["summary"]["skill_auc"]["mean"], 4)}
        (out / "ablation_decision.json").write_text(json.dumps(d, indent=2))
        for c, v in d["candidates"].items():
            print(f"{c}: gain {v['mean_gain']:+.3f}, wins {v['wins']}/{v['pairs']} -> "
                  f"{'PASSES' if v['passes'] else 'does not pass'}")
        print(f"augmentation vs none (descriptive): gain {aug['mean_gain']:+.3f}, wins {aug['wins']}/{aug['pairs']}")
        print(f"chosen input: {d['chosen_input']} ({d['chosen']})")
    else:
        dec = json.loads((out / "ablation_decision.json").read_text())
        full = load(out, dec["chosen"])
        acc = {1.0: full["summary"]["acc"]["mean"]}
        for n, f in [("LC_25", 0.25), ("LC_50", 0.5), ("LC_75", 0.75)]:
            acc[f] = load(out, n)["summary"]["acc"]["mean"]
        d = learning_curve_decision(acc)
        d["full_config"] = dec["chosen"]
        (out / "learning_curve.json").write_text(json.dumps(d, indent=2))
        print(json.dumps(d, indent=1))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fr = sorted(acc)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot([100 * f for f in fr], [acc[f] for f in fr], marker="o", color="#2A62C9")
        ax.set_xlabel("share of training players used (%)")
        ax.set_ylabel("THETIS held-out accuracy")
        ax.set_title(f"Learning curve: {d['verdict']} (75 -> 100%: {100 * d['gain_75_to_100']:+.1f} pts)",
                     fontsize=10, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        figs = FIGURES / ("smoke" if args.smoke else "")
        figs.mkdir(parents=True, exist_ok=True)
        fig.savefig(figs / "fig_learning_curve.png", dpi=150, bbox_inches="tight")
        print(f"wrote {figs / 'fig_learning_curve.png'}")


if __name__ == "__main__":
    main()
