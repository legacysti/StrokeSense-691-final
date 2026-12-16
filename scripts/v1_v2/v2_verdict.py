"""Score the locked v2 experiment from full-precision result files."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

def main():
    loso = json.loads((RESULTS / "run2_encoder_rtmpose_v2.json").read_text())
    court = pd.read_csv(RESULTS / "preds_court_rtmpose_v2.csv")
    stress = pd.read_csv(RESULTS / "stress_test_v2.csv")
    checks = json.loads((RESULTS / "stress_test_v2.json").read_text())
    folds = {(r["seed"], r["fold"]) for r in loso["runs"]}
    if folds != {(s, f) for s in range(3) for f in range(5)}:
        raise ValueError("Incomplete LOSO folds")
    ball = court[court.condition == "ball"]
    if len(ball) != 175 or checks["clips"] != 266 or checks["baseline_check"].get("pred_match") != 1:
        raise ValueError("Registered evaluation is incomplete")
    acc = stress.set_index(["kind", "amount"]).acc_all
    base = acc["none", 0]
    seven = [("pad", .5), ("pad", 1), ("hsquash", .9), ("hsquash", .8),
             ("hsquash", .6), ("rotate", 5), ("rotate", 10)]
    ten = seven + [("vsquash", s) for s in (.9, .8, .7)]
    bars = [
        ("H1", loso["summary"]["acc"]["mean"], ">=", .679),
        ("H2", loso["summary"]["skill_auc"]["mean"], ">=", .862),
        ("H3", (ball.stroke == ball.pred).sum(), ">=", 131),
        ("R1", (base - acc.loc[seven]).mean(), "<=", .022),
        ("R2", (base - acc.loc[ten]).max(), "<=", .05),
        ("S1", acc["pad", 2], ">=", .640),
        ("S2", acc["hsquash", .4], ">=", .621),
        ("S3", acc["rotate", 20], ">=", .471),
    ]
    gates = []
    for name, value, operator, threshold in bars:
        passed = value >= threshold if operator == ">=" else value <= threshold
        print(f"{name}  {value:.5f}  {operator} {threshold}  {'PASS' if passed else 'FAIL'}")
        if not name.startswith("S"):
            gates.append(passed)
    print("Decision:", "adopt v2 after Dec 3" if all(gates) else "retain v1")

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), sharey=True)
    for label, data in [("v1", pd.read_csv(RESULTS / "stress_test.csv")), ("v2", stress)]:
        baseline = data.loc[data.kind == "none", "acc_all"].item()
        for ax, (family, group) in zip(axes, data[data.kind != "none"].groupby("family", sort=False)):
            ticks = ["As filmed"] + [f"{x:g}" for x in group.amount]
            ax.plot(ticks, [baseline, *group.acc_all], "o-", label=label)
            ax.set_title(family)
            ax.tick_params(axis="x", rotation=40)
            ax.set_ylim(0, 1)
    axes[0].set_ylabel("Stroke accuracy")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig_stress_v1_v2.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
