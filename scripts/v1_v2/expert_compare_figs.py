"""Figures for the expert comparison (reads results only).

    python scripts/expert_compare_figs.py
-> figures/fig_expert_vs_ig.png, figures/fig_expert_shoulder_turn.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
FAULT_LABEL = {"no_unit_turn": "no unit turn", "late_contact": "late contact",
               "short_follow_through": "short follow-through"}
STROKE_LABEL = {"foreflat": "Flat forehand", "backhand2h": "Two-handed backhand", "serflat": "Flat serve"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contact", default="D0", help="D0 = locked prereg, D2 = addendum 1")
    sfx = "" if ap.parse_args().contact == "D0" else "_" + ap.parse_args().contact
    res, fig_dir = Path("results"), Path("figures")
    r = json.loads((res / f"expert_compare{sfx}.json").read_text())
    ig = pd.DataFrame(json.loads((res / "rq4_attribution.json").read_text())["skill_head_fault_vs_normal"])
    ig["hit"] = ig.share_fault > ig.share_normal
    dtw = pd.DataFrame(r["test_A"]["cases"])
    order = list(FAULT_LABEL)

    # 1) hits per fault type: network heatmap (IG) vs expert comparison, same 18 cases, same rule
    a = ig.groupby("fault").hit.sum().reindex(order)
    b = dtw.groupby("fault").hit.sum().reindex(order)
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    x = np.arange(len(order)); w = 0.36
    for off, vals, col, lab in ((-w / 2 - 0.01, a, CAT[0], f"network heatmap (IG): {int(a.sum())}/18"),
                                (w / 2 + 0.01, b, CAT[1], f"expert comparison (DTW): {int(b.sum())}/18")):
        bars = ax.bar(x + off, vals, w, color=col, label=lab)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.08, f"{int(v)}/6", ha="center", va="bottom",
                    fontsize=10, color=INK)
    ax.axhline(3, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(order) - 0.45, 3.08, "coin flip (3/6)", color=INK2, fontsize=9, ha="right", va="bottom")
    ax.set_xticks(x, [FAULT_LABEL[f] for f in order])
    ax.set_ylim(0, 6.9); ax.set_yticks(range(0, 7))
    ax.set_ylabel("cases where the method points\nat the faulted body part + phase", color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    style(ax)
    ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Which method finds the acted fault? (court, 3 strokes x 2 players per fault type"
                 + (", audio-checked contact)" if sfx else ")"),
                 color=INK, fontsize=11, loc="left")
    fig.savefig(fig_dir / f"fig_expert_vs_ig{sfx}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2) shoulder turn: normal vs no-unit-turn, per player x stroke, against the THETIS expert range
    cl = pd.read_csv(res / f"expert_compare_clips{sfx}.csv")
    ref = np.load(res / f"expert_reference_rtmpose{sfx}.npz")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, ["foreflat", "backhand2h", "serflat"]):
        e = ref[f"shoulder_turn_{s}"]
        lo, hi = np.percentile(e, [10, 90])
        ax.axhspan(lo, hi, color="#cce3fd", zorder=0)
        ax.axhline(np.median(e), color="#2370cd", linewidth=1.5, zorder=1)
        pos = 0
        ticks, labels = [], []
        for p in ["P1", "P2"]:
            for k, (cond, col, lab) in enumerate((("ball", CAT[0], "normal"), ("fault", CAT[1], "no unit turn"))):
                g = cl[(cl.stroke == s) & (cl.subject == p) & (cl.condition == cond) &
                       ((cl.fault == "none") if cond == "ball" else (cl.fault == "no_unit_turn"))]
                ax.scatter(pos + rng.uniform(-0.12, 0.12, len(g)), g.shoulder_turn, s=34, color=col,
                           edgecolor="white", linewidths=0.8, zorder=3, label=lab if (p == "P1" and s == "foreflat") else None)
                ticks.append(pos); labels.append(f"{p}\n{'normal' if cond == 'ball' else 'no turn'}")
                pos += 1
            pos += 0.6
        ax.set_xticks(ticks, labels, fontsize=9)
        ax.set_title(STROKE_LABEL[s], color=INK, fontsize=11, loc="left")
        style(ax)
    axes[0].set_ylabel("narrowest shoulder width in prep\n(torso lengths; lower = more turned)", color=INK2)
    axes[-1].text(1.02, 0.5, "shaded: middle 80% of\nTHETIS experts\nline: expert median",
                  transform=axes[-1].transAxes, color=INK2, fontsize=9, va="center")
    fig.legend(frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(0.995, 1.04), ncol=2)
    fig.suptitle("Shoulder turn before the swing, measured from 2D pose (front camera)",
                 color=INK, fontsize=12, x=0.01, y=1.03, ha="left")
    fig.savefig(fig_dir / f"fig_expert_shoulder_turn{sfx}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote figures/fig_expert_vs_ig{sfx}.png, figures/fig_expert_shoulder_turn{sfx}.png")


if __name__ == "__main__":
    main()
