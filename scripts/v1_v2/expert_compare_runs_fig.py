"""One figure comparing the three expert-comparison runs (locked, addendum 1, addendum 2). Reads results only.

    python scripts/expert_compare_runs_fig.py   -> figures/fig_expert_runs.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUNS = [("locked\n(prereg)", ""), ("addendum 1\n(sound-checked\ndetector)", "_D2"), ("addendum 2\n(post-hoc v2)", "_v2")]
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)


R = [json.loads(Path(f"results/expert_compare{s}.json").read_text()) for _, s in RUNS]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1, 1.5]})
x = np.arange(len(RUNS))
hits = [r["test_A"]["hits"] for r in R]
bars = a1.bar(x, hits, 0.55, color=[CAT[0] if r["test_A"]["PASS"] else "#9dc8f7" for r in R])
for b, h, r in zip(bars, hits, R):
    a1.text(b.get_x() + b.get_width() / 2, h + 0.2, f"{h}/18 {'PASS' if r['test_A']['PASS'] else 'FAIL'}",
            ha="center", color=INK, fontsize=10)
a1.axhline(13, color=INK, linewidth=1, linestyle=(0, (4, 3)))
a1.text(2.45, 13.3, "pass bar 13", color=INK, fontsize=9, ha="left", va="bottom")
a1.axhline(9, color=INK2, linewidth=1, linestyle=":")
a1.text(2.45, 9.3, "heatmap 9", color=INK2, fontsize=9, ha="left", va="bottom")
a1.set_xticks(x, [n for n, _ in RUNS]); a1.set_ylim(0, 19); a1.set_xlim(-0.5, 3.35); a1.set_ylabel("cases localised (of 18)", color=INK2)
a1.set_title("Test A: generic deviation map", loc="left", color=INK, fontsize=11)
style(a1)

meas = [("shoulder_turn", "shoulders reach\nside-on"), ("follow_through", "follow-through\nlength"),
        ("turn_past_side_on", "turn past\nside-on\n(exploratory)"), ("contact_height", "serve contact\nheight")]
w = 0.26
for k, (_, sfx) in enumerate(RUNS):
    vals = [R[k]["test_B"].get(m, {}).get("auc", np.nan) for m, _ in meas]
    pos = np.arange(len(meas)) + (k - 1) * (w + 0.02)
    a2.bar(pos, vals, w, color=CAT[k], label=RUNS[k][0].replace("\n", " "))
a2.axhline(0.75, color=INK, linewidth=1, linestyle=(0, (4, 3)))
a2.text(3.45, 0.76, "bar 0.75", color=INK, fontsize=9, ha="right")
a2.axhline(0.5, color=INK2, linewidth=1, linestyle=":")
a2.text(3.45, 0.51, "coin flip", color=INK2, fontsize=9, ha="right")
a2.set_xticks(np.arange(len(meas)), [l for _, l in meas]); a2.set_ylim(0, 1.0)
a2.set_ylabel("AUC: fault vs normal swings", color=INK2)
a2.set_title("Test B: targeted coach measures", loc="left", color=INK, fontsize=11)
a2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
style(a2)
fig.suptitle("Same data, three contact definitions: the targeted measures hold, the generic map does not",
             color=INK, fontsize=12, x=0.01, ha="left", y=1.04)
fig.savefig("figures/fig_expert_runs.png", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote figures/fig_expert_runs.png")
