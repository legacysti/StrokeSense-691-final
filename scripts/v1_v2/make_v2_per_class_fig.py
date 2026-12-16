"""Lab vs court per-class figure for model v2 (same code as Fig 2 in make_report_figs.py, v2 result files).

    python scripts/make_v2_per_class_fig.py results figures
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RES = Path(sys.argv[1])          # results dir
OUT = Path(sys.argv[2])          # figures out dir
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#bbbbbb"})

NAMES = {"backhand": "Backhand", "backhand2h": "Two-handed BH", "bslice": "Backhand slice",
         "bvolley": "Backhand volley", "foreflat": "Forehand flat", "foreopen": "Forehand open",
         "fslice": "Forehand slice", "fvolley": "Forehand volley", "serflat": "Flat serve",
         "serkick": "Kick serve", "serslice": "Slice serve", "smash": "Smash"}


def style(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


r2 = json.load(open(RES / "run2_encoder_rtmpose_v2.json"))
# ---- Fig 2: per-class accuracy, lab (9 filmed strokes) vs court shadow vs court ball (ensemble)
r3 = json.load(open(RES / "run3_court_rtmpose_v2.json"))
nine = ["backhand", "backhand2h", "bslice", "bvolley", "foreflat", "foreopen", "fslice", "fvolley", "serflat"]
lab = [r2["per_class_recall"][c] for c in nine]
sh = [r3["by_condition"]["shadow"]["per_class_recall"][c] for c in nine]
ba = [r3["by_condition"]["ball"]["per_class_recall"][c] for c in nine]
n_sh = [int(sum(r)) for r in r3["by_condition"]["shadow"]["confusion"]["matrix"]]
n_ba = [int(sum(r)) for r in r3["by_condition"]["ball"]["confusion"]["matrix"]]
y = np.arange(len(nine))[::-1]
h = 0.27
fig, ax = plt.subplots(figsize=(8, 7.2))
series = [(lab, "THETIS held-out (lab; n = 495 per stroke)"),
          (sh, "Court shadow swings"), (ba, "Court real-ball swings")]
for k, (vals, name) in enumerate(series):
    bars = ax.barh(y + (1 - k) * h, vals, h - 0.03, color=CAT[k], label=name)
    for b, v in zip(bars, vals):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(y, [f"{NAMES[c]}\n(court n = {s} / {b})" for c, s, b in zip(nine, n_sh, n_ba)], fontsize=8.5)
ax.set_xlim(0, 1.1)
ax.set_xlabel("per-class accuracy (recall)")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=1, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
ax.set_title("Lab vs court accuracy per stroke\n(model v2; court = 3-model ensemble, RTMPose; court n = shadow / ball)",
             loc="left", fontsize=10.5, pad=58)
fig.savefig(OUT / "fig_lab_vs_court_per_class_v2.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

