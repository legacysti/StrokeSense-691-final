"""Report figures for StrokeSense (reads result JSONs only; no raw video)."""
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


# ---- Fig 1: THETIS confusion matrix, run 2 (RTMPose), summed over 3 seeds x 5 folds, row-normalised
r2 = json.load(open(RES / "run2_encoder_rtmpose.json"))
labels = r2["confusion"]["labels"]
M = np.array(r2["confusion"]["matrix"], float)
R = M / M.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(R, cmap=SEQ, vmin=0, vmax=1)
for i in range(len(labels)):
    for j in range(len(labels)):
        v = R[i, j]
        if v >= 0.05:
            ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 1 else "1.0", ha="center", va="center",
                    fontsize=7.5, color="white" if v > 0.55 else INK)
ax.set_xticks(range(len(labels)), [NAMES[l] for l in labels], rotation=45, ha="right")
ax.set_yticks(range(len(labels)), [NAMES[l] for l in labels])
ax.set_xlabel("predicted stroke")
ax.set_ylabel("true stroke")
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("share of true-class clips (row-normalised)", color=INK2)
cb.outline.set_visible(False)
ax.set_title("THETIS held-out subjects: 1D-CNN encoder (RTMPose)\n"
             "5-fold leave-subjects-out x 3 seeds, 5,940 test predictions", loc="left", fontsize=10.5)
fig.savefig(OUT / "fig_thetis_confusion.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---- Fig 2: per-class accuracy, lab (9 filmed strokes) vs court shadow vs court ball (ensemble)
r3 = json.load(open(RES / "run3_court_rtmpose.json"))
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
ax.set_title("Lab vs court accuracy per stroke\n(court = 3-model ensemble, RTMPose; court n = shadow / ball)",
             loc="left", fontsize=10.5, pad=58)
fig.savefig(OUT / "fig_lab_vs_court_per_class.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---- Fig 3: gold-set PCK@0.1 by estimator x domain, with intra-rater ceiling
g = json.load(open(RES / "gold_scores.json"))
ests = [("rtmpose", "RTMPose-m"), ("vitpose", "ViTPose-B"), ("mediapipe", "MediaPipe BlazePose")]
x = np.arange(len(ests))
w = 0.36
fig, ax = plt.subplots(figsize=(6.8, 4.0))
for k, (dom, name) in enumerate([("thetis", "THETIS frames (n = 50)"), ("court", "Court frames (n = 50)")]):
    vals = [g["pck"][e][dom] for e, _ in ests]
    bars = ax.bar(x + (k - 0.5) * w, vals, w - 0.03, color=CAT[k], label=name)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.03, f"{v:.3f}", ha="center", va="top",
                fontsize=8.5, color="white", fontweight="bold")
ceil = g["intra_rater"]["pck_self"]
ax.axhline(ceil, color=INK2, lw=1, ls="--")
ax.text(-0.45, ceil + 0.015, f"labeller self-agreement (repeat frames) {ceil:.3f}", ha="left", fontsize=8, color=INK2)
ax.set_xticks(x, [n for _, n in ests])
ax.set_ylim(0, 1.05)
ax.set_ylabel("PCK@0.1 (torso-normalised)")
style(ax)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=8.5)
ax.set_title("Hand-labelled gold set: pose accuracy is higher on court than on THETIS",
             loc="left", fontsize=10.5, pad=26)
fig.savefig(OUT / "fig_gold_pck.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("ok")
