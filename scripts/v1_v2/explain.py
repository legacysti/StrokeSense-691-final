"""RQ4: which joints and swing phases drive the predictions, and do they match coaching cues?
Plus the embedding map (PCA + UMAP) of THETIS and court clips.

    python scripts/explain.py            # RTMPose ensemble models, ~3-5 min on GPU

Outputs
  results/rq4_attribution.json   cue shares per stroke (stroke head) and fault-vs-normal (skill head)
  figures/rq4_stroke_heatmaps.png
  figures/rq4_fault_cues.png
  figures/rq4_embedding.png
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
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from strokesense.constants import STROKES  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.interpret.attribution import (CUES, FAULT_CUE, GROUPS,  # noqa: E402
                                               cue_shares, group_time_map, integrated_gradients,
                                               phase_mask)
from strokesense.interpret.contact import SERVE_LIKE, annotated_contacts, d2, racket_conf64  # noqa: E402
from strokesense.models.encoder import load_model, predict_arrays  # noqa: E402
from strokesense.pose.extract import load_npz  # noqa: E402

# reference palette (dataviz skill): sequential blue ramp; categorical slots in fixed order
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
FAMILY = {"foreflat": "forehand", "foreopen": "forehand", "fslice": "forehand",
          "backhand": "backhand", "backhand2h": "backhand", "bslice": "backhand",
          "fvolley": "volley", "bvolley": "volley",
          "serflat": "serve/smash", "serkick": "serve/smash", "serslice": "serve/smash", "smash": "serve/smash"}
PRETTY = {"foreflat": "Forehand flat", "backhand2h": "Two-handed backhand", "serflat": "Flat serve",
          "bslice": "Backhand slice"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimator", default="rtmpose")
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--thetis-sample", type=int, default=480, help="THETIS clips for attribution (40/stroke)")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.figures.mkdir(parents=True, exist_ok=True)

    models = [load_model(p, device)[0] for p in sorted(Path("models").glob(f"encoder_{args.estimator}_s*.pt"))]
    print(f"{len(models)} models on {device}")

    court = pd.read_csv("data/manifest_court.csv")
    court = court[court.status == "good"].reset_index(drop=True)
    Xc, mc = build_arrays(court, args.kp, args.estimator)
    thetis = pd.read_csv("data/manifest_thetis.csv")
    Xt_all, mt_all = build_arrays(thetis, args.kp, args.estimator)
    pick = mt_all.groupby("stroke", group_keys=False).apply(
        lambda g: g.sample(min(len(g), args.thetis_sample // 12), random_state=0)).index.to_numpy()

    def ig(X, target):
        return np.mean([integrated_gradients(m, X, target, device=device) for m in models], 0)

    stroke_t = lambda lo, sk, idx: lo.gather(1, lo.argmax(1, keepdim=True)).squeeze(1)  # noqa: E731
    skill_t = lambda lo, sk, idx: sk  # noqa: E731
    A_stroke_c = ig(Xc, stroke_t)
    A_skill_c = ig(Xc, skill_t)
    A_stroke_t = ig(Xt_all[pick], stroke_t)
    mt = mt_all.iloc[pick].reset_index(drop=True)
    Xt = Xt_all[pick]

    # annotated contact (specs/DATA_FACTS.md section 4): court = manual > lag-corrected sound > D2;
    # THETIS = D2 (no audio). Serves/smash have no reliable contact -> left out of every phase-based number.
    cc = annotated_contacts().set_index("clip_id")
    contact = {"court_ball": mc.clip_id.map(cc.c64).astype(int).to_numpy(),
               "thetis": np.array([d2(Xt[i], racket_conf64(load_npz(args.kp / args.estimator / f"{r.clip_id}.npz")["kp"],
                                                            bool(r.mirrored))) for i, r in mt.iterrows()])}

    out = {"estimator": args.estimator, "n_models": len(models), "baseline": "zero pose", "ig_steps": 32,
           "contact": "annotated (DATA_FACTS.md s.4); serves/smash excluded from phase-based numbers",
           "stroke_head_cue_share": {}, "skill_head_fault_vs_normal": [], "group_share_by_stroke": {}}
    # stroke head: cue shares by stroke, THETIS vs court ball
    for name, (A, X, meta) in {"thetis": (A_stroke_t, Xt, mt),
                               "court_ball": (A_stroke_c, Xc, mc)}.items():
        keep = [i for i, s in enumerate(meta.stroke) if s not in SERVE_LIKE
                and (name == "thetis" or meta.condition.iloc[i] == "ball")]
        rows = [{"stroke": meta.stroke.iloc[i], **cue_shares(A[i], X[i], contact[name][i])} for i in keep]
        out["stroke_head_cue_share"][name] = pd.DataFrame(rows).groupby("stroke").mean().round(3).to_dict("index")
        # chance = share the cue would get if attribution were uniform over joints x frames
        ch = []
        for i in keep:
            pm = phase_mask(X.shape[1], int(contact[name][i]))
            ch.append({"stroke": meta.stroke.iloc[i], **{k: len(j) / 17 * pm[ph].mean() for k, (j, ph) in CUES.items()}})
        ch = pd.DataFrame(ch).groupby("stroke").mean()
        obs = pd.DataFrame(rows).groupby("stroke").mean()
        out.setdefault("stroke_head_cue_vs_chance", {})[name] = (obs / ch).round(2).to_dict("index")
        gs = {}
        for s in sorted(set(meta.stroke)):  # heatmaps use time bins, not contact -> serves included
            ii = [i for i, ss in enumerate(meta.stroke) if ss == s and (name == "thetis" or meta.condition.iloc[i] == "ball")]
            M = np.mean([group_time_map(A[i]) for i in ii], 0)
            gs[s] = dict(zip(GROUPS, M.sum(1).round(3).tolist()))
        out["group_share_by_stroke"][name] = gs

    # skill head: does attribution move to the faulted cue? fault clips vs normal ball clips,
    # same player and stroke
    # flat serve left out: its contact (and so its phases) cannot be located
    for (s, p), g in mc[mc.stroke.isin(["foreflat", "backhand2h"])].groupby(["stroke", "subject"]):
        normal = [i for i in g.index if mc.condition[i] == "ball"]
        for f, cue in FAULT_CUE.items():
            fi = [i for i in g.index if mc.condition[i] == "fault" and mc.fault[i] == f]
            if not fi or not normal:
                continue
            sh = lambda ids: float(np.mean([cue_shares(A_skill_c[i], Xc[i], contact["court_ball"][i])[cue] for i in ids]))  # noqa: E731
            out["skill_head_fault_vs_normal"].append({"stroke": s, "player": p, "fault": f, "cue": cue,
                                                      "share_fault": round(sh(fi), 4), "share_normal": round(sh(normal), 4),
                                                      "n_fault": len(fi), "n_normal": len(normal)})
    fv = pd.DataFrame(out["skill_head_fault_vs_normal"])
    fv["ratio"] = fv.share_fault / fv.share_normal
    out["skill_head_summary"] = fv.groupby("fault").agg(ratio_mean=("ratio", "mean"),
                                                        n_cases=("ratio", "size"),
                                                        cases_up=("ratio", lambda r: int((r > 1).sum()))).round(3).to_dict("index")
    (args.results / "rq4_attribution.json").write_text(json.dumps(out, indent=2))

    # --- figure 1: stroke-head heatmaps, court ball, 4 strokes (small multiples, shared scale)
    show = ["foreflat", "backhand2h", "serflat", "bslice"]
    maps = []
    for s in show:
        ii = [i for i in range(len(mc)) if mc.stroke[i] == s and mc.condition[i] == "ball"]
        maps.append(np.mean([group_time_map(A_stroke_c[i]) for i in ii], 0))
    vmax = max(m.max() for m in maps)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, s, M in zip(axes, show, maps):
        im = ax.imshow(M, aspect="auto", cmap=SEQ, vmin=0, vmax=vmax)
        ax.set_title(PRETTY[s], color=INK, fontsize=11, loc="left")
        ax.set_xticks([0, 3.5, 7], ["start", "mid", "end"])
        ax.set_yticks(range(len(GROUPS)), list(GROUPS))
        style(ax)
    axes[0].set_ylabel("joint group", color=INK2)
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01).set_label("attribution per joint", color=INK2)
    fig.suptitle("What the stroke classifier looks at (court, real-ball shots; integrated gradients, 3-model mean)",
                 color=INK, fontsize=12, x=0.01, y=1.06, ha="left")
    fig.savefig(args.figures / "rq4_stroke_heatmaps.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- figure 2: skill head, share on the faulted cue: normal vs fault (2 series)
    agg = fv.groupby("fault")[["share_normal", "share_fault"]].mean().reindex(list(FAULT_CUE))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(agg))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, agg.share_normal, w, color=CAT[0], label="normal swing")
    b2 = ax.bar(x + w / 2 + 0.01, agg.share_fault, w, color=CAT[1], label="acted fault")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, ["no unit turn\n→ shoulders+hips, prep", "late contact\n→ racket arm, contact",
                      "cut-off follow-through\n→ racket arm, follow"])
    ax.set_ylabel("share of skill-score attribution\non the matching cue", color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Does the skill score look where the fault is? (court, same player and stroke)",
                 color=INK, fontsize=11, loc="left")
    fig.savefig(args.figures / "rq4_fault_cues.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- figure 3: embedding map (UMAP fitted on THETIS, court projected)
    import umap
    from sklearn.decomposition import PCA
    Et = np.mean([predict_arrays(m, Xt_all, device)[2] for m in models], 0)
    Ec = np.mean([predict_arrays(m, Xc, device)[2] for m in models], 0)
    pca = PCA(2).fit(Et)
    red = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit(Et)
    Ut, Uc = red.transform(Et), red.transform(Ec)
    fam = mt_all.stroke.map(FAMILY)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2))
    for k, f in enumerate(["forehand", "backhand", "volley", "serve/smash"]):
        mm = (fam == f).to_numpy()
        a1.scatter(Ut[mm, 0], Ut[mm, 1], s=9, color=CAT[k], alpha=0.75, label=f, linewidths=0)
    a1.set_title("THETIS clips by stroke family", color=INK, fontsize=11, loc="left")
    a1.legend(frameon=False, fontsize=9, markerscale=2)
    sk = mt_all.skill.to_numpy()
    a2.scatter(Ut[sk == 0, 0], Ut[sk == 0, 1], s=8, color=CAT[0], alpha=0.35, label="THETIS beginner", linewidths=0)
    a2.scatter(Ut[sk == 1, 0], Ut[sk == 1, 1], s=8, color=CAT[1], alpha=0.35, label="THETIS expert", linewidths=0)
    for k, (lab, sel) in enumerate([("court pro (P1)", (mc.level == "pro") & (mc.condition != "fault")),
                                    ("court semi-pro (P2)", (mc.level == "semipro") & (mc.condition != "fault")),
                                    ("court acted fault", mc.condition == "fault")]):
        sel = sel.to_numpy()
        a2.scatter(Uc[sel, 0], Uc[sel, 1], s=22, color=CAT[2 + k], edgecolor="white", linewidths=0.6, label=lab)
    a2.set_title("Skill: THETIS vs your court clips (projected)", color=INK, fontsize=11, loc="left")
    a2.legend(frameon=False, fontsize=9, markerscale=1.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for a in (a1, a2):
        style(a)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Encoder embedding (UMAP; PCA explains {pca.explained_variance_ratio_.sum():.0%} in 2D)",
                 color=INK, fontsize=12, x=0.01, y=1.02, ha="left")
    fig.savefig(args.figures / "rq4_embedding.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(json.dumps(out["skill_head_summary"], indent=1))
    for nm in ("court_ball", "thetis"):
        print(f"stroke-head cue share / chance, {nm} (>1 = model attends to the cue more than uniform):")
        print(pd.DataFrame(out["stroke_head_cue_vs_chance"][nm]).T.to_string())
    print(f"wrote results/rq4_attribution.json and 3 figures in {args.figures}/")


if __name__ == "__main__":
    main()
