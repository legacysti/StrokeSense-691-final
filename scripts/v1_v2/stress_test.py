"""Stress test (EXPLORATORY): which filming differences break the model, and by how much?

    python scripts/stress_test.py           # laptop GPU, ~1-2 min  -> results/stress_test.{json,csv}, figures/fig_stress_test.png
    python scripts/stress_test.py --stub    # mechanics only (random stroke model), for testing without torch

Motivation (NOTES 11-29 23:47): uploads filmed differently from the court session (camera low / at an angle, untrimmed)
were misclassified with very low confidence. Instead of guessing, change ONE thing at a time on the 266 normal court
clips (real ball + shadow, no acted faults) and measure.

Perturbations act on the RAW keypoints (pixels), so everything downstream is the real pipeline: predict() ->
preprocess (gap fill, hip-centred, torso-scaled, 64 frames) -> 3-model RTMPose ensemble. 2D approximations:
  untrimmed      idle frames (first / last pose repeated) added before and after the swing
  camera height  vertical squash about the body centre   (a camera far below/above chest height foreshortens y)
  side angle     horizontal squash about the body centre (a camera off to the side foreshortens x)
  phone tilt     in-plane rotation
  camera behind  mirror x, left/right labels KEPT (the 2D view from behind is the mirror image)
Reported per condition: stroke accuracy (all, ball, shadow), median top-1 confidence, share that would trigger the demo's
low-confidence warning (top-1 < 0.30), and for groundstrokes whether the shoulder-turn verdict (mo's 90/110 thresholds,
annotated contact) stays the same. The unperturbed baseline must reproduce results/preds_court_rtmpose.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.constants import J, STROKES
from strokesense.interpret.coach import panel_kind, turn_deg, turn_verdict
from strokesense.interpret.contact import annotated_contacts
from strokesense.pose.extract import load_npz
from strokesense.predict import predict, stub_encoder

ROOT = Path(__file__).resolve().parents[1]
LOW_CONF = 0.30
FAMILIES = {  # family -> (kind, amounts); amount = seconds / scale / degrees
    "untrimmed": ("pad", [0.5, 1.0, 2.0]),
    "camera height": ("vsquash", [0.9, 0.8, 0.7, 0.6]),
    "side angle": ("hsquash", [0.9, 0.8, 0.6, 0.4]),
    "phone tilt": ("rotate", [5.0, 10.0, 20.0]),
    "camera behind": ("mirror", [1.0]),
}
AXIS = {"pad": "idle seconds added each side", "vsquash": "vertical scale", "hsquash": "horizontal scale",
        "rotate": "rotation (degrees)", "mirror": "mirrored"}


def perturb(kp: np.ndarray, fps: float, kind: str, a: float) -> tuple[np.ndarray, int]:
    """kp[T,17,3] raw pixels -> (perturbed kp, frames added at the start). NaNs stay NaN; confidences unchanged."""
    if kind == "none":
        return kp, 0
    if kind == "pad":
        k = int(round(a * fps))
        return np.concatenate([np.repeat(kp[:1], k, 0), kp, np.repeat(kp[-1:], k, 0)]), k
    xy = kp[..., :2].astype(np.float64)
    c = np.nanmean((xy[:, J["l_hip"]] + xy[:, J["r_hip"]]) / 2, axis=0)  # body centre over the clip
    d = xy - c
    if kind == "vsquash":
        d[..., 1] *= a
    elif kind == "hsquash":
        d[..., 0] *= a
    elif kind == "rotate":
        th = np.radians(a)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        d = d @ R.T
    elif kind == "mirror":
        d[..., 0] *= -1
    else:
        raise ValueError(kind)
    out = kp.copy()
    out[..., :2] = (c + d).astype(kp.dtype)
    return out, 0


def shifted_contact(c64: int, T: int, pad: int, T2: int) -> int:
    """Annotated contact on the 64-grid of the original clip -> the same moment on the 64-grid of the padded clip."""
    raw = c64 * (T - 1) / 63 + pad
    return int(np.clip(round(raw * 63 / (T2 - 1)), 1, 62))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true", help="random stroke model: test the mechanics without torch")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (quick test)")
    ap.add_argument("--tag", choices=["v2"])
    ap.add_argument("--models-dir", type=Path)
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    if args.stub:
        encoder = stub_encoder
    else:
        import torch
        from strokesense.demo.ensemble import EnsembleEncoder
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        encoder = EnsembleEncoder.from_dir(args.models_dir or ROOT / "models" / (args.tag or ""), "rtmpose", device=device, attribution=False)
        print(f"ensemble of {len(encoder.models)} on {device}")

    m = pd.read_csv(ROOT / "data" / "manifest_court.csv")
    m = m[(m.status == "good") & (m.condition != "fault")].reset_index(drop=True)
    if args.limit:
        m = m.head(args.limit)
    ct = annotated_contacts(ROOT / "results" / "contact_v2.csv").set_index("clip_id")
    raw = {cid: load_npz(ROOT / "data" / "keypoints" / "rtmpose" / f"{cid}.npz") for cid in m.clip_id}

    conditions = [("baseline", "none", 0.0)] + [(f, k, a) for f, (k, amts) in FAMILIES.items() for a in amts]
    rows, per_clip = [], []
    for fam, kind, a in conditions:
        recs = []
        for r in m.itertuples():
            z = raw[r.clip_id]
            kp, fps = z["kp"], float(z["fps"]) or 30.0
            kp2, pad = perturb(kp, fps, kind, a)
            res = predict(r.clip_id, pose_fn=lambda _, k=kp2, f=fps: (k, f), encoder=encoder)
            top_s, top_p = res.top_strokes(1)[0]
            rec = {"family": fam, "kind": kind, "amount": a, "clip_id": r.clip_id, "condition": r.condition,
                   "stroke": r.stroke, "pred": top_s, "top1": top_p, "ok": top_s == r.stroke,
                   "turn": np.nan, "turn_base": np.nan}
            if panel_kind(r.stroke) == "turn" and r.clip_id in ct.index and bool(ct.loc[r.clip_id, "reliable"]):
                c64 = int(ct.loc[r.clip_id, "c64"])
                c2 = shifted_contact(c64, len(kp), pad, len(kp2)) if pad else c64
                rec["turn"] = turn_deg(res.model_input, c2)[0]
            recs.append(rec)
        d = pd.DataFrame(recs)
        per_clip.append(d)
        print(f"  {fam:14s} {kind:8s} {a:5.2f}: acc {d.ok.mean():.3f}  median top-1 {d.top1.median():.2f}")

    allc = pd.concat(per_clip, ignore_index=True)
    base = allc[allc.kind == "none"].set_index("clip_id")
    allc["turn_base"] = allc.clip_id.map(base.turn)
    same = lambda g: np.mean([turn_verdict(x)[1] == turn_verdict(y)[1] for x, y in zip(g.turn, g.turn_base)  # noqa: E731
                              if np.isfinite(x) and np.isfinite(y)]) if g.turn.notna().any() else np.nan
    for (fam, kind, a), g in allc.groupby(["family", "kind", "amount"], sort=False):
        rows.append({"family": fam, "kind": kind, "amount": a, "n": int(len(g)),
                     "acc_all": float(g.ok.mean()), "acc_ball": float(g[g.condition == "ball"].ok.mean()),
                     "acc_shadow": float(g[g.condition == "shadow"].ok.mean()),
                     "median_top1": float(g.top1.median()), "low_conf_rate": float((g.top1 < LOW_CONF).mean()),
                     "turn_n": int(g.turn.notna().sum()), "turn_verdict_same": float(same(g)),
                     "turn_mean_abs_change": float(np.nanmean(np.abs(g.turn - g.turn_base)))})
    tab = pd.DataFrame(rows)

    # sanity: the unperturbed run must reproduce the recorded evaluation (same predict path, same ensemble)
    check = {}
    if not args.stub and not args.limit:
        pc = pd.read_csv(ROOT / "results" / f"preds_court_rtmpose{suffix}.csv").set_index("clip_id")
        b = allc[allc.kind == "none"]
        check["pred_match"] = float((b.pred.to_numpy() == pc.loc[b.clip_id, "pred"].to_numpy()).mean())
        check["acc_ball_recorded"] = float((pc[pc.condition == "ball"].pred == pc[pc.condition == "ball"].stroke).mean())
        check["acc_ball_here"] = float(tab.iloc[0].acc_ball)
        if check["pred_match"] < 1.0:
            raise SystemExit(f"baseline does not reproduce preds_court_rtmpose.csv: {check}")
        cm = pd.read_csv(ROOT / "results" / "coach_measures.csv").set_index("clip_id")
        bt = b.dropna(subset=["turn"])
        check["turn_matches_coach_measures"] = bool(np.allclose(bt.turn, cm.loc[bt.clip_id, "turn_deg"], atol=1e-6))

    tag = suffix + ("_stub" if args.stub else "")
    out = {"status": "Pre-registered v2" if args.tag and not args.stub and not args.limit else "EXPLORATORY (not pre-registered)", "clips": int(len(m)), "low_conf_threshold": LOW_CONF,
           "stub": args.stub, "baseline_check": check, "conditions": tab.round(4).to_dict("records")}
    (ROOT / "results" / f"stress_test{tag}.json").write_text(json.dumps(out, indent=2))
    tab.to_csv(ROOT / "results" / f"stress_test{tag}.csv", index=False)
    allc.to_csv(ROOT / "results" / f"stress_test_clips{tag}.csv", index=False)
    figure(tab, ROOT / "figures" / f"fig_stress_test{tag}.png")
    print("\n" + tab[["family", "amount", "acc_all", "acc_ball", "median_top1", "low_conf_rate", "turn_verdict_same"]]
          .round(3).to_string(index=False))
    print(f"\nbaseline check: {check}\nwrote results/stress_test{tag}.json/.csv, figures/fig_stress_test{tag}.png")


def figure(tab: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, C = "#191919", "#666666", "#e7e7e7", "#2370cd"
    fams = list(FAMILIES)
    base = tab[tab.kind == "none"].iloc[0]
    rows = [("acc_all", "stroke accuracy", base.acc_all, (0, 1)),
            ("low_conf_rate", "share flagged\nlow-confidence", base.low_conf_rate, (0, 1)),
            ("turn_verdict_same", "turn verdict\nunchanged", 1.0, (0, 1.02))]
    fig, axes = plt.subplots(len(rows), len(fams), figsize=(15, 8.2), sharey="row")
    for j, fam in enumerate(fams):
        kind, amts = FAMILIES[fam]
        g = tab[tab.family == fam]
        xs = [0.0 if kind == "pad" else 1.0 if kind in ("vsquash", "hsquash") else 0.0] + list(g.amount)
        for i, (col, lab, b, ylim) in enumerate(rows):
            ax = axes[i, j]
            ys = [b] + list(g[col])
            if kind == "mirror":
                ax.bar(["as filmed", "mirrored"], ys, color=[GRID, C], width=0.55)
                for k, y in enumerate(ys):
                    ax.text(k, y + 0.02, f"{y:.2f}", ha="center", fontsize=9, color=INK)
            else:
                ax.plot(xs, ys, "-o", color=C, markersize=6, linewidth=2)
                for x, y in zip(xs, ys):
                    ax.text(x, y + 0.03, f"{y:.2f}", ha="center", fontsize=8, color=INK2)
                if kind in ("vsquash", "hsquash"):
                    ax.invert_xaxis()
            ax.set_ylim(*ylim)
            if col == "acc_all":
                ax.axhline(1 / len(STROKES), color=INK2, linestyle=":", linewidth=1)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=9)
            if i == 0:
                ax.set_title(fam, color=INK, fontsize=11, loc="left")
            if i == len(rows) - 1 and kind != "mirror":
                ax.set_xlabel(AXIS[kind], color=INK2, fontsize=9)
            if j == 0:
                ax.set_ylabel(lab, color=INK2, fontsize=10)
    axes[0, 0].text(0.02, 1 / len(STROKES) + 0.02, "chance", color=INK2, fontsize=8, transform=axes[0, 0].get_yaxis_transform())
    fig.suptitle(f"Stress test (exploratory): one filming change at a time on {int(base.n)} normal court clips; "
                 f"first point = as filmed", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
