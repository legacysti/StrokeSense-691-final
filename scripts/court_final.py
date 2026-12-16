"""Stage 3a + 3b: the one court pass of the final model (PRD §5 Stage 3, LOCK.json).

    cd "D:\\UH\\691\\final run"
    python scripts\\court_final.py           # ~1-2 min on the GPU

3a  all 366 analysed court clips: accuracy by condition (bootstrap 95% CI), per stroke, confusion; court
    calibration and whether the locked "uncertain" flag catches errors; unfamiliar input (acted faults vs normal
    ball swings, bar AUROC >= 0.70) and the backhand sink; style score summaries (descriptive).
3b  stress test with configs/stress_final.json on the 266 normal clips (ball + shadow): accuracy per family and
    level, the descriptive target (in-use levels within 5 points of as filmed) and unfamiliar input per family
    (altered vs as filmed at the beyond level, bar AUROC >= 0.70).
Everything uses the locked setup: the 5 final models (md5-checked against results/final/train_final.json),
raw ensemble, uncertain cut-off from LOCK.json. Perturbations act on the raw keypoints, then the shared
preprocessing runs, as in the earlier stress test. This is the single court pass: it refuses to run twice.
Writes results/court/{court_final.json, preds_court_final.csv, stress_final.json, stress_final.csv}
and figures/fig_stress_final.png.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from finalrun.calib import auroc, ece  # noqa: E402
from finalrun.lab import apply_input  # noqa: E402
from finalrun.paths import CONFIGS, FIGURES, KP, MANIFEST_COURT, MODELS, RESULTS, ROOT  # noqa: E402
from strokesense.constants import J, STROKES  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.models.encoder import load_model  # noqa: E402
from strokesense.pose.extract import load_npz  # noqa: E402
from strokesense.pose.normalize import fill_gaps, preprocess, torso_length  # noqa: E402

N_BOOT, AUROC_BAR, TARGET_PTS = 2000, 0.70, 0.05


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def boot_ci(ok: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


class Ensemble:
    def __init__(self, paths: list[Path], device: str):
        self.models = [load_model(p, device)[0] for p in paths]
        self.device = device

    @torch.no_grad()
    def __call__(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P, S = [], []
        for m in self.models:
            lo, sk, _ = m(torch.from_numpy(X).to(self.device))
            P.append(torch.softmax(lo, -1).cpu().numpy())
            S.append(torch.sigmoid(sk).cpu().numpy())
        return np.mean(P, 0), np.mean(S, 0)


def perturb(kp: np.ndarray, fps: float, op: str, a: float, seed: int = 0) -> np.ndarray:
    """kp[T,17,3] raw pixels -> perturbed copy (same maths as the earlier stress test, plus far camera and fps)."""
    if op == "pad_seconds_per_side":
        k = int(round(a * fps))
        return np.concatenate([np.repeat(kp[:1], k, 0), kp, np.repeat(kp[-1:], k, 0)])
    if op == "target_fps":
        n = int(round(fps / a))
        return kp[::n] if n > 1 else kp
    xy = kp[..., :2].astype(np.float64)
    out = kp.copy()
    if op == "jitter_torso_sd":
        filled, _ = fill_gaps(kp)
        sd = a * torso_length(filled)
        out[..., :2] = (xy + np.random.default_rng(seed).normal(0, sd, xy.shape)).astype(kp.dtype)
        return out
    c = np.nanmean((xy[:, J["l_hip"]] + xy[:, J["r_hip"]]) / 2, axis=0)
    d = xy - c
    if op == "hsquash":
        d[..., 0] *= a
    elif op == "vsquash":
        d[..., 1] *= a
    elif op == "rotate_deg":
        th = np.radians(a)
        d = d @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T
    elif op == "mirror":
        d[..., 0] *= -1
    else:
        raise ValueError(op)
    out[..., :2] = (c + d).astype(kp.dtype)
    return out


def block(df: pd.DataFrame) -> dict:
    present = [s for s in STROKES if s in set(df.stroke)]
    ok = (df.stroke == df.pred).to_numpy()
    return {"n": int(len(df)), "acc": round(float(ok.mean()), 4), "acc_ci95": boot_ci(ok),
            "correct": int(ok.sum()),
            "macro_f1": round(float(f1_score(df.stroke, df.pred, labels=present, average="macro")), 4),
            "per_class_recall": {s: round(float((df[df.stroke == s].pred == s).mean()), 3) for s in present},
            "confusion": pd.crosstab(df.stroke, df.pred).to_dict()}


def flag_block(df: pd.DataFrame, cut: float) -> dict:
    ok = (df.stroke == df.pred).to_numpy()
    fl = (df.top1 <= cut).to_numpy()
    return {"n": int(len(df)), "ece": round(ece(df.top1.to_numpy(), ok), 4),
            "mean_top1": round(float(df.top1.mean()), 4), "share_flagged": round(float(fl.mean()), 4),
            "acc_flagged": round(float(ok[fl].mean()), 4) if fl.any() else None,
            "acc_unflagged": round(float(ok[~fl].mean()), 4) if (~fl).any() else None,
            "share_of_errors_flagged": round(float(fl[~ok].mean()), 4) if (~ok).any() else None,
            "error_detection_auroc": round(auroc(df.top1.to_numpy(), ok.astype(int)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="uses LOCK_smoke.json and models/smoke_final")
    args = ap.parse_args()
    lock = json.loads((RUN / ("LOCK_smoke.json" if args.smoke else "LOCK.json")).read_text())
    tf = json.loads((RESULTS / ("smoke_final" if args.smoke else "final") / "train_final.json").read_text())
    mdir = MODELS / ("smoke_final" if args.smoke else "final")
    out = RESULTS / ("smoke_court" if args.smoke else "court")
    resume_3b = (out / "court_final.json").exists()
    if resume_3b and (out / "stress_final.json").exists():
        sys.exit(f"{out} already holds the Stage 3 results: it is a single pass. Not running again.")
    for m in tf["models"]:
        if md5(mdir / m["file"]) != m["md5"]:
            sys.exit(f"{m['file']} does not match its md5 in train_final.json: stop")
    if md5(CONFIGS / "stress_final.json") != lock["files"]["configs/stress_final.json"]:
        sys.exit("configs/stress_final.json changed after the lock: stop")
    kind = lock["decisions"]["model"]["input"]
    cut = float(lock["decisions"]["uncertain_cutoff"]["value"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ens = Ensemble([mdir / m["file"] for m in tf["models"]], device)
    t0 = time.time()

    if resume_3b:   # 3a finished earlier, 3b did not: reuse the saved 3a predictions, never recompute 3a
        print("3a already done (court_final.json exists): resuming the stress test only", flush=True)
        meta = pd.read_csv(out / "preds_court_final.csv")
        res3a = json.loads((out / "court_final.json").read_text())
        normal = meta[meta.condition != "fault"]
        stress(args, lock, ens, kind, cut, normal, out, res3a, t0)
        return

    # ---- 3a ----
    man = pd.read_csv(MANIFEST_COURT)
    man = man[man.status == "good"].reset_index(drop=True)
    X0, meta = build_arrays(man, KP, "rtmpose")
    if meta.mirrored.any():
        sys.exit("a court player was mirrored; both court players are right-handed: stop")
    P, S = ens(apply_input(X0, kind))
    meta["pred"] = [STROKES[i] for i in P.argmax(1)]
    meta["top1"] = P.max(1)
    meta["p_true"] = [P[i, STROKES.index(s)] for i, s in enumerate(meta.stroke)]
    meta["style_score"] = S
    meta["uncertain"] = meta.top1 <= cut
    for j, s in enumerate(STROKES):
        meta[f"p_{s}"] = P[:, j]
    normal = meta[meta.condition != "fault"]
    ball, faults = meta[meta.condition == "ball"], meta[meta.condition == "fault"]
    fam = lambda s: "serve" if s in ("serflat", "serkick", "serslice") else "other"  # noqa: E731  (smash = not a serve, as in the 0/266 headline)
    unf = auroc(np.r_[1 - faults.top1, 1 - ball.top1], np.r_[np.ones(len(faults)), np.zeros(len(ball))])
    sink = {"faults_predicted_backhand": round(float((faults.pred == "backhand").mean()), 4),
            "normal_non_backhand_predicted_backhand": round(float(((normal.pred == "backhand")
                                                                    & (normal.stroke != "backhand")).mean()), 4)}
    pro_ball = ball.loc[ball.level == "pro", "style_score"]
    sp_ball = ball.loc[ball.level == "semipro", "style_score"]
    style = {"by_level_condition": meta.groupby(["level", "condition"])["style_score"].agg(["mean", "std", "count"])
                                       .round(3).reset_index().to_dict("records"),
             "auroc_pro_ball_vs_faults": round(auroc(np.r_[pro_ball, faults["style_score"]],
                                                     np.r_[np.ones(len(pro_ball)), np.zeros(len(faults))]), 4),
             "auroc_pro_vs_semipro_ball": round(auroc(np.r_[pro_ball, sp_ball],
                                                      np.r_[np.ones(len(pro_ball)), np.zeros(len(sp_ball))]), 4)}
    per_model = []
    for i, m in enumerate(ens.models):
        with torch.no_grad():
            pm = torch.softmax(m(torch.from_numpy(apply_input(X0, kind)).to(device))[0], -1).cpu().numpy()
        okm = np.array([STROKES[k] for k in pm.argmax(1)]) == meta.stroke.to_numpy()
        per_model.append({c: round(float(okm[(meta.condition == c).to_numpy()].mean()), 4)
                          for c in ("ball", "shadow", "fault")})
    record = {}
    old = ROOT / "results" / "v1_v2" / "run3_court_rtmpose_v2.json"
    if old.exists():
        o = json.loads(old.read_text())["by_condition"]
        record = {c: {"acc": round(o[c]["acc"], 4), "acc_ci95": [round(v, 4) for v in o[c]["acc_ci95"]]} for c in o}
    res3a = {"lock": lock["locked_at"], "models": [m["md5"] for m in tf["models"]], "device": device,
             "by_condition": {c: block(g) for c, g in meta.groupby("condition")},
             "normal_as_filmed": block(normal),
             "family_errors_serve_vs_other": int((normal.stroke.map(fam) != normal.pred.map(fam)).sum()),
             "per_model_accuracy": per_model,
             "calibration_and_uncertain_flag": {"cutoff": cut, "ball": flag_block(ball, cut),
                                                "shadow": flag_block(meta[meta.condition == "shadow"], cut),
                                                "normal": flag_block(normal, cut), "fault": flag_block(faults, cut)},
             "unfamiliar_input_faults_vs_normal_ball": {"auroc": round(unf, 4), "bar": AUROC_BAR,
                                                        "passes": bool(unf >= AUROC_BAR),
                                                        "tier": "B, flagged: faults partly informed"},
             "backhand_sink": sink, "style_descriptive": style,
             "locked_record_v2_for_comparison": record}
    out.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out / "preds_court_final.csv", index=False)
    (out / "court_final.json").write_text(json.dumps(res3a, indent=2))   # written now: the single-pass marker
    stress(args, lock, ens, kind, cut, normal, out, res3a, t0)


def stress(args, lock: dict, ens: "Ensemble", kind: str, cut: float, normal: pd.DataFrame, out: Path,
           res3a: dict, t0: float) -> None:
    # ---- 3b ----
    design = json.loads((CONFIGS / "stress_final.json").read_text())
    clips = normal.reset_index(drop=True)
    raw = {cid: load_npz(KP / "rtmpose" / f"{cid}.npz") for cid in clips.clip_id}
    conds = [("as_filmed", "none", 0.0, "base")]
    for f, d in design["families"].items():
        conds += [(f, d["op"], float(a), "in_use") for a in d["in_use"]]
        conds += [(f, d["op"], float(a), "beyond") for a in d["beyond"]]
    rows, per_clip = [], []
    for f, op, a, tier in conds:
        Xs = []
        for r in clips.itertuples():
            z = raw[r.clip_id]
            kp, fps = z["kp"], float(z["fps"]) or 30.0
            kp2 = kp if op == "none" else perturb(kp, fps, op, a, seed=design["families"].get(f, {}).get("seed", 0))
            Xs.append(preprocess(kp2)[0])
        Pp, _ = ens(apply_input(np.stack(Xs).astype(np.float32), kind))
        d = clips[["clip_id", "stroke", "condition"]].assign(family=f, op=op, amount=a, tier=tier,
                                                            pred=[STROKES[i] for i in Pp.argmax(1)], top1=Pp.max(1))
        d["ok"] = d.pred == d.stroke
        per_clip.append(d)
        print(f"  {f:11s} {tier:7s} {a:6.3f}: acc {d.ok.mean():.3f}  median top-1 {d.top1.median():.2f}", flush=True)
    allc = pd.concat(per_clip, ignore_index=True)
    base = allc[allc.family == "as_filmed"]
    base_match = float((base.pred.to_numpy() == clips.pred.to_numpy()).mean())
    if base_match < 1.0:
        sys.exit(f"stress baseline does not reproduce the 3a predictions ({base_match:.3f}): stop")
    b_acc = float(base.ok.mean())
    for (f, op, a, tier), g in allc.groupby(["family", "op", "amount", "tier"], sort=False):
        row = {"family": f, "op": op, "amount": a, "tier": tier, "n": int(len(g)), "acc": round(float(g.ok.mean()), 4),
               "acc_ball": round(float(g[g.condition == "ball"].ok.mean()), 4),
               "acc_shadow": round(float(g[g.condition == "shadow"].ok.mean()), 4),
               "median_top1": round(float(g.top1.median()), 4),
               "share_uncertain": round(float((g.top1 <= cut).mean()), 4)}
        if f != "as_filmed":
            row["auroc_vs_as_filmed"] = round(auroc(np.r_[1 - g.top1, 1 - base.top1],
                                                    np.r_[np.ones(len(g)), np.zeros(len(base))]), 4)
            row["within_5_pts_of_as_filmed"] = bool(row["acc"] >= b_acc - TARGET_PTS) if tier == "in_use" else None
        rows.append(row)
    tab = pd.DataFrame(rows)
    beyond = tab[tab.tier == "beyond"]
    res3b = {"lock": lock["locked_at"], "clips": int(len(clips)), "as_filmed_acc": round(b_acc, 4),
             "baseline_reproduces_3a": base_match,
             "target_descriptive": design["target_descriptive"],
             "in_use_all_within_5_pts": bool(tab[tab.tier == "in_use"].within_5_pts_of_as_filmed.all()),
             "unfamiliar_input_beyond_level": {r.family: {"auroc": r.auroc_vs_as_filmed,
                                                          "passes": bool(r.auroc_vs_as_filmed >= AUROC_BAR)}
                                               for r in beyond.itertuples()},
             "conditions": tab.to_dict("records"), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "stress_final.json").write_text(json.dumps(res3b, indent=2, default=lambda x: None))
    allc.to_csv(out / "stress_final.csv", index=False)
    figure(tab, b_acc, FIGURES / ("smoke" if args.smoke else "") / "fig_stress_final.png")

    a3 = res3a["by_condition"]
    sink = res3a["backhand_sink"]
    print(f"\nCOURT (final ensemble): ball {a3['ball']['acc']:.3f} {a3['ball']['acc_ci95']} | shadow "
          f"{a3['shadow']['acc']:.3f} | faults {a3['fault']['acc']:.3f} | as filmed {res3a['normal_as_filmed']['acc']:.3f}")
    print(f"serve-vs-other family errors: {res3a['family_errors_serve_vs_other']} / {len(normal)}")
    print("uncertain flag (normal clips):", res3a["calibration_and_uncertain_flag"]["normal"])
    print("unfamiliar input, faults vs normal ball:", res3a["unfamiliar_input_faults_vs_normal_ball"])
    print("backhand sink:", sink)
    print("stress, unfamiliar input at the beyond level:", res3b["unfamiliar_input_beyond_level"])
    print(f"in-use levels all within 5 pts of as filmed: {res3b['in_use_all_within_5_pts']}")
    print(f"wrote {out} ({res3b['minutes']} min)")


def figure(tab: pd.DataFrame, base: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [f for f in tab.family.unique() if f != "as_filmed"]
    fig, axes = plt.subplots(1, len(fams), figsize=(2.3 * len(fams), 3.2), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), fams):
        g = tab[tab.family == f]
        xs = ["as filmed"] + [f"{a:g}" for a in g.amount]
        ys = [base] + list(g.acc)
        cols = ["#AEB8C2"] + ["#2A62C9" if t == "in_use" else "#13202E" for t in g.tier]
        ax.bar(xs, ys, color=cols)
        ax.axhline(base - TARGET_PTS, ls=":", color="#5A636E", lw=1)
        ax.set_title(f.replace("_", " "), fontsize=9, loc="left")
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("court accuracy (266 normal clips)")
    fig.suptitle("Final model stress test: grey = as filmed, blue = in use, dark = beyond; dotted = as filmed - 5 pts",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
