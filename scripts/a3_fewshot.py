"""PRD Addendum A3: few-shot curve (design and pass line written before this code).

    cd "D:\\UH\\691\\final run"
    python scripts\\a3_fewshot.py          # GPU, a few minutes

k = 1, 3, 5, 10 labelled court clips per stroke from one player (ball + shadow), 3 random draws per k, both
directions. Each run: the 5 locked final models fine-tuned with A2's recipe but exactly 135 optimisation steps
(A2's count), so only the number of labelled clips varies; ensembled (raw mean) and tested on the other player.
k = 0 = the zero-shot final ensemble; "all" = A2. Pass line: the smallest k whose 3-draw mean ball gain is
>= 5 points averaged over both directions and > 0 in both. Single pass; fine-tuned models are not kept.
Writes results/addendum/a3.json, a3_runs.csv and figures/fig_a3_fewshot.png.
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
from torch import nn  # noqa: E402

from finalrun.lab import apply_input  # noqa: E402
from finalrun.paths import FIGURES, KP, MANIFEST_COURT, MANIFEST_THETIS, MODELS, RESULTS  # noqa: E402
from strokesense.constants import STROKES  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.models.encoder import augment, load_model  # noqa: E402

KS, DRAWS, STEPS, BAR = (1, 3, 5, 10), 3, 135, 0.05
LR, WD, BS, LS = 1e-4, 1e-3, 32, 0.05          # A2's recipe


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def finetune_steps(model, cfg, Xc, yc, Xt, yt, st, seed: int, device: str, steps: int) -> nn.Module:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    ce = nn.CrossEntropyLoss(label_smoothing=LS, reduction="none")
    bce = nn.BCEWithLogitsLoss(reduction="none")
    Xc_t, yc_t = torch.from_numpy(Xc).to(device), torch.from_numpy(yc).long().to(device)
    done = 0
    while done < steps:
        model.train()
        ti = rng.choice(len(Xt), size=len(Xc), replace=False)
        X = torch.cat([Xc_t, torch.from_numpy(Xt[ti]).to(device)])
        y = torch.cat([yc_t, torch.from_numpy(yt[ti]).long().to(device)])
        s = torch.cat([torch.zeros(len(Xc), device=device), torch.from_numpy(st[ti]).float().to(device)])
        is_t = torch.cat([torch.zeros(len(Xc), device=device), torch.ones(len(ti), device=device)])
        perm = torch.randperm(len(X), generator=gen, device=device)
        for i in range(0, len(X), BS):
            b = perm[i:i + BS]
            if len(b) < 2:
                continue
            lo, sl, _ = model(augment(X[b], cfg.noise_std, gen, cfg))
            loss = ce(lo, y[b]).mean() + cfg.skill_weight * (bce(sl, s[b]) * is_t[b]).sum() / is_t[b].sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
            done += 1
            if done >= steps:
                break
    return model.eval()


@torch.no_grad()
def ens_pred(models, X: np.ndarray, device: str) -> np.ndarray:
    return np.mean([torch.softmax(m(torch.from_numpy(X).to(device))[0], -1).cpu().numpy() for m in models], 0).argmax(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="k=1,3 only, 1 draw, 10 steps; smoke folders")
    args = ap.parse_args()
    sm = args.smoke
    lock = json.loads((RUN / ("LOCK_smoke.json" if sm else "LOCK.json")).read_text())
    tf = json.loads((RESULTS / ("smoke_final" if sm else "final") / "train_final.json").read_text())
    fdir = MODELS / ("smoke_final" if sm else "final")
    out = RESULTS / ("smoke_addendum" if sm else "addendum")
    if (out / "a3.json").exists():
        sys.exit(f"{out / 'a3.json'} exists: A3 is a single pass. Not running again.")
    for m in tf["models"]:
        if md5(fdir / m["file"]) != m["md5"]:
            sys.exit(f"{m['file']} does not match train_final.json: stop")
    kind = lock["decisions"]["model"]["input"]
    ks, draws, steps = ((1, 3), 1, 10) if sm else (KS, DRAWS, STEPS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    Xt0, tmeta = build_arrays(pd.read_csv(MANIFEST_THETIS), KP, "rtmpose")
    Xt = apply_input(Xt0, kind)
    yt = tmeta.stroke.map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    st = tmeta.skill.astype(int).to_numpy()
    cm = pd.read_csv(MANIFEST_COURT)
    cm = cm[cm.status == "good"].reset_index(drop=True)
    Xc0, cmeta = build_arrays(cm, KP, "rtmpose")
    Xc = apply_input(Xc0, kind)
    yc = cmeta.stroke.map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    zs = pd.read_csv(RESULTS / ("smoke_court" if sm else "court") / "preds_court_final.csv").set_index("clip_id")
    a2 = json.loads((out / "a2.json").read_text()) if (out / "a2.json").exists() else None

    rows = []
    for train_p, test_p in (("P1", "P2"), ("P2", "P1")):
        pool = cmeta.index[(cmeta.subject == train_p) & cmeta.condition.isin(["ball", "shadow"])].to_numpy()
        te = cmeta.index[cmeta.subject == test_p].to_numpy()
        tmc = cmeta.loc[te]
        zs_ok = (zs.loc[tmc.clip_id, "pred"].to_numpy() == tmc.stroke.to_numpy())
        for k in ks:
            for d in range(draws):
                rng = np.random.default_rng(10_000 * (train_p == "P2") + 100 * k + d)
                pick = np.concatenate([rng.choice(g, size=min(k, len(g)), replace=False)
                                       for _, g in pd.Series(pool).groupby(cmeta.stroke[pool].to_numpy())])
                short = {s: int(n) for s, n in cmeta.stroke[pool].value_counts().items() if n < k}
                tuned = []
                for m in tf["models"]:
                    model, cfg, _ = load_model(fdir / m["file"], device)
                    tuned.append(finetune_steps(model, cfg, Xc[pick], yc[pick], Xt, yt, st,
                                                seed=int(m["seed"]) + 1000 * d, device=device, steps=steps))
                pred = np.array([STROKES[i] for i in ens_pred(tuned, Xc[te], device)])
                ok = pred == tmc.stroke.to_numpy()
                row = {"direction": f"{train_p}->{test_p}", "k": k, "draw": d, "n_labelled": int(len(pick)),
                       "strokes_short_of_k": short}
                for cond in ("ball", "shadow", "fault"):
                    mask = (tmc.condition == cond).to_numpy()
                    row[f"{cond}_finetuned"] = round(float(ok[mask].mean()), 4)
                    row[f"{cond}_zero_shot"] = round(float(zs_ok[mask].mean()), 4)
                    row[f"{cond}_gain"] = round(float(ok[mask].mean() - zs_ok[mask].mean()), 4)
                rows.append(row)
                print(f"  {train_p}->{test_p} k={k:2d} draw {d}: {len(pick)} clips, ball {row['ball_zero_shot']:.3f} -> "
                      f"{row['ball_finetuned']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    runs = pd.DataFrame(rows)
    curve = runs.groupby(["direction", "k"]).agg(ball_gain_mean=("ball_gain", "mean"), ball_gain_min=("ball_gain", "min"),
                                                 ball_gain_max=("ball_gain", "max"), ball_mean=("ball_finetuned", "mean"),
                                                 shadow_gain_mean=("shadow_gain", "mean"),
                                                 fault_gain_mean=("fault_gain", "mean"),
                                                 n_labelled=("n_labelled", "mean")).round(4).reset_index()
    per_k = curve.groupby("k").agg(mean_gain=("ball_gain_mean", "mean"), min_dir_gain=("ball_gain_mean", "min")).reset_index()
    passing = per_k[(per_k.mean_gain >= BAR) & (per_k.min_dir_gain > 0)]
    needed = int(passing.k.min()) if len(passing) else None
    res = {"lock": lock["locked_at"], "steps_per_run": steps, "draws": draws, "ks": list(ks),
           "curve": curve.to_dict("records"), "per_k": per_k.round(4).to_dict("records"),
           "clips_per_stroke_needed": needed if needed is not None else "more than 10 per stroke",
           "pass_line": f"smallest k with mean ball gain >= {BAR} over both directions and > 0 in both",
           "a2_all_clips_for_reference": None if a2 is None else {k: v["ball"]["gain"] for k, v in a2["directions"].items()},
           "minutes": round((time.time() - t0) / 60, 1)}
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "a3_runs.csv", index=False)
    (out / "a3.json").write_text(json.dumps(res, indent=2, default=str))
    figure(curve, res, FIGURES / ("smoke" if sm else "") / "fig_a3_fewshot.png")
    print(curve.to_string(index=False))
    print(f"clips per stroke needed: {res['clips_per_stroke_needed']} | A2 (all clips): {res['a2_all_clips_for_reference']}")


def figure(curve: pd.DataFrame, res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for (dname, g), col in zip(curve.groupby("direction"), ["#2A62C9", "#13202E"]):
        xs = [0] + list(g.k)
        ys = [0] + [100 * v for v in g.ball_gain_mean]
        ax.plot(xs, ys, marker="o", color=col, label=f"fine-tune {dname}")
        ax.fill_between(list(g.k), 100 * g.ball_gain_min, 100 * g.ball_gain_max, color=col, alpha=0.12)
        a2 = (res.get("a2_all_clips_for_reference") or {}).get(dname)
        if a2 is not None:
            ax.scatter([12.5], [100 * a2], marker="s", color=col)
    ax.axhline(100 * BAR, ls=":", color="#5A636E")
    ax.set_xticks([0, 1, 3, 5, 10, 12.5], ["0", "1", "3", "5", "10", "all\n(A2)"])
    ax.set_xlabel("labelled court clips per stroke from the other player")
    ax.set_ylabel("ball accuracy gain (points)")
    ax.set_title("How many labelled clips help? (mean of 3 draws; band = min-max)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
