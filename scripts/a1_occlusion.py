"""PRD Addendum A1: an honest second try at a trustworthy heatmap (bars written before any of this ran).

    cd "D:\\UH\\691\\final run"
    python scripts\\a1_occlusion.py        # GPU, a few minutes

A1.1  IG deletion with a FAIR control: random blocks with the same run lengths as the top-10% mask
      (descriptive; the 1d gate stands).
A1.2  Occlusion map (hide one joint for one 8-frame window; value = drop in the predicted class's
      probability). Bars: median Spearman(trained, fully randomised) < 0.3, and hiding the top 14 cells
      drops the probability >= 2x 14 random cells, with a paired bootstrap CI above 0.
A1.3  Only if A1.2 passes: fault localisation with the final ensemble's style (skill) head on the court acted
      faults, 18 cases, phases from data/contact_clean.csv. Bar: >= 13/18 hits and >= 4/6 in 2 of 3 types.
Same 300 held-out THETIS clips and seed-0 fold models as 1d (the sample is redrawn exactly as 1d drew it).
Writes results/addendum/a1.json (+ a1_fault_clips.csv when A1.3 runs) and figures/fig_a1_randomisation.png.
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

from finalrun.ig import hide, ig_maps, prob, random_mask, randomised, stage_names, top_mask  # noqa: E402
from finalrun.lab import apply_input  # noqa: E402
from finalrun.occlusion import (CUES, all_cells, block_random_mask, cell_mask, cue_share, fault_cases,  # noqa: E402
                                spearman_ties, to_map)
from finalrun.paths import DATA, FIGURES, KP, MANIFEST_COURT, MANIFEST_THETIS, MODELS, RESULTS  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.models.encoder import load_model  # noqa: E402

FRAC, PER_FOLD, N_RANDOM, TOP_CELLS, RAND_BAR, DEL_BAR = 0.10, 60, 3, 14, 0.3, 2.0


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 1) -> list[float]:
    rng = np.random.default_rng(seed)
    d = a - b
    m = [float(d[rng.integers(0, len(d), len(d))].mean()) for _ in range(2000)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


@torch.no_grad()
def probs_batched(model, X: np.ndarray, cls: np.ndarray, device: str, batch: int = 2048) -> np.ndarray:
    return np.concatenate([prob(model, X[i:i + batch], cls[i:i + batch], device) for i in range(0, len(X), batch)])


@torch.no_grad()
def skill_batched(models, X: np.ndarray, device: str, batch: int = 2048) -> np.ndarray:
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        out.append(np.mean([torch.sigmoid(m(xb)[1]).cpu().numpy() for m in models], 0))
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per-fold", type=int, default=PER_FOLD)
    args = ap.parse_args()
    tag = "smoke" if args.smoke else "lab"
    lab, mdir = RESULTS / tag, MODELS / tag
    out = RESULTS / ("smoke_addendum" if args.smoke else "addendum")
    lock = json.loads((RUN / ("LOCK_smoke.json" if args.smoke else "LOCK.json")).read_text())
    dec = json.loads((lab / "ablation_decision.json").read_text())
    chosen, kind = dec["chosen"], dec["chosen_input"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    X0, meta = build_arrays(pd.read_csv(MANIFEST_THETIS), KP, "rtmpose")
    X = apply_input(X0, kind)
    z = np.load(lab / f"{chosen}_logits.npz")
    rng1d = np.random.default_rng(0)                 # replays 1d's draws so the clips are the same 300
    rng = np.random.default_rng(11)                  # A1's own randomness

    ig_top, ig_block, oc_corr, oc_top, oc_rand, stages = [], [], [], [], [], None
    for k in range(5):
        model, _, _ = load_model(mdir / chosen / f"s0_f{k}.pt", device)
        stages = stage_names(model)
        te = z[f"s0_f{k}_test_idx"]
        idx = np.sort(rng1d.choice(te, size=min(args.per_fold, len(te)), replace=False))
        for _ in range(N_RANDOM * len(idx)):          # 1d's random-mask draws, replayed to keep rng1d in step
            random_mask((64, 17), FRAC, rng1d)
        x = X[idx]
        cls = z[f"s0_f{k}_test_logits"][np.searchsorted(te, idx)].argmax(1)
        p0 = prob(model, x, cls, device)
        # A1.1: IG top-10% vs fair block control
        a0 = ig_maps(model, x, cls, None, device=device)
        tops = [top_mask(a0[i], FRAC) for i in range(len(x))]
        ig_top.append(p0 - prob(model, np.stack([hide(x[i], tops[i]) for i in range(len(x))]).astype(np.float32), cls, device))
        blk = []
        for _ in range(N_RANDOM):
            xb = np.stack([hide(x[i], block_random_mask(tops[i], rng)) for i in range(len(x))]).astype(np.float32)
            blk.append(p0 - prob(model, xb, cls, device))
        ig_block.append(np.mean(blk, 0))
        # A1.2: occlusion maps for the trained model and each randomisation stage
        variants, cells = zip(*[all_cells(x[i]) for i in range(len(x))])
        V = np.concatenate(variants).astype(np.float32)
        C = np.repeat(cls, len(cells[0]))
        nC = len(cells[0])
        d_tr = (np.repeat(p0, nC) - probs_batched(model, V, C, device)).reshape(len(x), nC)
        corr_k = []
        for s in range(1, len(stages) + 1):
            mr = randomised(model, s, seed=k)
            pr0 = prob(mr, x, cls, device)
            d_r = (np.repeat(pr0, nC) - probs_batched(mr, V, C, device)).reshape(len(x), nC)
            corr_k.append([spearman_ties(d_tr[i], d_r[i]) for i in range(len(x))])
        oc_corr.append(np.array(corr_k))
        top_cells = [[cells[0][c] for c in np.argsort(d_tr[i])[::-1][:TOP_CELLS]] for i in range(len(x))]
        oc_top.append(p0 - prob(model, np.stack([hide(x[i], cell_mask(top_cells[i])) for i in range(len(x))])
                                .astype(np.float32), cls, device))
        rr = []
        for _ in range(N_RANDOM):
            xr = np.stack([hide(x[i], cell_mask([cells[0][c] for c in rng.choice(nC, TOP_CELLS, replace=False)]))
                           for i in range(len(x))]).astype(np.float32)
            rr.append(p0 - prob(model, xr, cls, device))
        oc_rand.append(np.mean(rr, 0))
        print(f"fold {k}: {len(x)} clips, {time.time() - t0:.0f}s", flush=True)

    ig_t, ig_b = np.concatenate(ig_top), np.concatenate(ig_block)
    occ = np.concatenate(oc_corr, 1)
    ot, orr = np.concatenate(oc_top), np.concatenate(oc_rand)
    full = float(np.median(occ[-1]))
    o_ci = paired_ci(ot, orr)
    a12_rand = full < RAND_BAR
    a12_del = bool(ot.mean() > 0 and ot.mean() >= DEL_BAR * max(orr.mean(), 0) and o_ci[0] > 0)
    ig1d = json.loads((lab / "ig_sanity.json").read_text())
    res = {"lock": lock["locked_at"], "clips": int(len(ig_t)), "config": chosen,
           "A1_1_ig_deletion_fair_control": {
               "mean_drop_top": round(float(ig_t.mean()), 4), "mean_drop_block_random": round(float(ig_b.mean()), 4),
               "ratio": round(float(ig_t.mean() / ig_b.mean()), 2) if ig_b.mean() > 0 else None,
               "paired_difference_ci95": paired_ci(ig_t, ig_b),
               "1d_scattered_random_drop_for_reference": ig1d["deletion"]["mean_drop_random"],
               "status": "descriptive (the 1d gate stands)"},
           "A1_2_occlusion": {
               "randomisation": {"bar": f"median Spearman(trained, fully randomised) < {RAND_BAR}",
                                 "stages": stages,
                                 "median_spearman_by_stage": [round(float(np.median(r)), 3) for r in occ],
                                 "fully_randomised": round(full, 3), "passes": bool(a12_rand),
                                 "ig_1d_for_comparison": ig1d["randomisation"]["median_spearman_by_stage"]},
               "deletion": {"bar": f"top {TOP_CELLS} cells drop >= {DEL_BAR}x {TOP_CELLS} random cells, CI > 0",
                            "mean_drop_top": round(float(ot.mean()), 4), "mean_drop_random": round(float(orr.mean()), 4),
                            "ratio": round(float(ot.mean() / orr.mean()), 2) if orr.mean() > 0 else None,
                            "paired_difference_ci95": o_ci, "passes": a12_del,
                            "note": "partly built in for occlusion: cells are ranked by their own single drops"},
               "passes": bool(a12_rand and a12_del)}}

    if res["A1_2_occlusion"]["passes"]:
        res["A1_3_fault_localisation"] = fault_test(args, device, kind)
    else:
        res["A1_3_fault_localisation"] = "not run: A1.2 did not pass both bars (PRD A1.3)"
    res["minutes"] = round((time.time() - t0) / 60, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "a1.json").write_text(json.dumps(res, indent=2))
    figure(res, FIGURES / ("smoke" if args.smoke else "") / "fig_a1_randomisation.png")
    show = {k: v for k, v in res.items() if k != "A1_3_fault_localisation"}
    a13 = res["A1_3_fault_localisation"]
    show["A1_3"] = a13 if isinstance(a13, str) else {k: a13[k] for k in ("hits", "n_cases", "by_type", "passes")}
    print(json.dumps(show, indent=1))


def fault_test(args, device: str, kind: str) -> dict:
    tf = json.loads((RESULTS / ("smoke_final" if args.smoke else "final") / "train_final.json").read_text())
    mdir = MODELS / ("smoke_final" if args.smoke else "final")
    for m in tf["models"]:
        if md5(mdir / m["file"]) != m["md5"]:
            sys.exit(f"{m['file']} does not match train_final.json: stop")
    models = [load_model(mdir / m["file"], device)[0] for m in tf["models"]]
    man = pd.read_csv(MANIFEST_COURT)
    man = man[(man.status == "good") & man.stroke.isin(["foreflat", "backhand2h", "serflat"])
              & man.condition.isin(["ball", "fault"])].reset_index(drop=True)
    X0, meta = build_arrays(man, KP, "rtmpose")
    X = apply_input(X0, kind)
    contact = pd.read_csv(DATA / "contact_clean.csv").set_index("clip_id").c64
    rows = []
    for i, r in meta.iterrows():
        V, cells = all_cells(X[i])
        s0 = skill_batched(models, X[i:i + 1], device)[0]
        m = to_map(s0 - skill_batched(models, V.astype(np.float32), device), cells)
        c = int(contact[r.clip_id])
        rows.append({"clip_id": r.clip_id, "subject": r.subject, "stroke": r.stroke, "condition": r.condition,
                     "fault": r.fault, "style": round(float(s0), 4), "contact64": c,
                     **{f"share_{f}": cue_share(m, f, c) for f in CUES}})
    d = pd.DataFrame(rows)
    out = RESULTS / ("smoke_addendum" if args.smoke else "addendum")
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "a1_fault_clips.csv", index=False)
    r = fault_cases(d)
    r["bar"] = ">= 13/18 hits and >= 4/6 in 2 of 3 fault types (the original Test A bar)"
    r["tier"] = "A, flagged: court acted faults seen before"
    return r


def figure(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res["A1_2_occlusion"]["randomisation"]
    xs = ["trained"] + r["stages"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(range(len(xs)), [1.0] + r["ig_1d_for_comparison"], marker="o", color="#AEB8C2", label="integrated gradients (1d)")
    ax.plot(range(len(xs)), [1.0] + r["median_spearman_by_stage"], marker="o", color="#2A62C9", label="occlusion (A1)")
    ax.axhline(RAND_BAR, ls=":", color="#13202E")
    ax.set_xticks(range(len(xs)), xs, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("median Spearman vs trained map")
    ax.set_title("Does the heatmap change when the model is randomised?", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
