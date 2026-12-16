"""Stage 1 lab runs on THETIS (PRD §5 1a + 1b): 5 seeds x 5-fold by player, nothing from the court.

    cd "D:\\UH\\691\\final run"
    python scripts\\lab_runs.py ablation            # A_hip, B_shoulder, C_upper, A_hip_noaug
    python scripts\\lab_decide.py ablation          # applies the pre-registered rule -> chosen input
    python scripts\\lab_runs.py learning_curve      # LC_25 / 50 / 75 with the chosen input
    python scripts\\lab_decide.py learning_curve

A finished config is skipped on a rerun (its results file exists) unless --force; so a crash only costs the
config that was running. --smoke = 2 epochs, 1 seed, for a quick pipeline check (writes under results/smoke).

Per config, writes:
  results/lab/<name>.json          summary + one row per seed x fold (acc, macro-F1, skill AUC, players used)
  results/lab/<name>_preds.csv     one row per held-out clip per seed
  results/lab/<name>_logits.npz    raw stroke and skill logits for test AND validation players per seed x fold
                                   (stage 1f calibration fits temperature on validation players only)
  models/lab/<name>/s<seed>_f<fold>.pt
Model, training loop, folds and validation split are the shared, unchanged strokesense code.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402

from finalrun.lab import apply_input, subsample_subjects  # noqa: E402
from finalrun.paths import CONFIGS, KP, MANIFEST_THETIS, MODELS, RESULTS  # noqa: E402
from strokesense.constants import STROKES  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.data.splits import loso_folds, val_split  # noqa: E402
from strokesense.models.encoder import EncoderConfig, save_model  # noqa: E402
from strokesense.models.train import fit  # noqa: E402


@torch.no_grad()
def raw_logits(model, X: np.ndarray, device: str, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    L, S = [], []
    for i in range(0, len(X), batch):
        lo, sl, _ = model(torch.from_numpy(X[i:i + batch]).to(device))
        L.append(lo.cpu()); S.append(sl.cpu())
    return torch.cat(L).numpy(), torch.cat(S).numpy()


def encoder_config(spec: dict, smoke: bool) -> EncoderConfig:
    over = {}
    if spec.get("aug"):
        over = {k: v for k, v in json.loads((CONFIGS / spec["aug"]).read_text()).items() if not k.startswith("_")}
    cfg = EncoderConfig(**over)
    if smoke:
        cfg.epochs, cfg.patience = 2, 1
    return cfg


def run_config(name: str, spec: dict, X0: np.ndarray, meta: pd.DataFrame, y: np.ndarray, skill: np.ndarray,
               seeds: int, device: str, out: Path, models: Path, smoke: bool) -> dict:
    X = apply_input(X0, spec["input"])
    cfg = encoder_config(spec, smoke)
    frac = float(spec.get("train_frac", 1.0))
    t0 = time.time()
    runs, preds, arrays = [], [], {}
    for seed in range(seeds):
        for k, (tr, te) in enumerate(loso_folds(meta, seed=seed)):
            fit_idx, val_idx = val_split(meta, tr, seed=seed)
            fit_idx = subsample_subjects(meta, fit_idx, frac, seed=1000 * seed + k)
            model, info = fit(X, y, skill, fit_idx, val_idx, cfg, seed, device)
            lt, st = raw_logits(model, X[te], device)
            lv, sv = raw_logits(model, X[val_idx], device)
            p = torch.softmax(torch.from_numpy(lt), -1).numpy()
            s = 1 / (1 + np.exp(-st))
            pred = p.argmax(1)
            runs.append({"seed": seed, "fold": k, "n_test": int(len(te)),
                         "n_train_players": int(meta.subject.iloc[fit_idx].nunique()),
                         "acc": float(accuracy_score(y[te], pred)),
                         "macro_f1": float(f1_score(y[te], pred, average="macro")),
                         "skill_auc": float(roc_auc_score(skill[te], s)),
                         "epochs": info["epochs_run"], "val_macro_f1": float(info["best_val_macro_f1"])})
            for i, row in enumerate(te):
                preds.append({"clip_id": meta.clip_id[row], "subject": meta.subject[row], "seed": seed,
                              "fold": k, "true": STROKES[y[row]], "pred": STROKES[pred[i]],
                              "p_top": float(p[i].max()), "p_true": float(p[i, y[row]]),
                              "skill": int(skill[row]), "skill_score": float(s[i])})
            key = f"s{seed}_f{k}"
            arrays.update({f"{key}_test_idx": te, f"{key}_test_logits": lt, f"{key}_test_skill": st,
                           f"{key}_val_idx": val_idx, f"{key}_val_logits": lv, f"{key}_val_skill": sv})
            mdir = models / name
            mdir.mkdir(parents=True, exist_ok=True)
            save_model(mdir / f"{key}.pt", model.cpu(), cfg, {"input": spec["input"], "seed": seed, "fold": k,
                                                               "train_frac": frac, "trained_on": "THETIS fold"})
            r = runs[-1]
            print(f"  {name} seed {seed} fold {k}: acc {r['acc']:.3f} skillAUC {r['skill_auc']:.3f} "
                  f"({r['n_train_players']} players, {r['epochs']} ep, {time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(runs)
    by_seed = df.groupby("seed")[["acc", "macro_f1", "skill_auc"]].mean()
    summary = {m: {"mean": round(float(by_seed[m].mean()), 4),
                   "sd_over_seeds": round(float(by_seed[m].std()), 4) if seeds > 1 else None,
                   "sd_over_folds": round(float(df[m].std()), 4)} for m in ["acc", "macro_f1", "skill_auc"]}
    result = {"name": name, "spec": spec, "config": cfg.to_dict(), "seeds": seeds, "summary": summary,
              "runs": runs, "minutes": round((time.time() - t0) / 60, 1), "device": device,
              "torch": torch.__version__, "python": platform.python_version(), "smoke": smoke,
              "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).to_csv(out / f"{name}_preds.csv", index=False)
    np.savez_compressed(out / f"{name}_logits.npz", **arrays)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))   # written last = the "done" marker
    print(f"{name}: acc {summary['acc']['mean']:.3f} (sd seeds {summary['acc']['sd_over_seeds']}), "
          f"skill AUC {summary['skill_auc']['mean']:.3f}, {result['minutes']} min", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ablation", "learning_curve"])
    ap.add_argument("--only", nargs="*", help="run only these config names")
    ap.add_argument("--force", action="store_true", help="rerun configs that already have results")
    ap.add_argument("--smoke", action="store_true", help="2 epochs, 1 seed; writes under results/smoke")
    args = ap.parse_args()

    plan = json.loads((CONFIGS / "lab_configs.json").read_text())
    specs = {k: dict(v) for k, v in plan[args.stage].items()}
    out = RESULTS / ("smoke" if args.smoke else "lab")
    models = MODELS / ("smoke" if args.smoke else "lab")
    if args.stage == "learning_curve":
        dec = out / "ablation_decision.json"
        if not dec.exists():
            sys.exit(f"run the ablation and `python scripts/lab_decide.py ablation` first ({dec} is missing)")
        chosen_input = json.loads(dec.read_text())["chosen_input"]
        for s in specs.values():
            s["input"] = chosen_input
    if args.only:
        specs = {k: v for k, v in specs.items() if k in args.only}
    seeds = 1 if args.smoke else int(plan["seeds"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta_m = pd.read_csv(MANIFEST_THETIS)
    X0, meta = build_arrays(meta_m, KP, "rtmpose")
    y = meta.stroke.map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    skill = meta.skill.astype(int).to_numpy()
    print(f"device {device} | torch {torch.__version__} | {len(X0)} THETIS clips | seeds {seeds} | "
          f"configs {list(specs)}", flush=True)
    for name, spec in specs.items():
        if (out / f"{name}.json").exists() and not args.force:
            print(f"{name}: already done, skipping (use --force to rerun)")
            continue
        run_config(name, spec, X0, meta, y, skill, seeds, device, out, models, args.smoke)


if __name__ == "__main__":
    main()
