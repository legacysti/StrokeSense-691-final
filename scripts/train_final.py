"""Stage 2: train the 5 final models on all of THETIS with the locked setup (PRD §5 Stage 2, LOCK.json).

    cd "D:\\UH\\691\\final run"
    python scripts\\train_final.py          # ~5 min on the GPU

Refuses to run without LOCK.json, or if the locked augmentation config has changed since the lock.
Refuses to overwrite existing final models (they are what the court evaluation is tied to).
Writes models/final/encoder_s<seed>.pt and results/final/train_final.json (with each model's md5).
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

from finalrun.lab import apply_input  # noqa: E402
from finalrun.paths import CONFIGS, KP, MANIFEST_THETIS, MODELS, RESULTS  # noqa: E402
from strokesense.constants import STROKES  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.data.splits import val_split  # noqa: E402
from strokesense.models.encoder import EncoderConfig, save_model  # noqa: E402
from strokesense.models.train import fit  # noqa: E402


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 epochs, uses LOCK_smoke.json, writes models/smoke_final")
    args = ap.parse_args()
    lock_path = RUN / ("LOCK_smoke.json" if args.smoke else "LOCK.json")
    if not lock_path.exists():
        sys.exit(f"{lock_path.name} is missing: run `python scripts/lock_stage2.py` first (PRD Stage 2)")
    lock = json.loads(lock_path.read_text())
    if lock["files"]["configs/aug_final.json"] != md5(CONFIGS / "aug_final.json"):
        sys.exit("configs/aug_final.json changed after the lock: stop (a change needs a dated addendum)")
    mdir = MODELS / ("smoke_final" if args.smoke else "final")
    if any(mdir.glob("encoder_s*.pt")):
        sys.exit(f"{mdir} already holds final models: not overwriting them")
    m = lock["decisions"]["model"]
    cfg = EncoderConfig(**m["augmentation"])
    if args.smoke:
        cfg.epochs, cfg.patience = 2, 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    X0, meta = build_arrays(pd.read_csv(MANIFEST_THETIS), KP, "rtmpose")
    X = apply_input(X0, m["input"])
    y = meta.stroke.map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    skill = meta.skill.astype(int).to_numpy()
    all_idx = np.arange(len(X))
    mdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in m["seeds"]:
        fit_idx, val_idx = val_split(meta, all_idx, seed=s)
        model, info = fit(X, y, skill, fit_idx, val_idx, cfg, s, device)
        path = mdir / f"encoder_s{s}.pt"
        save_model(path, model.cpu(), cfg, {"input": m["input"], "seed": s, "trained_on": "THETIS all players",
                                            "val_players": sorted(meta.subject.iloc[val_idx].unique().tolist()),
                                            "val_macro_f1": info["best_val_macro_f1"], "lock": lock["locked_at"]})
        rows.append({"seed": s, "file": path.name, "md5": md5(path), "val_macro_f1": round(info["best_val_macro_f1"], 4),
                     "epochs": info["epochs_run"], "n_fit_players": int(meta.subject.iloc[fit_idx].nunique())})
        print(f"seed {s}: val macro-F1 {info['best_val_macro_f1']:.3f}, {info['epochs_run']} epochs -> {path.name} "
              f"({time.time() - t0:.0f}s)", flush=True)
    out = RESULTS / ("smoke_final" if args.smoke else "final")
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_final.json").write_text(json.dumps(
        {"lock": lock["locked_at"], "input": m["input"], "config": cfg.to_dict(), "device": device,
         "torch": torch.__version__, "models": rows, "minutes": round((time.time() - t0) / 60, 1),
         "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"wrote {out / 'train_final.json'}")


if __name__ == "__main__":
    main()
