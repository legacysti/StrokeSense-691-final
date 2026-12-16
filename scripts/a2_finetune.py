"""PRD Addendum A2: cross-player fine-tuning on court (design and bar written before this code).

    cd "D:\\UH\\691\\final run"
    python scripts\\a2_finetune.py          # GPU, a few minutes

For each direction (P1 -> P2, P2 -> P1): start from each of the 5 locked final models, fine-tune ALL layers on
the training player's normal court clips (ball + shadow) mixed with an equal-size THETIS draw per epoch, with
the fixed recipe below (no early stopping: the test player is never used for any choice), then ensemble the 5
(raw mean) and test on the other player's ball / shadow / fault clips. Compared with the zero-shot final
ensemble on the SAME clips (results/court/preds_court_final.csv), exact paired McNemar per direction.
Bar: ball gain >= 5 points averaged over both directions AND > 0 in both. The zero-shot 0.743 stays the headline.
Single pass: refuses to run again once results/addendum/a2.json exists.
Writes results/addendum/a2.json, a2_preds.csv, models/a2/<direction>/encoder_s<seed>.pt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from math import comb
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from finalrun.lab import apply_input  # noqa: E402
from finalrun.paths import KP, MANIFEST_COURT, MANIFEST_THETIS, MODELS, RESULTS  # noqa: E402
from strokesense.constants import STROKES  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.models.encoder import EncoderConfig, augment, load_model, save_model  # noqa: E402

RECIPE = {"epochs": 15, "lr": 1e-4, "weight_decay": 1e-3, "batch_size": 32, "label_smoothing": 0.05,
          "thetis_replay": "equal-size random THETIS draw per epoch", "layers": "all", "early_stopping": None}
BAR_GAIN = 0.05


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b = correct (bool) for the same clips under two models."""
    only_b, only_a = int((~a & b).sum()), int((a & ~b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only_zero_shot_right": only_a, "only_finetuned_right": only_b, "p_exact": round(p, 4)}


def finetune(model: nn.Module, cfg: EncoderConfig, Xc, yc, Xt, yt, st, seed: int, device: str,
             epochs: int) -> nn.Module:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    ce = nn.CrossEntropyLoss(label_smoothing=RECIPE["label_smoothing"], reduction="none")
    bce = nn.BCEWithLogitsLoss(reduction="none")
    Xc_t, yc_t = torch.from_numpy(Xc).to(device), torch.from_numpy(yc).long().to(device)
    for _ in range(epochs):
        model.train()
        ti = rng.choice(len(Xt), size=len(Xc), replace=False)
        X = torch.cat([Xc_t, torch.from_numpy(Xt[ti]).to(device)])
        y = torch.cat([yc_t, torch.from_numpy(yt[ti]).long().to(device)])
        s = torch.cat([torch.zeros(len(Xc), device=device), torch.from_numpy(st[ti]).float().to(device)])
        is_thetis = torch.cat([torch.zeros(len(Xc), device=device), torch.ones(len(ti), device=device)])
        perm = torch.randperm(len(X), generator=gen, device=device)
        for i in range(0, len(X), RECIPE["batch_size"]):
            b = perm[i:i + RECIPE["batch_size"]]
            if len(b) < 2:
                continue
            lo, sl, _ = model(augment(X[b], cfg.noise_std, gen, cfg))
            loss = ce(lo, y[b]).mean() + cfg.skill_weight * (bce(sl, s[b]) * is_thetis[b]).sum() / is_thetis[b].sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


@torch.no_grad()
def ensemble_probs(models, X: np.ndarray, device: str) -> np.ndarray:
    return np.mean([torch.softmax(m(torch.from_numpy(X).to(device))[0], -1).cpu().numpy() for m in models], 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 epoch; LOCK_smoke / smoke_final / smoke_court")
    args = ap.parse_args()
    sm = args.smoke
    lock = json.loads((RUN / ("LOCK_smoke.json" if sm else "LOCK.json")).read_text())
    tf = json.loads((RESULTS / ("smoke_final" if sm else "final") / "train_final.json").read_text())
    fdir = MODELS / ("smoke_final" if sm else "final")
    out = RESULTS / ("smoke_addendum" if sm else "addendum")
    if (out / "a2.json").exists():
        sys.exit(f"{out / 'a2.json'} exists: A2 is a single pass. Not running again.")
    for m in tf["models"]:
        if md5(fdir / m["file"]) != m["md5"]:
            sys.exit(f"{m['file']} does not match train_final.json: stop")
    kind = lock["decisions"]["model"]["input"]
    epochs = 1 if sm else RECIPE["epochs"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    tm = pd.read_csv(MANIFEST_THETIS)
    Xt0, tmeta = build_arrays(tm, KP, "rtmpose")
    Xt = apply_input(Xt0, kind)
    yt = tmeta.stroke.map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    st = tmeta.skill.astype(int).to_numpy()
    cm = pd.read_csv(MANIFEST_COURT)
    cm = cm[cm.status == "good"].reset_index(drop=True)
    Xc0, cmeta = build_arrays(cm, KP, "rtmpose")
    Xc = apply_input(Xc0, kind)
    yc = cmeta.stroke.map({s: i for i, s in enumerate(STROKES)}).to_numpy()
    zs = pd.read_csv(RESULTS / ("smoke_court" if sm else "court") / "preds_court_final.csv").set_index("clip_id")

    base_models = [load_model(fdir / m["file"], device)[0] for m in tf["models"]]
    thetis_before = float((ensemble_probs(base_models, Xt, device).argmax(1) == yt).mean())
    res, rows = {"lock": lock["locked_at"], "recipe": RECIPE, "bar": f"ball gain >= {BAR_GAIN} averaged over both "
                 "directions AND > 0 in both", "directions": {}}, []
    for train_p, test_p in (("P1", "P2"), ("P2", "P1")):
        tr = ((cmeta.subject == train_p) & cmeta.condition.isin(["ball", "shadow"])).to_numpy()
        te = (cmeta.subject == test_p).to_numpy()
        tuned = []
        for m in tf["models"]:
            model, cfg, _ = load_model(fdir / m["file"], device)
            model = finetune(model, cfg, Xc[tr], yc[tr], Xt, yt, st, seed=int(m["seed"]), device=device, epochs=epochs)
            path = MODELS / ("smoke_a2" if sm else "a2") / f"{train_p}_to_{test_p}" / m["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            save_model(path, model.cpu(), cfg, {"finetuned_on": f"court {train_p} ball+shadow", "from": m["file"],
                                                "from_md5": m["md5"], "recipe": RECIPE, "epochs": epochs})
            tuned.append(model.to(device).eval())
            print(f"  {train_p}->{test_p} seed {m['seed']} fine-tuned ({time.time() - t0:.0f}s)", flush=True)
        P = ensemble_probs(tuned, Xc[te], device)
        d = cmeta[te][["clip_id", "subject", "stroke", "condition", "fault"]].copy()
        d["pred_ft"] = [STROKES[i] for i in P.argmax(1)]
        d["pred_zero_shot"] = zs.loc[d.clip_id, "pred"].to_numpy()
        d["direction"] = f"{train_p}->{test_p}"
        rows.append(d)
        block = {}
        for cond in ("ball", "shadow", "fault"):
            g = d[d.condition == cond]
            a, b = (g.pred_zero_shot == g.stroke).to_numpy(), (g.pred_ft == g.stroke).to_numpy()
            block[cond] = {"n": int(len(g)), "zero_shot": round(float(a.mean()), 4), "finetuned": round(float(b.mean()), 4),
                           "gain": round(float(b.mean() - a.mean()), 4), **mcnemar_exact(a, b)}
        g = d[d.condition == "ball"]
        block["ball_per_stroke"] = {s: {"zero_shot": round(float((h.pred_zero_shot == s).mean()), 3),
                                        "finetuned": round(float((h.pred_ft == s).mean()), 3), "n": int(len(h))}
                                    for s, h in g.groupby("stroke")}
        block["n_train_clips"] = int(tr.sum())
        block["thetis_acc_after (descriptive; THETIS was the final models' training data)"] = round(float(
            (ensemble_probs(tuned, Xt, device).argmax(1) == yt).mean()), 4)
        res["directions"][f"{train_p}->{test_p}"] = block
        print(f"{train_p}->{test_p}: ball {block['ball']['zero_shot']:.3f} -> {block['ball']['finetuned']:.3f} "
              f"(p={block['ball']['p_exact']}), shadow {block['shadow']['zero_shot']:.3f} -> "
              f"{block['shadow']['finetuned']:.3f}, faults {block['fault']['zero_shot']:.3f} -> "
              f"{block['fault']['finetuned']:.3f}", flush=True)
    gains = [v["ball"]["gain"] for v in res["directions"].values()]
    res["thetis_acc_before"] = round(thetis_before, 4)
    res["ball_gain_mean"] = round(float(np.mean(gains)), 4)
    res["passes"] = bool(np.mean(gains) >= BAR_GAIN and all(g > 0 for g in gains))
    res["verdict"] = ("fine-tuning on one player helps the other (same camera and court)" if res["passes"]
                      else "no reliable gain from one other player's clips")
    res["minutes"] = round((time.time() - t0) / 60, 1)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out / "a2_preds.csv", index=False)
    (out / "a2.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("ball_gain_mean", "passes", "verdict", "thetis_acc_before")}, indent=1))


if __name__ == "__main__":
    main()
