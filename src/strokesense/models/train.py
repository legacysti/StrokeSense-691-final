"""Training loop for the StrokeEncoder (early stopping on validation macro-F1)."""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from strokesense.models.encoder import EncoderConfig, StrokeEncoder, augment, predict_arrays


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit(X: np.ndarray, y: np.ndarray, skill: np.ndarray, tr: np.ndarray, va: np.ndarray,
        cfg: EncoderConfig, seed: int, device: str) -> tuple[StrokeEncoder, dict]:
    """Train on rows `tr`, early-stop on macro-F1 of rows `va`. Returns best model + history."""
    set_seed(seed)
    model = StrokeEncoder(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    ce, bce = nn.CrossEntropyLoss(label_smoothing=0.05), nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(X[tr]).to(device)
    yt = torch.from_numpy(y[tr]).long().to(device)
    st = torch.from_numpy(skill[tr]).float().to(device)
    gen = torch.Generator(device=device).manual_seed(seed)

    best, best_f1, bad, hist = None, -1.0, 0, []
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=gen, device=device)
        tot = 0.0
        for i in range(0, len(tr), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            if len(b) < 2:
                continue
            xb = augment(Xt[b], cfg.noise_std, gen, cfg)
            lo, sl, _ = model(xb)
            loss = ce(lo, yt[b]) + cfg.skill_weight * bce(sl, st[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        p, _, _ = predict_arrays(model, X[va], device)
        f1 = f1_score(y[va], p.argmax(1), average="macro")
        hist.append({"epoch": ep, "train_loss": tot / len(tr), "val_macro_f1": f1})
        if f1 > best_f1:
            best_f1, best, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best)
    return model, {"best_val_macro_f1": best_f1, "epochs_run": len(hist), "history": hist}
