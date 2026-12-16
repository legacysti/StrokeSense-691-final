"""Stage 1d: can the integrated-gradients heatmaps be trusted? (PRD §5 1d, §6)

1. Model randomisation (cascading, top layer first): if the heatmap barely changes when the weights are
   replaced by random ones, it is not reading what the model learned. Bar: median Spearman between the
   trained-model map and the fully randomised map < 0.3.
2. Deletion: hide the 10% of joint x time cells the heatmap ranks highest vs a random 10%. Hidden cells are
   filled by interpolating that joint over time from its unhidden frames (a fully hidden joint is held at
   its mean position). Bar: the drop in the explained class's probability is >= 2x the random drop.
3. Baseline (descriptive): zero pose (the old RQ4 setting) vs the mean THETIS pose: share of attribution
   on the hips, and how similar the two maps are.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from strokesense.constants import J

HIPS = [J["l_hip"], J["r_hip"]]


def ig_maps(model: nn.Module, x: np.ndarray, cls: np.ndarray, baseline: np.ndarray | None = None,
            steps: int = 32, device: str = "cpu", batch: int = 64) -> np.ndarray:
    """x[N, T, 17, 2] -> |IG| for the stroke logit `cls[i]`, summed over (x, y): [N, T, 17], each clip
    normalised to sum 1. baseline[T, 17, 2] (None = zero pose)."""
    model.eval()
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device)
    b = torch.zeros(x.shape[1:], device=device) if baseline is None else torch.from_numpy(baseline).to(device)
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).to(device)
        cb = torch.from_numpy(cls[i:i + batch]).long().to(device)
        diff = xb - b
        grads = torch.zeros_like(xb)
        for a in alphas:
            xi = (b + a * diff).detach().requires_grad_(True)
            lo, _, _ = model(xi)
            g, = torch.autograd.grad(lo.gather(1, cb[:, None]).sum(), xi)
            grads += g / steps
        att = (diff * grads).abs().sum(-1)
        out.append((att / att.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)).detach().cpu().numpy())
    return np.concatenate(out)


def stage_names(model: nn.Module) -> list[str]:
    """Cascading randomisation order: stroke head, then the conv blocks from the top, then the stem."""
    return ["stroke_head"] + [f"blocks.{i}" for i in reversed(range(len(model.blocks)))] + ["stem"]


def randomised(model: nn.Module, n_stages: int, seed: int = 0) -> nn.Module:
    """A copy of `model` with its top `n_stages` stages re-initialised (weights and batch-norm statistics)."""
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    for name in stage_names(model)[:n_stages]:
        for mod in m.get_submodule(name).modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.reset_running_stats()
    return m.eval()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a.ravel())).astype(float)
    rb = np.argsort(np.argsort(b.ravel())).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def hide(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """x[T, 17, 2], mask[T, 17] True = hidden -> hidden cells interpolated over time per joint."""
    out = x.copy()
    t = np.arange(len(x))
    for j in range(x.shape[1]):
        m = mask[:, j]
        if not m.any():
            continue
        if m.all():
            out[:, j] = x[:, j].mean(0)
            continue
        for d in range(2):
            out[m, j, d] = np.interp(t[m], t[~m], x[~m, j, d])
    return out


@torch.no_grad()
def prob(model: nn.Module, x: np.ndarray, cls: np.ndarray, device: str = "cpu") -> np.ndarray:
    lo, _, _ = model(torch.from_numpy(x).to(device))
    return torch.softmax(lo, -1).gather(1, torch.from_numpy(cls).long().to(device)[:, None]).squeeze(1).cpu().numpy()


def top_mask(att: np.ndarray, frac: float = 0.10) -> np.ndarray:
    k = int(round(frac * att.size))
    flat = np.zeros(att.size, bool)
    flat[np.argsort(att.ravel())[::-1][:k]] = True
    return flat.reshape(att.shape)


def random_mask(shape: tuple, frac: float, rng: np.random.Generator) -> np.ndarray:
    k = int(round(frac * np.prod(shape)))
    flat = np.zeros(int(np.prod(shape)), bool)
    flat[rng.choice(flat.size, size=k, replace=False)] = True
    return flat.reshape(shape)
