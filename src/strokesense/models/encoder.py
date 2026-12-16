"""Run 2/4 model: temporal 1D-CNN over keypoint sequences with a stroke head and a skill head.

Input  x[B, T, 17, 2] (normalized, right-handed form)
Output stroke_logits[B, 12], skill_logit[B], embedding[B, width]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from strokesense.constants import STROKES


@dataclass
class EncoderConfig:
    width: int = 128
    depth: int = 4
    kernel: int = 5
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-3
    skill_weight: float = 0.5     # loss = CE(stroke) + skill_weight * BCE(skill)
    noise_std: float = 0.02       # augmentation, torso units
    epochs: int = 80
    patience: int = 12
    batch_size: int = 64

    aug_p: float = 0.5
    aug_tilt_deg: float = 0.0
    aug_aspect_lo: float = 1.0
    aug_aspect_hi: float = 1.0
    aug_pad_min_frac: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


class Block(nn.Module):
    def __init__(self, w: int, k: int, dilation: int, p: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(w, w, k, padding=dilation * (k // 2), dilation=dilation),
            nn.BatchNorm1d(w), nn.GELU(), nn.Dropout(p),
            nn.Conv1d(w, w, k, padding=dilation * (k // 2), dilation=dilation),
            nn.BatchNorm1d(w))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class StrokeEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig, n_joints: int = 17):
        super().__init__()
        c_in = n_joints * 2 * 2  # positions + velocities
        self.stem = nn.Sequential(nn.Conv1d(c_in, cfg.width, 1), nn.BatchNorm1d(cfg.width), nn.GELU())
        self.blocks = nn.Sequential(*[Block(cfg.width, cfg.kernel, 2 ** i, cfg.dropout)
                                      for i in range(cfg.depth)])
        self.drop = nn.Dropout(cfg.dropout)
        self.stroke_head = nn.Linear(cfg.width, len(STROKES))
        self.skill_head = nn.Linear(cfg.width, 1)

    @staticmethod
    def features(x: torch.Tensor) -> torch.Tensor:
        """[B, T, J, 2] -> [B, C, T] positions and velocities as channels."""
        B, T, Jn, _ = x.shape
        pos = x.reshape(B, T, Jn * 2)
        vel = torch.diff(pos, dim=1, prepend=pos[:, :1])
        return torch.cat([pos, vel], -1).transpose(1, 2)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(self.features(x)))
        return h.mean(-1)

    def forward(self, x: torch.Tensor):
        e = self.embed(x)
        z = self.drop(e)
        return self.stroke_head(z), self.skill_head(z).squeeze(-1), e


def filming_augment(x: torch.Tensor, cfg: EncoderConfig, gen=None) -> torch.Tensor:
    batch, frames = x.shape[:2]

    def draw():
        return torch.rand(batch, generator=gen, device=x.device)

    if cfg.aug_p == 0:
        return x
    if cfg.aug_tilt_deg:
        angles = torch.deg2rad((2 * draw() - 1) * cfg.aug_tilt_deg) * (draw() < cfg.aug_p)
        cos, sin = angles.cos()[:, None, None], angles.sin()[:, None, None]
        a, b = x.unbind(-1)
        x = torch.stack((cos * a - sin * b, sin * a + cos * b), dim=-1)
    if (cfg.aug_aspect_lo, cfg.aug_aspect_hi) != (1, 1):
        low, high = np.log([cfg.aug_aspect_lo, cfg.aug_aspect_hi])
        scale = torch.exp(low + draw() * (high - low))
        scale = torch.where(draw() < cfg.aug_p, scale, 1.0)
        x = torch.stack((x[..., 0] * scale[:, None, None], x[..., 1]), dim=-1)
    if cfg.aug_pad_min_frac < 1 and frames > 1:
        fraction = cfg.aug_pad_min_frac + draw() * (1 - cfg.aug_pad_min_frac)
        length = (frames * fraction).round().long().clamp(2, frames)
        length = torch.where(draw() < cfg.aug_p, length, frames)
        start = (draw() * (frames - length + 1)).long()
        t = torch.arange(frames, device=x.device) - start[:, None]
        src = (t * (frames - 1) / (length[:, None] - 1)).clamp(0, frames - 1)
        lo = src.long()
        indices = torch.arange(batch, device=x.device)[:, None]
        x = torch.lerp(x[indices, lo], x[indices, (lo + 1).clamp(max=frames - 1)],
                       (src - lo)[..., None, None])
    return x


def augment(x: torch.Tensor, noise_std: float, gen: torch.Generator | None = None,
            cfg: EncoderConfig | None = None) -> torch.Tensor:
    """Gaussian jitter, small global scale, and a random time crop-and-stretch. No mirroring:
    mirroring swaps forehand/backhand semantics."""
    B, T = x.shape[:2]
    if cfg is not None:
        x = filming_augment(x, cfg, gen)
    out = x + noise_std * torch.randn(x.shape, generator=gen, device=x.device)
    scale = 1 + 0.05 * (2 * torch.rand(B, 1, 1, 1, generator=gen, device=x.device) - 1)
    out = out * scale
    # time crop: keep 85-100% of the clip, stretch back to T
    keep = (0.85 + 0.15 * torch.rand(B, generator=gen, device=x.device))
    start = (1 - keep) * torch.rand(B, generator=gen, device=x.device)
    grid_t = start[:, None] + keep[:, None] * torch.linspace(0, 1, T, device=x.device)[None]  # [B, T] in [0,1]
    src = grid_t * (T - 1)
    lo = src.floor().long().clamp(0, T - 1)
    hi = (lo + 1).clamp(max=T - 1)
    w = (src - lo.float())[..., None, None]
    idx = torch.arange(B, device=x.device)[:, None]
    return out[idx, lo] * (1 - w) + out[idx, hi] * w


@torch.no_grad()
def predict_arrays(model: StrokeEncoder, X: np.ndarray, device: str = "cpu", batch: int = 256):
    """X[N, T, 17, 2] -> (stroke_probs[N, 12], skill_prob[N], embedding[N, width])."""
    model.eval()
    P, S, E = [], [], []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        lo, sl, e = model(xb)
        P.append(torch.softmax(lo, -1).cpu()); S.append(torch.sigmoid(sl).cpu()); E.append(e.cpu())
    return torch.cat(P).numpy(), torch.cat(S).numpy(), torch.cat(E).numpy()


def save_model(path, model: StrokeEncoder, cfg: EncoderConfig, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(), "strokes": list(STROKES),
                **(extra or {})}, path)


def load_model(path, device: str = "cpu") -> tuple[StrokeEncoder, EncoderConfig, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = EncoderConfig(**ck["config"])
    model = StrokeEncoder(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg, ck
