import torch
from strokesense.models.encoder import EncoderConfig, augment, filming_augment


def legacy_augment(x: torch.Tensor, noise_std: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """Gaussian jitter, small global scale, and a random time crop-and-stretch. No mirroring:
    mirroring swaps forehand/backhand semantics."""
    B, T = x.shape[:2]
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


def test_v1_replay():
    x = torch.randn(4, 64, 17, 2)
    a, b = (torch.Generator().manual_seed(42) for _ in range(2))
    assert torch.equal(legacy_augment(x, .02, a), augment(x, .02, b, EncoderConfig()))
    assert torch.equal(a.get_state(), b.get_state())


def test_geometry():
    x = torch.randn(8, 64, 17, 2)
    tilted = filming_augment(x, EncoderConfig(aug_p=1, aug_tilt_deg=12))
    assert not torch.equal(x, tilted)
    torch.testing.assert_close(x.norm(dim=-1), tilted.norm(dim=-1))
    scaled = filming_augment(x, EncoderConfig(aug_p=1, aug_aspect_lo=.6, aug_aspect_hi=.6))
    torch.testing.assert_close(scaled[..., 0], .6 * x[..., 0])
    assert torch.equal(scaled[..., 1], x[..., 1])


def test_idle_padding():
    x = torch.arange(64.).view(1, 64, 1, 1).expand(16, -1, 17, 2)
    y = filming_augment(x, EncoderConfig(aug_p=1, aug_pad_min_frac=.6),
                        torch.Generator().manual_seed(123))[:, :, 0, 0]
    assert (y[:, 0] == 0).all() and (y[:, -1] == 63).all()
    assert (y.diff() >= 0).all()
    assert (y[:, 1] == 0).any() and (y[:, -2] == 63).any()
