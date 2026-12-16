"""Stage 1d helpers. The numpy parts run anywhere; the model parts skip without torch."""
import numpy as np
import pytest


def test_hide_interpolates_and_holds_fully_hidden_joints():
    pytest.importorskip("torch")
    from finalrun.ig import hide, random_mask, top_mask
    x = np.zeros((10, 17, 2), np.float32)
    x[:, 3, 0] = np.arange(10)
    m = np.zeros((10, 17), bool)
    m[4:7, 3] = True
    m[:, 5] = True
    x[:, 5, 1] = np.arange(10)
    h = hide(x, m)
    assert np.allclose(h[:, 3, 0], np.arange(10))          # straight line is recovered exactly
    assert np.allclose(h[:, 5, 1], 4.5)                     # fully hidden joint held at its mean
    att = np.random.default_rng(0).random((64, 17))
    assert top_mask(att, 0.1).sum() == round(0.1 * att.size)
    assert att[top_mask(att, 0.1)].min() >= att[~top_mask(att, 0.1)].max()
    assert random_mask((64, 17), 0.1, np.random.default_rng(0)).sum() == round(0.1 * 64 * 17)


def test_randomised_resets_only_the_requested_stages():
    torch = pytest.importorskip("torch")
    from finalrun.ig import randomised, stage_names
    from strokesense.models.encoder import EncoderConfig, StrokeEncoder
    torch.manual_seed(0)
    m = StrokeEncoder(EncoderConfig(width=16, depth=2)).eval()
    assert stage_names(m) == ["stroke_head", "blocks.1", "blocks.0", "stem"]
    r = randomised(m, 2)
    assert not torch.equal(m.stroke_head.weight, r.stroke_head.weight)
    assert not torch.equal(m.blocks[1].net[0].weight, r.blocks[1].net[0].weight)
    assert torch.equal(m.blocks[0].net[0].weight, r.blocks[0].net[0].weight)
    assert torch.equal(m.stem[0].weight, r.stem[0].weight)
