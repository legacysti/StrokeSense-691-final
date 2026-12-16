import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strokesense.models.encoder import (EncoderConfig, StrokeEncoder, augment, load_model,  # noqa: E402
                                        predict_arrays, save_model)
from strokesense.models.train import fit  # noqa: E402


def toy_data(n=96, T=64, seed=0):
    """Two separable 'strokes': right wrist swings left vs right."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.05, (n, T, 17, 2)).astype(np.float32)
    y = np.arange(n) % 2
    t = np.linspace(0, np.pi, T)
    X[y == 0, :, 10, 0] += np.sin(t)
    X[y == 1, :, 10, 0] -= np.sin(t)
    skill = (np.arange(n) // 2) % 2
    return X, y, skill


def test_shapes_and_augment():
    cfg = EncoderConfig(width=32, depth=2)
    m = StrokeEncoder(cfg)
    x = torch.randn(5, 64, 17, 2)
    lo, sk, e = m(x)
    assert lo.shape == (5, 12) and sk.shape == (5,) and e.shape == (5, 32)
    a = augment(x, 0.02, torch.Generator().manual_seed(0))
    assert a.shape == x.shape and torch.isfinite(a).all()


def test_fit_learns_toy_task_and_roundtrips(tmp_path):
    X, y, skill = toy_data(n=192)
    idx = np.arange(len(X))
    cfg = EncoderConfig(width=32, depth=2, epochs=40, patience=40, batch_size=32)
    model, info = fit(X, y, skill, idx[:128], idx[128:], cfg, seed=0, device="cpu")
    p, s, e = predict_arrays(model, X[128:])
    assert (p.argmax(1) == y[128:]).mean() > 0.9
    path = tmp_path / "m.pt"
    save_model(path, model, cfg, {"estimator": "toy"})
    m2, cfg2, ck = load_model(path)
    p2, _, _ = predict_arrays(m2, X[128:])
    np.testing.assert_allclose(p, p2, atol=1e-5)
    assert ck["estimator"] == "toy" and cfg2.width == 32
