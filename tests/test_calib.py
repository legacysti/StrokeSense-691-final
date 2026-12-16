"""Stage 1e/1f maths."""
import numpy as np

from finalrun.calib import auroc, decile_cutoff, ece, fit_temperature, icc1, softmax


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n, k = 4000, 12
    y = rng.integers(0, k, n)
    true_logits = rng.normal(0, 1, (n, k))
    true_logits[np.arange(n), y] += 2.0
    p = softmax(true_logits)
    y = np.array([rng.choice(k, p=pi) for pi in p])          # labels drawn from the true probabilities
    t = fit_temperature(3.0 * true_logits, y)                 # logits made 3x overconfident
    assert 2.5 < t < 3.6


def test_ece_zero_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.3, 1, 20000)
    assert ece(conf, rng.uniform(size=conf.size) < conf) < 0.02
    assert ece(np.full(1000, 0.95), np.r_[np.ones(500), np.zeros(500)]) > 0.4


def test_decile_cutoff_rule():
    conf = np.linspace(0.05, 0.95, 1000)
    correct = conf > 0.5                     # accuracy below 0.5 for the lower half
    c = decile_cutoff(conf, correct)
    assert 0.45 < c < 0.55
    assert decile_cutoff(conf, np.ones(1000, bool)) is None


def test_auroc_and_icc():
    assert auroc(np.array([3, 4, 1, 2.0]), np.array([1, 1, 0, 0])) == 1.0
    assert auroc(np.array([1, 1.0]), np.array([1, 0])) == 0.5
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(50), 20)
    between = rng.normal(0, 1, 50)[g]
    assert icc1(between + rng.normal(0, 0.3, g.size), g) > 0.8
    assert abs(icc1(rng.normal(0, 1, g.size), g)) < 0.1
