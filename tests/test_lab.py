"""Stage 1 helpers: input variants, learning-curve subsampling, decision rules. No torch needed."""
import numpy as np
import pandas as pd
import pytest

from finalrun.lab import (LEGS, ablation_decision, apply_input, learning_curve_decision,
                          subsample_subjects)
from strokesense.constants import J


def _X(n=4, t=8):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, t, 17, 2)).astype(np.float32)


def test_apply_input_variants():
    X = _X()
    assert apply_input(X, "hip") is X
    s = apply_input(X, "shoulder")
    mid = (s[:, :, J["l_shoulder"]] + s[:, :, J["r_shoulder"]]) / 2
    assert np.allclose(mid, 0, atol=1e-6)
    assert np.allclose(s[:, :, 9] - s[:, :, 10], X[:, :, 9] - X[:, :, 10])   # shapes preserved
    u = apply_input(X, "upper")
    assert (u[:, :, LEGS] == 0).all() and np.array_equal(u[:, :, :11], X[:, :, :11])
    assert not (X[:, :, LEGS] == 0).all()                                      # input untouched
    with pytest.raises(ValueError):
        apply_input(X, "feet")


def test_subsample_subjects_stratified_and_deterministic():
    meta = pd.DataFrame({"subject": [f"p{i // 3}" for i in range(120)],
                         "skill": [int(i // 3 >= 22) for i in range(120)]})
    fit = np.arange(120)
    a = subsample_subjects(meta, fit, 0.25, seed=7)
    assert np.array_equal(a, subsample_subjects(meta, fit, 0.25, seed=7))
    kept = meta.iloc[a]
    assert kept.subject.nunique() == round(0.25 * 22) + round(0.25 * 18)
    assert set(kept.skill) == {0, 1}
    assert set(a) <= set(fit)
    assert np.array_equal(subsample_subjects(meta, fit, 1.0, 0), fit)


def _runs(accs):
    return pd.DataFrame([{"seed": s, "fold": f, "acc": accs[s * 5 + f]} for s in range(5) for f in range(5)])


def test_ablation_rule():
    base = _runs([0.70] * 25)
    big_consistent = _runs([0.72] * 25)                       # +2 pts, wins 25/25
    big_inconsistent = _runs([0.80] * 10 + [0.69] * 15)       # +3.4 pts on average but wins 10/25
    small = _runs([0.705] * 25)                               # wins 25/25 but +0.5 pt
    d = ablation_decision({"A": base, "B": big_consistent, "C": big_inconsistent, "D": small}, "A",
                          ["B", "C", "D"])
    assert d["candidates"]["B"]["passes"] and not d["candidates"]["C"]["passes"]
    assert not d["candidates"]["D"]["passes"] and d["chosen"] == "B"
    assert ablation_decision({"A": base, "D": small}, "A", ["D"])["chosen"] == "A"


def test_learning_curve_rule():
    assert learning_curve_decision({0.25: .6, 0.5: .65, 0.75: .68, 1.0: .70})["verdict"] == "data-limited"
    assert learning_curve_decision({0.25: .6, 0.5: .67, 0.75: .69, 1.0: .70})["verdict"] == "model-limited"
