import numpy as np
import pytest

from strokesense.constants import J, LR_PAIRS
from strokesense.pose.normalize import fill_gaps, mirror, normalize, preprocess, resample


def fake_pose(T=40, seed=0):
    """A standing figure that swings its right wrist, in pixel space."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 5, (17, 2)) + np.array([320, 240])
    base[J["l_shoulder"]] = (300, 150); base[J["r_shoulder"]] = (340, 150)
    base[J["l_hip"]] = (305, 250); base[J["r_hip"]] = (335, 250)
    xy = np.repeat(base[None], T, 0)
    xy[:, J["r_wrist"], 0] += 80 * np.sin(np.linspace(0, np.pi, T))
    kp = np.concatenate([xy, np.ones((T, 17, 1))], -1)
    return kp.astype(np.float32)


def test_normalize_is_translation_and_scale_invariant():
    xy = fake_pose()[..., :2].astype(np.float64)
    a = normalize(xy)
    b = normalize(xy * 2.5 + np.array([400.0, -120.0]))
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_normalize_centers_hips_and_unit_torso():
    z = normalize(fake_pose()[..., :2].astype(np.float64))
    mid_hip = (z[:, J["l_hip"]] + z[:, J["r_hip"]]) / 2
    np.testing.assert_allclose(mid_hip, 0, atol=1e-9)
    mid_sh = (z[:, J["l_shoulder"]] + z[:, J["r_shoulder"]]) / 2
    np.testing.assert_allclose(np.linalg.norm(mid_sh, axis=-1), 1.0, atol=1e-9)


def test_fill_gaps_interpolates_low_confidence():
    kp = fake_pose()
    true = kp[10, J["r_wrist"], :2].copy()
    kp[10, J["r_wrist"], 2] = 0.05
    kp[10, J["r_wrist"], :2] = (0, 0)  # garbage the estimator returned
    xy, frac = fill_gaps(kp)
    assert frac == pytest.approx(1 / (40 * 17))
    np.testing.assert_allclose(xy[10, J["r_wrist"]], true, atol=2.0)


def test_resample_endpoints_and_length():
    seq = np.arange(10, dtype=float)[:, None, None] * np.ones((10, 17, 2))
    r = resample(seq, 64)
    assert r.shape == (64, 17, 2)
    assert r[0, 0, 0] == 0 and r[-1, 0, 0] == 9
    assert np.all(np.diff(r[:, 0, 0]) > 0)


def test_mirror_is_an_involution_and_swaps_sides():
    z = normalize(fake_pose()[..., :2].astype(np.float64))
    m = mirror(z)
    np.testing.assert_allclose(mirror(m), z)
    for a, b in LR_PAIRS:
        np.testing.assert_allclose(m[:, a, 0], -z[:, b, 0])


def test_preprocess_shape_dtype_and_no_nans():
    kp = fake_pose(T=55)
    kp[:, J["l_ankle"], 2] = 0.0  # a joint never seen
    x, info = preprocess(kp, n_frames=64)
    assert x.shape == (64, 17, 2) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert info["n_raw_frames"] == 55
