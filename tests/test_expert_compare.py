import numpy as np

from strokesense.constants import J
from strokesense.interpret.expert_compare import (align_references, auc, deviation, dtw_paths,
                                                  percentile_vs, stroke_measures)
from strokesense.pose.normalize import preprocess
from tests.test_normalize import fake_pose


def swing(T=50, seed=0):
    return preprocess(fake_pose(T=T, seed=seed))[0].astype(np.float64)


def test_dtw_identical_sequences_follow_the_diagonal():
    x = swing()
    (p,) = dtw_paths(x.reshape(64, -1), x.reshape(1, 64, -1))
    assert (p[:, 0] == p[:, 1]).all() and len(p) == 64


def test_dtw_undoes_a_timing_shift_that_frame_by_frame_comparison_punishes():
    x = swing()
    t = np.linspace(0, 1, 64)
    warped_t = t ** 1.3  # same motion, different tempo
    idx = np.clip(np.round(warped_t * 63).astype(int), 0, 63)
    ref = x[idx][None]
    aligned = align_references(x, ref)
    naive = np.linalg.norm(x - ref[0], axis=-1).mean()
    dtw = np.linalg.norm(x - aligned[0], axis=-1).mean()
    assert dtw < 0.5 * naive


def test_deviation_zero_for_an_expert_identical_swing_and_grows_with_wrist_error():
    x = swing()
    refs = np.stack([x, x, x])
    D0 = deviation(x, align_references(x, refs))
    assert np.allclose(D0, 0)
    bad = x.copy()
    bad[:, J["r_wrist"], 0] += 0.5
    D1 = deviation(bad, refs)  # unaligned refs fine here: same tempo
    assert D1[:, J["r_wrist"]].mean() > 5 * D1[:, J["l_wrist"]].mean()
    assert (D1[:, J["l_eye"]] == 0).all()  # eyes/ears are not scored


def test_follow_through_shrinks_when_the_swing_is_cut_short():
    x = swing()
    m = stroke_measures(x)
    cut = x.copy()
    c = m["contact_frame"]
    cut[c + 2:, J["r_wrist"]] = cut[c + 1, J["r_wrist"]]  # wrist stops right after contact
    assert stroke_measures(cut)["follow_through"] < m["follow_through"]
    assert np.isfinite(m["shoulder_turn"]) and np.isfinite(m["contact_height"])


def test_auc_and_percentile():
    assert auc([3, 4], [1, 2]) == 1.0 and auc([1, 2], [3, 4]) == 0.0 and auc([1], [1]) == 0.5
    assert np.isclose(percentile_vs(5, np.arange(10)), 55.0)
