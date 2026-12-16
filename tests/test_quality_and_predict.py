import numpy as np

from strokesense.constants import BODY13, J, MEDIAPIPE33_TO_COCO17, STROKES
from strokesense.predict import predict, stub_encoder
from strokesense.quality.metrics import clip_quality, disagreement, pck
from tests.test_normalize import fake_pose


def test_mediapipe_map_is_17_unique_indices():
    assert len(MEDIAPIPE33_TO_COCO17) == 17 == len(set(MEDIAPIPE33_TO_COCO17))
    assert max(MEDIAPIPE33_TO_COCO17) < 33


def test_pck_perfect_and_shifted():
    gold = fake_pose()[..., :2]
    assert pck(gold, gold).all()
    torso = 100.0  # shoulders y=150, hips y=250 in fake_pose
    shifted = gold + np.array([0.05 * torso, 0])
    assert pck(shifted, gold, alpha=0.1).all()
    far = gold + np.array([0.2 * torso, 0])
    assert not pck(far, gold, alpha=0.1).any()


def test_disagreement_zero_when_estimators_agree_and_grows_with_error():
    xy = fake_pose()[..., :2]
    same = disagreement({"a": xy, "b": xy, "c": xy})
    assert same.shape == (len(xy), len(BODY13))
    assert np.allclose(same, 0) and clip_quality(same) == 1.0
    bad = xy.copy(); bad[:, J["r_wrist"], 0] += 50  # 0.5 torso, x only
    d = disagreement({"a": xy, "b": xy, "c": bad})
    # median of pairwise distances: two of three pairs disagree by 0.5 torso
    assert np.isclose(d[:, BODY13.index(J["r_wrist"])], 0.5).all()


def test_predict_shared_path_with_stub_encoder():
    kp = fake_pose(T=50)
    res = predict("dummy.mp4", pose_fn=lambda _: (kp, 18.0), encoder=stub_encoder)
    assert res.model_input.shape == (64, 17, 2)
    assert set(res.stroke_probs) == set(STROKES)
    assert abs(sum(res.stroke_probs.values()) - 1) < 1e-6
    assert len(res.top_strokes(3)) == 3
    # same input -> same output (the demo must be reproducible)
    res2 = predict("dummy.mp4", pose_fn=lambda _: (kp, 18.0), encoder=stub_encoder)
    assert res.stroke_probs == res2.stroke_probs
