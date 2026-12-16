"""Demo app: the ensemble adapter matches the Encoder protocol and reproduces eval_court.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strokesense.constants import STROKES
from strokesense.predict import predict, stub_encoder
from tests.test_normalize import fake_pose

ROOT = Path(__file__).resolve().parents[1]


def _tiny_models(tmp_path, n=2):
    torch = pytest.importorskip("torch")
    from strokesense.models.encoder import EncoderConfig, StrokeEncoder, save_model
    paths = []
    for i in range(n):
        torch.manual_seed(i)
        cfg = EncoderConfig(width=16, depth=1)
        p = tmp_path / f"encoder_rtmpose_s{i}.pt"
        save_model(p, StrokeEncoder(cfg).eval(), cfg)
        paths.append(p)
    return paths


def test_ensemble_matches_encoder_protocol_like_stub(tmp_path):
    paths = _tiny_models(tmp_path)  # skips without torch
    from strokesense.demo.ensemble import EnsembleEncoder
    enc = EnsembleEncoder(paths, device="cpu", ig_steps=4)
    kp = fake_pose(T=50)
    res = predict("x", pose_fn=lambda _: (kp, 30.0), encoder=enc)
    ref = predict("x", pose_fn=lambda _: (kp, 30.0), encoder=stub_encoder)
    assert set(res.stroke_probs) == set(ref.stroke_probs) == set(STROKES)
    assert abs(sum(res.stroke_probs.values()) - 1) < 1e-5
    assert 0.0 <= res.skill_score <= 1.0
    assert res.attribution.shape == ref.attribution.shape == (64, 17)
    assert np.isclose(res.attribution.sum(), 1.0, atol=1e-4)
    # reproducible: the same clip gives the same answer twice
    res2 = predict("x", pose_fn=lambda _: (kp, 30.0), encoder=enc)
    assert res.stroke_probs == res2.stroke_probs and res.skill_score == res2.skill_score


def test_ensemble_is_mean_of_members(tmp_path):
    paths = _tiny_models(tmp_path)  # skips without torch
    from strokesense.demo.ensemble import EnsembleEncoder
    from strokesense.models.encoder import load_model, predict_arrays
    x = predict("x", pose_fn=lambda _: (fake_pose(T=50), 30.0)).model_input
    probs, skill, att = EnsembleEncoder(paths, device="cpu", attribution=False)(x)
    singles = [predict_arrays(load_model(p)[0], x[None]) for p in paths]
    np.testing.assert_allclose(probs, np.mean([s[0][0] for s in singles], 0), atol=1e-6)
    assert np.isclose(skill, np.mean([s[1][0] for s in singles]), atol=1e-6)
    assert att is None


PREDS = ROOT / "results" / "v1_v2" / "preds_court_rtmpose.csv"
MODELS = sorted((ROOT / "models").glob("encoder_rtmpose_s*.pt"))


@pytest.mark.skipif(not (PREDS.exists() and len(MODELS) == 3), reason="needs trained models + run-3 results")
def test_demo_path_reproduces_eval_court_predictions():
    """No train/serve skew: predict() + EnsembleEncoder on the cached court keypoints gives the
    numbers eval_court.py (build_arrays path) wrote, incl. every demo gallery clip."""
    pytest.importorskip("torch")
    from strokesense.demo.ensemble import EnsembleEncoder
    from strokesense.demo.pipeline import cached_pose_fn
    d = pd.read_csv(PREDS)
    assert not d["mirrored"].any()  # court players are right-handed: the demo never mirrors
    gallery = ["court/1000014300", "court/1000014395", "court/1000014471", "court/1000014490",
               "court/1000014583", "court/1000014514"]
    rows = pd.concat([d[d.clip_id.isin(gallery)], d.sample(10, random_state=0)])
    assert d.clip_id.isin(gallery).sum() == 6
    enc = EnsembleEncoder(MODELS, device="cpu", attribution=False)
    pose_fn = cached_pose_fn(ROOT / "data" / "keypoints")
    for r in rows.itertuples():
        res = predict(r.clip_id, pose_fn=pose_fn, encoder=enc)
        got = np.array([res.stroke_probs[s] for s in STROKES])
        want = np.array([getattr(r, f"p_{s}") for s in STROKES])
        np.testing.assert_allclose(got, want, atol=1e-4, err_msg=r.clip_id)
        assert abs(res.skill_score - r.skill_score) < 1e-4, r.clip_id
        assert abs(res.filled_frac - r.filled_frac) < 1e-9, r.clip_id


def test_agreement_identical_estimators_is_one():
    from strokesense.demo.pipeline import agreement
    kp = fake_pose(T=20)
    assert agreement(kp, kp) == 1.0
    assert agreement(kp, None) is None


def test_overlay_writes_a_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from strokesense.demo.pipeline import write_overlay
    frames = [np.zeros((480, 640, 3), np.uint8) for _ in range(10)]
    out = tmp_path / "o.mp4"
    write_overlay(frames, fake_pose(T=10), 30.0, out)
    cap = cv2.VideoCapture(str(out))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert out.stat().st_size > 0 and n == 10
