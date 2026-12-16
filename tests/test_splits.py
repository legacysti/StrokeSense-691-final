import numpy as np
import pandas as pd

from strokesense.data.splits import loso_folds, val_split
from strokesense.models.baseline_rf import features
from tests.test_normalize import fake_pose
from strokesense.pose.normalize import preprocess


def fake_meta(n_subj=20, clips=6):
    rows = [{"subject": f"p{s}", "skill": int(s >= 11), "stroke": "foreflat"}
            for s in range(1, n_subj + 1) for _ in range(clips)]
    return pd.DataFrame(rows)


def test_loso_has_no_subject_overlap_and_covers_everyone():
    m = fake_meta()
    folds = loso_folds(m)
    assert len(folds) == 5
    seen = []
    for tr, te in folds:
        assert not set(m.subject.iloc[tr]) & set(m.subject.iloc[te])
        assert m.skill.iloc[te].nunique() == 2  # both skill levels in every test fold
        seen += list(te)
    assert sorted(seen) == list(range(len(m)))


def test_val_split_holds_out_whole_training_subjects():
    m = fake_meta()
    tr, te = loso_folds(m)[0]
    fit, val = val_split(m, tr)
    assert not set(m.subject.iloc[fit]) & set(m.subject.iloc[val])
    assert not set(m.subject.iloc[val]) & set(m.subject.iloc[te])
    assert len(fit) + len(val) == len(tr)


def test_baseline_features_are_finite_and_fixed_width():
    X = np.stack([preprocess(fake_pose(T=40 + i))[0] for i in range(3)])
    F = features(X)
    assert F.ndim == 2 and F.shape[0] == 3 and np.isfinite(F).all()
