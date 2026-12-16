"""Leave-subjects-out folds: no THETIS subject ever appears in both train and test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def loso_folds(meta: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds grouped by subject, stratified by skill so each test fold has beginners and experts."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(meta)), meta["skill"].astype(int), groups=meta["subject"]))
    for tr, te in folds:
        overlap = set(meta["subject"].iloc[tr]) & set(meta["subject"].iloc[te])
        if overlap:
            raise AssertionError(f"subject leakage: {sorted(overlap)}")
    return folds


def val_split(meta: pd.DataFrame, train_idx: np.ndarray, frac: float = 0.2, seed: int = 0
              ) -> tuple[np.ndarray, np.ndarray]:
    """Hold out ~frac of the TRAINING subjects for early stopping / tuning."""
    rng = np.random.default_rng(seed)
    subs = np.array(sorted(meta["subject"].iloc[train_idx].unique()))
    n_val = max(1, int(round(frac * len(subs))))
    val_subs = set(rng.choice(subs, size=n_val, replace=False))
    is_val = meta["subject"].iloc[train_idx].isin(val_subs).to_numpy()
    return train_idx[~is_val], train_idx[is_val]
