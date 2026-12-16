"""Addendum A1 helpers (numpy only)."""
import numpy as np
import pandas as pd

from finalrun.occlusion import (all_cells, block_random_mask, cell_mask, cue_share, fault_cases, occlude_cell,
                                runs, spearman_ties, to_map)


def test_occlude_cell_interpolates_and_holds_edges():
    x = np.zeros((64, 17, 2), np.float32)
    x[:, 3, 0] = np.arange(64)
    x[:, 3, 0][16:24] = 99                                   # a bump, to be interpolated away
    y = occlude_cell(x, 3, 16, 24)
    assert np.allclose(y[16:24, 3, 0], np.arange(16, 24))
    assert np.array_equal(y[:, 4], x[:, 4]) and np.array_equal(y[:16], x[:16])
    assert np.allclose(occlude_cell(x, 3, 0, 8)[0:8, 3, 0], 8)          # held at the right neighbour
    assert np.allclose(occlude_cell(x, 3, 56, 64)[56:, 3, 0], 55)       # held at the left neighbour


def test_all_cells_and_map():
    x = np.random.default_rng(0).normal(size=(64, 17, 2)).astype(np.float32)
    v, cells = all_cells(x)
    assert v.shape == (136, 64, 17, 2) and len(cells) == 136
    m = to_map(np.arange(136, dtype=float), cells)
    assert m.shape == (64, 17) and np.isclose(m.sum(), np.arange(136).sum())
    assert cell_mask([(2, 0), (5, 7)]).sum() == 16


def test_spearman_ties_and_runs():
    assert spearman_ties(np.array([1, 1, 2, 3.0]), np.array([1, 1, 2, 3.0])) == 1.0
    assert spearman_ties(np.zeros(5), np.arange(5)) == 0.0
    assert runs(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool)) == [2, 1, 3]


def test_block_random_mask_keeps_run_lengths():
    top = np.zeros((64, 17), bool)
    top[10:18, 10] = True
    top[30:34, 9] = True
    r = block_random_mask(top, np.random.default_rng(0))
    assert r.sum() == top.sum()
    assert sorted(sum((runs(r[:, j]) for j in range(17)), [])) == [4, 8]


def test_cue_share_and_fault_cases():
    m = np.zeros((64, 17))
    m[40:45, 10] = 1.0                                            # racket wrist near contact
    assert cue_share(m, "late_contact", 42) == 1.0
    assert cue_share(m, "no_unit_turn", 42) == 0.0
    rows = []
    for subj in ("P1", "P2"):
        for stroke in ("foreflat", "backhand2h", "serflat"):
            rows.append({"subject": subj, "stroke": stroke, "condition": "ball", "fault": "none",
                         **{f"share_{f}": 0.1 for f in ("no_unit_turn", "late_contact", "short_follow_through")}})
            for f in ("no_unit_turn", "late_contact", "short_follow_through"):
                rows.append({"subject": subj, "stroke": stroke, "condition": "fault", "fault": f,
                             **{f"share_{g}": (0.3 if g == f else 0.05) for g in ("no_unit_turn", "late_contact",
                                                                                   "short_follow_through")}})
    r = fault_cases(pd.DataFrame(rows))
    assert r["n_cases"] == 18 and r["hits"] == 18 and r["passes"]


def test_cue_share_counts_negative_drops():
    m = np.zeros((64, 17))
    m[40:45, 10] = -1.0                       # hiding the racket wrist at contact RAISES the score
    m[0:5, 0] = 1.0
    assert np.isclose(cue_share(m, "late_contact", 42), 0.5)
