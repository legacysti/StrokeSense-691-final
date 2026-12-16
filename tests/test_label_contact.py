"""Contact-labelling app logic (specs/prd_clean_run.md §11). No Gradio or OpenCV needed."""
import numpy as np
import pandas as pd

from finalrun.contact_label import (MIN_GAP, build_queue, build_review_queue, first_open,
                                                 item_key, kp_index, load_review, load_saved, make_row,
                                                 review_row, saved_keys, to_c64, upsert, upsert_review)
from finalrun.contact_label import assemble_contacts


def _manifests(n_court=366):
    court = pd.DataFrame({"clip_id": [f"court/{i}" for i in range(n_court + 18)],
                          "stroke": "foreflat", "condition": "ball",
                          "status": ["good"] * n_court + ["mishit"] * 9 + ["discard"] * 9})
    rows = []
    for stroke in [f"s{k}" for k in range(12)]:
        for subj in range(55):
            for rep in range(3):
                rows.append({"clip_id": f"thetis/p{subj}_{stroke}_s{rep}", "stroke": stroke,
                             "condition": "shadow", "subject": f"p{subj}", "skill": int(subj >= 31)})
    return court, pd.DataFrame(rows)


def test_queue_size_and_composition():
    q = build_queue(*_manifests())
    assert len(q) == 366 + 120 + 37 + 12
    first = q[~q.is_repeat]
    assert first.clip_id.is_unique
    assert (first.domain == "court").sum() == 366
    t = first[first.domain == "thetis"]
    assert len(t) == 120 and t.groupby("stroke").size().eq(10).all()
    subj = t.clip_id.str.extract(r"thetis/(p\d+)_")[0]
    assert t.assign(subj=subj).groupby("stroke").subj.nunique().eq(10).all()   # different players
    assert (q[q.is_repeat].domain == "court").sum() == 37
    assert (q[q.is_repeat].domain == "thetis").sum() == 12


def test_queue_deterministic():
    a, b = build_queue(*_manifests()), build_queue(*_manifests())
    pd.testing.assert_frame_equal(a, b)


def test_repeats_are_hidden_far_enough():
    q = build_queue(*_manifests())
    for _, r in q[q.is_repeat].iterrows():
        first = q[(q.clip_id == r.clip_id) & ~q.is_repeat].pos.item()
        assert r.pos - first >= MIN_GAP


def test_c64_matches_contact_v2_mapping():
    for T in (40, 73, 151):
        for f in (0, 7, T // 2, T - 1):
            assert np.isclose(to_c64(f, T), float(f) * 63 / (T - 1))
    assert to_c64(0, 100) == 0 and np.isclose(to_c64(99, 100), 63)


def test_kp_index_by_time_when_counts_differ():
    assert kp_index(10, 120, 120) == 10
    assert kp_index(119, 120, 118) == 117
    assert kp_index(0, 120, 118) == 0


def test_save_resume_and_overwrite(tmp_path):
    out = tmp_path / "contact_gold.csv"
    q = build_queue(*_manifests())
    items = q.to_dict("records")
    for it in items[:3]:
        upsert(out, make_row(it, "ok", 20, 100, 100, 60.0, 4.2))
    d = load_saved(out)
    assert len(d) == 3 and first_open(q, saved_keys(d)) == 3
    upsert(out, make_row(items[1], "cant_tell", None, 100, 100, 60.0, 2.0))   # fix an earlier item
    d = load_saved(out)
    assert len(d) == 3
    assert d.set_index("clip_id").loc[items[1]["clip_id"], "status"] == "cant_tell"
    assert not (tmp_path / "contact_gold.tmp").exists()


def test_repeat_saved_separately(tmp_path):
    out = tmp_path / "c.csv"
    q = build_queue(*_manifests())
    rep = q[q.is_repeat].iloc[0].to_dict()
    first = q[(q.clip_id == rep["clip_id"]) & ~q.is_repeat].iloc[0].to_dict()
    upsert(out, make_row(first, "ok", 30, 100, 100, 60.0, 3.0))
    upsert(out, make_row(rep, "ok", 32, 100, 100, 60.0, 3.0))
    keys = saved_keys(load_saved(out))
    assert item_key(rep["clip_id"], False) in keys and item_key(rep["clip_id"], True) in keys


def _compare():
    rng = np.random.default_rng(0)
    n = 200
    raw = rng.integers(20, 120, n)
    c64 = raw * 63 / 149
    err = rng.normal(0, 8, n)
    return pd.DataFrame({"clip_id": [f"court/{i}" for i in range(n)], "domain": "court",
                         "stroke": np.where(np.arange(n) % 5 == 0, "serflat", "foreflat"),
                         "condition": np.where(np.arange(n) % 3 == 0, "fault", "ball"),
                         "raw_frame": raw, "n_frames": 150, "fps": 60.0, "c64": c64,
                         "sound64": c64 + err, "err_sound": np.where(np.arange(n) % 7 == 0, np.nan, err)})


def test_review_queue_selects_only_disputed_non_serves():
    cmp_ = _compare()
    q = build_review_queue(cmp_)
    want = cmp_[(cmp_.stroke != "serflat") & cmp_.err_sound.notna() & (cmp_.err_sound.abs() > 6)]
    assert set(q.clip_id) == set(want.clip_id)
    pd.testing.assert_frame_equal(q, build_review_queue(cmp_))
    m = cmp_.set_index("clip_id").loc[q.clip_id]
    mo_frame = np.where(q.a_is == "mo", q.frame_a, q.frame_b)
    assert (mo_frame == m.raw_frame.to_numpy()).all()
    assert 0.25 < (q.a_is == "mo").mean() < 0.75
    assert ((q.frame_a >= 0) & (q.frame_a < 150) & (q.frame_b >= 0) & (q.frame_b < 150)).all()


def test_review_rows_record_the_right_source(tmp_path):
    it = {"clip_id": "court/1", "stroke": "foreflat", "condition": "ball", "frame_a": 40, "frame_b": 70,
          "a_is": "sound"}
    assert review_row(it, "A", None, 150, 60.0, 3)["final_source"] == "sound"
    assert review_row(it, "B", None, 150, 60.0, 3)["final_source"] == "mo"
    assert review_row(it, "other", 70, 150, 60.0, 3)["final_source"] == "mo"
    r = review_row(it, "other", 55, 150, 60.0, 3)
    assert r["final_source"] == "new" and r["final_raw_frame"] == 55
    assert review_row(it, "cant_tell", None, 150, 60.0, 3)["final_raw_frame"] == ""
    out = tmp_path / "rev.csv"
    upsert_review(out, review_row(it, "A", None, 150, 60.0, 3))
    upsert_review(out, review_row(it, "B", None, 150, 60.0, 3))
    d = load_review(out)
    assert len(d) == 1 and d.choice.item() == "B"


def test_assemble_contacts_priorities():
    gold = pd.DataFrame([
        {"clip_id": "court/1", "domain": "court", "stroke": "foreflat", "condition": "ball", "status": "ok",
         "is_repeat": False, "c64": 30.0, "n_frames": 127},
        {"clip_id": "court/1", "domain": "court", "stroke": "foreflat", "condition": "ball", "status": "ok",
         "is_repeat": True, "c64": 31.0, "n_frames": 127},
        {"clip_id": "court/2", "domain": "court", "stroke": "serflat", "condition": "ball", "status": "ok",
         "is_repeat": False, "c64": 40.0, "n_frames": 127},
        {"clip_id": "court/3", "domain": "court", "stroke": "foreflat", "condition": "fault", "status": "ok",
         "is_repeat": False, "c64": 20.0, "n_frames": 127},
        {"clip_id": "thetis/a", "domain": "thetis", "stroke": "bslice", "condition": "shadow", "status": "ok",
         "is_repeat": False, "c64": 33.5, "n_frames": 80}])
    review = pd.DataFrame([{"clip_id": "court/1", "choice": "B", "final_raw_frame": "70"},
                           {"clip_id": "court/3", "choice": "cant_tell", "final_raw_frame": ""}])
    td2 = pd.DataFrame({"clip_id": ["thetis/a", "thetis/b", "thetis/c"], "stroke": ["bslice", "smash", "fvolley"],
                        "condition": "shadow", "d2": [36, 40, 1]})
    out = assemble_contacts(gold, review, td2, 1.71).set_index("clip_id")
    assert out.index.is_unique and len(out) == 6
    assert out.loc["court/1", "source"] == "mo_reviewed" and np.isclose(out.loc["court/1", "c64_exact"],
                                                                       round(70 * 63 / 126, 2))
    assert out.loc["court/2", "source"] == "mo" and out.loc["court/2", "c64"] == 40
    assert out.loc["court/3", "source"] == "mo" and out.loc["court/3", "flag"] == "review_cant_tell"
    assert out.loc["thetis/a", "source"] == "mo" and out.loc["thetis/a", "c64_exact"] == 33.5
    assert out.loc["thetis/b", "source"] == "d2_shifted" and np.isclose(out.loc["thetis/b", "c64_exact"], 38.29)
    assert out.loc["thetis/c", "c64"] == 1           # kept inside 1..62
