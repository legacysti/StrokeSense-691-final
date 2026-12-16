"""Coaching checks: mo's thresholds, and the demo panel == results/coach_measures.csv (so demo and notebook agree)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strokesense.interpret.coach import panel_kind, serve_verdict, turn_verdict

ROOT = Path(__file__).resolve().parents[1]
CM = ROOT / "results" / "v1_v2" / "coach_measures.csv"
CONTACTS = ROOT / "results" / "v1_v2" / "contact_v2.csv"
DEMO = ROOT / "scripts" / "v1_v2" / "demo_app.py"


def gallery_ids() -> list[str]:
    """The clip ids in scripts/v1_v2/demo_app.py's GALLERY (read from the source, so the test can't drift)."""
    src = DEMO.read_text(encoding="utf-8")
    block = src[src.index("GALLERY = ["):src.index("]", src.index("GALLERY = ["))]
    return re.findall(r'"(court/\d+)"', block)


def test_turn_thresholds_are_mos():
    assert turn_verdict(110.0)[0] == "✔" and turn_verdict(109.9)[0] == "–"
    assert turn_verdict(90.0)[0] == "–" and turn_verdict(89.9)[0] == "✖"
    assert turn_verdict(float("nan"))[0] == "?"


def test_serve_rule_is_mos():
    assert serve_verdict(170, 31) == ("✔", "good contact")
    assert serve_verdict(144.9, 10)[1] == "poor contact: arm bent"
    assert serve_verdict(170, 45.0)[1] == "poor contact: arm to the side"
    assert serve_verdict(120, 60)[1] == "poor contact: arm bent and to the side"


def test_which_check_applies():
    assert [panel_kind(s) for s in ("foreflat", "bslice", "backhand2h")] == ["turn"] * 3
    assert [panel_kind(s) for s in ("serflat", "serkick")] == ["serve"] * 2
    assert [panel_kind(s) for s in ("fvolley", "bvolley", "smash")] == ["none"] * 3


@pytest.mark.skipif(not (CM.exists() and CONTACTS.exists()), reason="needs results/v1_v2/coach_measures.csv + contact_v2.csv")
def test_demo_panel_equals_coach_measures_for_every_gallery_clip():
    from strokesense.demo.pipeline import cached_pose_fn, coach_values
    from strokesense.interpret.contact import annotated_contacts
    from strokesense.predict import predict

    ids = gallery_ids()
    assert len(ids) == 8, ids
    cm = pd.read_csv(CM).set_index("clip_id")
    ct = annotated_contacts(CONTACTS).set_index("clip_id")
    pose_fn = cached_pose_fn(ROOT / "data" / "keypoints")
    for cid in ids:
        r = cm.loc[cid]
        res = predict(cid, pose_fn=pose_fn)  # the demo's path: predict() -> model_input + raw keypoints
        c64 = int(ct.loc[cid, "c64"])
        assert c64 == int(r.contact64), cid
        v = coach_values(r.stroke, res.model_input, res.keypoints, c64)
        if v["kind"] == "turn":
            assert np.isclose(v["turn_deg"], r.turn_deg, atol=1e-6), cid
            assert v["turn_t64"] == int(r.turn_t64), cid
        elif v["kind"] == "serve":
            assert v["serve_contact_raw"] == int(r.serve_contact_raw), cid
            for k in ("elbow_deg", "reach", "arm_from_vertical"):
                assert np.isclose(v[k], r[k], atol=1e-6), (cid, k)
        else:
            pytest.fail(f"gallery clip {cid} ({r.stroke}) has no coaching check")
