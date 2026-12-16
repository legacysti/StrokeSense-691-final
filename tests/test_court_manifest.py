import pandas as pd

from strokesense.data.court import build_court_manifest


def test_court_manifest_drops_discards_numbers_reps_and_paths(tmp_path):
    root = tmp_path
    (root / "videos").mkdir(); (root / "data").mkdir()
    rows = [
        ("1.mp4", 0, "P1", "foreflat", "shadow", "none", "good"),
        ("2.mp4", 1, "P1", "foreflat", "shadow", "none", "discard"),
        ("3.mp4", 2, "P1", "foreflat", "shadow", "none", "mishit"),
        ("4.mp4", 3, "P2", "serflat", "fault", "late_contact", "good"),
    ]
    for r in rows:
        (root / "videos" / r[0]).write_bytes(b"")
    lab = pd.DataFrame(rows, columns=["file", "idx", "player", "stroke", "condition", "fault", "status"])
    lab["created"] = ["2026-11-20T21:09:0%d+00:00" % i for i in range(4)]
    lab.to_csv(root / "data" / "court_labels.csv", index=False)

    df = build_court_manifest(root / "data" / "court_labels.csv", root / "videos", root / "data")
    assert len(df) == 3 and "court/2" not in set(df.clip_id)
    assert df.set_index("clip_id").loc["court/3", "rep"] == 2
    assert df.set_index("clip_id").loc["court/4", "level"] == "semipro"
    assert set(df.path) == {"../videos/1.mp4", "../videos/3.mp4", "../videos/4.mp4"}
