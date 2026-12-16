from pathlib import Path

import pytest

from strokesense.constants import STROKES
from strokesense.data.manifest import build_thetis_manifest, canonical_stroke, parse_thetis_name


@pytest.mark.parametrize("name,subject,skill,stroke,rep", [
    ("VIDEO_RGB/forehand_flat/p12_foreflat_s2.avi", "p12", 0, "foreflat", 2),
    ("VIDEO_RGB/backhand2hands/p40_backhand2h_s1.avi", "p40", 1, "backhand2h", 1),
    ("VIDEO_RGB/smash/P35_smash_s3.avi", "p35", 1, "smash", 3),
    ("VIDEO_RGB/flat_service/p31_serflat_s1.avi", "p31", 0, "serflat", 1),
    ("VIDEO_RGB/flat_service/p32_serflat_s1.avi", "p32", 1, "serflat", 1),
])
def test_parse_thetis_name(name, subject, skill, stroke, rep):
    info = parse_thetis_name(Path(name))
    assert info == {"subject": subject, "skill": skill, "stroke": stroke, "rep": rep}


def test_stroke_from_folder_alias_when_code_unknown():
    info = parse_thetis_name(Path("VIDEO_RGB/forehand_openstands/p3_weird_s1.avi"))
    assert info["stroke"] == "foreopen"


def test_unparseable_name_returns_none():
    assert parse_thetis_name(Path("VIDEO_RGB/foo/readme_notes.avi")) is None


def test_every_alias_maps_to_a_known_stroke():
    for s in STROKES:
        assert canonical_stroke(s) == s


def test_build_manifest_and_no_duplicate_ids(tmp_path):
    root = tmp_path / "data"
    rgb = root / "raw" / "thetis" / "VIDEO_RGB"
    for folder, fname in [("forehand_flat", "p1_foreflat_s1.avi"),
                          ("forehand_flat", "p1_foreflat_s2.avi"),
                          ("smash", "p50_smash_s1.avi"),
                          ("smash", "notes.avi")]:
        (rgb / folder).mkdir(parents=True, exist_ok=True)
        (rgb / folder / fname).write_bytes(b"")
    df, unparsed = build_thetis_manifest(rgb, root)
    assert len(df) == 3 and len(unparsed) == 1
    assert df["clip_id"].is_unique
    assert set(df["path"]) == {"raw/thetis/VIDEO_RGB/forehand_flat/p1_foreflat_s1.avi",
                               "raw/thetis/VIDEO_RGB/forehand_flat/p1_foreflat_s2.avi",
                               "raw/thetis/VIDEO_RGB/smash/p50_smash_s1.avi"}
    assert df.set_index("subject")["skill"].to_dict() == {"p1": 0, "p50": 1}
