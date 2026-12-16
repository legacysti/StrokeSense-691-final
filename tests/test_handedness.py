import numpy as np
import pandas as pd

from strokesense.constants import J
from strokesense.pose.handedness import left_wrist_faster, subject_mirror_flags
from strokesense.pose.normalize import mirror, normalize
from tests.test_normalize import fake_pose  # right wrist swings in fake_pose


def test_fake_pose_is_right_handed_and_mirror_makes_it_left():
    kp = fake_pose()
    assert left_wrist_faster(kp) is False
    z = mirror(normalize(kp[..., :2].astype(float)))
    kp_m = np.concatenate([z, np.ones(z.shape[:-1] + (1,))], -1)
    assert left_wrist_faster(kp_m) is True


def test_subject_vote_mirrors_apparent_lefties_only():
    right = fake_pose()
    left = right.copy()
    left[:, [J["l_wrist"], J["r_wrist"]]] = left[:, [J["r_wrist"], J["l_wrist"]]]
    clips = pd.DataFrame({"clip_id": ["a1", "a2", "b1", "b2", "c1"],
                          "subject": ["pA", "pA", "pB", "pB", "pC"],
                          "stroke": ["foreflat", "serflat", "foreflat", "smash", "backhand2h"]})
    kps = {"a1": left, "a2": left, "b1": right, "b2": right, "c1": left}
    f = subject_mirror_flags(clips, kps).set_index("subject")
    assert bool(f.loc["pA", "mirror"]) and not bool(f.loc["pB", "mirror"])
    assert "pC" not in f.index  # two-handed backhand isn't used to vote
