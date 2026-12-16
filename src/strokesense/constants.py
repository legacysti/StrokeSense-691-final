"""Shared label sets and keypoint layouts. Single source of truth for every module."""

# THETIS action codes as they appear in the RGB file names, in a fixed class order.
STROKES: tuple[str, ...] = (
    "backhand",    # one-handed topspin backhand
    "backhand2h",  # two-handed backhand
    "bslice",      # backhand slice
    "bvolley",     # backhand volley
    "foreflat",    # forehand flat
    "foreopen",    # forehand open stance
    "fslice",      # forehand slice
    "fvolley",     # forehand volley
    "serflat",     # flat serve
    "serkick",     # kick serve
    "serslice",    # slice serve
    "smash",
)
STROKE_TO_IDX = {s: i for i, s in enumerate(STROKES)}

# Folder / long-form names seen in THETIS directory listings -> canonical code.
STROKE_ALIASES = {
    "backhand2hands": "backhand2h",
    "backhand_slice": "bslice",
    "backhand_volley": "bvolley",
    "forehand_flat": "foreflat",
    "forehand_openstands": "foreopen",
    "forehand_slice": "fslice",
    "forehand_volley": "fvolley",
    "flat_service": "serflat",
    "kick_service": "serkick",
    "slice_service": "serslice",
}

# THETIS skill labels: p1-p31 beginners, p32-p55 experts (dataset README).
THETIS_EXPERT_MIN_SUBJECT = 32

CONDITIONS = ("shadow", "ball", "fault")
FAULTS = ("none", "no_unit_turn", "late_contact", "short_follow_through")

# COCO-17 keypoint order (RTMPose body7 and ViTPose-COCO both output this).
COCO17 = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
)
J = {name: i for i, name in enumerate(COCO17)}

# The 13 joints used for the gold set and PCK (COCO-17 minus eyes and ears).
BODY13 = tuple(i for i, n in enumerate(COCO17) if n not in ("l_eye", "r_eye", "l_ear", "r_ear"))

# Left/right index pairs, for mirroring left-handed subjects.
LR_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))

# MediaPipe BlazePose 33 -> COCO-17.
MEDIAPIPE33_TO_COCO17 = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

SKELETON_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
)

ESTIMATORS = ("rtmpose", "vitpose", "mediapipe")
