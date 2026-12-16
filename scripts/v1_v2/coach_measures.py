"""Expert-defined coaching measures (exploratory, defined by mo's coaching cues; NOT pre-registered).

    python scripts/coach_measures.py      -> results/coach_measures.csv

Per clip, from RTMPose keypoints in normalized right-handed form (64 frames):
  turn_deg      max shoulder rotation before contact. 0 = square to camera, 90 = side-on,
                >90 = past side-on ("can see the back": left/right shoulders swap sides in the image).
                Rotation = arccos(signed shoulder width / shoulder breadth), breadth = 95th pct |width| in the clip.
  serve_top_t   frame where the racket wrist is highest (no contact detection needed)
  elbow_deg     racket-arm elbow angle at that frame (180 = fully straight)
  reach         wrist height above the shoulder midpoint at that frame (torso lengths)
Court contact = annotated contact (DATA_FACTS s.4); THETIS contact = D2.

Serve "contact" (mo's coaching definition, 11-29): the highest and most extended point of the racket arm.
Measured on the RAW frames (every frame, not the 64-frame grid, which can step over the fast extension):
racket wrist confident (>= 0.5), find its peak height; among frames whose wrist is within 0.15 torso of that
peak, take the frame with the straightest elbow -> serve_contact_raw, elbow_deg, reach, arm_from_vertical.
  arm_from_vertical  shoulder->wrist line vs straight up at that frame (0 = overhead, 90 = sideways). mo: a straight
                     arm that points sideways still makes contact low -> also a poor serve.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.constants import J
from strokesense.data.dataset import build_arrays
from strokesense.interpret.contact import annotated_contacts, d2, racket_conf64
from strokesense.interpret.coach import serve_contact_raw, turn_deg  # one code path with the demo
from strokesense.pose.extract import load_npz

KP = Path("data/keypoints")


def serve_top(x: np.ndarray) -> tuple[int, float, float]:
    sh, el, wr = x[:, J["r_shoulder"]], x[:, J["r_elbow"]], x[:, J["r_wrist"]]
    t = int(np.argmin(wr[:, 1]))  # image y grows downward
    a, b = sh[t] - el[t], wr[t] - el[t]
    elbow = float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))
    sh_mid_y = (x[t, J["l_shoulder"], 1] + x[t, J["r_shoulder"], 1]) / 2
    return t, elbow, float(sh_mid_y - wr[t, 1])


def main() -> None:
    rows = []
    court = pd.read_csv("data/manifest_court.csv")
    court = court[court.status == "good"].reset_index(drop=True)
    Xc, mc = build_arrays(court, KP, "rtmpose")
    cc = annotated_contacts().set_index("clip_id")
    th = pd.read_csv("data/manifest_thetis.csv")
    Xt, mt = build_arrays(th, KP, "rtmpose")
    for dom, X, meta in (("court", Xc, mc), ("thetis", Xt, mt)):
        for i, r in meta.iterrows():
            if dom == "court":
                c = int(cc.loc[r.clip_id, "c64"])
            else:
                c = d2(X[i], racket_conf64(load_npz(KP / "rtmpose" / f"{r.clip_id}.npz")["kp"], bool(r.mirrored)))
            t, _, _ = serve_top(X[i])  # 64-grid highest wrist (kept only for reference)
            raw = load_npz(KP / "rtmpose" / f"{r.clip_id}.npz")["kp"]
            t_raw, el, reach, arm_v = serve_contact_raw(raw, bool(r.mirrored))
            turn, turn_t = turn_deg(X[i], c)
            rows.append({"clip_id": r.clip_id, "domain": dom, "subject": r.subject, "skill": r.get("skill"),
                         "stroke": r.stroke, "condition": r.get("condition", "shadow"), "fault": r.get("fault", "none"),
                         "contact64": c, "turn_deg": turn, "turn_t64": turn_t,
                         "serve_top_t": t, "serve_contact_raw": t_raw, "n_raw": len(raw),
                         "elbow_deg": el, "reach": reach, "arm_from_vertical": arm_v})
    d = pd.DataFrame(rows)
    d.to_csv("results/coach_measures.csv", index=False)
    print(f"wrote results/coach_measures.csv ({len(d)} clips)")


if __name__ == "__main__":
    main()
