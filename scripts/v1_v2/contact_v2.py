"""v2 contact frames for the court clips (specs/prereg_expert_compare.md, addendum 2, locked 15:13 HST).

    python scripts/contact_v2.py   # needs results/audio_contact.csv and data/review_discrepancies.csv

Priority per clip: mo's hand-marked contact (11 reviewed clips) > ball-strike sound (later-of-two-clicks rule,
shifted by the 0.10 s audio lag, chosen click >= 25 dB; real-ball and fault clips) > D2 (addendum 1).
Writes results/contact_v2.csv: clip_id, c64 (contact on the 64-frame grid), source, plus the D2 and sound
estimates for comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.data.dataset import build_arrays
from strokesense.interpret.contact import audio_contact_time, d2
from strokesense.pose.normalize import resample

LAG_S = 0.10
MIN_DB = 25.0


def main() -> None:
    kp = Path("data/keypoints")
    m = pd.read_csv("data/manifest_court.csv")
    m = m[m.status == "good"].reset_index(drop=True)
    X, meta = build_arrays(m, kp, "rtmpose")
    au = pd.read_csv("results/audio_contact.csv").set_index("clip_id")
    rv = pd.read_csv("data/review_discrepancies.csv", dtype=str).fillna("").set_index("clip_id")
    rows = []
    for i, r in meta.iterrows():
        raw = np.load(kp / "rtmpose" / f"{r.clip_id}.npz")["kp"]
        T = len(raw)
        to64 = lambda f: float(f) * 63 / (T - 1)  # noqa: E731
        c_d2 = d2(X[i], resample(np.nan_to_num(raw[:, 10, 2]), 64))
        a = au.loc[r.clip_id]
        snd, snd_db = np.nan, np.nan
        if r.condition in ("ball", "fault"):
            t = audio_contact_time(a.t_click, a.prom_db, a.second_dt, a.second_db)
            snd_db = a.prom_db if np.isclose(t, a.t_click) else a.second_db
            snd = to64((t - LAG_S) * a.fps)
        manual = rv.loc[r.clip_id, "contact_frame_mo"] if r.clip_id in rv.index else ""
        if manual != "":
            c, src = to64(int(manual)), "manual"
        elif np.isfinite(snd) and snd_db >= MIN_DB:
            c, src = snd, "sound"
        else:
            c, src = float(c_d2), "D2"
        rows.append({"clip_id": r.clip_id, "subject": r.subject, "stroke": r.stroke, "condition": r.condition,
                     "c64": int(np.clip(round(c), 1, 62)), "source": src, "d2": int(c_d2),
                     "sound64": round(snd, 2) if np.isfinite(snd) else np.nan, "sound_db": snd_db})
    d = pd.DataFrame(rows)
    d.to_csv("results/contact_v2.csv", index=False)
    print(d.groupby(["condition", "source"]).size().unstack(fill_value=0))
    both = d[d.sound64.notna() & (d.sound_db >= MIN_DB)]
    print("\n|sound − D2| median (frames of 64), where sound is usable:")
    print(both.assign(gap=(both.sound64 - both.d2).abs()).groupby(["subject", "stroke"]).gap.median().round(1).unstack(0))
    print("wrote results/contact_v2.csv")


if __name__ == "__main__":
    main()
