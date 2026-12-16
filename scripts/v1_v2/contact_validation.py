"""Which contact detector agrees with the ball-strike sound?  (declared deviation from the prereg; see
specs/prereg_expert_compare.md, addendum 1)

    python scripts/audio_contact.py        # first: results/audio_contact.csv
    python scripts/contact_validation.py   # -> results/contact_validation.json, contact_validation_clips.csv

Reference = audio contact (later-of-two-clicks rule) on real-ball clips whose chosen click is >= 25 dB above
the clip's median level. Step 1 checks the audio rule against D0 where D0 is trustworthy (P1, racket wrist
clearly visible). Step 2 scores every detector against audio, overall and per player. Selection rule (fixed
before Test A/B are rerun): lowest median |error| over all usable clips; must not be worse than D0 for P1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.data.dataset import build_arrays
from strokesense.interpret.contact import DETECTORS, audio_contact_time
from strokesense.pose.normalize import resample

MIN_DB = 25.0


def wrist_conf64(clip_id: str, kp_root: Path) -> np.ndarray:
    raw = np.load(kp_root / "rtmpose" / f"{clip_id}.npz")["kp"]
    return resample(np.nan_to_num(raw[:, 10, 2]), 64)


def main() -> None:
    kp = Path("data/keypoints")
    a = pd.read_csv("results/audio_contact.csv")
    a = a[a.condition == "ball"].reset_index(drop=True)
    a["t_contact"] = [audio_contact_time(r.t_click, r.prom_db, r.second_dt, r.second_db) for r in a.itertuples()]
    a["chosen_db"] = np.where(np.isclose(a.t_contact, a.t_click), a.prom_db, a.second_db)
    a["audio64"] = a.t_contact * a.fps * 63 / (a["T"] - 1)
    m = pd.read_csv("data/manifest_court.csv").set_index("clip_id").loc[a.clip_id].reset_index()
    X, meta = build_arrays(m, kp, "rtmpose")
    rows = []
    for i, r in a.iterrows():
        conf = wrist_conf64(r.clip_id, kp)
        c0 = DETECTORS["D0"](X[i], conf)
        rows.append({"clip_id": r.clip_id, "subject": r.subject, "stroke": r.stroke, "audio64": r.audio64,
                     "loudest64": r.frame64, "chosen_db": r.chosen_db,
                     "conf_at_D0": float(conf[max(0, c0 - 3):c0 + 4].mean()),
                     **{k: f(X[i], conf) for k, f in DETECTORS.items()}})
    d = pd.DataFrame(rows)
    use = d[d.chosen_db >= MIN_DB]
    for k in DETECTORS:
        d[f"err_{k}"] = d[k] - d.audio64
    d.to_csv("results/contact_validation_clips.csv", index=False)
    use = d[d.chosen_db >= MIN_DB]

    # step 1: is the audio rule right where D0 is trustworthy?
    trust = use[(use.subject == "P1") & (use.conf_at_D0 >= 0.7)]
    step1 = {"n": int(len(trust)),
             "median_abs_D0_vs_audio_rule": float((trust.D0 - trust.audio64).abs().median()),
             "median_abs_D0_vs_loudest": float((trust.D0 - trust.loudest64).abs().median()),
             "within4_audio_rule": float(((trust.D0 - trust.audio64).abs() <= 4).mean()),
             "within4_loudest": float(((trust.D0 - trust.loudest64).abs() <= 4).mean())}
    # step 2: score detectors
    score = {}
    for k in DETECTORS:
        e = (use[k] - use.audio64).abs()
        score[k] = {"median_abs_all": round(float(e.median()), 2),
                    **{f"median_abs_{p}": round(float(e[use.subject == p].median()), 2) for p in ("P1", "P2")},
                    "within4_all": round(float((e <= 4).mean()), 3),
                    **{f"within4_{p}": round(float((e[use.subject == p] <= 4).mean()), 3) for p in ("P1", "P2")}}
    ok = {k: v for k, v in score.items() if v["median_abs_P1"] <= score["D0"]["median_abs_P1"] + 1e-9}
    chosen = min(ok, key=lambda k: (ok[k]["median_abs_all"], list(DETECTORS).index(k)))
    per_stroke = (use.assign(**{k: (use[k] - use.audio64).abs() for k in DETECTORS})
                  .groupby(["subject", "stroke"])[list(DETECTORS)].median().round(1))
    out = {"reference": "audio, later-of-two-clicks rule, chosen click >= 25 dB, real-ball clips",
           "n_usable": int(len(use)), "n_by_player": use.subject.value_counts().to_dict(),
           "step1_audio_rule_check": step1, "detectors": score, "chosen": chosen,
           "selection_rule": "lowest median |error| over all usable clips; not worse than D0 for P1",
           "per_player_stroke_median_abs": {f"{p}/{s}": row for (p, s), row in per_stroke.to_dict("index").items()}}
    Path("results/contact_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_usable", "n_by_player", "step1_audio_rule_check")}, indent=1))
    print(pd.DataFrame(score).T.to_string())
    print("\nper player x stroke, median |error| (frames of 64):")
    print(per_stroke.to_string())
    print(f"\nCHOSEN: {chosen}")


if __name__ == "__main__":
    main()
