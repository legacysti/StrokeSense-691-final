"""Check mo's blind contact marks (specs/prd_clean_run.md §11, "After marking").

    cd "D:\\UH\\691\\final run"
    python scripts\\contact_gold_check.py   # needs final run/data/contact_gold.csv and the old results/contact_v2.csv

Reports, on the 64-frame grid (and in ms):
  1. mo's own consistency on the 49 hidden repeats;
  2. court: how far the sound rule, D2 and the contact used so far (contact_v2.csv) sit from mo's mark,
     by condition, serve vs not, and player; and how many clips would change swing phase (contact +/- 6);
  3. THETIS: how far D2 sits from mo's mark (the first time D2 is checked on THETIS).
Writes final run/results/contact/contact_gold_compare.csv (one row per clip) and .../contact_gold_check.json.
Read-only on everything else. Keypoints only: no video is opened.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from finalrun.paths import DATA, KP, MANIFEST_THETIS, OLD_CONTACT_V2, RESULTS  # noqa: E402
from strokesense.data.dataset import build_arrays, load_raw
from strokesense.interpret.contact import SERVE_LIKE, d2, racket_conf64
from strokesense.pose.handedness import subject_mirror_flags

OUT_DIR = RESULTS / "contact"
MIN_DB = 25.0      # same sound threshold as contact_v2.py
PHASE = 6          # contact window: +/- 6 frames of 64 (DATA_FACTS section 4)


def summary(err64: pd.Series, ms: pd.Series) -> dict:
    err64, ms = err64.dropna(), ms.dropna()
    a, m = err64.abs(), ms.abs()
    return {"n": int(err64.notna().sum()),
            "median_signed_64": round(float(err64.median()), 2),
            "median_abs_64": round(float(a.median()), 2), "p90_abs_64": round(float(a.quantile(0.9)), 2),
            "median_abs_ms": round(float(m.median()), 1), "p90_abs_ms": round(float(m.quantile(0.9)), 1),
            "within_2_of_64": round(float((a <= 2).mean()), 3),
            "outside_phase_window": int((a > PHASE).sum())}


def main() -> None:
    gold = pd.read_csv(DATA / "contact_gold.csv")
    gold["is_repeat"] = gold.is_repeat.astype(str).eq("True")
    gold = gold[gold.status == "ok"]
    ms_per64 = lambda g: (g.n_frames - 1) / 63 / g.fps * 1000  # noqa: E731  one grid frame in ms
    report: dict = {}

    # 1. repeat consistency
    first, rep = gold[~gold.is_repeat], gold[gold.is_repeat]
    r = rep.merge(first, on="clip_id", suffixes=("_rep", ""))
    r["d64"] = r.c64_rep - r.c64
    r["dms"] = (r.raw_frame_rep - r.raw_frame) / r.fps * 1000
    r["draw"] = r.raw_frame_rep - r.raw_frame
    report["repeats"] = {dom: {**summary(g.d64, g.dms),
                               "median_abs_raw_frames": float(g.draw.abs().median()),
                               "max_abs_raw_frames": int(g.draw.abs().max())}
                         for dom, g in [("all", r), *r.groupby("domain")]}

    # 2. court vs sound / D2 / contact_v2
    v2 = pd.read_csv(OLD_CONTACT_V2)
    c = first[first.domain == "court"].merge(
        v2[["clip_id", "subject", "c64", "source", "d2", "sound64", "sound_db"]].rename(
            columns={"c64": "v2_c64", "source": "v2_source"}), on="clip_id", how="left")
    c["serve"] = c.stroke.isin(SERVE_LIKE)
    unit = ms_per64(c)
    c["err_d2"] = c.d2 - c.c64
    c["err_sound"] = np.where(c.sound64.notna() & (c.sound_db >= MIN_DB), c.sound64 - c.c64, np.nan)
    c["err_v2"] = c.v2_c64 - c.c64
    court = {}
    for name in ("sound", "d2", "v2"):
        col = f"err_{name}"
        groups = {"all": c, "non-serve": c[~c.serve], "serve": c[c.serve]}
        for cond, g in c[~c.serve].groupby("condition"):
            groups[f"non-serve/{cond}"] = g
        for subj, g in c[~c.serve].groupby("subject"):
            groups[f"non-serve/{subj}"] = g
        court[name] = {k: summary(g[col], g[col] * unit[g.index]) for k, g in groups.items()
                       if g[col].notna().any()}
    court["v2_source_counts"] = c.v2_source.value_counts().to_dict()
    report["court"] = court

    # 3. THETIS: D2 vs mo (handedness flags from the full THETIS manifest, as in training)
    tman = pd.read_csv(MANIFEST_THETIS)
    kp_root = KP
    flags = subject_mirror_flags(tman, load_raw(tman, kp_root, "rtmpose"))
    t = first[first.domain == "thetis"]
    sub = tman.set_index("clip_id").loc[t.clip_id].reset_index()
    X, meta = build_arrays(sub, kp_root, "rtmpose", mirror_flags=flags)
    d2s = []
    for i, m in meta.iterrows():
        raw = np.load(kp_root / "rtmpose" / f"{m.clip_id}.npz")["kp"]
        d2s.append(d2(X[i], racket_conf64(raw, bool(m.mirrored))))
    t = t.assign(d2=d2s)
    t["err_d2"] = t.d2 - t.c64
    t["serve"] = t.stroke.isin(SERVE_LIKE)
    tu = ms_per64(t)
    report["thetis_d2"] = {k: summary(g.err_d2, g.err_d2 * tu[g.index])
                           for k, g in [("all", t), ("non-serve", t[~t.serve]), ("serve", t[t.serve])]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["clip_id", "domain", "stroke", "condition", "subject", "c64", "raw_frame", "fps", "n_frames",
            "d2", "sound64", "sound_db", "v2_c64", "v2_source", "err_d2", "err_sound", "err_v2"]
    pd.concat([c, t.assign(subject=np.nan)], ignore_index=True).reindex(columns=cols).to_csv(
        OUT_DIR / "contact_gold_compare.csv", index=False)
    (OUT_DIR / "contact_gold_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
