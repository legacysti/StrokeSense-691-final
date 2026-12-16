"""Assemble the clean-run contact file (specs/prd_clean_run.md §5 stage 0 + §11.1).

    cd "D:\\UH\\691\\final run"
    python scripts\\build_contact_clean.py

Court (366) and the 120 hand-marked THETIS clips: mo's blind marks, with his review answers for the 63
clips where the sound disagreed. The other THETIS clips: D2 minus its measured median lateness on the marked
THETIS clips (read from final run/results/contact/contact_gold_check.json, not typed in).
Writes final run/data/contact_clean.csv. Reads only; touches no other file. Keypoints only: no video is opened.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from finalrun.contact_label import assemble_contacts  # noqa: E402
from finalrun.paths import DATA, KP, MANIFEST_COURT, MANIFEST_THETIS, RESULTS  # noqa: E402
from strokesense.data.dataset import build_arrays, load_raw  # noqa: E402
from strokesense.interpret.contact import d2, racket_conf64  # noqa: E402
from strokesense.pose.handedness import subject_mirror_flags  # noqa: E402


def main() -> None:
    check = json.loads((RESULTS / "contact" / "contact_gold_check.json").read_text())
    shift = float(check["thetis_d2"]["all"]["median_signed_64"])
    tman = pd.read_csv(MANIFEST_THETIS)
    kp_root = KP
    flags = subject_mirror_flags(tman, load_raw(tman, kp_root, "rtmpose"))
    X, meta = build_arrays(tman, kp_root, "rtmpose", mirror_flags=flags)
    d2s = [d2(X[i], racket_conf64(np.load(kp_root / "rtmpose" / f"{m.clip_id}.npz")["kp"], bool(m.mirrored)))
           for i, m in meta.iterrows()]
    td2 = meta[["clip_id", "stroke", "condition"]].assign(d2=d2s)
    gold = pd.read_csv(DATA / "contact_gold.csv")
    review = pd.read_csv(DATA / "contact_review.csv", dtype=str, keep_default_na=False)
    out = assemble_contacts(gold, review, td2, shift)
    court_ids = set(pd.read_csv(MANIFEST_COURT).query("status == 'good'").clip_id)
    assert set(out.clip_id) == court_ids | set(tman.clip_id), "every analysed clip needs exactly one contact"
    out.to_csv(DATA / "contact_clean.csv", index=False)
    print(f"D2 shift for unmarked THETIS clips: -{shift:.2f} frames of 64")
    print(out.groupby(["domain", "source"]).size().to_string())
    print("flags:", out.flag[out.flag != ""].value_counts().to_dict())
    print(f"wrote {DATA / 'contact_clean.csv'} ({len(out)} clips)")


if __name__ == "__main__":
    main()
