"""Stage 2: lock every decision before any court evaluation of the final model (PRD §5 Stage 2).

    cd "D:\\UH\\691\\final run"
    python scripts\\lock_stage2.py

Writes LOCK.json once: the decisions, the clock time, and the md5 of every config, data file, lab result and
code file they rest on. It refuses to overwrite an existing lock: a later change needs a dated addendum in
PRD.md, not a new lock. train_final.py and the court scripts check their inputs against it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

from finalrun.paths import CONFIGS, DATA, RESULTS  # noqa: E402


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="read results/smoke, write LOCK_smoke.json")
    args = ap.parse_args()
    lab = RESULTS / ("smoke" if args.smoke else "lab")
    lock = RUN / ("LOCK_smoke.json" if args.smoke else "LOCK.json")
    if lock.exists():
        sys.exit(f"{lock.name} already exists (locked {json.loads(lock.read_text())['locked_at']}). "
                 "Changes go in a dated addendum in PRD.md.")
    abl = json.loads((lab / "ablation_decision.json").read_text())
    cal = json.loads((lab / "calibration.json").read_text())
    ig = json.loads((lab / "ig_sanity.json").read_text())
    aug = {k: v for k, v in json.loads((CONFIGS / "aug_final.json").read_text()).items() if not k.startswith("_")}
    stress = json.loads((CONFIGS / "stress_final.json").read_text())
    decisions = {
        "model": {"lab_config": abl["chosen"], "input": abl["chosen_input"], "augmentation": aug,
                  "encoder": "strokesense EncoderConfig defaults + the augmentation above", "seeds": [0, 1, 2, 3, 4],
                  "final_training": "all 1,980 THETIS clips; for seed s, 20% of players held out for early stopping "
                                    "(strokesense val_split, seed s)"},
        "ensemble": "mean of the 5 final models' raw softmax; no temperature (declared deviation, PRD 1f)",
        "uncertain_cutoff": {"value": cal["uncertain_cutoff_raw_ensemble"]["value"],
                             "rule": "ensemble top-1 probability <= value -> 'uncertain'",
                             "pre_registered_calibrated_version_reported_beside_it": cal["uncertain_cutoff"]["value"]},
        "heatmap_gate": ig["gate"],
        "stress_test": {"design": "configs/stress_final.json", "families": list(stress["families"]),
                        "target_descriptive": stress["target_descriptive"]},
        "unfamiliar_input": {"score": "1 - ensemble top-1 probability",
                             "bars": {"acted_faults_vs_normal_ball_auroc": 0.70,
                                      "each_stress_family_at_its_beyond_level_vs_as_filmed_auroc": 0.70},
                             "also_reported": "share of acted faults predicted 'backhand' (the backhand sink)",
                             "tier": "B, flagged: faults partly informed"},
        "court_eval": "one pass over the 366 analysed clips: ball / shadow / fault, bootstrap 95% CIs "
                      "(2,000 resamples, seed 0), per stroke; court ECE and whether 'uncertain' catches errors",
        "coaching": "mo's thresholds unchanged (turn: 90 deg side-on, 110 deg back showing; serve: elbow < 145 deg "
                    "too bent, arm >= 45 deg from vertical too sideways); contact from data/contact_clean.csv",
        "expert_comparison": "one run of the locked method with data/contact_clean.csv (Tier A: the 4th run, "
                             "not confirmatory)",
        "tiers": {"A (seen before, reported as a clean re-run)": ["court accuracy", "stress test", "coaching",
                                                                   "expert comparison"],
                  "B (new, bars above)": ["unfamiliar input", "court calibration / uncertain flag"]},
    }
    files = sorted([*CONFIGS.glob("*.json"), DATA / "contact_clean.csv", *lab.glob("*.json"),
                    *(RUN / "src" / "finalrun").glob("*.py"), *(RUN / "scripts").glob("*.py")])
    out = {"locked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "decisions": decisions, "files": {str(p.relative_to(RUN)).replace("\\", "/"): md5(p) for p in files}}
    lock.write_text(json.dumps(out, indent=2))
    print(f"locked {out['locked_at']} -> {lock.name} ({len(out['files'])} files hashed)")
    print(json.dumps({k: decisions[k] for k in ("model", "ensemble", "uncertain_cutoff", "heatmap_gate")}, indent=1))


if __name__ == "__main__":
    main()
