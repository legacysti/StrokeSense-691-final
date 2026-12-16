"""Expert comparison (DTW) — the pre-registered test in specs/prereg_expert_compare.md (locked 2026-11-29).

    python scripts/expert_compare.py --sanity-only   # THETIS only: beginners vs experts (no court clips)
    python scripts/expert_compare.py                 # + locked Test A / Test B on the court fault clips

CPU only, numpy. Outputs results/expert_compare.json, results/expert_compare_clips.csv,
results/expert_reference_rtmpose.npz (expert swings + measures for the demo), figures/fig_expert_*.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strokesense.data.dataset import build_arrays
from strokesense.interpret.attribution import CUES, FAULT_CUE
from strokesense.interpret.contact import DETECTORS
from strokesense.pose.normalize import resample
from strokesense.interpret.expert_compare import (align_references, auc, deviation,
                                                  deviation_cue_shares, stroke_measures)

STROKES3 = ["foreflat", "backhand2h", "serflat"]
MEASURES = {  # name: (fault it targets, strokes, expected sign of fault - normal)
    "shoulder_turn": ("no_unit_turn", STROKES3, +1),
    "follow_through": ("short_follow_through", STROKES3, -1),
    "contact_height": ("late_contact", ["serflat"], -1),
}
EXPLORATORY = {"turn_past_side_on": ("no_unit_turn", STROKES3, -1)}  # addendum 2 only
CUE_OF = {f: c for f, c in FAULT_CUE.items()}


def analyse(x, refs, c=None):
    aligned = align_references(x, refs)
    D = deviation(x, aligned)
    return D, deviation_cue_shares(D, x, c), stroke_measures(x, c)


def contact_for(detector, x, clip_id, mirrored, kp_root, estimator):
    """None = the prereg's contact_index (D0). Otherwise the addendum-1 detector, fed the racket wrist's
    confidence (the raw LEFT wrist for mirrored THETIS subjects)."""
    if detector == "D0":
        return None
    if detector == "v2":  # addendum 2: table for court clips (manual > sound > D2), D2 for THETIS
        tab = contact_for.v2
        if clip_id in tab:
            return int(tab[clip_id])
        detector = "D2"
    raw = np.load(kp_root / estimator / f"{clip_id}.npz")["kp"]
    conf = resample(np.nan_to_num(raw[:, 9 if mirrored else 10, 2]), len(x))
    return DETECTORS[detector](x, conf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimator", default="rtmpose")
    ap.add_argument("--kp", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    ap.add_argument("--contact", default="D0", choices=list(DETECTORS) + ["v2"],
                    help="D0 = locked prereg; D2 = addendum 1 (audio-validated). Non-D0 outputs get a suffix.")
    args = ap.parse_args()
    sfx = "" if args.contact == "D0" else f"_{args.contact}"
    allm = list(MEASURES) + (list(EXPLORATORY) if args.contact == "v2" else [])
    if args.contact == "v2":
        contact_for.v2 = pd.read_csv(args.results / "contact_v2.csv").set_index("clip_id").c64.to_dict()

    th = pd.read_csv("data/manifest_thetis.csv")
    Xt, mt = build_arrays(th, args.kp, args.estimator)
    Xt = Xt.astype(np.float64)
    out = {"prereg": "specs/prereg_expert_compare.md (locked 2026-11-29 12:12 HST)",
           "estimator": args.estimator, "reference": "THETIS experts (p32-p55), same stroke",
           "contact_detector": args.contact + ("" if args.contact == "D0" else " (addendum 1, locked 2026-11-29 ~14:40)")}

    # ---------- sanity: THETIS leave-one-subject-out, beginners vs experts
    rows = []
    for s in STROKES3:
        idx = np.where(mt.stroke == s)[0]
        for i in idx:
            refs = [k for k in idx if mt.skill[k] == 1 and mt.subject[k] != mt.subject[i]]
            ci = contact_for(args.contact, Xt[i], mt.clip_id[i], bool(mt.mirrored[i]), args.kp, args.estimator)
            D, _, meas = analyse(Xt[i], Xt[refs], ci)
            rows.append({"clip_id": mt.clip_id[i], "subject": mt.subject[i], "stroke": s,
                         "skill": int(mt.skill[i]), "mean_dev": float(D[D > 0].mean()) if (D > 0).any() else 0.0,
                         **meas})
    san = pd.DataFrame(rows)
    out["sanity_thetis_loso"] = {
        s: {"n_expert": int((g.skill == 1).sum()), "n_beginner": int((g.skill == 0).sum()),
            "median_dev_expert": round(float(g[g.skill == 1].mean_dev.median()), 3),
            "median_dev_beginner": round(float(g[g.skill == 0].mean_dev.median()), 3),
            "auc_beginner_more_deviant": round(auc(g[g.skill == 0].mean_dev, g[g.skill == 1].mean_dev), 3)}
        for s, g in san.groupby("stroke")}
    print("SANITY (THETIS, leave-one-subject-out):")
    for s, r in out["sanity_thetis_loso"].items():
        print(f"  {s:11s} AUC beginner>expert {r['auc_beginner_more_deviant']:.3f}  "
              f"median dev expert {r['median_dev_expert']}  beginner {r['median_dev_beginner']}")
    # expert reference for the demo: swings + measure distributions
    ex = san[san.skill == 1]
    ref_idx = {s: np.where((mt.stroke == s) & (mt.skill == 1))[0] for s in STROKES3}
    np.savez_compressed(args.results / f"expert_reference_{args.estimator}{sfx}.npz",
                        **{f"X_{s}": Xt[ref_idx[s]].astype(np.float32) for s in STROKES3},
                        **{f"{m}_{s}": ex[ex.stroke == s][m].to_numpy() for s in STROKES3 for m in allm})
    if args.sanity_only:
        (args.results / f"expert_compare_sanity{sfx}.json").write_text(json.dumps(out, indent=2))
        print("sanity only: court fault clips NOT scored")
        return

    # ---------- court: locked Test A + Test B
    court = pd.read_csv("data/manifest_court.csv")
    court = court[(court.status == "good") & court.stroke.isin(STROKES3) &
                  court.condition.isin(["ball", "fault"])].reset_index(drop=True)
    Xc, mc = build_arrays(court, args.kp, args.estimator)
    Xc = Xc.astype(np.float64)
    assert not mc.mirrored.any(), "court players are right-handed"
    rows = []
    for i in range(len(mc)):
        s = mc.stroke[i]
        ci = contact_for(args.contact, Xc[i], mc.clip_id[i], False, args.kp, args.estimator)
        D, shares, meas = analyse(Xc[i], Xt[ref_idx[s]], ci)
        rows.append({"clip_id": mc.clip_id[i], "subject": mc.subject[i], "stroke": s,
                     "condition": mc.condition[i], "fault": mc.fault[i],
                     **{f"share::{k}": v for k, v in shares.items()}, **meas,
                     **{f"pct::{m}": float(100 * (ex[ex.stroke == s][m] < meas[m]).mean()) for m in allm}})
    cl = pd.DataFrame(rows)
    cl.to_csv(args.results / f"expert_compare_clips{sfx}.csv", index=False)

    # Test A
    cases = []
    for (s, p), g in cl.groupby(["stroke", "subject"]):
        normal = g[g.condition == "ball"]
        for f, cue in FAULT_CUE.items():
            fg = g[(g.condition == "fault") & (g.fault == f)]
            if fg.empty or normal.empty:
                continue
            ratios = {c: fg[f"share::{c}"].mean() / normal[f"share::{c}"].mean() for c in CUES}
            cases.append({"stroke": s, "player": p, "fault": f, "cue": cue,
                          "share_fault": round(float(fg[f"share::{cue}"].mean()), 4),
                          "share_normal": round(float(normal[f"share::{cue}"].mean()), 4),
                          "ratio": round(float(ratios[cue]), 3), "hit": bool(ratios[cue] > 1),
                          "rank1": bool(max(ratios, key=ratios.get) == cue),
                          "n_fault": int(len(fg)), "n_normal": int(len(normal))})
    ca = pd.DataFrame(cases)
    per_fault = ca.groupby("fault").agg(hits=("hit", "sum"), n=("hit", "size"), rank1=("rank1", "sum"),
                                        ratio_mean=("ratio", "mean")).round(3)
    hits = int(ca.hit.sum())
    types_ok = int((per_fault.hits >= 4).sum())
    passed = bool(hits >= 13 and types_ok >= 2)
    ig = json.loads((args.results / "rq4_attribution.json").read_text()).get("skill_head_fault_vs_normal", [])
    ig_df = pd.DataFrame(ig)
    ig_hits = int((ig_df.share_fault > ig_df.share_normal).sum()) if len(ig_df) else None
    out["test_A"] = {"n_cases": int(len(ca)), "hits": hits, "rank1": int(ca.rank1.sum()),
                     "fault_types_with_4of6": types_ok, "PASS": passed,
                     "bar": ">=13/18 hits AND >=4/6 in >=2 of 3 fault types",
                     "ig_same_rule_hits": ig_hits,
                     "per_fault": per_fault.reset_index().to_dict("records"), "cases": cases}
    # Test B
    tb = {}
    measures = {**MEASURES, **(EXPLORATORY if args.contact == "v2" else {})}
    for m, (f, strokes, sign) in measures.items():
        per_case, pos, neg = [], [], []
        for s in strokes:
            for p in ["P1", "P2"]:
                g = cl[(cl.stroke == s) & (cl.subject == p)]
                fv, nv = g[(g.condition == "fault") & (g.fault == f)][m], g[g.condition == "ball"][m]
                if fv.empty or nv.empty:
                    continue
                ok = bool(np.sign(fv.median() - nv.median()) == sign)
                per_case.append({"stroke": s, "player": p, "fault_median": round(float(fv.median()), 3),
                                 "normal_median": round(float(nv.median()), 3), "expected_direction": ok,
                                 "n_fault": int(len(fv)), "n_normal": int(len(nv))})
                pos += list(sign * fv); neg += list(sign * nv)
        need = 2 if m == "contact_height" else 5
        n_ok = sum(c["expected_direction"] for c in per_case)
        a = auc(np.array(pos), np.array(neg))
        tb[m] = {"exploratory": m in EXPLORATORY, "fault": f, "cases": per_case, "direction_ok": n_ok, "n_cases": len(per_case),
                 "needed": need, "auc": round(a, 3), "PASS": bool(n_ok >= need and a >= 0.75)}
    out["test_B"] = tb
    (args.results / f"expert_compare{sfx}.json").write_text(json.dumps(out, indent=2))

    print(f"\nTEST A: {hits}/{len(ca)} hits, rank-1 {int(ca.rank1.sum())}/{len(ca)}, "
          f"fault types with >=4/6: {types_ok}  ->  {'PASS' if passed else 'FAIL'}   (IG same rule: {ig_hits}/18)")
    print(per_fault.to_string())
    print("\nTEST B:")
    for m, r in tb.items():
        print(f"  {m:15s} direction {r['direction_ok']}/{r['n_cases']} (need {r['needed']}), AUC {r['auc']:.3f} "
              f"-> {'PASS' if r['PASS'] else 'FAIL'}")
    print(f"\nwrote {args.results}/expert_compare{sfx}.json, expert_compare_clips{sfx}.csv")


if __name__ == "__main__":
    main()
