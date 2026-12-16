"""Stage 3c: coaching checks and the single expert-comparison run with mo's clean contact (PRD §5, LOCK.json).

    cd "D:\\UH\\691\\final run"
    python scripts\\coach_final.py          # CPU only, a few minutes

Same measure and test code as before (strokesense.interpret.coach / expert_compare, unchanged); the one thing
that changes is the contact frame: data/contact_clean.csv (court: mo's blind marks + review; THETIS: 120 marks,
D2 - 1.71 elsewhere). mo's thresholds unchanged.
  1. coach measures for all 366 court + 1,980 THETIS clips; verdict summaries; what changed vs the old file
  2. agreement with mo's 32 blind ratings (old values reproduced first as a check; turn items whose measured
     frame moved are listed, since mo rated the old frame)
  3. expert comparison, ONE run (Tier A, the 4th run, not confirmatory): THETIS sanity, Test A (deviation map,
     bar >= 13/18 and >= 4/6 in 2 of 3 types), Test B (targeted measures, direction + AUC >= 0.75). Serves now
     have a hand-marked contact, so serve contact height is testable for the first time.
Single pass. Writes results/coach/{coach_final.json, coach_measures_final.csv, expert_compare_final_clips.csv}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from finalrun.paths import DATA, KP, MANIFEST_COURT, MANIFEST_THETIS, RESULTS, ROOT  # noqa: E402
from strokesense.data.dataset import build_arrays  # noqa: E402
from strokesense.interpret.attribution import CUES, FAULT_CUE  # noqa: E402
from strokesense.interpret.coach import (panel_kind, serve_contact_raw, serve_verdict, turn_deg,  # noqa: E402
                                         turn_verdict)
from strokesense.interpret.expert_compare import (align_references, auc, deviation, deviation_cue_shares,  # noqa: E402
                                                  stroke_measures)
from strokesense.pose.extract import load_npz  # noqa: E402

STROKES3 = ["foreflat", "backhand2h", "serflat"]
MEASURES = {"shoulder_turn": ("no_unit_turn", STROKES3, +1), "follow_through": ("short_follow_through", STROKES3, -1),
            "contact_height": ("late_contact", ["serflat"], -1)}
EXPLORATORY = {"turn_past_side_on": ("no_unit_turn", STROKES3, -1)}


def corr(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.astype(float), b.astype(float)
    return {"n": int(len(a)), "pearson": round(float(np.corrcoef(a, b)[0, 1]), 3),
            "spearman": round(float(np.corrcoef(a.rank(), b.rank())[0, 1]), 3),
            "mean_abs_diff": round(float((a - b).abs().mean()), 1), "mean_measure_minus_mo": round(float((a - b).mean()), 1)}


def main() -> None:
    out = RESULTS / "coach"
    if (out / "coach_final.json").exists():
        sys.exit(f"{out / 'coach_final.json'} exists: Stage 3c is a single pass. Not running again.")
    t0 = time.time()
    lock = json.loads((RUN / "LOCK.json").read_text())
    contact = pd.read_csv(DATA / "contact_clean.csv").set_index("clip_id").c64

    # 1. measures
    rows = []
    court = pd.read_csv(MANIFEST_COURT)
    court = court[court.status == "good"].reset_index(drop=True)
    Xc, mc = build_arrays(court, KP, "rtmpose")
    th = pd.read_csv(MANIFEST_THETIS)
    Xt, mt = build_arrays(th, KP, "rtmpose")
    for dom, X, meta in (("court", Xc, mc), ("thetis", Xt, mt)):
        for i, r in meta.iterrows():
            c = int(contact[r.clip_id])
            raw = load_npz(KP / "rtmpose" / f"{r.clip_id}.npz")["kp"]
            t_raw, el, reach, arm_v = serve_contact_raw(raw, bool(r.mirrored))
            turn, turn_t = turn_deg(X[i], c)
            rows.append({"clip_id": r.clip_id, "domain": dom, "subject": r.subject, "skill": r.get("skill"),
                         "stroke": r.stroke, "condition": r.get("condition", "shadow"), "fault": r.get("fault", "none"),
                         "contact64": c, "turn_deg": turn, "turn_t64": turn_t, "serve_contact_raw": t_raw,
                         "elbow_deg": el, "reach": reach, "arm_from_vertical": arm_v})
    cm = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    cm.to_csv(out / "coach_measures_final.csv", index=False)
    old = pd.read_csv(ROOT / "results" / "v1_v2" / "coach_measures.csv").set_index("clip_id")
    cc = cm[cm.domain == "court"].set_index("clip_id")
    gs = cc[cc.stroke.map(panel_kind) == "turn"]
    o = old.loc[gs.index]
    v_new = gs.turn_deg.map(lambda d: turn_verdict(d)[1])
    v_old = o.turn_deg.map(lambda d: turn_verdict(d)[1])
    changed = {"court_groundstrokes": int(len(gs)),
               "turn_value_changed": int((~np.isclose(gs.turn_deg, o.turn_deg, equal_nan=True)).sum()),
               "median_abs_change_deg_where_changed": round(float((gs.turn_deg - o.turn_deg).abs()[
                   ~np.isclose(gs.turn_deg, o.turn_deg, equal_nan=True)].median()), 1),
               "turn_verdict_changed": int((v_new != v_old).sum()),
               "verdict_changes_by_condition": gs[v_new != v_old].condition.value_counts().to_dict(),
               "serve_values_changed": int((~np.isclose(cc.elbow_deg, old.loc[cc.index].elbow_deg, equal_nan=True)).sum())}
    summ = []
    for (p, s, cond), g in cc.groupby(["subject", "stroke", "condition"]):
        k = panel_kind(s)
        if k == "turn":
            vv = g.turn_deg.map(lambda d: turn_verdict(d)[0])
            summ.append({"player": p, "stroke": s, "condition": cond, "check": "turn", "n": int(len(g)),
                         "median_turn_deg": round(float(g.turn_deg.median()), 1),
                         "reached_side_on": round(float((g.turn_deg >= 90).mean()), 2),
                         "back_showing": round(float((g.turn_deg >= 110).mean()), 2), "verdicts": vv.value_counts().to_dict()})
        elif k == "serve":
            vv = [serve_verdict(e, a)[0] for e, a in zip(g.elbow_deg, g.arm_from_vertical)]
            summ.append({"player": p, "stroke": s, "condition": cond, "check": "serve", "n": int(len(g)),
                         "median_elbow_deg": round(float(g.elbow_deg.median()), 1),
                         "median_arm_from_vertical": round(float(g.arm_from_vertical.median()), 1),
                         "good_contact": round(float(np.mean([v == "✔" for v in vv])), 2)})

    # 2. blind review agreement
    form = pd.read_csv(ROOT / "data" / "coach_review_form.csv", dtype={"item": str})
    key = pd.read_csv(ROOT / "results" / "v1_v2" / "coach_review" / "key.csv", dtype={"item": str})
    rv = form.merge(key[["item", "clip_id"]], on="item")
    rv["mo"] = pd.to_numeric(rv.mo_degrees, errors="coerce")
    tu, se = rv[rv.kind == "turn"], rv[rv.kind == "serve"]
    tu_old = old.loc[tu.clip_id, ["turn_deg", "turn_t64"]].reset_index(drop=True)
    tu_new = cc.loc[tu.clip_id, ["turn_deg", "turn_t64"]].reset_index(drop=True)
    moved = tu.reset_index(drop=True)[(tu_old.turn_t64 != tu_new.turn_t64).to_numpy()]
    review = {"turn_old_values_reproduced": corr(tu_old.turn_deg, tu.mo.reset_index(drop=True)),
              "turn_new_values": corr(tu_new.turn_deg, tu.mo.reset_index(drop=True)),
              "turn_items_whose_measured_frame_moved": moved.item.tolist(),
              "turn_side_on_agreement_new": f"{int(((tu_new.turn_deg >= 90) == (tu.mo.reset_index(drop=True) >= 90)).sum())}/{len(tu)}",
              "turn_back_agreement_new": f"{int(((tu_new.turn_deg >= 110) == (tu.mo.reset_index(drop=True) >= 110)).sum())}/{len(tu)}",
              "serve_elbow_unchanged": corr(cc.loc[se.clip_id].elbow_deg.reset_index(drop=True), se.mo.reset_index(drop=True)),
              "note": "mo rated the frame shown on his sheet (deepest turn before the OLD contact). Items whose "
                      "measured frame moved with the new contact compare a new frame with that old rating."}

    # 3. expert comparison, one run
    Xt64 = Xt.astype(np.float64)
    ref_idx = {s: np.where((mt.stroke == s) & (mt.skill == 1))[0] for s in STROKES3}
    allm = {**MEASURES, **EXPLORATORY}
    san_rows = []
    for s in STROKES3:
        idx = np.where(mt.stroke == s)[0]
        for i in idx:
            refs = [k for k in idx if mt.skill[k] == 1 and mt.subject[k] != mt.subject[i]]
            al = align_references(Xt64[i], Xt64[refs])
            D = deviation(Xt64[i], al)
            san_rows.append({"stroke": s, "skill": int(mt.skill[i]), "mean_dev": float(D[D > 0].mean()) if (D > 0).any() else 0.0,
                             **stroke_measures(Xt64[i], int(contact[mt.clip_id[i]]))})
    san = pd.DataFrame(san_rows)
    sanity = {s: round(auc(g[g.skill == 0].mean_dev, g[g.skill == 1].mean_dev), 3) for s, g in san.groupby("stroke")}
    ex = san[san.skill == 1]
    sel = mc[mc.stroke.isin(STROKES3) & mc.condition.isin(["ball", "fault"])]
    crow = []
    for i in sel.index:
        s, c = mc.stroke[i], int(contact[mc.clip_id[i]])
        x = Xc[i].astype(np.float64)
        D = deviation(x, align_references(x, Xt64[ref_idx[s]]))
        shares, meas = deviation_cue_shares(D, x, c), stroke_measures(x, c)
        crow.append({"clip_id": mc.clip_id[i], "subject": mc.subject[i], "stroke": s, "condition": mc.condition[i],
                     "fault": mc.fault[i], **{f"share::{k}": v for k, v in shares.items()}, **meas})
    cl = pd.DataFrame(crow)
    cl.to_csv(out / "expert_compare_final_clips.csv", index=False)
    cases = []
    for (s, p), g in cl.groupby(["stroke", "subject"]):
        normal = g[g.condition == "ball"]
        for f, cue in FAULT_CUE.items():
            fg = g[(g.condition == "fault") & (g.fault == f)]
            if fg.empty or normal.empty:
                continue
            ratios = {c_: fg[f"share::{c_}"].mean() / normal[f"share::{c_}"].mean() for c_ in CUES}
            cases.append({"stroke": s, "player": p, "fault": f, "ratio": round(float(ratios[cue]), 3),
                          "hit": bool(ratios[cue] > 1), "rank1": bool(max(ratios, key=ratios.get) == cue)})
    ca = pd.DataFrame(cases)
    pf = ca.groupby("fault").agg(hits=("hit", "sum"), n=("hit", "size"))
    test_a = {"n_cases": int(len(ca)), "hits": int(ca.hit.sum()), "rank1": int(ca.rank1.sum()),
              "per_fault": {k: f"{int(v.hits)}/{int(v.n)}" for k, v in pf.iterrows()},
              "PASS": bool(ca.hit.sum() >= 13 and (pf.hits >= 4).sum() >= 2), "cases": cases,
              "earlier_runs": "locked D0 14/18, addendum 1 15/18, addendum 2 12/18"}
    test_b = {}
    for m, (f, strokes, sign) in allm.items():
        per, pos, neg = [], [], []
        for s in strokes:
            for p in ("P1", "P2"):
                g = cl[(cl.stroke == s) & (cl.subject == p)]
                fv, nv = g[(g.condition == "fault") & (g.fault == f)][m], g[g.condition == "ball"][m]
                if fv.empty or nv.empty:
                    continue
                per.append(bool(np.sign(fv.median() - nv.median()) == sign))
                pos += list(sign * fv); neg += list(sign * nv)
        need = 2 if m == "contact_height" else 5
        a = auc(np.array(pos), np.array(neg))
        test_b[m] = {"exploratory": m in EXPLORATORY, "direction_ok": f"{sum(per)}/{len(per)}", "needed": need,
                     "auc": round(a, 3), "PASS": bool(sum(per) >= need and a >= 0.75)}
    res = {"lock": lock["locked_at"], "contact": "data/contact_clean.csv", "tier": "A (seen before; reported as a clean re-run)",
           "measures_changed_vs_old": changed, "verdict_summary_court": summ, "blind_review": review,
           "expert_comparison": {"run": "single run with the clean contact (the 4th run, not confirmatory)",
                                 "thetis_sanity_auc_beginner_more_deviant": sanity, "test_A": test_a, "test_B": test_b},
           "minutes": round((time.time() - t0) / 60, 1)}
    (out / "coach_final.json").write_text(json.dumps(res, indent=2, default=str))
    print("measures changed vs old:", json.dumps(changed))
    print("blind review, turn (old reproduced):", review["turn_old_values_reproduced"])
    print("blind review, turn (new):", review["turn_new_values"], "| frames moved:", review["turn_items_whose_measured_frame_moved"])
    print("blind review, serve elbow:", review["serve_elbow_unchanged"])
    print("THETIS sanity AUC:", sanity)
    print(f"Test A: {test_a['hits']}/{test_a['n_cases']} hits, rank-1 {test_a['rank1']}, per fault {test_a['per_fault']} -> "
          f"{'PASS' if test_a['PASS'] else 'FAIL'}")
    for m, r in test_b.items():
        print(f"Test B {m:18s} direction {r['direction_ok']} (need {r['needed']}), AUC {r['auc']} -> "
              f"{'PASS' if r['PASS'] else 'FAIL'}{' (exploratory)' if r['exploratory'] else ''}")
    print(f"wrote {out} ({res['minutes']} min)")


if __name__ == "__main__":
    main()
