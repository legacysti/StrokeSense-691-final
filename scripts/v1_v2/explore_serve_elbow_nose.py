"""Exploratory, read-only: is the racket ELBOW above the NOSE in a serve? (mo's cue, 2026-11-30 09:41)
Raw RTMPose keypoints, racket arm = right (raw left joints for mirrored THETIS subjects).
height = (nose_y - elbow_y) / torso  -> > 0 means elbow above the nose (image y grows down).
  at_contact : at serve_contact_raw (mo's serve-contact frame, same code as the demo)
  peak       : highest confident elbow over the clip
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from strokesense.interpret.coach import serve_contact_raw
from strokesense.pose.extract import load_npz
from pathlib import Path
KP = Path("data/keypoints/rtmpose")
cm = pd.read_csv("results/coach_measures.csv")
hand = pd.read_csv("data/thetis_handedness.csv").set_index("subject")["hand"]
OVER = ["serflat", "serkick", "serslice", "smash"]
rows = []
for _, r in cm[cm.stroke.isin(OVER)].iterrows():
    mir = r.domain == "thetis" and hand.get(r.subject, "L") != "R"
    kp = load_npz(KP / f"{r.clip_id}.npz")["kp"]
    el_i = 7 if mir else 8
    torso = np.nanmedian(np.linalg.norm((kp[:, 5, :2] + kp[:, 6, :2]) / 2 - (kp[:, 11, :2] + kp[:, 12, :2]) / 2, axis=-1))
    ok = (kp[:, el_i, 2] >= 0.5) & (kp[:, 0, 2] >= 0.5)
    h = np.where(ok, (kp[:, 0, 1] - kp[:, el_i, 1]) / torso, np.nan)
    t, el, reach, armv = serve_contact_raw(kp, mir)
    rows.append(dict(clip_id=r.clip_id, domain=r.domain, subject=r.subject, skill=r.skill, stroke=r.stroke,
                     condition=r.condition, fault=r.fault, elbow_deg=el, arm_from_vertical=armv, reach=reach,
                     at_contact=h[t] if t >= 0 else np.nan, peak=np.nanmax(h) if ok.any() else np.nan))
d = pd.DataFrame(rows)
d.to_csv(sys.argv[1], index=False)

def auc(pos, neg):
    pos, neg = np.asarray(pos)[~np.isnan(pos)], np.asarray(neg)[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))

pd.set_option("display.width", 200)
c = d[d.domain == "court"]
print("=== COURT flat serve: elbow height above nose (torso lengths; >0 = above) ===")
g = c.groupby(["subject", "condition", "fault"]).agg(n=("clip_id", "size"),
    contact_med=("at_contact", "median"), contact_min=("at_contact", "min"), contact_max=("at_contact", "max"),
    above_at_contact=("at_contact", lambda s: f"{int((s > 0).sum())}/{s.notna().sum()}"),
    peak_med=("peak", "median"), above_peak=("peak", lambda s: f"{int((s > 0).sum())}/{s.notna().sum()}"),
    elbow_deg_med=("elbow_deg", "median"))
print(g.round(2).to_string())
for p in ("P1", "P2"):
    n = c[(c.subject == p) & (c.fault == "none")]
    for f in ("late_contact", "no_unit_turn", "short_follow_through"):
        fa = c[(c.subject == p) & (c.fault == f)]
        print(f"{p} normal vs {f:22s} AUC at_contact {auc(n.at_contact, fa.at_contact):.2f}  peak {auc(n.peak, fa.peak):.2f}")
t = d[d.domain == "thetis"]
print("\n=== THETIS overheads: experts (skill 1) vs beginners (0) ===")
for s in OVER:
    e, b = t[(t.stroke == s) & (t.skill == 1)], t[(t.stroke == s) & (t.skill == 0)]
    print(f"{s:9s} n {len(e)}/{len(b)}  at_contact median exp {e.at_contact.median():+.2f} beg {b.at_contact.median():+.2f} "
          f"| above nose exp {(e.at_contact>0).mean():.0%} beg {(b.at_contact>0).mean():.0%} | AUC {auc(e.at_contact, b.at_contact):.2f} "
          f"| peak exp {e.peak.median():+.2f} beg {b.peak.median():+.2f} AUC {auc(e.peak, b.peak):.2f}")
print("\n=== Overlap with existing measures (court serves, Spearman) ===")
print(c[["at_contact", "peak", "elbow_deg", "reach", "arm_from_vertical"]].corr(method="spearman").round(2).to_string())
print("\nTHETIS serves (3 serve types) Spearman:")
print(t[t.stroke != "smash"][["at_contact", "elbow_deg", "reach", "arm_from_vertical"]].corr(method="spearman").round(2).to_string())
