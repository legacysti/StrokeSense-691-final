"""Exploratory, read-only (mo 10:20): does 'racket elbow above the nose' tell a SERVE from a non-serve?
Peak over the clip of (nose_y - racket_elbow_y)/torso, frames with elbow & nose conf >= 0.5. > 0 = elbow above nose."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from strokesense.pose.extract import load_npz
from pathlib import Path
KP = Path("data/keypoints/rtmpose")
SERVES = {"serflat", "serkick", "serslice"}
hand = pd.read_csv("data/thetis_handedness.csv").set_index("subject")["hand"]

def peak(kp, mir):
    el = 7 if mir else 8
    torso = np.nanmedian(np.linalg.norm((kp[:, 5, :2] + kp[:, 6, :2]) / 2 - (kp[:, 11, :2] + kp[:, 12, :2]) / 2, axis=-1))
    ok = (kp[:, el, 2] >= 0.5) & (kp[:, 0, 2] >= 0.5)
    if not ok.any(): return np.nan, np.nan
    h = np.where(ok, (kp[:, 0, 1] - kp[:, el, 1]) / torso, np.nan)
    return float(np.nanmax(h)), float(np.nanmean(h > 0))

rows = []
court = pd.read_csv("data/manifest_court.csv"); court = court[court.status == "good"]
for _, r in court.iterrows():
    p, frac = peak(load_npz(KP / f"{r.clip_id}.npz")["kp"], False)
    rows.append(dict(clip_id=r.clip_id, domain="court", subject=r.subject, stroke=r.stroke, condition=r.condition, fault=r.fault, peak=p, frac_above=frac))
th = pd.read_csv("data/manifest_thetis.csv")
for _, r in th.iterrows():
    p, frac = peak(load_npz(KP / f"{r.clip_id}.npz")["kp"], hand.get(r.subject, "L") != "R")
    rows.append(dict(clip_id=r.clip_id, domain="thetis", subject=r.subject, stroke=r.stroke, condition="shadow", fault="none", peak=p, frac_above=frac))
d = pd.DataFrame(rows); d["serve"] = d.stroke.isin(SERVES)
d.to_csv(sys.argv[1], index=False)

def auc(p, n):
    p, n = p.dropna().values, n.dropna().values
    return np.mean((p[:, None] > n[None, :]) + 0.5 * (p[:, None] == n[None, :]))
for dom in ("court", "thetis"):
    x = d[d.domain == dom]
    print(f"\n=== {dom.upper()}: share of clips whose racket elbow gets above the nose (peak > 0), median peak ===")
    print(x.groupby("stroke").agg(n=("peak", "size"), above=("peak", lambda s: f"{(s > 0).mean():.0%}"), median=("peak", "median"),
                                   p10=("peak", lambda s: s.quantile(.1)), p90=("peak", lambda s: s.quantile(.9))).round(2).to_string())
    ns = x[~x.serve & (x.stroke != "smash")]
    print(f"serve vs groundstroke/volley AUC {auc(x[x.serve].peak, ns.peak):.3f};  serve vs smash AUC {auc(x[x.serve].peak, x[x.stroke=='smash'].peak):.2f}")
    for thr in (0.0, 0.1, 0.2):
        print(f"  rule peak>{thr}: serves passing {(x[x.serve].peak > thr).mean():.1%}  non-serve (no smash) passing {(ns.peak > thr).mean():.1%}")
    if dom == "court":
        print("  court non-serves above nose:", ns[ns.peak > 0].groupby(["subject", "stroke"]).size().to_dict())
        print("  court serves below nose:", x[x.serve & (x.peak <= 0)][["clip_id", "subject", "condition", "fault", "peak"]].round(2).values.tolist())
# would it fix v2's THETIS serve-family errors? (LOSO preds, 3 seeds)
pr = pd.read_csv("results/preds_thetis_rtmpose_v2.csv").merge(d[["clip_id", "peak"]], on="clip_id")
fam = lambda s: s.map(lambda v: "serve" if v in SERVES else ("smash" if v == "smash" else "other"))
pr["tf"], pr["pf"] = fam(pr["true"]), fam(pr["pred"])
print("\n=== THETIS v2 LOSO serve-family errors (rows = clip x seed) ===")
print(pd.crosstab(pr.tf, pr.pf).to_string())
a = pr[(pr.tf == "other") & (pr.pf == "serve")]; b = pr[(pr.tf == "serve") & (pr.pf == "other")]
print(f"non-serve -> serve: {len(a)}; elbow above nose (rule would NOT veto) {(a.peak > 0).sum()}, below (veto fixes it) {(a.peak <= 0).sum()}")
print(f"serve -> non-serve: {len(b)}; elbow above nose (rule could flag) {(b.peak > 0).sum()}, below {(b.peak <= 0).sum()}")
ok_serve = pr[(pr.tf == "serve") & (pr.pf == "serve")]
print(f"correct serves the veto would BREAK (elbow below nose): {(ok_serve.peak <= 0).sum()} of {len(ok_serve)}")
print(a.groupby("true").size().to_dict(), b.groupby("pred").size().to_dict())
# uploads
print("\n=== Phone uploads (P1 forehands, right-handed) ===")
for f, lab in (("results/demo_cache/uploads/20261130-001014/kp.npz", "clip 1 sunny"),
               ("results/demo_cache_v2/uploads/20261130-012448/kp.npz", "clip 2 night (window 1)"),
               ("results/demo_cache_v2/uploads/20261130-094016/kp.npz", "clip 2 night (09:40 window)")):
    z = np.load(f, allow_pickle=True); p, frac = peak(z["kp"], False)
    print(f"{lab:28s} racket elbow peak above nose {p:+.2f} torso, frames above {frac:.0%}")
