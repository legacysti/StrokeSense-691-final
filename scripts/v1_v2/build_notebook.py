"""Builds notebooks/StrokeSense_final.ipynb (final-submission walkthrough).

    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/StrokeSense_final.ipynb

The notebook loads saved results (results/, figures/, data/*.csv, specs/) and recomputes its tables from
them; it does not retrain anything. Section 1's stills read video from videos/ and only render on the
machine that has the footage; elsewhere the cell prints a notice and the rest still runs.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ------------------------------------------------------------------------------------------------ title
md(r"""
# StrokeSense — final project notebook (ICS 691)

**Pose-based tennis stroke recognition and skill scoring: trained on THETIS, tested on our own court footage.**

The question this project is built around (from the instructor):
> *If accuracy drops on court, how do you tell whether the pose estimator or the classifier is at fault?*

This notebook walks through every phase of the project in order. Each section states what was done, then
loads the saved results and recomputes the tables from them, then states the finding. **Nothing is retrained
here** — every section names the script that produced its files, so any number can be traced back.

| § | Phase | Research question |
|---|---|---|
| 1 | Data: THETIS and the court recordings | — |
| 2 | Pose estimation and its measured accuracy | pose side of the instructor's question |
| 3 | Models on THETIS (held-out subjects) | RQ1 |
| 4 | Court test | RQ2 |
| 5 | Pose or classifier? Attribution A1–A4 | instructor's question |
| 6 | Skill score | RQ3 |
| 7 | What the model looks at (integrated gradients) | RQ4 |
| 8 | Comparing swings with THETIS experts (pre-registered) | RQ4 / coaching |
| 8b | Expert-defined coaching measures + blind coach review | coaching |
| 9 | Limitations and deviations | — |

**Data handling.** Raw court video never leaves the laptop it was recorded to. Everything here is
keypoints, timings and results; the only camera images are the stills in §1.4, which are drawn on the
laptop at run time.
""")

code(r"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore")
pd.set_option("display.precision", 3)
pd.set_option("display.max_columns", 30)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
R, F, D = ROOT / "results", ROOT / "figures", ROOT / "data"

def J(name):
    return json.loads((R / name).read_text())

def fig(name, width=900):
    p = F / name
    display(Image(filename=str(p), width=width)) if p.exists() else print(f"(figure missing: {name})")

def auc(y, s):
    # P(score of a positive > score of a negative), ties count half
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())

STROKES = ["backhand", "backhand2h", "bslice", "bvolley", "foreflat", "foreopen",
           "fslice", "fvolley", "serflat", "serkick", "serslice", "smash"]
FILMED = STROKES[:9]
print("project root:", ROOT)
""")

# ------------------------------------------------------------------------------------------------ 1 data
md(r"""
## 1. Data

### 1.1 THETIS (training and lab evaluation)
1,980 RGB clips of 12 strokes from 55 players: 31 beginners (p1–p31) and 24 experts (p32–p55), indoor,
640×480, mostly 18 fps, **no ball** (shadow swings). Skill is labelled **per player**, not per shot.

**Finding — THETIS RGB is mirrored.** Taking each player's fastest wrist as the racket hand, 45 of 55 players
read as left-handed, which is impossible (~10–15% of players are). The 8 who read right-handed are the true
left-handers. Every clip is therefore put into right-handed form by mirroring all clips of a player whose
racket wrist reads left (`src/strokesense/pose/handedness.py`). The court players come out right-handed with
no flip under all three pose estimators, which confirms the fix.
""")
code(r"""
m_th = pd.read_csv(D / "manifest_thetis.csv")
hand = pd.read_csv(D / "thetis_handedness.csv")
print(f"THETIS: {len(m_th)} clips, {m_th.subject.nunique()} players, "
      f"{(m_th.groupby('subject').skill.first()==1).sum()} experts")
print("racket wrist reads as:", hand.hand.map({'L': 'left (mirrored)', 'R': 'right', '?': 'tie (mirrored)'}).value_counts().to_dict())
print("true left-handers:", ", ".join(sorted(hand[hand.hand == 'R'].subject, key=lambda s: int(s[1:]))))
""")

md(r"""
### 1.2 Court recordings (test only)
Filmed on Nov 20 2026 with one Android phone, front view, placed to match THETIS's camera. Two right-handed
players: **P1** (professional player and coach) and **P2** (semi-professional player and coach). One swing per
clip; 9 of THETIS's 12 strokes; three conditions — **shadow** (no ball), **ball** (fed ball), and **acted fault**
(a deliberate fault, hit with a real ball) on flat forehand, two-handed backhand and flat serve.
Full description: `specs/DATA_FACTS.md`. **Court clips are never used for training.**
""")
code(r"""
m_c = pd.read_csv(D / "manifest_court.csv")
print("recorded 384 clips; manifest:", m_c.status.value_counts().to_dict(), "(9 discards removed while labelling)")
g = m_c[m_c.status == "good"]
print(f"analysed: {len(g)} clips\n")
display(pd.crosstab(g.stroke, [g.subject, g.condition]).rename_axis(index="stroke", columns=["player", "condition"]))
au = pd.read_csv(R / "audio_contact.csv")
print("frame rate:", au.fps.round().astype(int).value_counts().to_dict(),
      "(every clip is resampled to 64 frames, so the model never sees the frame rate)")
display(g[g.condition == "fault"].groupby(["stroke", "fault"]).size().unstack().rename_axis(columns="acted fault"))
""")
md(r"""
**Acted faults are milder than a beginner's.** Experienced players cannot fully switch off a unit turn, so an
acted "no unit turn" is a partial turn that still reaches about side-on, while the same player's normal turn
goes well past it. This makes every fault test below harder, not easier. Eleven clips whose measurements
looked inconsistent with their labels were re-reviewed by P2: all 11 labels were correct.
""")

md(r"""
### 1.3 Contact timing (data preparation)
Several analyses need the frame where racket meets ball. Each clip's audio contains the player's strike but
also the **feeder's hit** (~0.5 s earlier), the **bounce of the feed**, and (on serves) the **ball landing**;
the phone's **audio lags the picture by ~0.10 s**. Contact is annotated per clip with this priority:

1. hand-marked by P2 (11 clips),
2. the ball-strike sound (later of the two loudest clicks when they are 0.25–1.5 s apart and within 10 dB,
   shifted 0.10 s earlier, used if ≥ 25 dB),
3. **D2**, a pose-based detector: peak racket-wrist speed, 3-frame smoothed, confident frames only.

**Serve contact cannot be located** — 2D wrist speed peaks after contact, and the sound rule picks the ball
landing — so serves are left out of every number that depends on swing phase. Produced by
`scripts/audio_contact.py`, `scripts/contact_validation.py`, `scripts/contact_v2.py`.
""")
code(r"""
c = pd.read_csv(R / "contact_v2.csv")
c["group"] = np.where(c.stroke == "serflat", "flat serve (unresolved)", c.condition)
display(pd.crosstab(c.group, c.source).rename_axis(index="clips", columns="contact source"))
cv = J("contact_validation.json")
det = pd.DataFrame(cv["detectors"]).T[["median_abs_all", "median_abs_P1", "median_abs_P2", "within4_all"]]
det.columns = ["median |error| all", "P1", "P2", "share within 4 frames"]
print(f"pose-based detectors vs the strike sound ({cv['n_usable']} real-ball clips; error in frames of 64):")
display(det)
""")
md(r"""
**Finding.** The plain detector (D0, unsmoothed peak wrist speed) is accurate for P1 but fires about 0.6 s early
on P2's forehand side: his racket wrist is hidden behind his body during the take-back (keypoint confidence
~0.47) and the guessed keypoint jumps. P2 caught this by looking at the clips; restricting to confident frames
and smoothing (D2) fixes most of it. D1 and D2 are within 0.3 frames of each other once the audio lag is
corrected, so the choice between them is not sensitive.
""")

md(r"""
### 1.4 What the footage looks like (stills, drawn on the laptop at run time)
Skeleton = RTMPose keypoints. The middle pair shows the detector problem from 1.3: P2's racket arm is hidden at
the frame the plain detector called "contact", while his hand-marked contact frame is clear.
""")
code(r"""
STILLS = [("1000014300", 36, "P1 · flat forehand · contact"),
          ("1000014392", 26, "P2 · flat forehand · 'contact' by plain detector (take-back)"),
          ("1000014392", 34, "P2 · same swing · contact marked by P2"),
          ("1000014514", 34, "P2 · backhand slice · contact")]
vid_dir = ROOT / "videos"
if not vid_dir.exists():
    print("videos/ not found on this machine: stills are skipped (they are only rendered where the footage lives).")
else:
    import cv2
    import matplotlib.pyplot as plt
    from strokesense.pose.extract import load_npz
    from strokesense.viz import draw_skeleton
    fig_, axes = plt.subplots(1, len(STILLS), figsize=(4 * len(STILLS), 6.2))
    for ax, (cid, c64, title) in zip(axes, STILLS):
        kp = load_npz(D / "keypoints" / "rtmpose" / "court" / f"{cid}.npz")["kp"]
        t = int(round(c64 * (len(kp) - 1) / 63))
        cap = cv2.VideoCapture(str(vid_dir / f"{cid}.mp4"))  # same decoder the keypoints came from
        for _ in range(t + 1):
            ok, frame = cap.read()  # keep only the frame we need
        cap.release()
        s = 640 / frame.shape[0]
        frame = cv2.resize(frame, (int(frame.shape[1] * s), 640))
        draw_skeleton(frame, kp[t], (0, 0, 0), thickness=6, scale=s)
        draw_skeleton(frame, kp[t], (48, 114, 244), thickness=3, scale=s)
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); ax.set_title(title, fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------ 2 pose
md(r"""
## 2. Pose estimation and its measured accuracy
Three 2D pose estimators of different lineage run on every clip: **RTMPose-m** and **ViTPose-B** (one shared
YOLOX person box, ONNX on GPU) and **MediaPipe BlazePose** (mapped from 33 to the 17 COCO joints).
Preprocessing (`src/strokesense/pose/normalize.py`): fill joints with confidence < 0.3 by interpolation over
time; centre on the mid-hip; scale by torso length; resample to 64 frames.

**Gold set.** To measure pose error directly, 100 frames (50 THETIS, 50 court, stratified by stroke and swing
phase, incl. 14 court backhand slices) were hand-labelled joint by joint, plus 10 hidden repeats to measure the
labeller's own consistency. Metric: **PCK@0.1** = share of joints within 0.1 torso lengths of the hand label.
Produced by `scripts/gold_sample.py`, `scripts/label_gold.py`, `scripts/score_gold.py`, `scripts/gold_phase.py`.
""")
code(r"""
gs = J("gold_scores.json")
t = pd.DataFrame({e: {"court PCK": v["court"], "THETIS PCK": v["thetis"],
                      "court median error": gs["median_err"][e]["court"], "THETIS median error": gs["median_err"][e]["thetis"],
                      "court L/R swaps": gs["lr_swap_rate"][e]["court"]} for e, v in gs["pck"].items()}).T
display(t)
print("labeller vs themself (10 repeats):", gs["intra_rater"])
print("does 3-estimator disagreement predict real error? Spearman (RTMPose):", gs["spearman_disagree_vs_err_rtmpose"])
fig("fig_gold_pck.png", 800)
""")
code(r"""
gp = J("gold_phase.json")
print("frames per phase (serves excluded):", gp["frames_by_phase"])
display(pd.DataFrame({(e, d): v for e, dv in gp["pck_by_phase"].items() for d, v in dv.items()}).T
        [["prep", "contact", "follow"]].rename_axis(["estimator", "domain"]))
""")
md(r"""
**Findings.**
- **Pose is more accurate on the court footage than on THETIS** for all three estimators (RTMPose 0.880 vs
  0.795), plausibly because 1080p phone video beats 640×480 Kinect. Court RTMPose/ViTPose approach the
  labeller's own consistency (0.915).
- **Contact is the hardest phase** for every estimator (blur at the fastest moment of the swing).
- Estimator disagreement is only a moderate proxy for real error (Spearman ≈ 0.3), which is why the
  hand-labelled gold set was needed.
- RTMPose and ViTPose tie within the labeller's noise; RTMPose is kept as the primary estimator (lower median
  error in both domains, best classifier in §3) under the pre-registered rule "choose by gold PCK".
""")

# ------------------------------------------------------------------------------------------------ 3 lab
md(r"""
## 3. Models on THETIS (RQ1)
- **Run 1, baseline:** 195 hand-built joint-angle features + random forest (500 trees).
- **Run 2, encoder:** residual dilated 1D-CNN over 64 frames × 17 joints (positions + velocities), two heads —
  stroke (12-way) and skill (expert vs beginner). Jitter / scale / time-crop augmentation, no mirroring.
  **Hyperparameters were fixed a priori** (no tuning).
- **Evaluation:** 5-fold leave-subjects-out (no player in both train and test, enforced by a test), stratified
  by skill, × 3 seeds = 15 runs. Validation = 20% of training players, for early stopping.

Produced by `scripts/run_baseline.py`, `scripts/train_encoder.py`.
""")
code(r"""
rows = {}
for name, f in [("run 1: RF (RTMPose)", "run1_baseline_rtmpose.json"), ("run 2: encoder (RTMPose)", "run2_encoder_rtmpose.json"),
                ("run 2: encoder (ViTPose)", "run2_encoder_vitpose.json"), ("run 2: encoder (MediaPipe)", "run2_encoder_mediapipe.json")]:
    s = J(f)["summary"]
    rows[name] = {"accuracy": s["acc"]["mean"], "sd over seeds": s["acc"]["sd_over_seeds"], "sd over folds": s["acc"]["sd_over_folds"],
                  "macro-F1": s["macro_f1"]["mean"], "skill AUC": s["skill_auc"]["mean"]}
display(pd.DataFrame(rows).T)
r1, r2 = pd.DataFrame(J("run1_baseline_rtmpose.json")["runs"]), pd.DataFrame(J("run2_encoder_rtmpose.json")["runs"])
pair = r1.merge(r2, on=["seed", "fold"], suffixes=("_rf", "_enc"))
print(f"paired by seed x fold: encoder - RF accuracy = {(pair.acc_enc - pair.acc_rf).mean():+.3f}, "
      f"encoder higher in {(pair.acc_enc > pair.acc_rf).sum()}/{len(pair)} runs")
pt = pd.read_csv(R / "preds_thetis_rtmpose.csv")
lab9 = pt[pt["true"].isin(FILMED)].groupby("seed").apply(lambda g: (g["true"] == g.pred).mean())
print(f"lab accuracy on the 9 strokes filmed on court: {lab9.mean():.3f} (seeds {', '.join(f'{v:.3f}' for v in lab9)})")
rec = pd.DataFrame({"RF": J("run1_baseline_rtmpose.json")["per_class_recall"], "encoder": J("run2_encoder_rtmpose.json")["per_class_recall"]})
display(rec.T)
fig("fig_thetis_confusion.png", 700)
""")
md(r"""
**Venue check.** THETIS was filmed in two venues, and one of them holds 8 of the 24 experts but only 1 beginner,
so the skill score could be learning the room. Restricting to the other venue:
""")
code(r"""
v = pd.read_csv(D / "thetis_venue.csv")
pt["subject"] = pt.clip_id.str.extract(r"thetis/(p\d+)_")[0]
q = pt.merge(v[["subject", "venue"]], on="subject")
print("players per venue (beginner/expert):",
      {int(k): g.groupby('subject').skill.first().value_counts().sort_index().tolist() for k, g in q.groupby("venue")})
gym = q[q.venue == 0]
per_clip = np.mean([auc(x.skill, x.skill_score) for _, x in gym.groupby("seed")])
subj = gym.groupby(["seed", "subject"]).agg(skill=("skill", "first"), s=("skill_score", "mean")).reset_index()
per_subj = np.mean([auc(x.skill, x.s) for _, x in subj.groupby("seed")])
print(f"skill AUC within the main venue only (3 seeds): per clip {per_clip:.3f}, per player {per_subj:.3f}")
""")
md(r"""
**Findings (RQ1).** The encoder beats the joint-angle baseline on held-out players (accuracy 0.699 vs 0.671,
higher in most paired runs; macro-F1 0.693 vs 0.661). The skill AUC gain (+0.01) is within noise and not claimed.
Serve variants are the hardest classes (flat / kick / slice serve confuse each other). The skill score
stays high within a single venue, so it is not a venue shortcut.
""")

# ------------------------------------------------------------------------------------------------ 4 court
md(r"""
## 4. Court test (RQ2)
The final model is an **ensemble of 3 encoders** (3 seeds, trained on all of THETIS, mean of probabilities):
single models varied too much on court from seed to seed to be reported alone. Bootstrap 95% CIs resample clips.
Produced by `scripts/eval_court.py`.
""")
code(r"""
rows = {}
for e in ["rtmpose", "vitpose", "mediapipe"]:
    d = J(f"run3_court_{e}.json")
    for cond in ["ball", "shadow", "fault"]:
        b = d["by_condition"][cond]
        rows[(e, cond)] = {"n": b["n"], "accuracy": b["acc"], "95% CI": f"[{b['acc_ci95'][0]:.3f}, {b['acc_ci95'][1]:.3f}]",
                           "macro-F1": b["macro_f1"], "single-model mean": d["per_model_mean_sd"][f"acc_{cond}"][0],
                           "single-model sd": d["per_model_mean_sd"][f"acc_{cond}"][1]}
display(pd.DataFrame(rows).T.rename_axis(["estimator", "condition"]))
lab = J("run2_encoder_rtmpose.json")["per_class_recall"]
rc = J("run3_court_rtmpose.json")["by_condition"]
display(pd.DataFrame({"lab (THETIS)": {s: lab[s] for s in FILMED},
                      "court ball": rc["ball"]["per_class_recall"], "court shadow": rc["shadow"]["per_class_recall"]}).T)
fig("fig_lab_vs_court_per_class.png", 850)
""")
md(r"""
**Findings (RQ2).**
- **No meaningful overall drop.** Court real-ball accuracy is 0.777 (ensemble) / 0.733 ± 0.027 (single model)
  vs 0.753 in the lab on the same 9 strokes.
- **One class breaks: backhand slice** (lab 0.66 → court ball 0.39, shadow 0.18), under all three estimators.
  Forehand volley drops in shadow only (0.27, n = 11) and recovers with a ball.
- **Acted faults are mostly misclassified** (0.26), and most fall into "one-handed backhand", which acts as a
  catch-all for unfamiliar motion.
""")

# ------------------------------------------------------------------------------------------------ 5 attribution
md(r"""
## 5. Pose or classifier? (the instructor's question)
Decision rules were **pre-registered** (PRD, locked Nov 25 12:40, before A1/A2/A4 were run). Disclosed: the
overall and per-class court results of the first run, including shadow vs ball, had been seen before the lock.

| test | idea | rule for "pose-limited" |
|---|---|---|
| A1 | does court accuracy rise with pose quality (3-estimator agreement)? | top tercile within 10 pts of lab |
| A2 | inject court-sized pose noise into THETIS | reproduces ≥ 50% of the drop |
| A3 | shadow vs ball vs fault | — (describes the shift) |
| A4 | swap the pose estimator | drop follows the estimator |
| gold | measure pose error directly | court error > THETIS error |
""")
code(r"""
a1 = J("a1_pose_quality.json")
t = pd.DataFrame({k: {"accuracy": v[0], "CI low": v[1], "CI high": v[2]} for k, v in a1["by_condition"]["ball"]["acc_by_tercile"].items()}).T
print("A1 — court real-ball accuracy by pose-agreement tercile:"); display(t)
print(f"logistic-regression coefficient of pose quality: {a1['by_condition']['ball']['logreg_quality_coef']:.2f};",
      "rule check:", a1["rule_check_overall"])
a4 = {e: {"lab accuracy": J(f"run2_encoder_{e}.json")["summary"]["acc"]["mean"],
          "court ball": J(f"run3_court_{e}.json")["by_condition"]["ball"]["acc"],
          "court ball, backhand slice": J(f"run3_court_{e}.json")["by_condition"]["ball"]["per_class_recall"]["bslice"],
          "gold PCK court": gs["pck"][e]["court"], "gold PCK THETIS": gs["pck"][e]["thetis"]} for e in ["rtmpose", "vitpose", "mediapipe"]}
print("A4 + gold set:"); display(pd.DataFrame(a4).T)
print("court backhand slice, pose accuracy:", gs["court_bslice"]["rtmpose"])
""")
md(r"""
**Verdict under the locked rules.**
- **Overall: not pose-limited.** There is no meaningful drop to explain; accuracy does not rise with pose
  agreement (A1); and pose is measurably *more* accurate on court than on THETIS (gold set). A2 is moot by
  construction: court pose error is smaller than THETIS error, so "court-sized extra noise" is zero.
- **Backhand slice: a lab→court shift that pose does not explain** (the "viewpoint-limited" rule). Its court pose
  accuracy (0.846) is above THETIS's overall, it fails under all three estimators (A4), and most of the drop is
  already there in shadow swings. The likely causes — camera geometry / portrait framing, or a pro's slice
  technique differing from THETIS's — cannot be separated with one camera. Small n (11 shadow, 18 ball):
  directional.
""")

# ------------------------------------------------------------------------------------------------ 6 skill
md(r"""
## 6. Skill score (RQ3)
The skill head outputs P(expert-like motion). Because THETIS labels skill **per player** and has **no ball**,
it means *"this swing resembles the 24 THETIS experts' shadow swings"* — **not** shot quality.
""")
code(r"""
pc = pd.read_csv(R / "preds_court_rtmpose.csv")
pc = pc[pc.status == "good"]
pc["who"] = pc.subject.map({"P1": "P1 (pro)", "P2": "P2 (semi-pro)"})
display(pc.pivot_table(index="who", columns="condition", values="skill_score", aggfunc="mean"))
s = pc[pc.condition != "fault"].pivot_table(index=["who", "stroke"], columns="condition", values="skill_score", aggfunc="mean")
s["ball - shadow"] = s["ball"] - s["shadow"]
display(s)
""")
md(r"""
**Findings (RQ3).**
- The ordering **pro > semi-pro > acted faults** holds (and holds under all three estimators); acted faults score
  ≈ 0.06.
- **The score is coarse.** P2's forehand-side strokes score near 0 (≤ 0.15) while his one-handed backhand scores 0.8–0.9;
  as a coach he judges his forehand not far behind. Per-player labels can only teach "style of these 24 people".
- **A real ball lowers P1's score on reactive strokes but not on the serve** (flat serve ≈ 0.9 both ways, the one
  stroke with no incoming ball). THETIS experts never hit a ball, so "expert" here means expert *shadow*
  swing; reacting to a real ball changes footwork, preparation and timing.
""")

# ------------------------------------------------------------------------------------------------ 7 RQ4
md(r"""
## 7. What the model looks at (RQ4, integrated gradients)
Integrated gradients (zero-pose baseline, 32 steps) on the stroke and skill outputs, averaged over the 3
ensemble models. Each coaching cue is a set of joints in a swing phase (phases from the contact annotation in
§1.3; serves excluded); its share of attribution is compared with **chance** (the share it would get if
attribution were spread evenly over joints × frames). Produced by `scripts/explain.py`.

**Built-in caveat:** hips get ~0 attribution by construction — every clip is centred on the mid-hip, so hip
coordinates are ~0 and so is input × gradient. The "unit turn" cue is therefore read through the shoulders only.
""")
code(r"""
rq = J("rq4_attribution.json")
for dom in ["court_ball", "thetis"]:
    print(f"stroke head, cue share / chance ({dom}; > 1 = more than chance):")
    display(pd.DataFrame(rq["stroke_head_cue_vs_chance"][dom]).T)
fig("rq4_stroke_heatmaps.png", 1000)
""")
code(r"""
fv = pd.DataFrame(rq["skill_head_fault_vs_normal"])
fv["fault / normal"] = fv.share_fault / fv.share_normal
print(f"skill head: does attribution move to the faulted body part? up in {(fv['fault / normal'] > 1).sum()}/{len(fv)} cases")
display(fv[["stroke", "player", "fault", "n_fault", "n_normal", "fault / normal"]])
fig("rq4_fault_cues.png", 700)
fig("rq4_embedding.png", 1000)
""")
md(r"""
**Findings (RQ4).**
- **The stroke classifier looks where a coach would at contact:** the racket arm at contact gets more than its
  chance share for every stroke, on court and in THETIS. Follow-through matters for backhand-side strokes;
  in the serve heatmap the early signal is the **non-hitting wrist — the toss arm**.
- **The skill score does not point at faults.** Attribution moved toward the faulted body part in only 4 of 12
  cases: the skill head lowers its score for the whole motion without localising what is wrong.
- In the embedding, court clips fall inside the matching THETIS stroke clusters (a small domain gap).
""")

# ------------------------------------------------------------------------------------------------ 8 expert
md(r"""
## 8. Comparing each swing with THETIS experts (pre-registered)
Because the network cannot say *what* is wrong, a transparent alternative was built: align each court swing in
time to every THETIS expert swing of the same stroke (dynamic time warping), and measure how far each body part
in each phase sits from the expert range. Reference = THETIS experts only (P1 is half the test cases).
Pre-registered (`specs/prereg_expert_compare.md`, **locked Nov 29 12:12**) before any fault clip was scored.

- **Test A (localisation):** does the deviation rise on the faulted body part + phase? 18 cases;
  **pass = ≥ 13/18 and ≥ 4/6 in 2 of 3 fault types.** The network's attribution scored 9/18 on the same rule.
- **Test B (coach measures):** shoulder turn, follow-through length, serve contact height; each needs the expected
  direction in ≥ 5/6 cases **and** AUC ≥ 0.75.

The locked run used the plain contact detector (D0). The contact problem in §1.3 was found afterwards, so two
**declared** follow-up runs were added: Addendum 1 (D2 detector, chosen by agreement with the strike sound only)
and Addendum 2 (the full contact annotation of §1.3, post-hoc — it was learned on the same clips, so it is not an
independent test). **All three are reported; the locked result is not replaced.**
Produced by `scripts/expert_compare.py`, `scripts/expert_compare_runs_fig.py`.
""")
code(r"""
san = J("expert_compare_sanity.json")["sanity_thetis_loso"]
print("sanity (THETIS, held-out players): do beginners deviate more than experts? AUC",
      {k: v["auc_beginner_more_deviant"] for k, v in san.items()})
runs = {"locked (D0)": "expert_compare.json", "addendum 1 (D2)": "expert_compare_D2.json", "addendum 2 (post-hoc)": "expert_compare_v2.json"}
rows = {}
for name, f in runs.items():
    d = J(f); A = d["test_A"]
    r = {"Test A hits /18": A["hits"], "rank-1 /18": A["rank1"], "Test A": "PASS" if A["PASS"] else "fail"}
    for k, b in d["test_B"].items():
        tag = " (exploratory)" if b.get("exploratory") else ""
        r[f"{k}{tag}"] = f"{b['direction_ok']}/{b['n_cases']}, AUC {b['auc']:.2f} {'PASS' if b['PASS'] else 'fail'}"
    rows[name] = r
display(pd.DataFrame(rows).T.fillna("—"))
fig("fig_expert_runs.png", 1000)
fig("fig_expert_vs_ig.png", 800)
""")
md(r"""
**Findings.**
- **The locked test passed** (14/18 vs the network attribution's 9/18 on the same rule). That 9/18 baseline used
  the plain-detector phases, as the lock specified; with the corrected contact the network's attribution does
  worse (4/12 on the groundstroke cases, §7), so the gap does not shrink.
- **Robustness:** the generic deviation map's localisation moved 14 → 15 → 12 across the three contact
  definitions, so it is **sensitive to where contact splits the phases** and is not claimed as robust.
- **The targeted coach measures held in every run:** "shoulders reach side-on" (AUC 0.85–0.89 across the three runs) and
  follow-through length (0.72 → 0.80 / 0.81, passing once contact is located correctly). These are the
  defensible outputs. A signed "turn past side-on" measure separates the partial acted turns (6/6, AUC 0.88) but
  is exploratory and needs fresh data.
- **Serve contact height failed in every run**, because serve contact cannot be located (§1.3).
- **Expert in the loop:** P2's review of 11 flagged clips found the take-back artifact and the audio lag that the
  summary numbers had hidden.
""")
code(r"""
rv = pd.read_csv(R / "review_contact_check.csv").rename(columns={
    "clip": "clip", "turn_seen": "turn as seen by P2", "mo": "P2's contact frame",
    "D2-mo_s": "D2 detector vs P2 (s)", "green-mo_s": "sound rule vs P2 (s)", "nearest_click_s": "nearest click vs P2 (s)",
    "nearest_dB": "nearest click (dB)", "turn_meas_D2": "shoulder width, D2 phases", "turn_meas_at_mo_contact": "shoulder width, P2's contact"})
print("P2's review of the 11 flagged clips (time offsets relative to P2's hand-marked contact; + = later):")
display(rv)
print("D2 is ~0.6 s early on P2's 4 normal forehands (take-back); a click sits +0.08-0.10 s after P2's mark in 8/11 clips = audio lag.")
""")

# ------------------------------------------------------------------------------------------------ 8b coach measures
md(r"""
## 8b. Expert-defined coaching measures (exploratory)
The generic expert comparison in §8 tells you *that* a swing differs from experts, not *what* a coach would say. So
the coaching cues were turned into measures directly, **defined by P2's coaching expertise** and refined by looking
at the data. These measures are **descriptive and exploratory**: no pass/fail bar was set in advance, and nothing is
claimed as a confirmatory test. Their validation is a **blind expert review** (below) and **THETIS experts vs
beginners**, which nothing here was tuned on. Produced by `scripts/coach_measures.py`.

| cue | measure (front camera, 2D keypoints) | coach's threshold |
|---|---|---|
| shoulder turn | max shoulder rotation before contact: 0° square, 90° side-on, >90° the back starts to show (left/right shoulders swap sides in the image) | < 90° didn't reach side-on · ≥ 110° back showing (proper) · one-handed backhand: most of the back |
| serve: arm straight | elbow angle at contact = the highest, most extended point of the arm, found on **every** raw frame | < 145° = too bent |
| serve: arm up | shoulder→wrist line vs straight up at that frame | ≥ 45° to the side = contact too low |
""")
code(r"""
cmz = pd.read_csv(R / "coach_measures.csv")
cc_ = cmz[cmz.domain == "court"]
gt = cc_[cc_.stroke.isin(["foreflat", "backhand2h", "backhand"])].copy()
gt["swing"] = np.where(gt.condition == "fault", "acted " + gt.fault.str.replace("_", " "), gt.condition)
print("shoulder turn (median degrees) on court:")
display(gt.pivot_table(index=["stroke", "swing"], columns="subject", values="turn_deg", aggfunc="median").round(0))
th = cmz[cmz.domain == "thetis"]
rows = {}
for st in ["foreflat", "foreopen", "fslice", "backhand", "backhand2h", "bslice"]:
    g = th[th.stroke == st]
    rows[st] = {"beginner median": g[g.skill == 0].turn_deg.median(), "expert median": g[g.skill == 1].turn_deg.median(),
                "AUC expert turns more": auc(g.skill, g.turn_deg)}
print("THETIS (independent check): do experts turn more than beginners?")
display(pd.DataFrame(rows).T.round(2))
""")
code(r"""
sv = cc_[cc_.stroke == "serflat"].copy()
sv["swing"] = np.where(sv.condition == "fault", "acted " + sv.fault.str.replace("_", " "), sv.condition)
sv["too bent (<145°)"] = sv.elbow_deg < 145
sv["arm to the side (≥45°)"] = sv.arm_from_vertical >= 45
sv["flagged poor"] = sv["too bent (<145°)"] | sv["arm to the side (≥45°)"]
print("flat serve at contact (medians):")
display(sv.groupby(["subject", "swing"])[["elbow_deg", "arm_from_vertical", "reach"]].median().round(1))
print("serves flagged poor by the coach's rule (elbow < 145° or arm ≥ 45° from vertical):")
display(sv.groupby(["swing"])["flagged poor"].agg(["sum", "size"]).rename(columns={"sum": "flagged", "size": "n"}))
rows = {}
for st in ["serflat", "serkick", "serslice", "smash"]:
    g = th[th.stroke == st]
    rows[st] = {"AUC expert straighter elbow": auc(g.skill, g.elbow_deg), "AUC expert higher reach": auc(g.skill, g.reach),
                "AUC expert arm more upright": auc(g.skill, -g.arm_from_vertical)}
print("THETIS overhead strokes, experts vs beginners (18 fps, coarse):")
display(pd.DataFrame(rows).T.round(2))
""")
md(r"""
### Blind expert review (validation)
32 frames (24 turn, 8 serve) were shown to P2 **without** the measured value, player label or condition
(`scripts/coach_review_sheets.py`, `scripts/coach_review_app.py`). He recorded a category and a degree estimate, and
whether the skeleton's left/right labels were wrong. The answer key was opened only afterwards; no measure or threshold
was changed after seeing his readings.
""")
code(r"""
form = pd.read_csv(D / "coach_review_form.csv", dtype=str).fillna("")
key = pd.read_csv(R / "coach_review" / "key.csv", dtype={"item": str})
rv = form[form.kind != "check"].merge(key[["item", "clip_id"]], on="item").merge(
    cmz[["clip_id", "turn_deg", "elbow_deg", "arm_from_vertical"]], on="clip_id")
rv["coach"] = pd.to_numeric(rv.mo_degrees)
def agree(x, y):
    return {"n": len(x), "Pearson r": np.corrcoef(x, y)[0, 1], "Spearman": pd.Series(x).rank().corr(pd.Series(y).rank()),
            "mean |diff| (deg)": np.mean(np.abs(x - y)), "measure minus coach (deg)": np.mean(y - x)}
t_, s_ = rv[rv.kind == "turn"], rv[rv.kind == "serve"]
display(pd.DataFrame({"shoulder turn": agree(t_.coach.values, t_.turn_deg.values),
                      "serve elbow": agree(s_.coach.values, s_.elbow_deg.values)}).T.round(2))
print("reached side-on (>= 90°), coach vs measure agree:", int(((t_.coach >= 90) == (t_.turn_deg >= 90)).sum()), "/", len(t_))
print("back showing (>= 110°) agree:", int(((t_.coach >= 110) == (t_.turn_deg >= 110)).sum()), "/", len(t_))
print("'too bent' (< 145°) agree:", int(((s_.mo_category == "clearly bent") == (s_.elbow_deg < 145)).sum()), "/", len(s_))
print("left/right tracking errors flagged by the coach:", int((rv.left_right_swapped_in_skeleton == "yes").sum()), "/", len(rv))
chk = form[form.kind == "check"]
if len(chk):
    print("\nflagged shadow serves checked on video by the coach:")
    display(chk[["clip", "mo_category", "mo_degrees"]].rename(columns={"mo_category": "coach verdict", "mo_degrees": "coach elbow guess"}))
""")
md(r"""
**Findings.**
- **Shoulder turn tracks the coach's eye closely** (r ≈ 0.97, ~8° apart; side-on agreed in every frame). Normal swings
  go past side-on and acted "no unit turn" swings mostly stay well short of it. P2's acted two-handed no-turn is a
  *partial* turn, as he described. In THETIS, experts turn more than beginners on every groundstroke, most clearly on
  the backhand side.
- **Serve:** a normal serve meets the ball with a nearly straight arm pointing up (≈ 17° from vertical). The coach's
  two checks together flag no real-ball normal serve, and they flag most acted too-low serves. A straight arm angled
  out to the side is caught by the arm-direction check even when the elbow looks fine.
- **Limitations:** two players, acted faults, one front camera, small n per cell. The measure reads elbows ~8° more
  bent than the coach on average, and much more on **two of P2's shadow serves that the coach confirmed were full serves**
  (tracked elbow never above ~129°). This is most likely the arm reaching toward the camera, so those are false alarms.
  In THETIS, arm direction does not separate experts from beginners (so it is stated as a flat-serve cue). The serve
  frame comes from the raw video frames because the 64-frame grid steps over the brief full extension at contact.
""")

# ------------------------------------------------------------------------------------------------ 9 limits
md(r"""
## 9. Limitations and deviations

**Limitations**
- **Two court players** from one session and one camera: clips from the same player are not independent;
  per-class court results are small-n and directional.
- **One front-on camera:** viewpoint is a stated but unmeasured confound (the backhand-slice result cannot
  separate camera geometry from technique).
- **Skill labels are per player and come from shadow swings** — the score measures resemblance to THETIS
  experts' style, not shot quality.
- **Acted faults** by experienced players are milder than real beginner faults.
- **Serve contact** cannot be located from 2D pose or from the audio rule; serves are excluded from phase-based
  numbers.
- **Hips** have the worst pose accuracy and are the normalisation centre; their attribution is ~0 by construction.
- **Single labeller** for the gold set (self-consistency 0.915 used as the noise floor).

**Deviations from the plan (all declared)**

| planned | done | why |
|---|---|---|
| 2 cameras, 12 strokes, 120 fps | 1 camera, 9 strokes, 60 fps (some 30) | filming time; kick/slice serve and smash judged redundant |
| coach 1–5 ratings | not collected | skill validity rests on pro > semi-pro > fault + THETIS AUC |
| Optuna tuning | hyperparameters fixed a priori | time; avoids optimism from tuning |
| single model on court | 3-seed ensemble | single models were seed-unstable on court (seen before the lock; disclosed) |
| gold set 300 frames, 2 labellers | 100 frames + 10 repeats, 1 labeller | time |
| A2 noise injection | moot | court pose error < THETIS error |
| A5 oracle pose | cut | time |
| expert comparison with D0 contact (locked) | + Addendum 1 (D2) + Addendum 2 (post-hoc) | contact problem found after the lock; all three reported |

**Answer to the instructor's question.** Measure the pose directly (a small hand-labelled gold set) instead of
trusting estimator confidence or agreement, then test whether accuracy tracks pose quality. Here the answer
was clear: the court footage produced *better* pose than the training data, accuracy did not depend on pose
quality, and the one stroke that failed did so with good pose under every estimator — so the remaining errors
are on the classifier/data-shift side, not the pose estimator.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "StrokeSense_final.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
