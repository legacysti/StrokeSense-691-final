"""Builds notebook/StrokeSense_final_run.ipynb: the final-run walkthrough, v1/v2 beside it.

    python scripts\\build_notebook_final.py                     (run from D:\\UH\\691\\final run)
    jupyter nbconvert --to notebook --execute --inplace notebook\\StrokeSense_final_run.ipynb

The notebook only reads saved files: the final run's results (final run/results, figures, data) and the locked
v1/v2 record (results/, figures/, data/ of the project). Nothing is retrained. The section 1.4 stills read
video from videos/ and render only on the laptop that has the footage; elsewhere the cell prints a notice.
The old v1 notebook (notebooks/StrokeSense_final.ipynb) is left as it is.
§13 (the demo app) reads results/demo/demo_cases.json, written by scripts/export_demo_cases.py from the demo
cache (numbers only); run that first if the demo cache changed. §3 counts parameters from models/final/ and
prints a notice if the models are absent (they are not in the submission zip).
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
# StrokeSense: final project notebook (ICS 691), final run

**Pose-based tennis stroke recognition and skill scoring: trained on THETIS, tested on our own court footage.**

The instructor's question:
> *If accuracy drops on court, how do you tell whether the pose estimator or the classifier is at fault?*

**What this notebook is.** The project was first built in two locked versions (**v1**, then **v2** with
camera augmentation). Afterwards the whole pipeline was **run again from scratch** ("the final run"), with
every lesson built in from the start:
- contact marked by hand on every clip;
- 5 seeds;
- augmentation chosen from a questionnaire about how players actually film;
- the "uncertain" cut-off measured instead of picked;
- trust checks on heatmaps before they are used;
- every decision rule written down before it ran.

This notebook walks through the final run. **v1 and v2 stay beside it as the locked record:** where
they differ, both are shown, and neither is picked afterwards.

**Labels used on every number:**
- **v1 / v2**: the locked record.
- **Final run, Tier A**: the court clips or the analysis had been seen in v1/v2, so the result is a
  *clean re-run*, not a new confirmatory test.
- **Final run, Tier B**: a new check whose bar was written in `final run/PRD.md` before it ran.

**Nothing is retrained here.** Every section names the script that wrote its files, and the tables are
recomputed from those files. `final run/RESULTS.md` is the one-page summary.

| § | Phase | Research question |
|---|---|---|
| 1 | Data, contact marked by hand | — |
| 2 | Pose estimation and its measured accuracy | pose side of the instructor's question |
| 3 | Lab: models on THETIS, ablations, learning curve | RQ1 |
| 4 | Calibration and the "uncertain" cut-off | — |
| 5 | Court test | RQ2 |
| 6 | Pose or classifier? | the instructor's question |
| 7 | Unfamiliar input and the stress test | robustness |
| 8 | Style score | RQ3 |
| 9 | Can the heatmaps be trusted? | RQ4 |
| 10 | Coaching measures and the expert comparison | coaching |
| 11 | Fine-tuning on court clips | — |
| 12 | What the network learned, judged by behaviour | — |
| 13 | The demo app | — |
| 14 | Limitations, deviations, and the answer | — |

**Data handling.** Raw court video never leaves the laptop it was recorded on. Everything here is keypoints,
timings and results. The only camera images are the §1.4 stills, drawn on the laptop at run time.
""")
md(r"""
### Glossary
- **Accuracy vs confidence.** *Accuracy* is how often the model is right over a set of clips (0.743 on court
  ball swings). *Confidence* is the model's top-1 probability on one clip: how sure it is, not whether it is
  right. Below the measured cut-off of 0.52 (§4), a prediction is right less than half the time.
- **Folds by player.** THETIS is split into 5 folds so that no player is in both training and test; every lab
  number is on players the model never saw.
- **Seed and ensemble.** A seed fixes the random start of training. The same model trained from 5 seeds gives 5
  models; the *ensemble* averages their probabilities and is what the court test and the demo use.
- **Softmax.** Turns the 12 stroke scores into probabilities that sum to 1; the largest is the confidence.
- **AUC / AUROC.** The chance that a random positive case scores above a random negative one: 0.5 = chance,
  1.0 = perfect separation.
- **ICC (intraclass correlation).** The share of a score's variation that comes from *who* the player is rather
  than which swing: 1.0 = the score depends only on the player.
- **PCK@0.1.** Share of keypoints within 0.1 × torso length of the hand-labelled position (pose accuracy, §2).
""")

code(r"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore")
pd.set_option("display.precision", 3)
pd.set_option("display.max_columns", 30)
RUN = Path.cwd().parent if Path.cwd().name == "notebook" else Path.cwd()
ROOT = RUN   # one folder since the 2026-12-08 relayout
R, F, D = ROOT / "results" / "v1_v2", ROOT / "figures" / "v1_v2", ROOT / "data"          # locked v1/v2 record
FR, FF, FD = RUN / "results", RUN / "figures", RUN / "data"          # final run
sys.path.insert(0, str(ROOT / "src"))

def J(name):   # locked record
    return json.loads((R / name).read_text(encoding="utf-8"))

def JF(name):  # final run
    return json.loads((FR / name).read_text(encoding="utf-8"))

def fig(path, width=900):
    path = Path(path)
    display(Image(filename=str(path), width=width)) if path.exists() else print(f"(figure missing: {path.name})")

def auc(y, s):
    # P(score of a positive > score of a negative), ties count half
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())

def ci(b):
    return f"[{b[0]:.3f}, {b[1]:.3f}]"

STROKES = ["backhand", "backhand2h", "bslice", "bvolley", "foreflat", "foreopen",
           "fslice", "fvolley", "serflat", "serkick", "serslice", "smash"]
FILMED = STROKES[:9]
SERVE = {"serflat", "serkick", "serslice", "smash"}
lock = json.loads((RUN / "LOCK.json").read_text(encoding="utf-8"))
print("project root:", ROOT)
print("final run locked at:", lock["locked_at"], "| files hashed:", len(lock["files"]))
""")

# ------------------------------------------------------------------------------------------------ 1 data
md(r"""
## 1. Data

### 1.1 THETIS (training and lab evaluation)
1,980 RGB clips of 12 strokes from 55 players: 31 beginners (p1–p31) and 24 experts (p32–p55), indoor,
640×480, mostly 18 fps, **no ball** (shadow swings). Skill is labelled **per player**, not per shot.

**THETIS RGB is mirrored.** Taking each player's fastest wrist as the racket hand, 45 of 55 players read as
left-handed, which is impossible (only ~10–15% of players are). The 8 who read right-handed are the true
left-handers. Every clip is therefore put into right-handed form by mirroring all clips of a player whose
racket wrist reads left (`src/strokesense/pose/handedness.py`).
""")
code(r"""
m_th = pd.read_csv(D / "manifest_thetis.csv")
hand = pd.read_csv(D / "thetis_handedness.csv")
print(f"THETIS: {len(m_th)} clips, {m_th.subject.nunique()} players, "
      f"{(m_th.groupby('subject').skill.first()==1).sum()} experts")
print("racket wrist reads as:", hand.hand.map({'L': 'left (mirrored)', 'R': 'right', '?': 'tie (mirrored)'}).value_counts().to_dict())
""")

md(r"""
### 1.2 Court recordings (test only)
- **When and how:** filmed on Nov 20 2026 with one Android phone, front view, placed to match THETIS's camera.
- **Players:** two right-handed players, **P1** (professional player and coach) and **P2** (semi-professional
  player and coach).
- **Clips:** one swing per clip; 9 of THETIS's 12 strokes.
- **Three conditions:**
  - **shadow**: no ball;
  - **ball**: a fed ball;
  - **acted fault**: a deliberate fault, hit with a real ball, on flat forehand, two-handed backhand and flat serve.

**Court clips are never used to train the main model.** §11 fine-tunes on one player's court clips, as a
separate experiment, and tests on the other player.
""")
code(r"""
m_c = pd.read_csv(D / "manifest_court.csv")
g = m_c[m_c.status == "good"]
print(f"analysed: {len(g)} clips (manifest status counts: {m_c.status.value_counts().to_dict()})\n")
display(pd.crosstab(g.stroke, [g.subject, g.condition]).rename_axis(index="stroke", columns=["player", "condition"]))
display(g[g.condition == "fault"].groupby(["stroke", "fault"]).size().unstack().rename_axis(columns="acted fault"))
""")
md(r"""
**Acted faults are milder than a beginner's.** Experienced players can't fully switch off a unit turn. Their
acted "no unit turn" is a partial turn that still reaches about side-on, while the same player's normal turn
goes well past it. That makes every fault test below harder, not easier.
""")

md(r"""
### 1.3 Contact, marked by hand (final run, Stage 0)
Contact = the frame where racket meets ball. **The classifier never uses it**, so contact can't move any
accuracy number. Contact matters for:
- the coaching turn check;
- the swing phases used by the heatmap tests;
- the expert comparison;
- the serve measures.

**The record (v1/v2)** timed contact from the strike sound, with a pose-based detector (D2) as a fallback.
That never located serve contact: the sound rule picks the ball landing.

**The final run** used a purpose-built labelling app (`final run/scripts/label_contact.py`, local only) in
which P2 marked contact by eye on every court clip, serves included. He marked **blind**: no sound marker,
no detector overlay, no fault label. The queue also held:
- 120 THETIS clips (10 per stroke);
- 49 hidden repeats, to measure his own consistency.

Where his mark and the sound click disagreed by more than 6 frames, a second blind pass showed both
candidates as A/B in a random order. THETIS clips that weren't hand-marked use D2 shifted by its measured
lateness.

Produced by `label_contact.py`, `contact_gold_check.py`, `build_contact_clean.py`.
""")
code(r"""
cg = JF("contact/contact_gold_check.json")
rep = pd.DataFrame(cg["repeats"]).T[["n", "median_abs_64", "p90_abs_64", "p90_abs_ms", "within_2_of_64"]]
rep.columns = ["repeats", "median |diff| (frames of 64)", "90th pct (frames)", "90th pct (ms)", "share within 2 frames"]
print("P2 against himself on the hidden repeats:"); display(rep)
rows = {}
for meth, label in [("sound", "strike sound"), ("d2", "pose detector D2"), ("v2", "contact used in v1/v2")]:
    for grp in ["non-serve", "serve"]:
        b = cg["court"][meth].get(grp)
        if b:
            rows[(label, grp)] = {"n": b["n"], "median signed (frames)": b["median_signed_64"], "median |error|": b["median_abs_64"],
                                  "within 2 frames": b["within_2_of_64"], "outside the ±6 contact window": b["outside_phase_window"]}
print("each older method against P2's marks (court; + = later than P2):")
display(pd.DataFrame(rows).T.rename_axis(["method", "swings"]))
td = cg["thetis_d2"]["all"]
print(f"THETIS, D2 vs P2's 120 marks: median signed {td['median_signed_64']:+.2f} frames -> unmarked THETIS clips use D2 - 1.71")
rv = pd.read_csv(FD / "contact_review.csv")
print(f"blind A/B review of {len(rv)} disputed clips (A/B order random): P2 picked",
      rv.final_source.map({"mo": "his own mark", "sound": "the sound click"}).fillna("a new frame").value_counts().to_dict())
cc = pd.read_csv(FD / "contact_clean.csv")
display(pd.crosstab(cc.domain, cc.source).rename_axis(index="clips", columns="contact source (final run)"))
""")
md(r"""
**Findings.**
- **The hand marks are consistent:** P2 matched himself to a median of 0 frames on the hidden repeats.
- **The sound rule is fine on most normal ball swings but wrong often enough to matter:**
  - it picks the feeder's hit on some normal ball swings;
  - it is off by a median 6–7 frames on acted faults;
  - on serves it picks the ball landing, about 15 frames late.
- **The contact used in v1/v2** fell outside the contact window on about a quarter of non-serve court clips.
- **Serves now have a contact frame**, which is what lets the serve contact-height measure work in §10.
""")

md(r"""
### 1.4 What the footage looks like (stills at P2's hand-marked contact, drawn on the laptop at run time)
Skeleton = RTMPose keypoints. The frame shown is the hand-marked contact from 1.3.
""")
code(r"""
cc_court = cc[cc.domain == "court"].assign(cid=lambda x: x.clip_id.str.replace("court/", "", regex=False)).set_index("cid")
serve_id = sorted(g[(g.subject == "P1") & (g.condition == "ball") & (g.stroke == "serflat")].clip_id.str.replace("court/", "", regex=False))[0]
STILLS = [("1000014300", "P1 · flat forehand"), ("1000014392", "P2 · flat forehand"),
          ("1000014514", "P2 · backhand slice"), (serve_id, "P1 · flat serve")]
vid_dir = ROOT / "videos"
try:
    import cv2
    from strokesense.pose.extract import load_npz
    from strokesense.viz import draw_skeleton
    ready = vid_dir.exists()
except ImportError:
    ready = False
if not ready:
    print("videos/ or OpenCV not available on this machine: stills are skipped (they render only where the footage lives).")
else:
    fig_, axes = plt.subplots(1, len(STILLS), figsize=(4 * len(STILLS), 6.2))
    for ax, (cid, title) in zip(axes, STILLS):
        kp = load_npz(D / "keypoints" / "rtmpose" / "court" / f"{cid}.npz")["kp"]
        c64 = float(cc_court.loc[cid, "c64"])
        t = int(round(c64 * (len(kp) - 1) / 63))
        cap = cv2.VideoCapture(str(vid_dir / f"{cid}.mp4"))  # same decoder the keypoints came from
        for _ in range(t + 1):
            ok, frame = cap.read()  # keep only the frame we need
        cap.release()
        s = 640 / frame.shape[0]
        frame = cv2.resize(frame, (int(frame.shape[1] * s), 640))
        draw_skeleton(frame, kp[t], (0, 0, 0), thickness=6, scale=s)
        draw_skeleton(frame, kp[t], (48, 114, 244), thickness=3, scale=s)
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); ax.set_title(f"{title} · contact", fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------------------------------------ 2 pose
md(r"""
## 2. Pose estimation and its measured accuracy (unchanged; pose was not re-run)
Three 2D pose estimators of different lineage run on every clip:
- **RTMPose-m** and **ViTPose-B**, sharing one YOLOX person box, ONNX on GPU;
- **MediaPipe BlazePose**, mapped from 33 to the 17 COCO joints.

**Preprocessing** (`src/strokesense/pose/normalize.py`):
1. fill joints with confidence < 0.3 by interpolation over time;
2. centre on the mid-hip;
3. scale by torso length;
4. resample to 64 frames.

**Gold set.** To measure pose error directly, 100 frames were hand-labelled joint by joint: 50 THETIS and 50
court, stratified by stroke and swing phase. Another 10 hidden repeats measure the labeller's own consistency.
Metric: **PCK@0.1**, the share of joints within 0.1 torso lengths of the hand label.

The final run reuses the same RTMPose keypoints.
""")
code(r"""
gs = J("gold_scores.json")
t = pd.DataFrame({e: {"court PCK": v["court"], "THETIS PCK": v["thetis"],
                      "court median error": gs["median_err"][e]["court"], "THETIS median error": gs["median_err"][e]["thetis"],
                      "court L/R swaps": gs["lr_swap_rate"][e]["court"]} for e, v in gs["pck"].items()}).T
display(t)
print("labeller vs themself (10 repeats):", gs["intra_rater"])
fig(F / "fig_gold_pck.png", 800)
""")
md(r"""
**Findings.**
- **Pose is more accurate on the court footage than on THETIS** for all three estimators (RTMPose 0.880 vs
  0.795), plausibly because 1080p phone video beats 640×480 Kinect.
- **Contact is the hardest phase** for every estimator: blur at the fastest moment of the swing.
- RTMPose and ViTPose tie within the labeller's noise. RTMPose is the primary estimator, under the
  pre-registered rule "choose by gold PCK".
""")

# ------------------------------------------------------------------------------------------------ 3 lab
md(r"""
## 3. Lab: models on THETIS (RQ1)
**The model: a small 1D-CNN, built from scratch, trained on THETIS only.**
- **Input:** 64 frames × 68 channels: 17 joints × (x, y) positions plus their frame-to-frame velocities,
  centred on the hip and scaled by torso length.
- **Body:** a 1×1 stem, then 4 residual blocks (2 convolutions each), 128 channels, kernel 5, dilated so the
  later blocks see most of the swing. About **0.67M parameters** (counted below).
- **Two heads:** stroke (12-way softmax) and style (one sigmoid: expert-like motion, see §8).
- **Loss = stroke + 0.5 × style.** Stroke is the main task; the style labels are per player (every swing of an
  expert is "expert"), so they are noisy and get half the weight. **0.5 was fixed in advance, not tuned.**
- **Why this size:** THETIS has 1,980 clips from 55 players. A small temporal CNN on keypoints is what that
  much data supports, and keypoints keep the transfer question (lab → court) about motion, not pixels.
  Hyperparameters were fixed in advance; there was no tuning.

**Baselines, labelled by version.** **v1:** joint-angle random forest 0.671 vs this CNN 0.699 (table below).
**Final run:** one CNN 0.696 (mean of 25 runs), and the **5-seed ensemble 0.742** (rebuilt below from the saved
per-model probabilities).

**Evaluation.** 5-fold leave-players-out: no player is in both training and test. The record used 3 seeds;
**the final run uses 5 seeds** (25 runs per configuration).

**Before any court number, the final run settled three questions on THETIS alone, each with a rule written
first:**
1. **Input:** hip centre (as in v1/v2), shoulder centre, or upper body only? Switch only if the alternative
   gains ≥ 1 point **and** wins ≥ 80% of the 25 paired runs.
2. **Data or model?** Train on 25 / 50 / 75 / 100% of the players. If the last step gains ≥ 2 points,
   the project is data-limited.
3. **Does the augmentation cost anything in the lab?** Descriptive only.

Produced by `final run/scripts/lab_runs.py`, `lab_decide.py`.
""")
code(r"""
ck = RUN / "models" / "final" / "encoder_s0.pt"
if ck.exists():
    import torch
    m = torch.load(ck, map_location="cpu", weights_only=False)
    sd = m["state_dict"]
    n_par = sum(v.numel() for k, v in sd.items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked")))
    print(f"parameters in encoder_s0.pt: {n_par:,} (~{n_par / 1e6:.2f}M); input: {m['input']}; trained on: {m['trained_on']}")
    print("config:", {k: m["config"][k] for k in ["width", "depth", "kernel", "dropout", "skill_weight", "epochs", "patience"]})
    print("first-layer weight:", tuple(sd["stem.0.weight"].shape), "(out channels, input channels, kernel)")
else:
    print("(models/final is not in the submission; recorded count: 669,197 parameters, width 128, depth 4, kernel 5)")
""")
code(r"""
# 5-model ensemble on THETIS held-out players, rebuilt from each model's saved logits
z = np.load(FR / "lab" / "A_hip_logits.npz")
pt_ = pd.read_csv(FR / "lab" / "A_hip_preds.csv")
probs, truth = {}, {}
for s_ in range(5):
    for f_ in range(5):
        L = z[f"s{s_}_f{f_}_test_logits"]
        e = np.exp(L - L.max(1, keepdims=True)); e /= e.sum(1, keepdims=True)
        q = pt_[(pt_.seed == s_) & (pt_.fold == f_)]
        assert len(q) == len(L) and (np.array(STROKES)[L.argmax(1)] == q.pred.values).all()
        for c_, t_, p_ in zip(q.clip_id, q["true"], e):
            probs.setdefault(c_, []).append(p_); truth[c_] = t_
ens = pd.DataFrame({"clip_id": list(probs), "true": [truth[c] for c in probs]})
P = np.array([np.mean(probs[c], 0) for c in probs])
ens["pred"], ens["p_top"] = np.array(STROKES)[P.argmax(1)], P.max(1)
ens["ok"] = ens.pred == ens["true"]
single_acc = (pt_.pred == pt_["true"]).groupby(pt_.seed).mean().mean()
print(f"clips {len(ens)}, each held out once per seed | one CNN (mean of 5 seeds): {single_acc:.4f} | "
      f"5-model ensemble: {ens.ok.mean():.4f}")
assert round(ens.ok.mean(), 4) == 0.7419 and round(single_acc, 4) == 0.6963
ens_rec = ens.groupby("true")["ok"].mean()
""")
code(r"""
ab = JF("lab/ablation_decision.json")
rows = {}
for name, f in [("v1 · random forest baseline", "run1_baseline_rtmpose.json"), ("v1 · encoder", "run2_encoder_rtmpose.json"),
                ("v2 · encoder + augmentation", "run2_encoder_rtmpose_v2.json")]:
    s = J(f)["summary"]
    rows[name] = {"seeds": 3, "accuracy": s["acc"]["mean"], "sd over seeds": s["acc"]["sd_over_seeds"],
                  "sd over folds": s["acc"]["sd_over_folds"], "macro-F1": s["macro_f1"]["mean"], "skill AUC": s["skill_auc"]["mean"]}
names = {"A_hip": "final · hip centre (chosen)", "B_shoulder": "final · shoulder centre", "C_upper": "final · upper body only",
         "A_hip_noaug": "final · hip centre, no augmentation"}
for k, lab_ in names.items():
    s = ab["summaries"][k]
    rows[lab_] = {"seeds": 5, "accuracy": s["acc"]["mean"], "sd over seeds": s["acc"]["sd_over_seeds"],
                  "sd over folds": s["acc"]["sd_over_folds"], "macro-F1": s["macro_f1"]["mean"], "skill AUC": s["skill_auc"]["mean"]}
print("THETIS, held-out players, single model (mean over seeds):")
display(pd.DataFrame(rows).T)
print("ablation rule (switch only if gain >= 1 pt AND wins >= 80% of 25 pairs):")
display(pd.DataFrame(ab["candidates"]).T)
print("chosen input:", ab["chosen"], "| no augmentation vs augmentation (descriptive):",
      {k: ab["augmentation_vs_none"][k] for k in ["mean_gain", "wins", "pairs"]})
""")
code(r"""
lc = JF("lab/learning_curve.json")
print("learning curve (share of THETIS players -> accuracy):", lc["acc_by_frac"],
      f"| last step gain {lc['gain_75_to_100']:+.4f} vs bar {lc['threshold']} -> {lc['verdict']}")
fig(FF / "fig_learning_curve.png", 650)
pt = pd.read_csv(FR / "lab" / "A_hip_preds.csv")
pt["ok"] = pt.pred == pt["true"]
rec = pt.groupby(["seed", "true"])["ok"].mean().groupby(level="true").mean()
v1rec, v2rec = J("run2_encoder_rtmpose.json")["per_class_recall"], J("run2_encoder_rtmpose_v2.json")["per_class_recall"]
display(pd.DataFrame({"v1": v1rec, "v2": v2rec, "final (one model)": rec, "final (5-model ensemble)": ens_rec}).T[STROKES]
        .rename_axis("per-stroke recall (THETIS)"))
lab9 = pt[pt["true"].isin(FILMED)].groupby("seed")["ok"].mean()
lab9_ens = ens[ens["true"].isin(FILMED)].ok.mean()
print(f"final run, lab accuracy on the 9 strokes filmed on court: one model {lab9.mean():.3f}, 5-model ensemble {lab9_ens:.3f}")
""")
md(r"""
**Venue check.** THETIS was filmed in two venues. One of them holds 8 of the 24 experts but only 1 beginner,
so the skill head could be learning the room. Restricting to the other venue, with the final run's predictions:
""")
code(r"""
v = pd.read_csv(D / "thetis_venue.csv")
q = pt.merge(v[["subject", "venue"]], on="subject")
gym = q[q.venue == 0]
per_clip = np.mean([auc(x.skill, x.skill_score) for _, x in gym.groupby("seed")])
subj = gym.groupby(["seed", "subject"]).agg(skill=("skill", "first"), s=("skill_score", "mean")).reset_index()
per_subj = np.mean([auc(x.skill, x.s) for _, x in subj.groupby("seed")])
print(f"skill AUC within the main venue only (5 seeds): per clip {per_clip:.3f}, per player {per_subj:.3f}")
""")
md(r"""
**Findings (RQ1).**
- **Lab accuracy is the same in all three versions:** about 0.70 for a single model, with a skill AUC of
  about 0.87–0.88. v1 also showed that the encoder beats the joint-angle baseline.
- **Hip centre stays.** The shoulder centre gained 1.4 points but won only 18 of 25 paired runs, short of
  the 80% rule. Upper body only is worse.
- **The model is model-limited, not data-limited:** going from 75% to 100% of the THETIS players adds
  0.6 points. More THETIS-style data would help little.
- **Augmentation costs about 0.6 points in the lab.** It is there for the court, not the lab.
- The serve variants (flat / kick / slice) remain the hardest classes. The skill score holds within a single
  venue, so it isn't a venue shortcut.
""")

# ------------------------------------------------------------------------------------------------ 4 calibration
md(r"""
## 4. Calibration and the "uncertain" cut-off (Tier B, from THETIS only)
- **The problem in the record:** the demo flagged a prediction as "uncertain" below a top-1 probability of
  0.30, a number picked by hand.
- **The rule written for the final run (before it ran):**
  1. sort the held-out THETIS predictions into ten equal bins (deciles) by confidence;
  2. the cut-off is the upper edge of the most confident bin whose accuracy is still below 50%.
- **The declared deviation (P2, 09:57):** the rule was written for temperature-calibrated predictions. But the
  5-model ensemble turned out to be well calibrated as it is, and per-model temperature scaling made it worse
  (underconfident). So the same rule is applied to the **raw ensemble**. The pre-registered calibrated version
  is shown beside it.

Produced by `final run/scripts/lab_calib_style.py`.
""")
code(r"""
cal = JF("lab/calibration.json")
t = {"single model (mean over seeds), raw": cal["single_model_mean_over_seeds"]["raw"],
     "single model, temperature-scaled": cal["single_model_mean_over_seeds"]["calibrated"],
     "5-model ensemble, raw (used)": cal["ensemble_5"]["raw"],
     "5-model ensemble, temperature-scaled": cal["ensemble_5"]["calibrated"]}
display(pd.DataFrame(t).T.rename(columns={"ece": "ECE (lower = better calibrated)", "mean_conf": "mean confidence",
                                          "error_detection_auroc": "AUROC: low confidence finds errors"}))
cut = pd.DataFrame({"raw ensemble (used)": cal["uncertain_cutoff_raw_ensemble"], "calibrated (pre-registered)": cal["uncertain_cutoff"]}).T
display(cut[["value", "share_below", "acc_below", "acc_above"]].rename(columns={
    "value": "cut-off", "share_below": "share flagged", "acc_below": "accuracy flagged", "acc_above": "accuracy not flagged"}))
display(pd.DataFrame(cal["deciles_raw_ensemble"]).set_index("decile"))
fig(FF / "fig_reliability.png", 650)
""")
md(r"""
**Finding.** The measured cut-off is **0.52**. Below it, a prediction is right less than half the time.
That is about a fifth of THETIS clips (43% right vs 82% for the rest). §7 checks how well the same cut-off
works on court.
""")

# ------------------------------------------------------------------------------------------------ 5 court
md(r"""
## 5. Court test (RQ2; final run Tier A)
**The final model:** an ensemble of 5 encoders (5 seeds) trained on all of THETIS, averaging their raw
probabilities. Everything about it was fixed and hashed in `LOCK.json` before it saw a court clip.

**The record:** v1 and v2 used 3-model ensembles.

Bootstrap 95% CIs resample clips. Produced by `final run/scripts/court_final.py` (one pass).
""")
code(r"""
cf = JF("court/court_final.json")
v1c, v2c = J("run3_court_rtmpose.json"), J("run3_court_rtmpose_v2.json")
rows = {}
for cond in ["ball", "shadow", "fault"]:
    b = cf["by_condition"][cond]
    rows[cond] = {"n": b["n"], "v1": v1c["by_condition"][cond]["acc"], "v2": v2c["by_condition"][cond]["acc"],
                  "final": b["acc"], "final 95% CI": ci(b["acc_ci95"]), "final macro-F1": b["macro_f1"]}
display(pd.DataFrame(rows).T.rename_axis("court accuracy"))
pm = pd.DataFrame(cf["per_model_accuracy"]); pm.index = [f"seed {i}" for i in range(len(pm))]
print("the five final models alone:"); display(pm.T)
""")
md(r"""
**Reading the three columns.**
- **The final run scores lower on ball swings than v2** (0.743 vs 0.817). The likely reason: v2's
  augmentation was chosen after v1's court stress test had been seen, so part of v2's gain is fitted to these
  clips. The final run's augmentation came from a questionnaire answered before any training.
- That is an explanation, not a tested claim. **0.743 is the only court number from a pipeline that was fully
  fixed before it saw a court clip.** Both are reported (PRD §2).
- Single models vary a lot from seed to seed on court (0.61–0.75 on ball swings), which is why every
  version reports an ensemble.
""")
code(r"""
pc = pd.read_csv(FR / "court" / "preds_court_final.csv")
pc["ok"] = pc.pred == pc.stroke
# like for like: the lab column is the same 5-model ensemble that ran on court (§3), not a single model
lab_rec = ens_rec.reindex(FILMED)
court_rec = pd.DataFrame({c: cf["by_condition"][c]["per_class_recall"] for c in ["ball", "shadow"]}).reindex(FILMED)
tab = pd.DataFrame({"lab (THETIS, ensemble)": lab_rec, "court shadow": court_rec["shadow"], "court ball": court_rec["ball"]})
display(tab.T.round(2))
print(f"same 9 strokes, all 5-model ensembles: lab {lab9_ens:.3f} | court shadow {cf['by_condition']['shadow']['acc']:.3f} | "
      f"court ball {cf['by_condition']['ball']['acc']:.3f}   (lab on all 12 strokes: {ens.ok.mean():.3f})")
ax = tab.plot.bar(figsize=(10, 3.6), width=0.8, color=["#9aa5b1", "#8fb8e6", "#2f6db5"])
ax.set_ylabel("recall"); ax.set_ylim(0, 1.05); ax.set_title("Final run: per-stroke recall, lab vs court (5-model ensemble throughout)")
ax.legend(frameon=False, ncol=3)
plt.xticks(rotation=0); plt.tight_layout(); plt.show()
""")
code(r"""
normal = pc[pc.condition != "fault"]
fam = lambda s: "serve" if s in SERVE else "other"
print("serve vs non-serve confusions on normal court clips:",
      int((normal.stroke.map(fam) != normal.pred.map(fam)).sum()), "/", len(normal),
      f"(serves {int((normal.stroke.map(fam) == 'serve').sum())}, other swings {int((normal.stroke.map(fam) == 'other').sum())})")
err = pc[(pc.condition == "ball") & ~pc.ok].groupby(["stroke", "pred"]).size().sort_values(ascending=False)
print("most common ball-swing errors (true -> predicted):"); display(err.head(8).rename("clips").to_frame())
print("accuracy by player and condition:")
display(pc.pivot_table(index="subject", columns="condition", values="ok", aggfunc="mean"))
""")
md(r"""
**Findings (RQ2).**
- **Lab to court, like for like** (the same 5-model ensemble, the same 9 strokes): lab **0.78** → court
  shadow **0.80** → court ball **0.74**. Shadow swings hold the lab level; ball swings lose about 4 points.
  (The often-quoted lab 0.742 is the ensemble on all 12 THETIS strokes, including the three serve variants
  and the smash that weren't filmed; it is not the comparison for court.)
- **Per stroke, the shadow/ball split points at the ball, not the stroke:** flat serve is read well as a shadow
  swing (0.90) but poorly with a ball (0.45); forehand volley goes the other way (shadow 0.18, ball 0.74).
  Backhand slice is low in both (0.55 / 0.44).
- **Most ball errors stay inside the right stroke family:**
  - flat serves are read as another serve type;
  - flat forehands as open-stance;
  - backhand slices as one-handed backhands.
- **Serves and non-serves are never confused:** 0 errors in 266 normal clips, as in v2. This doesn't show
  *which* cue the model uses (see §9).
- **Most of the court gap is one player.** P1's ball swings are read far better than P2's. §11 shows that a
  few labelled clips from one player close part of the gap for the other.
- **Acted faults are mostly misread** (0.24), as in v1/v2. §7 looks at them as unfamiliar input.
""")

# ------------------------------------------------------------------------------------------------ 6 pose or classifier
md(r"""
## 6. Pose or classifier? (the instructor's question; locked v1 tests, plus what the final run adds)
These decision rules were **pre-registered** (locked Nov 25, 12:40) and run in v1. Pose wasn't re-extracted
in the final run, so they stand as recorded.

| test | idea | rule for "pose-limited" |
|---|---|---|
| A1 | does court accuracy rise with pose quality (3-estimator agreement)? | top tercile within 10 pts of lab |
| A2 | inject court-sized pose noise into THETIS | reproduces ≥ 50% of the drop |
| A4 | swap the pose estimator | the drop follows the estimator |
| gold | measure pose error directly | court error > THETIS error |
""")
code(r"""
a1p = J("a1_pose_quality.json")
t = pd.DataFrame({k: {"accuracy": v[0], "CI low": v[1], "CI high": v[2]} for k, v in a1p["by_condition"]["ball"]["acc_by_tercile"].items()}).T
print("A1 (v1) - court ball accuracy by pose-agreement tercile:"); display(t)
a4 = {e: {"lab accuracy": J(f"run2_encoder_{e}.json")["summary"]["acc"]["mean"],
          "court ball": J(f"run3_court_{e}.json")["by_condition"]["ball"]["acc"],
          "court ball, backhand slice": J(f"run3_court_{e}.json")["by_condition"]["ball"]["per_class_recall"]["bslice"],
          "gold PCK court": gs["pck"][e]["court"], "gold PCK THETIS": gs["pck"][e]["thetis"]} for e in ["rtmpose", "vitpose", "mediapipe"]}
print("A4 + gold set (v1):"); display(pd.DataFrame(a4).T)
print("final run, court ball recall on backhand slice:", cf["by_condition"]["ball"]["per_class_recall"]["bslice"])
""")
code(r"""
# final run: what does extra pose noise do? (far-camera family of the stress test, §7)
sfc = pd.DataFrame(JF("court/stress_final.json")["conditions"])
far = sfc[sfc.family.isin(["as_filmed", "far_camera"])][["family", "amount", "tier", "acc", "acc_ball", "acc_shadow"]]
court_err = gs["median_err"]["rtmpose"]["court"]
far["noise vs real court error"] = (far.amount / court_err).round(1).astype(str) + "×"
print(f"real court pose error (gold set, RTMPose median): {court_err:.3f} torso lengths")
display(far.set_index(["family", "amount"]).rename(columns={"acc": "normal clips", "acc_ball": "ball", "acc_shadow": "shadow"}))
""")
md(r"""
**Verdict.**
- **Not pose-limited.** Accuracy doesn't rise with pose agreement (A1). Pose is measurably *more* accurate
  on court than on THETIS (gold set). A2 is moot: court pose error is smaller than THETIS error, so there's
  no court-sized extra noise to inject.
- **Doubling the pose error changes nothing** (final run): Gaussian pose noise of 0.08 torso lengths per joint,
  about twice the real court error, keeps 0.767 on normal clips against 0.763 as filmed (table above).
- **Backhand slice is a lab-to-court shift that pose doesn't explain.** It fails under all three estimators
  (A4) and again in the final run, with good court pose accuracy.
- **What the final run adds:**
  - The lab learning curve is flat (§3), so more THETIS-style data wouldn't fix the court errors.
  - The court gap is mostly one player (§5), and a few of that setup's own labelled swings recover part of it
    (§11).
  - Both point to a **data-shift problem on the classifier side**: a different player, a different court, a
    different camera, not worse pose.
""")

# ------------------------------------------------------------------------------------------------ 7 unfamiliar + stress
md(r"""
## 7. Unfamiliar input and the stress test
**Three questions:**
1. Does the "uncertain" flag from §4 catch court errors? *(Tier B)*
2. Are acted faults recognisable as unusual input? Bar: AUROC ≥ 0.70. *(Tier B, flagged: we already knew
   faults fall into "backhand")*
3. How much does accuracy fall when the filming changes? *(stress test, Tier A)*

**How the stress test was designed:** from P2's answers about how players actually film (front or a 45°
diagonal, ground or chest height, mostly level, about 1 s extra each side, 30 or 60 fps, sometimes from
behind). It is simulated on the keypoints of the 266 normal court clips:
- **"in use"** levels stay inside those answers;
- **"beyond"** levels go one step further, to show where it breaks.

Produced by `final run/scripts/court_final.py`.
""")
code(r"""
u = cf["calibration_and_uncertain_flag"]
display(pd.DataFrame({k: u[k] for k in ["normal", "ball", "shadow", "fault"]}).T[
    ["n", "ece", "share_flagged", "acc_flagged", "acc_unflagged", "share_of_errors_flagged", "error_detection_auroc"]].rename(columns={
    "ece": "ECE", "share_flagged": "share flagged", "acc_flagged": "accuracy flagged", "acc_unflagged": "accuracy not flagged",
    "share_of_errors_flagged": "share of errors flagged", "error_detection_auroc": "AUROC finding errors"}))
uf = cf["unfamiliar_input_faults_vs_normal_ball"]
print(f"acted faults vs normal ball swings as unfamiliar input: AUROC {uf['auroc']:.3f} (bar {uf['bar']}) -> "
      f"{'passes' if uf['passes'] else 'fails'}")
print("'backhand sink': faults predicted one-handed backhand", cf["backhand_sink"]["faults_predicted_backhand"],
      "vs normal non-backhand clips", cf["backhand_sink"]["normal_non_backhand_predicted_backhand"])
""")
code(r"""
sf = JF("court/stress_final.json")
st = pd.DataFrame(sf["conditions"])
st["tier"] = st["tier"].replace({"base": "as filmed"})
display(st[["family", "op", "amount", "tier", "acc", "acc_ball", "acc_shadow", "share_uncertain", "auroc_vs_as_filmed"]].rename(columns={
    "acc": "accuracy", "acc_ball": "ball", "acc_shadow": "shadow", "share_uncertain": "share flagged",
    "auroc_vs_as_filmed": "AUROC vs as filmed"}).set_index(["family", "amount"]))
print("every in-use level within 5 pts of as filmed:", sf["in_use_all_within_5_pts"])
print("detected as unfamiliar at the strongest level (bar 0.70):", {k: v["auroc"] for k, v in sf["unfamiliar_input_beyond_level"].items()})
fig(FF / "fig_stress_final.png", 900)
""")
code(r"""
s1, s2 = J("stress_test.json"), J("stress_test_v2.json")
def lvl(d, fam, amt, key="acc_all"):
    m = [c[key] for c in d["conditions"] if c["family"] == fam and abs(c["amount"] - amt) < 1e-9]
    return m[0] if m else np.nan
fin = {(c["family"], c["amount"]): c["acc"] for c in sf["conditions"]}
rows = {"as filmed": (lvl(s1, "baseline", 0), lvl(s2, "baseline", 0), fin[("as_filmed", 0.0)])}
for a in [0.5, 1.0, 2.0]:
    rows[f"untrimmed +{a:g} s per side"] = (lvl(s1, "untrimmed", a), lvl(s2, "untrimmed", a), fin[("untrimmed", a)])
for a in [5.0, 10.0]:
    rows[f"tilt {a:g}°"] = (lvl(s1, "phone tilt", a), lvl(s2, "phone tilt", a), fin[("tilt", a)])
rows["filmed from behind"] = (lvl(s1, "camera behind", 1.0), lvl(s2, "camera behind", 1.0), fin[("behind", 1.0)])
print("the levels shared by all three stress tests (normal court clips; the other families used different levels):")
display(pd.DataFrame(rows, index=["v1", "v2", "final"]).T)
""")
md(r"""
**Findings.**
- **The "uncertain" flag carries over from lab to court.** On normal court clips it flags about 18%: those
  are right 44% of the time, against 83% for the rest.
- **Acted faults are recognisable as unusual input** (AUROC 0.75, passes). 22% land in "one-handed
  backhand", against 7% of normal swings.
- **Every in-use filming change keeps accuracy within 2 points of as-filmed.** The beyond levels mostly hold
  too, so the confidence score barely notices them (AUROC near 0.5). That costs little, because accuracy
  hardly changes.
- **Filming from behind breaks every version** (2–8%). The flag catches it in the final run: 90% of those
  clips are marked uncertain.
- **Against the record,** v2 holds up best on the shared levels, but v2's augmentation was chosen after v1's
  stress test had been seen on these same clips. The final run's choices were fixed in advance. It loses far
  less than v1 at the larger shifts (untrimmed 2 s, tilt 10°) and stays within 5 points of its own
  as-filmed accuracy at every in-use level.
""")

# ------------------------------------------------------------------------------------------------ 8 style
md(r"""
## 8. Style score (RQ3)
The skill head outputs P(expert-like motion). THETIS labels skill **per player** and has **no ball**, so the
score means *"this swing resembles the 24 THETIS experts' shadow swings"*. It is **not** shot quality.

**Pre-registered final-run hypothesis (Tier B):** the score tracks the *player* more than the *shot*. Bar:
intraclass correlation (ICC) by player > 0.5 on THETIS held-out predictions.

Produced by `lab_calib_style.py`, `court_final.py`.
""")
code(r"""
sv_ = JF("lab/style_variance.json")
print(f"ICC by player (THETIS, {sv_['players']} players): {sv_['icc_all']:.3f} {ci(sv_['icc_all_ci95'])} -> {sv_['verdict']}; "
      f"within beginners {sv_['icc_within_beginners']:.2f}, within experts {sv_['icc_within_experts']:.2f}")
sd = cf["style_descriptive"]
display(pd.DataFrame(sd["by_level_condition"]).pivot(index="level", columns="condition", values="mean").rename_axis("mean style score (final)"))
print("court style AUROCs (v1 -> v2 -> final):")
display(pd.DataFrame({"pro ball vs acted faults": [0.904, 0.951, sd["auroc_pro_ball_vs_faults"]],
                      "pro vs semi-pro ball": [0.700, 0.775, sd["auroc_pro_vs_semipro_ball"]]}, index=["v1", "v2", "final"]))
pc["who"] = pc.subject.map({"P1": "P1 (pro)", "P2": "P2 (semi-pro)"})
s = pc[pc.condition != "fault"].pivot_table(index=["who", "stroke"], columns="condition", values="style_score", aggfunc="mean")
display(s.round(2))
""")
md(r"""
**Findings (RQ3).**
- **The style score is a player-level signal:** ICC 0.77, well above the bar. Part of that is built in,
  because the labels are per player. Even within beginners or within experts it is about 0.5.
- **The ordering pro > semi-pro > acted faults holds** and is sharpest in the final run (pro ball vs faults
  AUROC 0.98). The v1 and v2 values are the record's (NOTES.md, 11-30), computed the same way.
- **Read the ranking, not the number:** absolute values differ between versions and between strokes.
""")

# ------------------------------------------------------------------------------------------------ 9 heatmaps
md(r"""
## 9. Can the heatmaps be trusted? (RQ4)
**The record (v1)** used integrated gradients (IG) to show which joints and moments drive a prediction. It
claimed, for example, that the serve heatmap lights up the toss arm early. A heatmap can look sensible without
reflecting what the model learned, so the final run **checked IG before using it** (Tier B):
- **Randomisation:** scramble the model's weights layer by layer. If the map barely changes, it is showing the
  input, not the model. Bar: rank correlation with the fully scrambled model's map < 0.3.
- **Deletion:** hide the top 10% of cells and compare the drop with hiding random cells. Bar: ≥ 2×.
- **Gate:** if either check fails, heatmap fault localisation is skipped.

**The trusted-heatmap addendum** (bars written before it ran) then tried a different method, **occlusion**: hide each joint
for 8 frames and measure the drop. It applied the same trust checks, then the original fault test.

Produced by `lab_ig_sanity.py`, `a1_occlusion.py`.
""")
code(r"""
ig = JF("lab/ig_sanity.json")
a1 = JF("addendum/a1.json")
occ = a1["A1_2_occlusion"]
display(pd.DataFrame({"IG (1d)": ig["randomisation"]["median_spearman_by_stage"],
                      "occlusion (trusted heatmap)": occ["randomisation"]["median_spearman_by_stage"]},
                     index=[f"randomised down to {s}" for s in ig["randomisation"]["stages"]]).rename_axis("median Spearman with trained map"))
print(f"IG: randomisation {'passes' if ig['randomisation']['passes'] else 'FAILS'} (fully randomised {ig['randomisation']['fully_randomised']}); "
      f"deletion ratio vs a fair block control {a1['A1_1_ig_deletion_fair_control']['ratio']} (descriptive)")
print(f"occlusion: randomisation {'passes' if occ['randomisation']['passes'] else 'fails'}; deletion ratio {occ['deletion']['ratio']} "
      f"(partly built in), CI {ci(occ['deletion']['paired_difference_ci95'])}")
fig(FF / "fig_ig_randomisation.png", 650)
fig(FF / "fig_a1_randomisation.png", 650)
""")
code(r"""
fl = a1["A1_3_fault_localisation"]
print(f"Trusted heatmap, step 3 - fault localisation: {fl['hits']}/{fl['n_cases']} hits, by type {fl['by_type']} "
      f"-> {'passes' if fl['passes'] else 'fails'} (bar: {fl['bar']})")
display(pd.DataFrame(fl["cases"])[["stroke", "subject", "fault", "n_fault", "n_normal", "ratio", "hit"]].rename(
    columns={"ratio": "cue share, fault / normal"}))
""")
md(r"""
**Findings (RQ4).**
- **IG fails its trust check.** A scrambled model's map still correlates 0.41 with the trained one, so much
  of the picture comes from the input's shape. **The record's heatmap claims, including "the toss arm lights up
  early in the serve", are not supported.** That the model separates serves from other strokes rests on
  behaviour instead (0/266, §5). Which cue it uses isn't shown.
- **Occlusion passes its trust checks:** its map changes completely once the model is scrambled.
- **But even the trusted map doesn't point at the acted faults:** 5/18 hits against a bar of 13/18. The
  network judges style from the whole motion without localising what is wrong. One built-in limit: a fault
  that is an *absence* of movement (no unit turn) leaves nothing to hide.
- **So fault feedback comes from the targeted coaching measures (§10), not from heatmaps.**
""")

# ------------------------------------------------------------------------------------------------ 10 coaching
md(r"""
## 10. Coaching measures and the expert comparison (final run, Tier A)
**The coaching measures** were defined by P2's coaching expertise in the record and are unchanged; the
thresholds weren't touched:

| cue | measure (front camera, 2D keypoints) | coach's threshold |
|---|---|---|
| shoulder turn | max shoulder rotation before contact (0° square, 90° side-on, > 90° the back starts to show) | < 90° didn't reach side-on · ≥ 110° back showing |
| serve: arm straight | elbow angle at the highest, most extended point of the arm | < 145° = too bent |
| serve: arm up | shoulder→wrist line vs straight up at that frame | ≥ 45° to the side = contact too low |

**What changed in the final run:** the turn is now measured before P2's **hand-marked** contact.

**The expert comparison** (pre-registered Nov 29) aligns each swing in time with the THETIS experts'.
- **Test A:** does the deviation rise on the faulted body part and phase? Pass = ≥ 13/18.
- **Test B:** three targeted measures, each needing the expected direction and AUC ≥ 0.75.

The final run is its **4th run** and is never presented as confirmatory; all four are shown.

Produced by `final run/scripts/coach_final.py`.
""")
code(r"""
co = JF("coach/coach_final.json")
print("measures changed by the hand-marked contact:", co["measures_changed_vs_old"])
cmf = pd.read_csv(FR / "coach" / "coach_measures_final.csv")
ct = cmf[(cmf.domain == "court") & cmf.stroke.isin(["foreflat", "backhand2h", "backhand"])].copy()
ct["swing"] = np.where(ct.condition == "fault", "acted " + ct.fault.str.replace("_", " "), ct.condition)
print("shoulder turn (median degrees) on court, final run:")
display(ct.pivot_table(index=["stroke", "swing"], columns="subject", values="turn_deg", aggfunc="median").round(0))
th = cmf[cmf.domain == "thetis"]
rows = {st: {"beginner median": th[(th.stroke == st) & (th.skill == 0)].turn_deg.median(),
             "expert median": th[(th.stroke == st) & (th.skill == 1)].turn_deg.median(),
             "AUC expert turns more": auc(th[th.stroke == st].skill, th[th.stroke == st].turn_deg)}
        for st in ["foreflat", "foreopen", "fslice", "backhand", "backhand2h", "bslice"]}
print("THETIS (nothing tuned here): do experts turn more than beginners?")
display(pd.DataFrame(rows).T.round(2))
""")
code(r"""
br = co["blind_review"]
display(pd.DataFrame({"turn, old contact (record reproduced)": br["turn_old_values_reproduced"],
                      "turn, hand-marked contact": br["turn_new_values"],
                      "serve elbow (no contact needed)": br["serve_elbow_unchanged"]}).T.round(3))
print("side-on agreement:", br["turn_side_on_agreement_new"], "| back-showing agreement:", br["turn_back_agreement_new"],
      "| items whose measured frame moved:", br["turn_items_whose_measured_frame_moved"])
print("note:", br["note"])
""")
code(r"""
def ab_(b):
    ok = b["direction_ok"] if isinstance(b["direction_ok"], str) else f"{b['direction_ok']}/{b['n_cases']}"
    return f"{ok}, AUC {b['auc']:.2f} {'PASS' if b['PASS'] else 'fail'}"
runs = {"1 · locked (D0 contact)": J("expert_compare.json"), "2 · contact fix 1 (D2)": J("expert_compare_D2.json"),
        "3 · contact fix 2 (sound + D2)": J("expert_compare_v2.json"), "4 · final run (hand-marked)": co["expert_comparison"]}
rows = {}
for name, d in runs.items():
    A = d["test_A"]
    r = {"Test A hits /18": A["hits"], "rank-1 /18": A["rank1"], "Test A": "PASS" if A["PASS"] else "fail"}
    for k, b in d["test_B"].items():
        r[k + (" (exploratory)" if b.get("exploratory") else "")] = ab_(b)
    rows[name] = r
display(pd.DataFrame(rows).T.fillna("—"))
print("final run Test A by fault type:", co["expert_comparison"]["test_A"]["per_fault"])
""")
md(r"""
**Findings.**
- **Shoulder turn still tracks the coach's eye:** r = 0.95 against P2's blind ratings, with the side-on verdict
  agreeing in 23 of 24 (0.97 with the old contact). Three items now measure a different frame from the one
  he rated.
- **The expert comparison passes in the final run** (14/18). Across four contact definitions it moved
  14 → 15 → 12 → 14, so the generic deviation map **depends on where contact splits the phases** and isn't
  claimed as robust.
- **Every targeted measure passes in the final run.** **Serve contact height passes for the first time**
  (AUC 1.00). It failed in all three earlier runs because serve contact was never located; the hand marks
  fixed that.
- **Caveat:** P2 marked contact without seeing the fault label, but he performed P2's acted faults and watched
  P1's, so recognising them can't be ruled out. Contact is a "where does the racket meet the ball" judgment,
  not a fault judgment.
""")

# ------------------------------------------------------------------------------------------------ 11 fine-tune
md(r"""
## 11. Fine-tuning on court clips (cross-player fine-tune and few-shot curve; bars written before each ran)
*Naming:* these two addenda were called A2 and A3 in the PRD; they are renamed here so they are not confused with
the v1 attribution tests A1–A4 in §6. File names (`a2_finetune.py`, `addendum/a2.json`, ...) keep the old codes.

**The question for an app:** if a user labelled some of their own swings, would the model improve for
*someone else* filmed the same way?

**Cross-player fine-tune: train on one player, test on the other.** Each of the 5 locked final models is fine-tuned with a
fixed recipe (15 epochs, THETIS mixed in to limit forgetting, no tuning), then ensembled. The test player is
never used for training or any choice.
- Bar: ball accuracy gain ≥ 5 points averaged over both directions, and > 0 in both.
- **The zero-shot result in §5 stays the headline;** the fine-tune is a separate experiment.

**Few-shot curve: how few clips are enough?** The same recipe with only k = 1, 3, 5 or 10 labelled clips per stroke, with
3 random draws per k and the training steps held equal, so only the number of clips changes.

Produced by `a2_finetune.py`, `a3_fewshot.py`.
""")
code(r"""
a2 = JF("addendum/a2.json")
rows = {}
for d, v in a2["directions"].items():
    for cond in ["ball", "shadow", "fault"]:
        b = v[cond]
        rows[(d, cond)] = {"n": b["n"], "zero-shot": b["zero_shot"], "fine-tuned": b["finetuned"], "gain": b["gain"],
                           "clips gained / lost": f"+{b['only_finetuned_right']} / -{b['only_zero_shot_right']}", "exact p": b["p_exact"]}
display(pd.DataFrame(rows).T.rename_axis(["direction", "condition"]))
print(f"mean ball gain {a2['ball_gain_mean']:+.4f} -> {'passes' if a2['passes'] else 'fails'}; THETIS accuracy",
      a2["thetis_acc_before"], "->", [v[k] for v in a2["directions"].values() for k in v if k.startswith("thetis_acc_after")])
a3 = JF("addendum/a3.json")
pk = pd.DataFrame(a3["per_k"] + [{"k": "all (cross-player fine-tune)", "mean_gain": a2["ball_gain_mean"],
                                   "min_dir_gain": min(v["ball"]["gain"] for v in a2["directions"].values())}])
pk["k"] = pk["k"].astype(str); pk = pk.set_index("k")
print("ball gain over zero-shot, both directions averaged (3 draws per k):"); display(pk)
print("clips per stroke needed by the pre-registered line:", a3["clips_per_stroke_needed"], "|", a3["pass_line"])
fig(FF / "fig_a3_fewshot.png", 650)
""")
md(r"""
**Findings.**
- **One player's labelled clips help the other:** +9 points for P2 and +6 for P1 on ball swings, and no ball
  swing that was right turned wrong. **The cross-player fine-tune passes** (+7.4). Shadow improves slightly, and THETIS accuracy barely
  moves.
- **Few-shot curve:** by the pre-registered line, **3 labelled clips per stroke** (24–27 in all) is the smallest number
  that qualifies, but only just (+5.1 against 5.0). The curve is noisy: k = 5 dips, draws differ by up to
  8 points, and one clip is about 1 point.
- **Plain reading:** a handful of labelled swings per stroke from the same camera and court give +3 to +6
  points. The full +7 needs all of them.
- **Caveat stated in advance:** both players were filmed in one session with one phone. The gain is "this
  camera and court", not new views.
""")

# ------------------------------------------------------------------------------------------------ 12 behaviour
md(r"""
## 12. What the network learned, judged by behaviour
The heatmaps can't say which cue the network uses for each stroke (§9). What *can* be measured is how it
behaves: where it transfers, which mistakes it makes, what breaks it, and what it ignores. Every number below
is recomputed from files already used above; nothing new was run.
""")
code(r"""
normal = pc[pc.condition != "fault"]
ball = pc[pc.condition == "ball"]
errs = ball[~ball.ok]
named = {("serflat", "serslice"), ("serflat", "serkick"), ("foreflat", "foreopen"), ("bslice", "backhand")}
n_named = int(sum((a, b) in named for a, b in zip(errs.stroke, errs.pred)))
side = lambda x: "serve" if x in SERVE else ("forehand" if x.startswith("f") else "backhand")
n_side = int((errs.stroke.map(side) == errs.pred.map(side)).sum())
sfd = pd.DataFrame(sf["conditions"])
base = sfd.loc[sfd.family == "as_filmed", "acc"].iloc[0]
in_use = sfd[sfd.tier == "in_use"]
beh = {
    "lab → court, same 9 strokes (ensemble)": f"lab {lab9_ens:.3f} → shadow {cf['by_condition']['shadow']['acc']:.3f}, ball {cf['by_condition']['ball']['acc']:.3f}",
    "serve vs non-serve confusions (normal clips)": f"{int((normal.stroke.map(fam) != normal.pred.map(fam)).sum())} / {len(normal)}",
    "ball errors that are one of 3 near-miss pairs": f"{n_named} / {len(errs)} (by forehand/backhand/serve side: {n_side} / {len(errs)})",
    "filmed from behind (left/right mirrored)": f"{sfd.loc[sfd.family == 'behind', 'acc'].iloc[0]:.3f} (as filmed {base:.3f})",
    "largest loss at any in-use filming change": f"{(base - in_use.acc).max() * 100:.1f} pts",
    "upper body only, lab (vs hip-centred full body)": f"{ab['candidates']['C_upper']['mean_gain'] * 100:+.1f} pts",
    "style score: ICC by player (THETIS)": f"{sv_['icc_all']:.2f}",
    "style score: pro ball vs acted faults, AUROC": f"{sd['auroc_pro_ball_vs_faults']:.2f}",
}
display(pd.DataFrame({"result": beh}))
print("near-miss pairs:", errs.groupby(["stroke", "pred"]).size().loc[lambda x: [i in named for i in x.index]].to_dict())
""")
md(r"""
**What the behaviour shows.**
- **It transfers to a new player, court and camera** as far as shadow swings go (lab 0.78 → shadow 0.80), and
  loses about 4 points with a ball (0.74). Like for like, using the 5-model ensemble on the same 9 strokes
  throughout.
- **It has learned the big structure of a stroke.** Serve vs non-serve is never confused (0 of 266), and 29 of
  the 45 ball errors are three near-misses inside the right family: flat serve read as another serve (11),
  flat forehand as open-stance (9), backhand slice as one-handed backhand (9). (Counting any error that stays
  on the same side, forehand / backhand / serve, gives 41 of 45; the 29 is the stricter count used on the
  slides.)
- **It depends on left vs right, as it should:** mirroring the clip (filmed from behind) drops accuracy to
  0.02, while the everyday changes players actually make (tilt, side angle, pose noise, idle time before and
  after) each cost under 2 points.
- **Most of the information is in the upper body:** dropping the legs costs only 2.3 points in the lab.
- **The style score describes the player, not the swing** (ICC 0.77), yet it ranks pro swings far above
  acted faults (AUROC 0.98).

**What this can't claim:** *which* cue the network uses for each stroke (the racket-arm path, the trunk turn,
the footwork). The trusted occlusion heatmap (§9) is the tool that could answer that per stroke; it is future
work.
""")

# ------------------------------------------------------------------------------------------------ 13 demo
md(r"""
## 13. The demo app
A local web app (`final run/scripts/demo_final.py`, Gradio) shown in the talk. It runs on the laptop only:
address 127.0.0.1, no share link, no download buttons, and video never leaves the machine. This section
reports **numbers only**; it shows no video.

**What it shows for a clip:** the skeleton overlay; the predicted stroke and its confidence; the top 3; one
coaching check (shoulder turn for groundstrokes, arm straight / arm up for serves, with the coach's thresholds
from §10) and the frame it was measured on; the style score; pose quality.

**Choices, on purpose:**
- **The untuned 5-model ensemble** from §5, not the fine-tuned models of §11, which have seen P1 or P2.
- **"Uncertain" below a confidence of 0.5225** (§4). The headline then reads "Uncertain stroke. Top guess: …",
  and the coaching check is still shown, computed for the top guess, with a caution line.
- **Contact** (where the turn is measured): the hand marks for gallery clips; for uploads, the pose-based
  detector shifted 1.7 frames earlier (its median lateness on hand-marked clips). Contact feeds only the
  coaching check, never the classifier.

The numbers are exported from the app's cache by `final run/scripts/export_demo_cases.py`
(`results/demo/demo_cases.json`); the cache itself, with its video-derived images, stays on the laptop.
""")
code(r"""
dm = JF("demo/demo_cases.json")
print("app:", dm["app"])
def coach_txt(c):
    if not c:
        return "—"
    if c["kind"] == "turn":
        return f"turn {c['turn_deg']:.0f}°: {c['text']}"
    return f"elbow {c['elbow_deg']:.0f}°, arm {c['arm_from_vertical']:.0f}° from vertical: {c['text']}"
g = pd.DataFrame([{"clip": x["label"], "acted fault": "yes" if x["acted_fault"] else "", "true stroke": x["truth"],
                   "top guess": x["pred"], "confidence": x["confidence"], "uncertain": "yes" if x["uncertain"] else "",
                   "style": x["style"], "coaching check": coach_txt(x["coach"])} for x in dm["gallery"]]).set_index("clip")
print(f"gallery ({len(g)} clips, contact = hand marks; coaching check computed for the true stroke):")
display(g)
n = pd.DataFrame([{"trim": i + 1, "top guess": x["pred"], "confidence": x["confidence"],
                   "uncertain": "yes" if x["uncertain"] else "", "window (s)": x["window_s"],
                   "coaching check": coach_txt(x["coach"])} for i, x in enumerate(dm["night_clip_trims"])]).set_index("trim")
print("the night-clip upload (a new clip, not in any test set) at each trim tried:")
display(n)
""")
md(r"""
**The three talk cases.**
1. **P1, flat forehand:** flat forehand at 0.87, and the turn reaches "back showing".
2. **mo, flat forehand acted with no unit turn:** read as a one-handed backhand at 0.43, so it is flagged
   **uncertain**. The coaching check, computed on the forehand, shows the fault: a 42° turn that never
   reaches side-on (the coach's bar is 90°). The classifier can't point at a fault; the coaching check is
   the part that does.
3. **A night clip uploaded live:** every trim tried is flagged **uncertain**: open-stance forehand at 0.33
   or 0.38, or flat forehand at 0.49, depending on where the clip is cut. **The confidence on an upload
   depends on the trim**, which is one more reason the app says "uncertain" rather than giving a confident
   wrong answer.

The demo is an illustration of §4, §5 and §10, not a new test: the gallery clips are court-test clips.
""")

# ------------------------------------------------------------------------------------------------ 14 limits
md(r"""
## 14. Limitations, deviations, and the answer

**Limitations**
- **Two court players** from one session and one camera. Clips from the same player aren't independent, and
  per-stroke court results are small-n.
- **One front-on camera; new camera angles are untested.** Other views are simulated in 2D on the keypoints
  (§7), not filmed, and the fine-tuning of §11 used the same phone, court and session. Filming from behind fails.
- **Skill labels are per player and come from shadow swings.** The style score measures resemblance to THETIS
  experts' style, not shot quality.
- **Acted faults** by experienced players are milder than real beginner faults.
- **Heatmaps don't localise faults,** even the one that passes its trust checks (§9).
- **One labeller** for the gold set and the contact marks. Their own consistency is measured on hidden repeats.
- **The demo uses the untuned models** (§13) on purpose; the fine-tuned ones have seen the court players.
- **Contact never feeds the classifier.** It is used only by the coaching checks, the expert comparison and
  the heatmap phase analyses.
- **The final run re-used clips seen in v1/v2.** Its court numbers are a clean re-run (Tier A), not a new test.
  A truly fresh test needs new footage.

**Deviations in the final run (all declared in `final run/PRD.md`)**

| planned | done | why |
|---|---|---|
| ablation: wins in ≥ 4 of 5 folds | wins in ≥ 80% of the 25 seed × fold pairs | folds are reshuffled per seed, so "4 of 5 folds" can't be computed; same strictness |
| frame-rate augmentation (60 → 30 fps) | dropped | THETIS is already 18 fps; the 30 fps stress level stays |
| mean-pose attribution baseline as a training run (1a) | moved to the IG checks (1d) | it is an attribution check, not a model |
| THETIS contact = D2 | D2 shifted 1.71 frames earlier on unmarked clips | its median lateness on the 120 hand-marked THETIS clips |
| "uncertain" cut-off on calibrated predictions | same rule on the raw ensemble (0.52); calibrated version reported | temperature scaling made the ensemble worse (decided by P2 after seeing the lab calibration, before any court number) |
| heatmap fault localisation (RQ4) | skipped by the gate; occlusion tried in the trusted-heatmap addendum | IG failed randomisation |
| — | cross-player fine-tune and few-shot curve addenda | added after Stage 3 at P2's request; bars written first |

The record's own deviations (v1: one camera, 9 strokes, no Optuna, ensemble instead of a single model,
a smaller gold set; v2: augmentation chosen after v1's stress test) are in the report and the old notebook
(`notebooks/StrokeSense_final.ipynb`).

**Answer to the instructor's question.**
1. **Measure the pose directly** with a small hand-labelled gold set, instead of trusting estimator confidence
   or agreement.
2. **Test whether accuracy tracks pose quality.** Here it didn't:
   - the court footage gave *better* pose than the training data;
   - accuracy didn't rise with pose agreement;
   - the stroke that failed (backhand slice) did so with good pose under every estimator.
3. **Then test the classifier side.** The final run adds two checks there:
   - a lab learning curve, which is flat, so more of the same data won't help;
   - fine-tuning on a few court clips, which helps another player.

So the remaining errors are a **data shift on the classifier side** (new player, court, camera), not the pose
estimator.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebook" / "StrokeSense_final_run.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
