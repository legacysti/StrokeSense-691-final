# StrokeSense: final run results summary

Written 2026-12-01 10:57 HST, after every planned step and addendum had run. Every number comes from a file under `results\` (named in brackets; before the 2026-12-08 relayout this was `final_run\results\`).

**How to read the labels:**
- **Clean run** = this folder: one lock (`LOCK.json`, 2026-12-01 10:09:27), 5 seeds, one pass per step.
- **Tier A** = the court clips or the analysis were seen in v1/v2, so the result is a clean re-run, not a confirmatory test.
- **Tier B** = new, with a bar written in `PRD.md` §6 before it ran.
- **v1 / v2** = the locked record. Both are reported, and nobody picks the better one afterwards (PRD §2).

## 1. The headline

| | v1 (locked) | v2 (locked) | **Final run** |
|---|---|---|---|
| THETIS 5-fold by player, single model (mean over seeds) | 0.699 | 0.701 | **0.696** |
| THETIS, 5-model held-out ensemble | — | — | **0.742** |
| Skill AUC (THETIS) | 0.882 | 0.874 | **0.875** |
| **Court, ball (175)** | 0.777 | 0.817 | **0.743** [0.680–0.806] |
| Court, shadow (91) | 0.758 | 0.835 | **0.802** [0.714–0.890] |
| Court, acted faults (100) | 0.26 | 0.25 | **0.24** [0.16–0.33] |
| Style: pro ball vs faults (AUROC) | 0.904 | 0.951 | **0.977** |
| Style: pro vs semi-pro ball (AUROC) | 0.700 | 0.775 | **0.826** |

[`lab/ablation_decision.json`, `lab/calibration.json`, `court/court_final.json`, `coach/coach_final.json`]

- v1 and v2 court numbers are 3-model ensembles; the final run uses a 5-model ensemble.
- **The court ball number is lower than v2 (0.743 vs 0.817).** The likely reason: v2's augmentation was chosen after its court results had been seen, while the final run's was fixed from mo's questionnaire before any training. This is an explanation, not a tested claim. **0.743 is the only court number from a pipeline that was fixed before it saw court results.**
- The five final models alone score 0.611–0.749 on ball clips; the ensemble is at the top of that range [`court_final.json`, per-model accuracy].

## 2. Stage 0: contact, marked by hand

[`contact/contact_gold_check.json`, `data/contact_clean.csv`]

- **What was marked:** mo marked contact by eye on 535 items, blind to the sound and to the pose detector: all 366 court clips (serves included), 120 THETIS clips, and 49 hidden repeats.
- **Self-agreement on the repeats:**
  - median difference 0 frames (of 64);
  - 90% within 0.5 frames (20 ms);
  - 98% within 2 frames.
- **Blind A/B review of 63 clips** where his mark and the sound click disagreed: mo chose his own mark 63/63.
- **What the old contact got wrong:** v2's contact (sound > D2) was outside the contact window on 83 of 306 non-serve court clips (27%).
  - On serves, the sound rule picks the ball landing (median +15 frames late).
- **THETIS:**
  - the 120 hand-marked clips use mo's marks;
  - the other 1,860 use D2 shifted 1.71 frames earlier (its median lateness on the marked ones).
- **Result:** `contact_clean.csv` has one contact per clip for 2,346 clips.

## 3. Stage 1: lab decisions (THETIS only, before any court number)

| Check | Result | Bar | Decision |
|---|---|---|---|
| Input: shoulder centre vs hip | +1.4 pts, but wins only 18/25 pairs (72%) | ≥ 1 pt and ≥ 80% | **keep hip centre** |
| Input: upper body only | −2.3 pts | — | keep full body |
| No augmentation (descriptive) | 0.702 vs 0.696 (wins 10/25) | — | augmentation costs ~0.6 pt in the lab; it is there for the court |
| Learning curve 25/50/75/100% | 0.619 / 0.665 / 0.690 / 0.696 (+0.6 pt last step) | ≥ 2 pts → data-limited | **model-limited**: more THETIS players wouldn't help much |
| Style score by player (ICC) | 0.77 [0.69–0.82]; within beginners 0.49, within experts 0.54 | > 0.5 → player-level | **player-level**: it describes the player more than the single shot |
| Calibration | 5-model ensemble raw ECE 0.021; temperature scaling makes it worse (0.052) | — | **raw ensemble kept** (declared deviation, mo 09:57) |
| "Uncertain" cut-off | **0.5225** (top-1 confidence) | decile rule | flags 20% of lab clips: 43% right vs 82% for the rest |
| IG heatmap trust | randomised model's map still correlates 0.41 with the trained one | < 0.3 | **fails → heatmap fault localisation skipped** |

[`lab/*.json`]

## 4. Stage 3: court (one pass, Tier A unless marked)

[`court/court_final.json`, `court/stress_final.json`, `coach/coach_final.json`]

**Accuracy:**
- Ball 0.743, shadow 0.802, normal clips together 0.763 [0.711–0.812].
- Most ball errors stay inside the right stroke family:
  - flat serves called slice or kick serve (11 of 20);
  - flat forehands called open-stance (9);
  - backhand slices called one-handed backhand (9).
- **Serve vs non-serve: 0 errors in 266 normal clips.**

**"Uncertain" flag (Tier B), normal court clips:**
- Flags 18% of clips: 44% right, against 83% for the rest.
- Catches 43% of the errors.
- Error-detection AUROC 0.81; ECE 0.061.

**Acted faults:**
- Accuracy 0.24. Faulted flat forehands are mostly called open-stance (26 of 36). Faulted serves stay serves but get the wrong serve type (17 of 30).
- 22% of faults land in one-handed backhand (the "backhand sink"), against 7% of normal non-backhand clips.
- As unfamiliar input (Tier B, flagged as partly informed): **AUROC 0.75, passes** the 0.70 bar.

**Stress test** (keypoint simulation of the questionnaire's camera setups; as filmed 0.763):

| Family | In use (worst level) | Beyond use | Detected as unfamiliar? |
|---|---|---|---|
| Side angle | 0.759 (45°) | 0.726 (60°) | no (0.69) |
| Low camera | 0.763 | 0.763 | no (0.54) |
| Tilt | 0.756 (5°) | 0.774 (10°) | no (0.58) |
| Untrimmed | **0.744** (0.5 s each side) | 0.729 (2 s; v1 0.590, v2 0.805 at 2 s) | no (0.68) |
| Far camera (pose noise) | 0.771 | 0.767 | no (0.53) |
| Frame rate | 0.763 (30 fps) | 0.767 (15 fps) | no (0.50) |
| Behind (mirror) | — | **0.02** | **yes (0.92); 90% flagged uncertain** |

- **Every in-use level is within 5 points of as-filmed** (worst −1.9).
- Beyond-use levels mostly don't hurt accuracy either, so "not detected" there costs little.
- **Filming from behind breaks the model,** but the uncertain flag catches it.
- **Against the record** (only untrimmed and tilt share levels): v2 holds up best, but its augmentation was chosen after v1's stress test on these clips. The final run loses far less than v1 at the larger shifts (untrimmed 2 s, tilt 10°: 0.774 vs v1 0.714, v2 0.835).

**Coaching measures (Tier A) on the hand-marked contact:**
- Turn values changed on 25 of 245 court groundstrokes (median 16°); 11 verdicts changed.
- **Blind agreement with mo's ratings:**
  - shoulder turn r 0.95 (24 clips); side-on verdict 23/24;
  - serve elbow r 0.94 (8 clips).

**Expert comparison** (Tier A, the 4th run, never confirmatory):
- Test A 14/18 (late contact 5/6, no unit turn 4/6, short follow-through 5/6) → passes.
- The earlier runs: locked D0 14/18, addendum 1 15/18, addendum 2 12/18. The test uses pose only, not the classifier, so it doesn't belong to v1 or v2.
- Test B, every measure passes:
  - shoulder turn AUC 0.94;
  - follow-through 0.93;
  - **serve contact height 1.00**, which failed in every earlier run because serve contact wasn't located.

## 5. Addenda (bars written before each ran)

*Naming (2026-12-02):* the PRD calls these Addenda A1, A2 and A3. They are renamed here, because v1's attribution tests (pose vs classifier) are also called A1–A4. File names keep the old codes: trusted heatmap = `a1_*`, cross-player fine-tune = `a2_*`, few-shot curve = `a3_*`.

[`addendum/a1.json`, `a2.json`, `a3.json`]

**Trusted heatmap: a heatmap that can be trusted.**
- Occlusion maps pass the randomisation check: a randomised model's map correlates 0.03 with the trained one (bar < 0.3).
- They also pass deletion: hiding the top cells drops the class probability 21× more than random cells. This is partly built in, because occlusion ranks cells by their own drops.
- **But they don't localise acted faults:** 5/18 (late contact 3/6, no unit turn 0/6, short follow-through 2/6) against a bar of 13/18 → fails.
- **Reading:** the network recognises strokes from cues that are not where the fault is. Fault feedback comes from the targeted coach measures, not the heatmap.

**Cross-player fine-tune: train on one player, test on the other** (Tier A-flagged; never replaces the zero-shot headline):

| Direction | Ball before | Ball after | Clips changed |
|---|---|---|---|
| P1 → P2 | 0.614 | 0.705 | +8 / −0 (p = 0.008) |
| P2 → P1 | 0.874 | 0.931 | +5 / −0 (p = 0.06) |

- **Mean gain +7.4 pts, passes.** Shadow +2 both ways; THETIS accuracy unchanged (0.953 → 0.948 / 0.947).
- **Most of the court gap is P2 (mo):** zero-shot 0.614 vs 0.874 for P1.

**Few-shot curve: how many labelled clips are enough?** Gain over zero-shot, ball, 3 draws per k, both directions averaged:

| Clips per stroke | 1 | **3** | 5 | 10 | all (~15) |
|---|---|---|---|---|---|
| Gain | +3.0 | **+5.1** | +2.9 | +5.3 | +7.4 |

- **3 per stroke (24–27 clips) is the smallest that clears the 5-point line, but only just.**
- The curve is noisy: draws differ by up to 8 pts, and 1 clip is about 1.1 pts.
- All 24 runs are ≥ 0.
- **Plain reading:** a few labelled swings per stroke from the same camera and court give +3 to +6 points; the full +7 needs all of them.

## 6. What the final run changes in the story

1. **Headline court number: 0.743 (clean run), with v2's 0.817 beside it.** Both are reported; the difference is explained, not hidden.
2. **"The network learned the toss" is dropped.** What stands is behaviour: 0 serve vs non-serve errors in 266 clips. Which cue the model uses isn't shown: IG failed its trust check, and occlusion passed it but wasn't run on that question.
3. **Contact is no longer a weak spot:** it is hand-marked, mo agrees with himself to within 0 frames (median), and serve contact height finally passes.
4. **The "uncertain" flag is measured, not picked:** in both lab and court, it flags about a fifth of clips, and they are right less than half the time.
5. **What would help the model most is court data, not more THETIS:** the lab learning curve is flat, while 3–15 labelled court swings per stroke give +3 to +7 points.
6. **Limits that stay:**
   - two players, one court, one camera;
   - acted faults are milder than real ones;
   - filming from behind fails, though it is flagged;
   - the heatmaps don't localise faults.
