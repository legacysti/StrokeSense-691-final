# StrokeSense: lab-to-court transfer of a pose-based tennis stroke and skill model

ICS 691 final project, University of Hawaiʻi (Fall 2026). Author: matt

A small temporal CNN reads 2D body keypoints (RTMPose) from one tennis swing and outputs the stroke type (12 classes) and a
"style" score (does the motion resemble a THETIS expert?). It is trained only on THETIS (1,980 indoor shadow swings,
55 players) and tested, unchanged, on 366 swings by two players filmed on a real court with one phone. The project asks the
instructor's question: when accuracy drops on court, is the pose estimator or the classifier at fault?

**Start here:** the report is in `docs/StrokeSense final report.pdf`. `RESULTS.md` summarises every number on one page,
and `notebook/StrokeSense_final_run.ipynb` (executed) walks through each step with tables and figures.

## Results at a glance

| Metric (dataset) | Random forest baseline | 1D-CNN encoder |
| --- | --- | --- |
| Stroke accuracy, THETIS held-out players (5-fold by player × 5 seeds, single model) | 0.670 | **0.696** |
| Stroke accuracy, THETIS, 5-model ensemble | — | 0.742 |
| Stroke accuracy, court real ball (n = 175), 5-model ensemble [95% CI] | 0.771 [0.714–0.834] | 0.743 [0.680–0.806] |
| Stroke accuracy, court shadow swings (n = 91), ensemble | 0.769 | **0.802** |
| Style AUROC, THETIS expert vs beginner | 0.874 | 0.875 |
| Style AUROC, court pro vs semi-pro (ball) | 0.770 | **0.826** |
| Uniform guess / most frequent stroke (court ball) | 0.083 / 0.154 | |

- On the nine strokes filmed on court the encoder ensemble scores 0.782 in the lab, 0.802 on court shadow swings and 0.743 with a real ball.
- Pose is not the bottleneck: on a hand-labelled gold set RTMPose is more accurate on court than on THETIS (PCK@0.1 0.880 vs 0.795).
- The court ball result of the two models is a tie (paired McNemar p = 0.50): the encoder's lab advantage does not transfer.
- Coach-defined measures (shoulder turn, serve elbow) agree with blind expert readings at r = 0.95 / 0.94; heatmaps don't localise faults.

## Repository layout

Everything is in one folder: one sub-folder per kind of file. Commands are run from this folder.

```
StrokeSense/
├── README.md          this file
├── RESULTS.md         one-page summary of every final-run number
├── LOCK.json          md5 hashes of the 31 files that fixed the final run (1 Dec 2026, 10:09:27 HST)
├── run_all.ps1        runs the whole pipeline in order (smoke mode by default)
├── requirements.txt   pinned Python packages (Python 3.12)
├── pyproject.toml     installs the shared library `strokesense`
├── docs/              report PDF, proposal, demo screenshots
├── notebook/          executed walkthrough notebook
├── src/
│   ├── strokesense/   shared library: pose extraction, normalisation, splits, models, coaching measures
│   └── finalrun/      final-run code: paths, lab runs, calibration, IG, occlusion, contact labelling
├── scripts/           one script per pipeline step (table below) + the demo app
│   └── v1_v2/         scripts of the earlier v1/v2 runs (record), incl. pose extraction
├── configs/           augmentation, lab configs, stress-test design (all locked)
├── data/              manifests, RTMPose keypoints, gold set, contact marks; see data/README.md
├── models/final/      the 5 final encoders (seeds 0–4), 2.7 MB each
├── results/           final-run outputs, one folder per stage
│   └── v1_v2/         the locked v1/v2 record (read by the final run for comparison)
├── figures/           final-run figures
│   └── v1_v2/         v1/v2 figures
└── tests/             unit tests (shared library + final-run code)
```

### Where each file is

| What | File |
| --- | --- |
| Report, proposal | `docs/StrokeSense final report.pdf`, `docs/StrokeSense_Proposal.pdf` |
| Demo screenshots | `docs/screenshots/` |
| Every final number on one page | `RESULTS.md` |
| Walkthrough notebook | `notebook/StrokeSense_final_run.ipynb` |
| The lock (pre-registered choices) | `LOCK.json` |
| THETIS / court clip lists | `data/manifest_thetis.csv`, `data/manifest_court.csv` |
| Body keypoints (model input) | `data/keypoints/rtmpose/thetis/`, `data/keypoints/rtmpose/court/` |
| Pose gold set (hand labels) | `data/gold/` |
| Contact frames (hand marked) | `data/contact_clean.csv` (+ `contact_gold*.csv`, `contact_review*.csv`) |
| Blind coaching readings | `data/coach_review_form.csv` |
| Final models | `models/final/encoder_s0.pt` … `encoder_s4.pt` |
| Lab results (THETIS) | `results/lab/` |
| Court test + stress test | `results/court/` |
| Coaching measures vs expert | `results/coach/` |
| Random-forest baseline | `results/baseline/` |
| Addendum (occlusion, fine-tune, few-shot) | `results/addendum/` |
| Demo app | `scripts/demo_final.py` |
| Paths used by all final-run code | `src/finalrun/paths.py` |

## Environment

Windows 11 + NVIDIA GPU was used (RTX 5080 Laptop, CUDA 13 driver). Python 3.12 in a [uv](https://docs.astral.sh/uv/)
virtual environment. From the repository root in PowerShell:

```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt
uv pip install rtmlib==0.0.16 --no-deps      # pose extraction only; --no-deps avoids a CPU onnxruntime/opencv clash
uv pip install -e . --no-deps
```

On Linux/macOS or without a GPU, install the CPU build instead (`uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`).
Everything except pose extraction and the demo's live upload runs on a CPU; training is slower. The smoke run and the tests were checked on a fresh copy of this repository (Linux, CPU, Python 3.12) before submission.

## Reproducing the results

All commands run from this folder (the one holding `run_all.ps1`).

**1. Check (under a minute).** Unit tests (expected: 71 passed, 1 skipped; the skip is a v1 demo parity check that needs
the v1 models, which are not shipped):
```powershell
python -m pytest -q tests
```

**2. Smoke run of the whole pipeline (about 10 minutes on a 4-core CPU, less on a GPU).** Every step runs with 1 seed and
2 epochs and writes under `results/smoke*`, `models/smoke*` and `LOCK_smoke.json`, so the shipped results are untouched:
```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

**3. Baseline comparison (2–5 minutes, CPU).** Re-runs the random forest on THETIS and the court set and rewrites
`results/baseline/` (deterministic, same numbers):
```powershell
python scripts\baseline_rf_court.py
```

**4. Full re-run from scratch (about 30 minutes on an RTX 5080 Laptop GPU).** The final-run steps are single-pass by
design: the court, coaching, fine-tune and few-shot scripts refuse to run if their outputs already exist, and
`lock_stage2.py` refuses to overwrite `LOCK.json`. To reproduce everything, work in a copy with `LOCK.json`, `models/`
and every folder in `results/` **except** `results/v1_v2/` removed (steps 3a and 3c compare against that record), then run
`powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Full`.

| Stage | Script (in `scripts/`) | Output | Hardware |
| --- | --- | --- | --- |
| 0 contact marks (needs the court video, not shipped) | `label_contact.py`, `contact_gold_check.py`, `build_contact_clean.py` | `data/contact_clean.csv` (shipped) | — |
| 1a input ablations | `lab_runs.py ablation` → `lab_decide.py ablation` | `results/lab/` | GPU |
| 1b learning curve | `lab_runs.py learning_curve` → `lab_decide.py learning_curve` | `results/lab/` | GPU |
| 1d heatmap trust (IG) | `lab_ig_sanity.py` | `results/lab/ig_sanity.json` | GPU |
| 1e–f style variance, calibration | `lab_calib_style.py` | `results/lab/` | CPU |
| 2 lock | `lock_stage2.py` | `LOCK.json` | CPU |
| 2 final models | `train_final.py` | `models/final/` | GPU |
| 3a–b court test + stress test | `court_final.py` | `results/court/` | GPU |
| 3c coaching measures + expert comparison | `coach_final.py` | `results/coach/` | CPU |
| addendum: trusted heatmap (occlusion) | `a1_occlusion.py` | `results/addendum/a1*` | GPU |
| addendum: cross-player fine-tune | `a2_finetune.py` | `results/addendum/a2*` | GPU |
| addendum: few-shot curve | `a3_fewshot.py` | `results/addendum/a3*` | GPU |
| baseline comparison | `baseline_rf_court.py` | `results/baseline/` | CPU |
| notebook | `build_notebook_final.py`, then `jupyter nbconvert --to notebook --execute --inplace notebook\StrokeSense_final_run.ipynb` | `notebook/` | CPU |

Pose extraction (THETIS RGB → keypoints) is upstream of all of this and is not needed to reproduce the results, because
the keypoints are shipped. To redo it: download THETIS (`git clone` of `THETIS-dataset/dataset`, folder `VIDEO_RGB`) into
`data/raw/thetis`, then from this folder `python scripts\v1_v2\build_manifest.py` and
`python scripts\v1_v2\extract_pose.py` (GPU, about 4.5 hours for 1,980 clips).

The other scripts in `scripts/v1_v2/` are kept as the record of the earlier runs. Their outputs are in `results/v1_v2/`
and `figures/v1_v2/`; they were written for the earlier folder layout and are not part of the pipeline above.

## Demo app

`scripts/demo_final.py` is the Gradio app shown in the presentation (screenshots in `docs/screenshots/`). It
serves only on `127.0.0.1:7865`. Without the court video only uploads work: `python scripts\demo_final.py` and upload
your own clip (needs the pose models, downloaded by rtmlib on first use). The gallery cache is not shipped because it
holds video frames.

## Data and privacy

- **THETIS** (Gourgari et al., 2013) is public: https://github.com/THETIS-dataset/dataset.
- **Court set:** 384 clips of two consenting adult players (P1 professional, P2 the author), filmed 20 Nov 2026. The
  video is **not** included. Keypoints, labels and contact marks are. See `data/README.md`.
- The executed notebook contains a few still frames of both players, included with their consent.

## Process

The project was run as three versions. v1 and v2 are kept as the locked record; the final run re-did every step with
the decision rules written first and every choice hashed into `LOCK.json` before any court clip was scored
(report §2.4).

On 8 Dec 2026 the folder was reorganised for submission: the final run, previously in `final_run/`, now sits at the
top level, and the v1/v2 record moved into `results/v1_v2/`, `figures/v1_v2/` and `scripts/v1_v2/`. Files were moved,
not changed, except for path lines; `LOCK.json` → `relayout` lists the one locked file this touched (`src/finalrun/paths.py`).
