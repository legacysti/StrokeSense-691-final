r"""StrokeSense presentation demo, final run (Thu Dec 3), with the 12-02 UI polish (PRD: final run/PRD_demo_ui.md).
Layout, look and wording only: one tab bar (Court clips / Upload / How it works), tennis-ball clip picker grouped into
normal swings and acted faults, the answer shown once, the coaching check in its own card with a larger measured
frame, the upload box beside the skeleton video, a scoreboard header. Analysis, models, cut-off, contact rules and
containment are unchanged from the 12-01 build (backup: final run/_backup_20261202/demo_final_20261201.py).
Replaced 12-02 23:46 with mo's OK after his full-run check (the UI-polish copy, demo_ui.py, is not shipped).

    python scripts\demo_final.py                  # from the repository root -> http://127.0.0.1:7865
    python scripts\demo_final.py --rebuild-cache  # recompute the 9 gallery results
    python scripts\demo_final.py --from-cache     # FALLBACK: gallery from disk, no models loaded
    python scripts\demo_final.py --stub           # UI work without models (stub encoder, no upload)

Local only: binds 127.0.0.1, never a share link, Gradio analytics off, no share or download button on any image or video.
Raw video never leaves the laptop. Right-handed players only: the demo does not mirror.
Port: 7865.
"""
from __future__ import annotations

import argparse
import hashlib
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # keep the app fully offline: no telemetry

import logging

# Windows: the browser closes a video stream on every clip switch and asyncio logs a harmless
# ConnectionResetError traceback each time. Hide that noise; real errors still surface.
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
import json
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from strokesense.demo.pipeline import (COACH_CAPTION, PRETTY, agreement, cached_keypoints, cached_pose_fn,
                                       coach_html, coach_still, coach_values, contact_confidence, thetis_reference,
                                       write_overlay)
from strokesense.interpret.contact import d2, racket_conf64
from strokesense.pose.extract import read_video
from strokesense.predict import predict, stub_encoder

RUN = Path(__file__).resolve().parents[1]     # repository root
ROOT = RUN                                     # data, keypoints (same folder since the 2026-12-08 relayout)
KP = ROOT / "data" / "keypoints"
MANIFEST = ROOT / "data" / "manifest_court.csv"
PORT = 7865
LONG_CLIP_S = 5.0     # court clips are 0.5-3 s, THETIS ~4 s: longer means more than one swing
MAX_FRAMES = 240      # cap on decoded upload frames (8 s at 30 fps; ~1.5 GB of 1080p frames in RAM)
FILLED_WARN = 0.10
CONF_MIN = 0.5        # uploads: skip the turn check below this racket-wrist confidence around contact
CACHE_VERSION = 3     # bump when the result panel changes, so stale caches are recomputed
LOW_CONF = 0.5225     # top-1 below this = "uncertain": measured on THETIS (final run lab/calibration.json)
D2_SHIFT = 1.71       # uploads: D2 runs this many frames (of 64) late vs mo's marks (THETIS 1.71, court 1.69)
MODELS = RUN / "models" / "final"

# mo approved the first 6 on 11-25 and the last 2 on 11-29 (each shows a coaching check failing).
# Picked to illustrate, not typical of every stroke. The last 3 are acted faults (shown in their own row).
ACTED_FAULTS = {"court/1000014407", "court/1000014490", "court/1000014636"}
GALLERY = [
    ("court/1000014300", "P1 (pro) · flat forehand"),
    ("court/1000014395", "mo (semi-pro) · flat forehand"),
    ("court/1000014328", "P1 · one-handed backhand"),   # added 12-02 (mo): backhand 97%, turn 126°, real ball
    ("court/1000014471", "mo · two-handed backhand"),
    ("court/1000014514", "mo · backhand slice"),
    ("court/1000014583", "P1 · flat serve"),
    ("court/1000014407", "mo · flat forehand, no unit turn"),
    ("court/1000014490", "mo · two-handed backhand, late contact"),
    ("court/1000014636", "mo · flat serve, too-low contact"),
]

# Tennis look, taken from the court in the footage: court green, white lines, ball yellow, chain-link fence.
# Texture lives in the frame (page + header); the panels that carry numbers stay plain for Zoom legibility.
COURT, COURT_DARK, LINE, BALL, INK, FAULT = "#2f6b4f", "#24553f", "#ffffff", "#d4ec3a", "#14261c", "#b3261e"
INK_SOFT = "#34463b"   # secondary text: dark green-grey, ~10:1 on white (mo: grey was too light over Zoom)
SCOREBOARD = "Bahnschrift, 'DIN Alternate', 'Segoe UI', system-ui, sans-serif"   # ships with Windows: offline
CSS = """
/* PRD_demo_ui.md. Palette: deep court #123D2A, court #1E5B3E, line white, optic yellow #D8F03C, ink #0F2018,
   paper #F2F5F0. Bahnschrift (Windows system font, offline) condensed for the scoreboard parts; Segoe UI body. */
.gradio-container {--text-sm: 16px; --text-md: 19px; --text-lg: 21px; --text-xl: 26px; --text-xxl: 32px;
                   font-size: 20px; max-width: 1500px !important;}
body, gradio-app, .gradio-container {background-color: #F2F5F0 !important;
  background-image: repeating-linear-gradient(45deg, rgba(30,91,62,.06) 0 2px, transparent 2px 28px),
                    repeating-linear-gradient(-45deg, rgba(30,91,62,.06) 0 2px, transparent 2px 28px) !important;}
.sb {font-family: Bahnschrift, 'DIN Alternate', 'Segoe UI', system-ui, sans-serif;}

/* header: a scoreboard on the court, optic-yellow baseline with the centre mark */
.ss-header {position: relative; overflow: hidden; background: #123D2A; border-radius: 14px;
            padding: 24px 34px 34px; margin-bottom: 4px; box-shadow: inset 0 -8px 0 #D8F03C;}
.ss-header::before {content: ""; position: absolute; right: 0; top: 50%; width: 34%; height: 3px;
                    background: rgba(255,255,255,.22);}
.ss-header {background-image: linear-gradient(rgba(255,255,255,.22), rgba(255,255,255,.22)) !important;
            background-size: 3px 50% !important; background-position: 83% 100% !important;
            background-repeat: no-repeat !important;}
.ss-header::after {content: ""; position: absolute; left: 50%; bottom: 8px; width: 5px; height: 16px;
                   background: #FFFFFF; transform: translateX(-50%);}
.ss-title {font-family: Bahnschrift, 'DIN Alternate', 'Segoe UI', sans-serif; font-stretch: 75%;
           font-variation-settings: 'wdth' 75, 'wght' 700; font-weight: 700; font-size: 56px; line-height: 1;
           color: #FFFFFF !important; display: flex; align-items: center; gap: 16px; letter-spacing: .5px;}
.ss-title::before {content: ""; flex: none; width: 44px; height: 44px; background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><circle cx='16' cy='16' r='14.5' fill='%23D8F03C' stroke='%23123D2A' stroke-width='1.5'/><path d='M5.5 6.5c5 4.2 5 14.8 0 19M26.5 6.5c-5 4.2-5 14.8 0 19' fill='none' stroke='white' stroke-width='2.2'/></svg>") center/contain no-repeat;}
.ss-sub {color: #FFFFFF !important; font-size: 20px; margin-top: 12px; max-width: 72ch; opacity: .93;}

/* one tab bar */
.ss-tabs button[role="tab"] {font-family: Bahnschrift, 'Segoe UI', sans-serif; font-stretch: 85%;
  font-variation-settings: 'wdth' 85, 'wght' 600; font-size: 25px !important; color: #1E5B3E !important;
  padding: 10px 26px !important; background: transparent !important; border: none !important;}
.ss-tabs button[role="tab"][aria-selected="true"], .ss-tabs button[role="tab"].selected {color: #0F2018 !important;
  box-shadow: inset 0 -5px 0 #D8F03C !important;}

/* clip picker: chips with a tennis ball as the selector */
.pick-card {background: #FFFFFF; border: 1px solid #D5DED6; border-radius: 14px; padding: 6px 14px 12px;}
.ball-picker, .pick-card .form {background: transparent !important; border: none !important; box-shadow: none !important;}
.ball-picker [data-testid="block-info"] {font-family: Bahnschrift, 'Segoe UI', sans-serif; font-size: 18px;
  font-weight: 600; color: #34463b; margin-bottom: 6px;}
.ball-picker .wrap {display: grid !important; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px;}
.ball-picker label {font-family: Bahnschrift, 'Segoe UI', sans-serif; font-stretch: 90%;
  font-variation-settings: 'wdth' 90, 'wght' 500; font-size: 20px !important; color: #0F2018 !important;
  background: #FFFFFF !important; border: 1.5px solid #CFDCD1 !important; border-radius: 999px !important;
  padding: 9px 18px 9px 10px !important; box-shadow: none !important; cursor: pointer;}
.ball-picker label:hover {border-color: #1E5B3E !important;}
.ball-picker label.selected, .ball-picker label:has(input:checked) {background: #123D2A !important;
  color: #FFFFFF !important; border-color: #123D2A !important;}
.ball-picker input[type="radio"] {appearance: none; -webkit-appearance: none; flex: none; width: 30px !important;
  height: 30px !important; margin: 0 10px 0 0 !important; border: none !important; border-radius: 50% !important;
  box-shadow: none !important; background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><circle cx='16' cy='16' r='14.5' fill='%23E8EEE6' stroke='%23A9B8AC' stroke-width='1.5'/><path d='M5.5 6.5c5 4.2 5 14.8 0 19M26.5 6.5c-5 4.2-5 14.8 0 19' fill='none' stroke='%23C3CFC5' stroke-width='2.2'/></svg>") center/contain no-repeat !important;}
.ball-picker input[type="radio"]:checked {background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><circle cx='16' cy='16' r='14.5' fill='%23D8F03C' stroke='%23123D2A' stroke-width='1.5'/><path d='M5.5 6.5c5 4.2 5 14.8 0 19M26.5 6.5c-5 4.2-5 14.8 0 19' fill='none' stroke='white' stroke-width='2.2'/></svg>") center/contain no-repeat !important;}

/* answer: shown once, big */
.ss-answer {background: #FFFFFF; border: 1px solid #D5DED6; border-radius: 14px; padding: 4px 6px;}
.ss-answer h2.output-class, .ss-answer [data-testid="label-output-value"] {font-family: Bahnschrift, 'Segoe UI', sans-serif;
  font-stretch: 80%; font-variation-settings: 'wdth' 80, 'wght' 700; font-size: 46px !important; color: #0F2018 !important;}
.ans-strip {padding: 4px 12px 10px;}
.ans-strip .truth {font-size: 21px; margin: 6px 0;}
.ans-strip .badge {display: inline-block; background: #FFF1C2; color: #4a3000; border: 2px solid #E2B714;
  border-radius: 999px; padding: 3px 16px; font-family: Bahnschrift, 'Segoe UI', sans-serif; font-weight: 700;
  font-size: 20px; margin: 4px 0 6px;}
.empty {color: #34463b; font-size: 20px; padding: 16px 12px;}
.ss-answer dl.label, .ss-answer dl.label * {font-family: 'Segoe UI', system-ui, sans-serif !important; font-size: 19px !important;}
footer {display: none !important;}

/* coaching check: its own card */
.coach-card {background: #FFFFFF !important; border: 1px solid #D5DED6 !important; border-radius: 14px !important;
  overflow: hidden; padding: 0 !important; gap: 0 !important;}
.coach-head, .coach-head * {color: #FFFFFF !important;}
.coach-head {background: #123D2A; padding: 12px 22px 14px; box-shadow: inset 0 -4px 0 #D8F03C;
  font-family: Bahnschrift, 'Segoe UI', sans-serif; font-stretch: 85%; font-variation-settings: 'wdth' 85, 'wght' 600;
  font-size: 25px;}
.coach-head .sub {font-family: 'Segoe UI', system-ui, sans-serif; font-stretch: 100%; font-variation-settings: normal;
  font-weight: 400; font-size: 18px; opacity: .9; margin-left: 14px;}
.coach-body {padding: 6px 18px 14px !important;}
.coach h3 {display: none;}
.still-cap {font-size: 17px; color: #34463b; margin-top: 6px; line-height: 1.35;}

/* coaching panel internals (classes from strokesense.demo.pipeline.coach_html, unchanged) */
.coach p {margin: 6px 0;}
.coach .big {font-size: 23px; margin: 6px 0;}
.coach .num {font-family: Bahnschrift, 'Segoe UI', sans-serif; font-size: 30px; font-weight: 600;}
.ok {color: #1f7a3a; font-weight: 700;}  .bad {color: #b3261e; font-weight: 700;}  .mid {color: #0F2018;}
.gauge {position: relative; height: 24px; background: #24553f; border-radius: 12px; margin: 42px 0 4px 0; max-width: 520px;}
.gfill {height: 24px; background: #2f6b4f; border-radius: 12px;}
.gball {position: absolute; top: -6px; width: 34px; height: 34px; margin-left: -17px; border-radius: 50%;
        background: radial-gradient(circle at 35% 32%, #f4ff9a, #D8F03C 55%, #aac21c); border: 2px solid #0F2018;}
.gball::after {content: ""; position: absolute; top: 3px; bottom: 3px; left: -9px; width: 22px; border-radius: 50%;
               border-right: 2px solid #FFFFFF;}
.gtick {position: absolute; top: 0; height: 24px; border-left: 3px solid #FFFFFF;}
.gtick span {position: absolute; top: 30px; left: -22px; width: 48px; text-align: center; font-size: 16px;
             font-weight: 600; color: #0F2018;}
.gmark {position: absolute; top: -26px; width: 0; height: 26px; border-left: 3px dashed #0F2018;}
.gmark span {position: absolute; top: -22px; left: -7px; font-size: 17px; font-weight: 700; color: #0F2018;}
.gscale {display: flex; justify-content: space-between; max-width: 520px; font-size: 16px; color: #34463b; margin-top: 26px;}
.style {font-size: 19px; color: #0F2018; padding: 4px 4px;}
.muted {color: #34463b; font-size: 17px;}
.caution {display: block; color: #7a2e0e; background: #fff4d6; border-left: 5px solid #E2B714;
          padding: 6px 10px; border-radius: 4px; font-size: 18px; margin: 6px 0;}
.tip {font-size: 17px; color: #34463b;}
"""


def tennis_theme():
    """Court green replaces Gradio's orange accent; system fonts only (no Google Fonts fetch: stays offline)."""
    return gr.themes.Default(primary_hue=gr.themes.colors.green, text_size="lg",
                             font=["Segoe UI", "system-ui", "-apple-system", "Helvetica Neue", "Arial", "sans-serif"],
                             font_mono=["Consolas", "monospace"]).set(
        color_accent=COURT, color_accent_soft="#dfeee3", loader_color=COURT,
        button_primary_background_fill=COURT, button_primary_background_fill_hover=COURT_DARK,
        button_primary_text_color=LINE, checkbox_background_color_selected=COURT,
        checkbox_border_color_selected=COURT, block_background_fill="#ffffff", block_border_color="#cfdcd1",
        body_text_color=INK, body_text_color_subdued=INK_SOFT, block_title_text_color=INK,
        block_label_text_color=INK_SOFT, block_info_text_color=INK_SOFT)
# Always render in the light theme: dark panels lose contrast in Zoom's compressed screen share, and the
# "How it works" figures have white backgrounds.
FORCE_LIGHT = """() => { const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }"""


def low_conf_stats(thr: float = LOW_CONF) -> dict | None:
    """How often the ensemble is right on the court clips (non-fault) when its top answer is below thr,
    and the median top answer — read from the final run's court predictions so the warning can't drift."""
    f = RUN / "results" / "court" / "preds_court_final.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d.condition != "fault"]
    top = d[[c for c in d.columns if c.startswith("p_") and c != "p_true"]].max(axis=1)
    low, high = d[top < thr], d[top >= thr]
    return {"thr": thr, "n_low": int(len(low)), "n": int(len(d)), "acc_low": float((low.pred == low.stroke).mean()),
            "acc_high": float((high.pred == high.stroke).mean()), "median_top": float(top.median())}


# ---------- upload reading: only the chosen window (one swing), decoded once

def read_window(path: str, start_s: float | None, end_s: float | None, max_frames: int = MAX_FRAMES):
    """Decode frames from start_s to end_s (seconds; None = clip start / end), at most max_frames.
    OpenCV applies the phone's rotation tag, like the extraction did."""
    import cv2

    from strokesense.pose.extract import Video
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise gr.Error("Can't open this video file. Try an .mp4 or .mov straight from the phone.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i0 = int(round(max(start_s or 0.0, 0.0) * fps))
    i1 = int(round(end_s * fps)) if end_s else None
    frames, i, truncated = [], 0, False
    while True:
        ok, f = cap.read()
        if not ok or (i1 is not None and i >= i1):
            break
        if i >= i0:
            if len(frames) >= max_frames:
                truncated = True
                break
            frames.append(f)
        i += 1
    cap.release()
    if not frames:
        raise gr.Error("No frames between Start and End: check the times (seconds).")
    h, w = frames[0].shape[:2]
    return Video(frames, float(fps), w, h), truncated


# ---------- analysis (shared by gallery precompute and upload)

def analyse(key: str, pose_fn, frames, fps: float, encoder, out_dir: Path, *, panel_stroke: str | None,
            contact64: int | None, contact_note: str, vit_kp=None, truth: str | None = None,
            t0: float | None = None) -> dict:
    """panel_stroke: stroke that picks the coaching check (true stroke for gallery clips, predicted for uploads).
    contact64: contact on the 64-frame grid (annotated for gallery; None = derive D2 here, for uploads)."""
    t0 = t0 or time.perf_counter()
    res = predict(key, pose_fn=pose_fn, encoder=encoder)  # raises ValueError if no body found
    top = res.top_strokes(3)
    pred = top[0][0]
    stroke = panel_stroke or pred
    contact_ok = True
    reviewed_frame = None
    if contact64 is None:  # upload: a user-confirmed contact if one is on file, else D2 shifted earlier
        ann_path = ROOT / "data" / "upload_contact_annotations.json"
        annotations = json.loads(ann_path.read_text()) if ann_path.exists() else {}
        fingerprint = hashlib.sha256(res.keypoints.tobytes()).hexdigest()
        n_raw, n64 = len(res.keypoints), len(res.model_input)
        if fingerprint in annotations:
            reviewed_frame = int(annotations[fingerprint]["frame_raw"])
            contact64 = int(round(reviewed_frame * (n64 - 1) / max(n_raw - 1, 1)))
            contact_note = contact_note.replace("contact from the pose (D2, shifted 1.7 frames earlier)",
                                                "contact confirmed by the user")
        else:
            conf64 = racket_conf64(res.keypoints, False)
            contact64 = int(np.clip(round(float(d2(res.model_input, conf64)) - D2_SHIFT), 0, n64 - 1))
            contact_ok = contact_confidence(conf64, contact64) >= CONF_MIN
    coach = coach_values(stroke, res.model_input, res.keypoints, contact64, contact_ok)
    out_dir.mkdir(parents=True, exist_ok=True)
    codec = write_overlay(frames, res.keypoints, fps, out_dir / "overlay.mp4")
    still = None
    f = coach.get("frame_raw", -1)
    if f is not None and 0 <= f < min(len(frames), len(res.keypoints)):
        still = str(coach_still(frames[f], res.keypoints[f], out_dir / "coach.png").name)
    n = int(res.keypoints.shape[0])
    rec = {"cache_version": CACHE_VERSION, "key": key, "truth": truth, "pred": pred, "top": top,
           "stroke_probs": res.stroke_probs, "skill": res.skill_score, "filled_frac": res.filled_frac,
           "agreement": agreement(res.keypoints, vit_kp), "n_frames": n, "fps": fps,
           "duration_s": n / fps if fps else None, "codec": codec, "coach": coach, "coach_still": still,
           "reviewed_contact_frame": reviewed_frame, "still_frame_raw": f, "contact64": int(contact64), "contact_note": contact_note,
           "seconds": round(time.perf_counter() - t0, 2)}
    (out_dir / "result.json").write_text(json.dumps(rec, indent=2, default=float))
    return rec


CHECK_NAME = {"turn": "Shoulder turn", "serve": "Serve contact"}
STILL_CAPTION = {
    "turn": ("<b>Measured frame:</b> the deepest shoulder turn before contact, where the angle was taken. "
             "Orange = the player's right side, blue = left: check the angle by eye."),
    "serve": ("<b>Measured frame:</b> the highest, most-extended arm point (serve contact), where the elbow and arm "
              "angles were taken. Orange = the player's right side, blue = left."),
}
N_OUT = 9   # overlay, answer strip, top-3, coaching header, coaching panel, still, still caption, style, pose quality


def outputs(rec: dict, out_dir: Path, source: str, thetis_ref: dict | None = None, lc: dict | None = None):
    """Same logic and wording as demo_final.outputs(); arranged as: the top-3 box carries the answer (shown once),
    a strip under it (true stroke, uncertain badge and sentence, frames), the coaching card header, panel and still."""
    pred = PRETTY[rec["pred"]]
    top1 = float(rec["top"][0][1])
    lines = []
    if top1 < LOW_CONF:
        lines.append(f"<div class='badge'>Uncertain stroke. Top guess: {pred}</div>")
    if rec.get("truth"):
        ok = rec["truth"] == rec["pred"]
        lines.append(f"<div class='truth'>True stroke: <b>{PRETTY[rec['truth']]}</b> "
                     f"<span class='{'ok' if ok else 'bad'}'>{'✓ correct' if ok else '✗ missed'}</span></div>")
    if rec.get("duration_s") and rec["duration_s"] > LONG_CLIP_S:
        lines.append(f"<div class='caution'>⚠ {rec['duration_s']:.1f} s clip: the model squeezes the whole clip into one "
                     "swing (64 frames). Trim to a single swing for a fair result.</div>")
    caution = ""
    if lc and top1 < lc["thr"]:
        why = ("Often the camera angle differs from the training data (front camera, chest height), or the swing is unusual."
               if source == "upload" else
               "This clip was filmed like the training data, so the swing itself is the likely cause.")
        lines.append(f"<div class='caution'>⚠ Uncertain ({100 * top1:.0f}%, below the measured cut-off of "
                     f"{100 * lc['thr']:.0f}%). On our court clips the model is right only about {round(10 * lc['acc_low'])} "
                     f"times in 10 at this level, against {round(10 * lc['acc_high'])} in 10 above it. {why}</div>")
        if source == "upload":
            caution = (f"The stroke is uncertain: this check assumes the top guess ({pred}) is right. "
                       "It also assumes a front camera at chest height. Read the numbers with caution.")
    when = "precomputed" if source == "gallery" else f"analysed in {rec['seconds']:.1f} s"
    lines.append(f"<div class='muted'>{when} · {rec['n_frames']} frames at {rec['fps']:.0f} fps</div>")
    answer = "<div class='ans-strip'>" + "".join(lines) + "</div>"

    c = rec["coach"]
    kind = c.get("kind")
    checked = PRETTY.get(c.get("stroke"), pred)
    who = (f"picked from the true stroke ({checked})" if source == "gallery" and rec.get("truth")
           else f"picked from the top guess ({checked})")
    name = CHECK_NAME.get(kind, "No validated check for this stroke")
    coach_head = f"<div class='coach-head'>Coaching check · {name}<span class='sub'>{who}</span></div>"
    coach = coach_html(c, rec.get("contact_note", ""), (thetis_ref or {}).get(c.get("stroke")), caution)
    still = str(out_dir / rec["coach_still"]) if rec.get("coach_still") else None
    cap = f"<div class='still-cap'>{STILL_CAPTION[kind]}</div>" if still and kind in STILL_CAPTION else ""
    s = rec["skill"]
    style = (f"<div class='style'><b>Style match to THETIS experts (not a quality score):</b> {s:.2f} "
             f"<span class='muted'>(0–1, learned from per-player labels)</span></div>")
    q = f"**Pose quality:** {100 * rec['filled_frac']:.1f}% of keypoints gap-filled"
    if rec.get("agreement") is not None:
        q += f" · RTMPose–ViTPose agreement {rec['agreement']:.2f}"
    if rec["filled_frac"] > FILLED_WARN:
        q += "  \n⚠ Many keypoints missing: is the whole body, head to ankles, in frame?"
    q += "  \n<span class='muted'>Agreement only moderately tracks true pose error (ρ ≈ 0.3).</span>"
    probs = {PRETTY[k]: float(v) for k, v in rec["stroke_probs"].items()}
    return (str(out_dir / "overlay.mp4"), answer, probs, coach_head, coach, still, cap, style, q)


# ---------- "How it works" tab: numbers read from the result files, so the tab can't drift from the notebook

FIGURES = [
    ("fig_stress_final.png", "Filming conditions (final model): accuracy on the 266 court clips as side angle, camera "
                             "height, tilt, untrimmed time, pose noise and frame rate change. Filmed from behind "
                             "fails, and the model flags it as uncertain."),
    ("fig_a1_randomisation.png", "Can a heatmap be trusted? Integrated gradients barely changes when the model is "
                                 "randomised (fails the check); occlusion does (passes). Even the trusted map points "
                                 "at the acted fault in only 5 of 18 cases."),
    ("fig_a3_fewshot.png", "A few labelled court swings per stroke from one player improve the model on the other "
                           "player (+3 to +6 points; all of them: +7)."),
]


def how_it_works_md() -> str:
    jr = lambda f: json.loads((RUN / "results" / f).read_text())   # noqa: E731  final run
    jo = lambda f: json.loads((ROOT / "results" / "v1_v2" / f).read_text())  # noqa: E731  locked v1/v2 record
    ab, cal = jr("lab/ablation_decision.json"), jr("lab/calibration.json")
    cf, sv, ig, a1 = jr("court/court_final.json"), jr("lab/style_variance.json"), jr("lab/ig_sanity.json"), jr("addendum/a1.json")
    co, a2 = jr("coach/coach_final.json"), jr("addendum/a2.json")
    v1b, v2b = jo("run3_court_rtmpose.json")["by_condition"]["ball"]["acc"], jo("run3_court_rtmpose_v2.json")["by_condition"]["ball"]["acc"]
    rf = jo("run1_baseline_rtmpose.json")["summary"]["acc"]["mean"]
    pck = jo("gold_scores.json")["pck"]["rtmpose"]
    th = pd.read_csv(ROOT / "data" / "manifest_thetis.csv")
    ct = pd.read_csv(MANIFEST)
    ct = ct[ct.status == "good"]
    c = cf["by_condition"]
    b, sh, fa = c["ball"], c["shadow"], c["fault"]
    u = cf["calibration_and_uncertain_flag"]
    nb = u["normal"]
    br, tb = co["blind_review"], co["expert_comparison"]["test_B"]
    aucs = [v["auc"] for k, v in tb.items() if not v.get("exploratory")]
    fl = a1["A1_3_fault_localisation"]
    return f"""
## How it works

**Data.** THETIS (lab): {len(th):,} clips, {th.subject.nunique()} players ({int((th.groupby('subject').skill.first() == 1).sum())} experts),
12 strokes, indoor, **no ball**. Court: {len(ct)} clips of 2 players (P1 pro, P2 semi-pro), filmed for this project
and **never used for training**.

**Model.** Video → 2D pose (RTMPose, 17 joints per frame) → swing normalised (centred on the hips, scaled by the torso,
resampled to 64 frames) → temporal 1D-CNN with two heads: stroke type (12 classes) and expert-likeness.
5 training seeds, averaged (single models are unstable on court). Trained with filming augmentation chosen from how
players actually film: phone tilt, side angle or low camera, untrimmed clips.

**This is the final run.** The whole pipeline was rebuilt from scratch, with every choice written down and locked before
any court clip was scored: contact marked by hand, 5 seeds, a measured "uncertain" cut-off, trust checks on heatmaps.
v1 and v2 are the earlier versions, kept as the record.

**Evaluation (no leakage).** Cross-validation split **by player**, so nobody is in both training and test.
Lab accuracy {ab['summaries']['A_hip']['acc']['mean']:.3f} per model, {cal['ensemble_5']['raw']['acc']:.3f} for the
5-model ensemble (v1 random-forest baseline {rf:.3f}).

**Lab → court (the research question).**
- Real-ball court accuracy **{b['acc']:.3f}** [95% CI {b['acc_ci95'][0]:.3f}–{b['acc_ci95'][1]:.3f}], shadow {sh['acc']:.3f}.
  Earlier versions: v1 {v1b:.3f}, v2 {v2b:.3f}. v2's augmentation was chosen after seeing v1 fail on these same clips,
  so the final run is the only version fixed before it saw the court.
- Serves and other strokes are never confused: {cf['family_errors_serve_vs_other']} errors in {nb['n']} normal clips.
- Acted faults {fa['acc']:.2f}: accuracy falls on unusual motion.
- Is pose to blame where it fails? A hand-labelled gold set says no: pose is **more** accurate on court
  (PCK {pck['court']:.2f}) than on THETIS ({pck['thetis']:.2f}). What helps is court data: fine-tuning on one player's
  labelled swings lifts the other player by {100 * a2['ball_gain_mean']:.1f} points.

**"Uncertain".** Below {100 * u['cutoff']:.0f}% top confidence, a cut-off measured on THETIS before any court clip was
scored. On court it flags {100 * nb['share_flagged']:.0f}% of clips: those are right {100 * nb['acc_flagged']:.0f}% of
the time, against {100 * nb['acc_unflagged']:.0f}% for the rest.

**What the network can't do.** The expert-likeness score was learned from one label per player, so it means "resembles
the THETIS experts' style" and tracks the player more than the shot (intraclass correlation {sv['icc_all']:.2f}). It is
not shot quality. Heatmaps don't explain faults: integrated gradients failed a trust check (randomising the model barely
changed it), and a heatmap that passes points at the acted fault in only {fl['hits']}/{fl['n_cases']} cases.

**What a coach adds.** Coach-defined checks (shoulder turn; serve arm straight and up) agree with P2's blind review
(turn r = {br['turn_new_values']['pearson']:.2f}, serve elbow r = {br['serve_elbow_unchanged']['pearson']:.2f}) and
separate the acted faults from normal swings (AUC {min(aucs):.2f}–{max(aucs):.2f}). Exploratory: 2 players, 1 front camera.
"""


# ---------- app

def port_in_use(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--from-cache", action="store_true", help="fallback: gallery from disk, load no models")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--stub", action="store_true", help="stub encoder, no pose models (UI work only)")
    ap.add_argument("--no-vitpose", action="store_true", help="skip ViTPose on uploads (no agreement)")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if port_in_use(args.port):  # checked before loading any model, so the message comes in a second
        raise SystemExit(
            f"Port {args.port} is already in use - most likely an earlier StrokeSense window is still running.\n"
            f"Open it at http://127.0.0.1:{args.port}, or stop it first (PowerShell):\n"
            f"  $p = (Get-NetTCPConnection -LocalPort {args.port} -State Listen).OwningProcess; "
            f"Get-Process -Id $p; Stop-Process -Id $p\n"
            f"or start this one on another port: python scripts\\demo_final.py --port 7866")
    cache = RUN / "results" / ("demo_cache_stub" if args.stub else "demo_cache_final")

    encoder, pose = None, None
    if args.stub:
        encoder = stub_encoder
        print("STUB encoder: stroke and style results are random placeholders (coaching checks are real)")
    elif not args.from_cache:
        import torch  # also loads the CUDA DLLs onnxruntime-gpu needs on Windows (see extract_pose.py)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        from strokesense.demo.ensemble import EnsembleEncoder
        paths = sorted(MODELS.glob("encoder_s*.pt"))
        expected = {m["file"]: m["md5"] for m in json.loads((RUN / "results" / "final" / "train_final.json").read_text())["models"]}
        if [p.name for p in paths] != sorted(expected):
            raise SystemExit(f"expected the 5 final models {sorted(expected)} in {MODELS}, found {[p.name for p in paths]}")
        for p in paths:
            if hashlib.md5(p.read_bytes()).hexdigest() != expected[p.name]:
                raise SystemExit(f"{p.name} does not match its md5 in results/final/train_final.json: refusing to run")
        encoder = EnsembleEncoder(paths, device=device, attribution=False)
        print(f"encoder: {len(encoder.models)}-model ensemble on {device}: {[p.name for p in encoder.paths]}")
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        from strokesense.pose.extract import TopDown
        pose = TopDown(["rtmpose"] + ([] if args.no_vitpose else ["vitpose"]), device=device)
        for name, provs in pose.providers().items():
            print(f"  pose {name:8s} runs on {provs[0] if provs else 'none'}")

    # gallery: compute once (or load from disk) so clicking a clip is instant
    man = pd.read_csv(MANIFEST).set_index("clip_id")
    contacts = pd.read_csv(RUN / "data" / "contact_clean.csv").set_index("clip_id")  # mo's blind hand marks
    gallery: dict[str, tuple[dict, Path]] = {}
    for cid, label in GALLERY:
        out_dir = cache / cid.replace("/", "_")
        f = out_dir / "result.json"
        cached = json.loads(f.read_text()) if f.exists() else None
        if cached and cached.get("cache_version") == CACHE_VERSION and not args.rebuild_cache:
            gallery[label] = (cached, out_dir)
        elif encoder is not None:
            video = read_video(ROOT / "data" / man.loc[cid, "path"])
            truth = man.loc[cid, "stroke"]
            note = "Contact: marked by the coach, blind to the sound and the fault label."
            rec = analyse(cid, cached_pose_fn(KP), video.frames, video.fps or 30.0, encoder, out_dir,
                          panel_stroke=truth, contact64=int(round(float(contacts.loc[cid, "c64"]))),
                          contact_note=note + " Check from the true stroke.",
                          vit_kp=cached_keypoints(KP, cid, "vitpose"), truth=truth)
            gallery[label] = (rec, out_dir)
            c = rec["coach"]
            summary = (f"turn {c['turn_deg']:.1f}°" if "turn_deg" in c else
                       f"elbow {c['elbow_deg']:.1f}°, arm {c['arm_from_vertical']:.1f}°" if "elbow_deg" in c
                       else c["kind"])
            print(f"  gallery {cid}: {rec['pred']} (true {rec['truth']}), {summary} -> {c.get('text', '')}, "
                  f"{rec['seconds']:.1f} s")
        else:
            print(f"  WARNING: no current cached result for {cid}; run once without --from-cache")
    if not gallery:
        raise SystemExit("no gallery results: run without --from-cache first")
    cm_path = RUN / "results" / "coach" / "coach_measures_final.csv"
    ref = thetis_reference(cm_path) if cm_path.exists() else {}
    lc = low_conf_stats()

    if pose is not None:  # warm up CUDA so the first live upload is not the slow one
        cid0 = GALLERY[0][0]
        pose.run(read_video(ROOT / "data" / man.loc[cid0, "path"], max_frames=5))

    def on_upload(path, start_s, end_s):
        if not path:
            raise gr.Error("Upload a video first.")
        if pose is None or encoder is None or args.stub:
            raise gr.Error("Upload needs the pose models: restart without --from-cache / --stub.")
        if end_s and start_s and end_s <= start_s:
            raise gr.Error("End must be after Start.")
        t0 = time.perf_counter()
        video, truncated = read_window(path, start_s, end_s)
        fps = video.fps or 30.0
        po = pose.run(video)
        out_dir = cache / "uploads" / time.strftime("%Y%m%d-%H%M%S")
        try:
            rec = analyse(Path(path).name, lambda _: (po["rtmpose"]["kp"], fps), video.frames, fps, encoder,
                          out_dir, panel_stroke=None, contact64=None,
                          contact_note="Upload: contact from the pose (D2, shifted 1.7 frames earlier); "
                                       "check from the predicted stroke.",
                          vit_kp=po.get("vitpose", {}).get("kp"), t0=t0)
        except ValueError:
            raise gr.Error("No full body found. Film the player head to ankles, one swing per clip.")
        # keypoints only (no video) for diagnosis: python scripts\upload_diag.py <this folder>
        np.savez_compressed(out_dir / "kp.npz", kp=po["rtmpose"]["kp"], fps=fps, name=Path(path).name,
                            start_s=float(start_s or 0.0), end_s=float(end_s or 0.0))
        if truncated:
            gr.Warning(f"Only {MAX_FRAMES} frames ({MAX_FRAMES / fps:.1f} s) were used: set Start/End around one swing.")
        print(f"  upload {Path(path).name}: {rec['pred']}, coach {rec['coach'].get('text', rec['coach']['kind'])}, "
              f"{rec['seconds']:.1f} s")
        return outputs(rec, out_dir, "upload", ref, lc)

    upload_note = ("Film from the front at chest height, about 3 m away, whole body in frame (right-handed player). "
                   "Set Start/End around one swing (about 1.5–3 s)."
                   if pose is not None else "**Upload is off** in this mode (no pose models loaded).")
    normal = [lab for cid, lab in GALLERY if cid not in ACTED_FAULTS and lab in gallery]
    faults = [lab for cid, lab in GALLERY if cid in ACTED_FAULTS and lab in gallery]

    EMPTY_UPLOAD = "Upload one swing and press Analyse."

    def answer_card(empty: str):
        with gr.Column(scale=5, elem_classes=["ss-answer"]):
            top3 = gr.Label(num_top_classes=3, label="Top-3 strokes")
            answer = gr.HTML(f"<div class='empty'>{empty}</div>")
        return top3, answer

    def coach_card():
        with gr.Column(elem_classes=["coach-card"], visible=False) as card:
            head = gr.HTML("<div class='coach-head'>Coaching check<span class='sub'>appears with a result</span></div>")
            with gr.Row(equal_height=False, elem_classes=["coach-body"]):
                with gr.Column(scale=3):
                    coach = gr.HTML()
                with gr.Column(scale=2):
                    still = gr.Image(label="Measured frame", show_label=False, buttons=["fullscreen"],
                                     interactive=False, height=440)
                    cap = gr.HTML()
        return card, head, coach, still, cap

    def extras():
        with gr.Column(visible=False) as box:
            style = gr.HTML()
            with gr.Accordion("More detail: pose quality and how the checks were validated", open=False):
                quality = gr.Markdown()
                gr.Markdown(f"<span class='muted'>{COACH_CAPTION}</span>")
        return box, style, quality

    with gr.Blocks(title="StrokeSense") as demo:
        gr.HTML("<div class='ss-header'><div class='ss-title'>StrokeSense</div><div class='ss-sub'>Stroke type "
                "from 2D pose, plus coach-defined checks. Trained on THETIS (lab) only: every court clip here is "
                "unseen data.</div></div>")
        with gr.Tabs(elem_classes=["ss-tabs"]):
            with gr.Tab("Court clips"):
                with gr.Column(elem_classes=["pick-card"]):
                    pick_n = gr.Radio(normal, label="Normal swings", value=None, elem_classes=["ball-picker"])
                    pick_f = gr.Radio(faults, label="Acted faults", value=None, elem_classes=["ball-picker"])
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        ov_c = gr.Video(label="Pose (RTMPose skeleton)", autoplay=True, loop=True, height=560,
                                        buttons=[], interactive=False)
                    top_c, ans_c = answer_card("Pick a clip above: the answer appears here.")
                card_c, head_c, coach_c, still_c, cap_c = coach_card()
                box_c, style_c, q_c = extras()
            with gr.Tab("Upload"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        up = gr.Video(sources=["upload"], label="Your video: one swing", height=480, buttons=[],
                                      include_audio=True,  # True: Gradio strips audio with a system
                                      interactive=pose is not None)  # ffmpeg otherwise (absent on Windows)
                        with gr.Row():
                            start = gr.Number(value=0, label="Start (s)", precision=2, minimum=0)
                            end = gr.Number(value=None, label="End (s), blank = end of clip", precision=2, minimum=0)
                        with gr.Row():
                            new = gr.Button("Choose a different video", variant="secondary", size="lg",
                                            interactive=pose is not None)
                            go = gr.Button("Analyse", variant="primary", size="lg", interactive=pose is not None)
                        gr.Markdown(upload_note, elem_classes=["tip"])
                    with gr.Column(scale=5):
                        ov_u = gr.Video(label="Pose (RTMPose skeleton)", autoplay=True, loop=True, height=480,
                                        buttons=[], interactive=False)
                with gr.Row():
                    top_u, ans_u = answer_card(EMPTY_UPLOAD)
                card_u, head_u, coach_u, still_u, cap_u = coach_card()
                box_u, style_u, q_u = extras()
            with gr.Tab("How it works"):
                try:
                    gr.Markdown(how_it_works_md())
                except (OSError, KeyError, ValueError) as e:  # a missing results file must not break the demo
                    gr.Markdown(f"_How-it-works numbers unavailable: {e}_")
                for fname, cap in FIGURES:
                    fp = RUN / "figures" / fname
                    if fp.exists():
                        gr.Image(str(fp), label=cap, interactive=False, show_label=True, buttons=["fullscreen"])
        outs_c = [ov_c, ans_c, top_c, head_c, coach_c, still_c, cap_c, style_c, q_c, card_c, box_c]
        outs_u = [ov_u, ans_u, top_u, head_u, coach_u, still_u, cap_u, style_u, q_u, card_u, box_u]
        shown = [gr.update(visible=True), gr.update(visible=True)]   # coaching card + details appear with a result

        def pick_from(label):
            """A pick in one row clears the other row (.input fires on user clicks only, so no loop)."""
            if not label:
                return [gr.update()] * (N_OUT + 3)
            rec, out_dir = gallery[label]
            return [*outputs(rec, out_dir, "gallery", ref, lc), *shown, gr.update(value=None)]

        pick_n.input(pick_from, inputs=pick_n, outputs=outs_c + [pick_f])
        pick_f.input(pick_from, inputs=pick_f, outputs=outs_c + [pick_n])
        go.click(lambda *a: [*on_upload(*a), *shown], inputs=[up, start, end], outputs=outs_u)

        def reset_upload():
            """Clear the video, the trim and the previous result, so the upload box is ready for the next clip."""
            return [None, 0, None, None, f"<div class='empty'>{EMPTY_UPLOAD}</div>", None,
                    gr.update(visible=False), gr.update(visible=False)]

        new.click(reset_upload, outputs=[up, start, end, ov_u, ans_u, top_u, card_u, box_u])

    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
                allowed_paths=[str(cache), str(RUN / "figures")], theme=tennis_theme(), css=CSS,
                js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
