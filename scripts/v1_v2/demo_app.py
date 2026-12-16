"""StrokeSense presentation demo (Thu Dec 3). Pick a court clip or upload a one-swing video:
skeleton overlay, top-3 strokes, coaching checks (expert-defined), style match, pose quality.

    python scripts/demo_app.py                  # http://127.0.0.1:7862, opens the browser
    python scripts/demo_app.py --rebuild-cache  # recompute the 8 gallery results
    python scripts/demo_app.py --from-cache     # FALLBACK: gallery from disk, no models loaded
    python scripts/demo_app.py --stub           # UI work without models (stub encoder, no upload)

Local only: binds 127.0.0.1, never a share link, Gradio analytics off. Raw video never leaves the laptop.
Stroke inference goes through strokesense.predict (the evaluation's path) with the 3-model RTMPose ensemble.
Coaching checks use strokesense.interpret.coach (same functions as scripts/coach_measures.py; tests/test_coach.py
keeps them equal). Contact: gallery = annotated contact (specs/DATA_FACTS.md s.4); uploads = D2, and the turn
check is skipped when the racket wrist is hidden around contact (confidence < 0.5).
Right-handed players only: the demo does not mirror. Port 7862 (7860 court labeller, 7861 gold labeller,
7863 clip review, 7864 coaching review).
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
from strokesense.interpret.contact import annotated_contacts, d2, racket_conf64
from strokesense.pose.extract import read_video
from strokesense.predict import predict, stub_encoder

ROOT = Path(__file__).resolve().parents[1]
KP = ROOT / "data" / "keypoints"
MANIFEST = ROOT / "data" / "manifest_court.csv"
PORT = 7862
LONG_CLIP_S = 5.0     # court clips are 0.5-3 s, THETIS ~4 s: longer means more than one swing
MAX_FRAMES = 240      # cap on decoded upload frames (8 s at 30 fps; ~1.5 GB of 1080p frames in RAM)
FILLED_WARN = 0.10
CONF_MIN = 0.5        # uploads: skip the turn check below this racket-wrist confidence around contact
CACHE_VERSION = 2     # bump when the result panel changes, so stale caches are recomputed
LOW_CONF = 0.30       # top-1 below this: warn (rare on front-camera court clips; see low_conf_stats)

# mo approved the first 6 on 11-25 and the last 2 on 11-29 (each shows a coaching check failing).
# Picked to illustrate, not typical of every stroke.
GALLERY = [
    ("court/1000014300", "P1 (pro) · flat forehand"),
    ("court/1000014395", "mo (semi-pro) · flat forehand"),
    ("court/1000014471", "mo · two-handed backhand"),
    ("court/1000014490", "mo · two-handed backhand, acted late contact"),
    ("court/1000014583", "P1 · flat serve"),
    ("court/1000014514", "mo · backhand slice"),
    ("court/1000014407", "mo · flat forehand, acted no unit turn"),
    ("court/1000014636", "mo · flat serve, acted too-low contact"),
]

# Tennis look, taken from the court in the footage: court green, white lines, ball yellow, chain-link fence.
# Texture lives in the frame (page + header); the panels that carry numbers stay plain for Zoom legibility.
COURT, COURT_DARK, LINE, BALL, INK, FAULT = "#2f6b4f", "#24553f", "#ffffff", "#d4ec3a", "#14261c", "#b3261e"
INK_SOFT = "#34463b"   # secondary text: dark green-grey, ~10:1 on white (mo: grey was too light over Zoom)
SCOREBOARD = "Bahnschrift, 'DIN Alternate', 'Segoe UI', system-ui, sans-serif"   # ships with Windows: offline
CSS = f"""
/* Legibility over Zoom: larger theme text sizes everywhere, fewer low-contrast lines. */
.gradio-container {{--text-sm: 16px; --text-md: 19px; --text-lg: 21px; --text-xl: 26px; --text-xxl: 32px;
                   font-size: 20px;}}
/* page: faint chain-link fence */
body, gradio-app, .gradio-container {{background-color: #edf2ed !important;
  background-image: repeating-linear-gradient(45deg, rgba(47,107,79,.08) 0 2px, transparent 2px 28px),
                    repeating-linear-gradient(-45deg, rgba(47,107,79,.08) 0 2px, transparent 2px 28px) !important;}}
/* header: court surface with the baseline and its centre mark */
.ss-header {{position: relative; background: {COURT}; color: {LINE}; border-radius: 10px;
             padding: 20px 28px 26px; border-bottom: 7px solid {LINE}; margin-bottom: 6px;}}
.ss-header::after {{content: ""; position: absolute; left: 50%; bottom: 0; width: 5px; height: 18px;
                   background: {LINE}; transform: translateX(-50%);}}
.ss-title {{font-family: {SCOREBOARD}; font-size: 44px; font-weight: 600; line-height: 1.1;}}
.ss-sub {{font-size: 20px; opacity: .95; margin-top: 6px; max-width: 72ch;}}
.coach h3 {{margin: 0 0 8px 0; font-size: 26px; font-family: {SCOREBOARD}; color: {INK};}}
.coach p {{margin: 6px 0;}}
.coach .big {{font-size: 23px; margin: 6px 0;}}
.coach .num {{font-family: {SCOREBOARD}; font-size: 28px; font-weight: 600;}}
.ok {{color: #1f7a3a; font-weight: 700;}}  .bad {{color: {FAULT}; font-weight: 700;}}  .mid {{color: {INK};}}
/* gauge: a strip of court, white court lines at 90/110, a tennis ball at the value */
.gauge {{position: relative; height: 24px; background: {COURT_DARK}; border-radius: 12px;
        margin: 42px 0 4px 0; max-width: 460px;}}
.gfill {{height: 24px; background: {COURT}; border-radius: 12px;}}
.gball {{position: absolute; top: -6px; width: 34px; height: 34px; margin-left: -17px; border-radius: 50%;
        background: radial-gradient(circle at 35% 32%, #f4ff9a, {BALL} 55%, #aac21c); border: 2px solid {INK};}}
.gball::after {{content: ""; position: absolute; top: 3px; bottom: 3px; left: -9px; width: 22px; border-radius: 50%;
               border-right: 2px solid {LINE};}}
.gtick {{position: absolute; top: 0; height: 24px; border-left: 3px solid {LINE};}}
.gtick span {{position: absolute; top: 30px; left: -22px; width: 48px; text-align: center; font-size: 16px;
             font-weight: 600; color: {INK};}}
.gmark {{position: absolute; top: -26px; width: 0; height: 26px; border-left: 3px dashed {INK};}}
.gmark span {{position: absolute; top: -22px; left: -7px; font-size: 17px; font-weight: 700; color: {INK};}}
.gscale {{display: flex; justify-content: space-between; max-width: 460px; font-size: 16px;
         color: {INK_SOFT}; margin-top: 26px;}}
.style {{font-size: 18px; color: var(--body-text-color);}}
.muted {{color: {INK_SOFT}; font-size: 17px;}}
.caution {{display: block; color: #7a2e0e; background: #fff4d6; border-left: 5px solid {BALL};
          padding: 6px 10px; border-radius: 4px; font-size: 18px; margin: 6px 0;}}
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
    and the median top answer — read from results/preds_court_rtmpose_v2.csv so the warning can't drift."""
    f = ROOT / "results" / "preds_court_rtmpose_v2.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d.condition != "fault"]
    top = d[[c for c in d.columns if c.startswith("p_") and c != "p_true"]].max(axis=1)
    low = d[top < thr]
    return {"thr": thr, "n_low": int(len(low)), "n": int(len(d)), "acc_low": float((low.pred == low.stroke).mean()),
            "median_top": float(top.median())}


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
    if contact64 is None:  # upload: D2 from the pose, skip the turn check if the wrist is hidden at contact
        conf64 = racket_conf64(res.keypoints, False)
        contact64 = int(d2(res.model_input, conf64))
        contact_ok = contact_confidence(conf64, contact64) >= CONF_MIN
    coach = coach_values(stroke, res.model_input, res.keypoints, contact64, contact_ok)
    out_dir.mkdir(parents=True, exist_ok=True)
    codec = write_overlay(frames, res.keypoints, fps, out_dir / "overlay.mp4")
    still = None
    f = coach.get("frame_raw", -1)
    reviewed_frame = None
    if panel_stroke is None and top[0][1] < LOW_CONF:
        # The coaching event depends on an uncertain class. Show the independent D2 estimate.
        f = round(contact64 * (len(res.keypoints) - 1) / (len(res.model_input) - 1))
        ann_path = ROOT / "data" / "upload_contact_annotations.json"
        annotations = json.loads(ann_path.read_text()) if ann_path.exists() else {}
        fingerprint = hashlib.sha256(res.keypoints.tobytes()).hexdigest()
        if fingerprint in annotations:
            reviewed_frame = annotations[fingerprint]["frame_raw"]
            f = reviewed_frame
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


def outputs(rec: dict, out_dir: Path, source: str, thetis_ref: dict | None = None, lc: dict | None = None):
    pred = PRETTY[rec["pred"]]
    if rec.get("truth"):
        ok = rec["truth"] == rec["pred"]
        head = (f"### Predicted: {pred}  \nTrue stroke: {PRETTY[rec['truth']]} "
                f"{'✓ correct' if ok else '✗ missed'}")
    else:
        head = f"### Predicted: {pred}"
    when = "precomputed" if source == "gallery" else f"analysed in {rec['seconds']:.1f} s"
    head += f"  \n<span class='muted'>{when} · {rec['n_frames']} frames at {rec['fps']:.0f} fps</span>"
    if rec.get("duration_s") and rec["duration_s"] > LONG_CLIP_S:
        head += (f"  \n⚠ {rec['duration_s']:.1f} s clip: the model squeezes the whole clip into one swing "
                 "(64 frames). Trim to a single swing for a fair result.")
    top1 = float(rec["top"][0][1])
    caution = ""
    if lc and top1 < lc["thr"]:
        why = ("Usually the camera angle differs from the training data: front camera, chest height."
               if source == "upload" else
               "This clip was filmed like the training data, so the swing itself (here an acted fault) is the likely cause.")
        head += (f"  \n<span class='caution'>⚠ The model isn't sure ({100 * top1:.0f}%). At this level it is right "
                 f"about {round(10 * lc['acc_low'])} times in 10 on our court clips (typical: {100 * lc['median_top']:.0f}%). "
                 f"{why}</span>")
        if source == "upload":
            caution = ("These checks assume a front camera at chest height. The model is unsure, so the camera angle "
                       "may differ: read the numbers with caution.")
    coach = coach_html(rec["coach"], rec.get("contact_note", ""), (thetis_ref or {}).get(rec["coach"].get("stroke")),
                       caution)
    still = str(out_dir / rec["coach_still"]) if rec.get("coach_still") else None
    if source == "upload" and top1 < LOW_CONF:
        head = head.replace("### Predicted:", "### Uncertain stroke. Top guess:", 1)
        coach = ("<p>Stroke-specific coaching needs a reliable stroke prediction. "
                 "See the candidate strokes above.</p>")
        if still and rec.get("still_frame_raw") is not None:
            seconds = rec["still_frame_raw"] / rec["fps"]
            label = "User-confirmed contact" if rec.get("reviewed_contact_frame") is not None else "Estimated contact"
            coach += f"<p>{label} at {seconds:.2f} s into the analysed window.</p>"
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
    return (str(out_dir / "overlay.mp4"), head, probs, coach, still, style, q)


# ---------- "How it works" tab: numbers read from the result files, so the tab can't drift from the notebook

FIGURES = [
    ("fig_lab_vs_court_per_class_v2.png", "Lab (THETIS, cross-validated by player) vs court accuracy, per stroke (model v2)."),
    ("fig_stress_v1_v2.png", "Filming conditions: v1 vs v2 accuracy on the 266 court clips as tilt, side angle and "
                             "untrimmed idle time grow (v2 trained with these augmentations; camera behind still fails)."),
    ("rq4_embedding.png", "The v1 model's learned representation: court swings land inside the matching THETIS "
                          "clusters (small domain gap)."),
    ("fig_expert_runs.png", "Transparent comparison with THETIS experts vs the network's heatmap, across three "
                            "contact definitions: the targeted coach measures hold, the generic map does not."),
]


def how_it_works_md() -> str:
    r = ROOT / "results"
    ld = lambda f: json.loads((r / f).read_text())  # noqa: E731
    lab, rf = ld("run2_encoder_rtmpose_v2.json")["summary"], ld("run1_baseline_rtmpose.json")["summary"]
    court = ld("run3_court_rtmpose_v2.json")["by_condition"]
    pck = ld("gold_scores.json")["pck"]["rtmpose"]
    ig = ld("rq4_attribution.json")["skill_head_summary"]
    ig_up, ig_n = sum(v["cases_up"] for v in ig.values()), sum(v["n_cases"] for v in ig.values())
    th = pd.read_csv(ROOT / "data" / "manifest_thetis.csv")
    ct = pd.read_csv(MANIFEST)
    ct = ct[ct.status == "good"]
    b, sh, fa = court["ball"], court["shadow"], court["fault"]
    return f"""
## How it works

**Data.** THETIS (lab): {len(th):,} clips, {th.subject.nunique()} players ({int((th.groupby('subject').skill.first() == 1).sum())} experts),
12 strokes, indoor, **no ball**. Court: {len(ct)} clips of 2 players (P1 pro, P2 semi-pro), filmed for this project
and **never used for training**.

**Model.** Video → 2D pose (RTMPose, 17 joints per frame) → swing normalised (centred on the hips, scaled by the torso,
resampled to 64 frames) → temporal 1D-CNN with two heads: stroke type (12 classes) and expert-likeness.
3 training seeds, averaged (single models were unstable on court). **v2:** trained with filming-condition augmentation (phone tilt, side angle, untrimmed idle time); adopted after passing bars fixed in advance.

**Evaluation (no leakage).** Cross-validation split **by player**, so nobody is in both training and test.
- Lab accuracy {lab['acc']['mean']:.3f} on 12 strokes (random-forest baseline {rf['acc']['mean']:.3f}); skill AUC {lab['skill_auc']['mean']:.3f}.

**Lab → court (the research question).**
- Real-ball court accuracy **{b['acc']:.3f}** [95% CI {b['acc_ci95'][0]:.3f}–{b['acc_ci95'][1]:.3f}], shadow {sh['acc']:.3f}: the transfer holds.
- Acted faults {fa['acc']:.2f}: accuracy falls on unusual motion.
- Is pose to blame where it fails? Hand-labelled gold set: pose is **more** accurate on court (PCK {pck['court']:.2f})
  than on THETIS ({pck['thetis']:.2f}) → not pose-limited.

**What the network can't do.** The expert-likeness score was learned from one label per player, so it means
"resembles the THETIS experts' style", not shot quality. The original v1 attribution heatmap pointed at the acted fault in only
{ig_up}/{ig_n} cases.

**What a coach adds.** Coach-defined checks (shoulder turn; serve arm straight and up) agree with P2's blind review
(32 frames: turn r = 0.97, serve elbow r = 0.94) and flag the acted faults. Exploratory: 2 players, 1 front camera.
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
            f"or start this one on another port: python scripts\\demo_app.py --port 7865")
    cache = ROOT / "results" / ("demo_cache_stub" if args.stub else "demo_cache_v2")

    encoder, pose = None, None
    if args.stub:
        encoder = stub_encoder
        print("STUB encoder: stroke and style results are random placeholders (coaching checks are real)")
    elif not args.from_cache:
        import torch  # also loads the CUDA DLLs onnxruntime-gpu needs on Windows (see extract_pose.py)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        from strokesense.demo.ensemble import EnsembleEncoder
        encoder = EnsembleEncoder.from_dir(ROOT / "models" / "v2", "rtmpose", device=device, attribution=False)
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
    contacts = annotated_contacts(ROOT / "results" / "contact_v2.csv").set_index("clip_id")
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
            src = contacts.loc[cid, "source"]
            note = {"manual": "Contact: marked by the coach.", "sound": "Contact: ball-strike sound.",
                    "D2": "Contact: from the pose (D2)."}.get(src, "")
            rec = analyse(cid, cached_pose_fn(KP), video.frames, video.fps or 30.0, encoder, out_dir,
                          panel_stroke=truth, contact64=int(contacts.loc[cid, "c64"]),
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
    cm_path = ROOT / "results" / "coach_measures.csv"
    ref = thetis_reference(cm_path) if cm_path.exists() else {}
    lc = low_conf_stats()

    if pose is not None:  # warm up CUDA so the first live upload is not the slow one
        cid0 = GALLERY[0][0]
        pose.run(read_video(ROOT / "data" / man.loc[cid0, "path"], max_frames=5))

    def on_pick(label):
        if not label:
            return [gr.update()] * 7
        rec, out_dir = gallery[label]
        return outputs(rec, out_dir, "gallery", ref, lc)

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
                          contact_note="Upload: contact from the pose (D2); check from the predicted stroke.",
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

    upload_note = ("**Film it like the training data:** camera in front of the player, at chest height, about 3 m "
                   "away, whole body (head to ankles) in frame; right-handed player.  \n"
                   "One swing at a time: if the video has more than one, set Start/End around a single swing "
                   "(about 1.5–3 s)."
                   if pose is not None else "**Upload is off** in this mode (no pose models loaded).")
    with gr.Blocks(title="StrokeSense v2") as demo:
        gr.HTML("<div class='ss-header'><div class='ss-title'>StrokeSense v2</div><div class='ss-sub'>Stroke type "
                "from 2D pose, plus coach-defined checks. Trained on THETIS (lab) only: every court clip here is "
                "unseen data.</div></div>")
        with gr.Tab("Demo"):
          with gr.Row(equal_height=False):
              with gr.Column(scale=4):
                  with gr.Tabs():
                      with gr.Tab("Court clips"):
                          pick = gr.Radio([lab for lab in gallery], label="Pick a clip", value=None)
                      with gr.Tab("Upload"):
                          gr.Markdown(upload_note)
                          up = gr.Video(sources=["upload"], label="Video file", height=240, buttons=[],
                                        include_audio=True,  # True: Gradio strips audio with a system
                                          interactive=pose is not None)  # ffmpeg otherwise (absent on Windows)
                          with gr.Row():
                              start = gr.Number(value=0, label="Start (s)", precision=2, minimum=0)
                              end = gr.Number(value=None, label="End (s), blank = end of clip", precision=2,
                                              minimum=0)
                          go = gr.Button("Analyse", variant="primary", interactive=pose is not None)
                  overlay = gr.Video(label="Pose (RTMPose skeleton)", autoplay=True, loop=True, height=560, buttons=[],
                                     interactive=False)
              with gr.Column(scale=5):
                  head = gr.Markdown("### Pick a court clip or upload one swing")
                  top3 = gr.Label(num_top_classes=3, label="Top-3 strokes")
                  with gr.Row(equal_height=False):
                      with gr.Column(scale=3):
                          coach = gr.HTML()
                      with gr.Column(scale=2):
                          still = gr.Image(label="Measured frame: orange = right", buttons=["fullscreen"],
                                           interactive=False, height=300)
                  gr.Markdown(f"<span class='muted'>{COACH_CAPTION}</span>")
                  style = gr.HTML()
                  quality = gr.Markdown()
        with gr.Tab("How it works"):
            try:
                gr.Markdown(how_it_works_md())
            except (OSError, KeyError, ValueError) as e:  # a missing results file must not break the demo
                gr.Markdown(f"_How-it-works numbers unavailable: {e}_")
            for fname, cap in FIGURES:
                fp = ROOT / "figures" / fname
                if fp.exists():
                    gr.Image(str(fp), label=cap, interactive=False, show_label=True, buttons=["fullscreen"])
        outs = [overlay, head, top3, coach, still, style, quality]
        pick.change(on_pick, inputs=pick, outputs=outs)
        go.click(on_upload, inputs=[up, start, end], outputs=outs)

    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
                allowed_paths=[str(cache), str(ROOT / "figures")], theme=tennis_theme(), css=CSS,
                js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
