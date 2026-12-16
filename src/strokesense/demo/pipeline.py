"""Demo plumbing around strokesense.predict: pose sources, skeleton overlay video, attribution
heatmap, pose-quality numbers. No model logic lives here; inference always goes through predict().
"""
from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from strokesense.constants import STROKES
from strokesense.interpret.coach import (ARM_TOO_SIDEWAYS, ELBOW_TOO_BENT, TURN_BACK, TURN_SIDE_ON, panel_kind,
                                         serve_contact_raw, serve_verdict, turn_deg, turn_verdict)
from strokesense.pose.extract import load_npz
from strokesense.quality.metrics import clip_quality, disagreement
from strokesense.viz import BLUE_RAMP, INK, INK2, draw_sided, draw_skeleton

PRETTY = {"backhand": "One-handed backhand", "backhand2h": "Two-handed backhand",
          "bslice": "Backhand slice", "bvolley": "Backhand volley", "foreflat": "Flat forehand",
          "foreopen": "Open-stance forehand", "fslice": "Forehand slice", "fvolley": "Forehand volley",
          "serflat": "Flat serve", "serkick": "Kick serve", "serslice": "Slice serve", "smash": "Smash"}
assert set(PRETTY) == set(STROKES)

# Orange with a dark outline: render_overlay.py's RTMPose green disappears on a green court over Zoom.
SKELETON_BGR = (48, 114, 244)   # #f47230
OUTLINE_BGR = (25, 25, 25)


# ---------- pose sources (all return what predict's pose_fn must: kp[T,17,3] pixels, fps)

def cached_pose_fn(kp_root: str | Path, estimator: str = "rtmpose") -> Callable:
    """Gallery clips: the keypoints extracted for evaluation, so the demo shows exactly what
    eval_court.py scored. Called with a clip_id such as 'court/1000014300'."""
    def fn(clip_id: str):
        z = load_npz(Path(kp_root) / estimator / f"{clip_id}.npz")
        return z["kp"], float(z["fps"]) or 30.0
    return fn


def cached_keypoints(kp_root: str | Path, clip_id: str, estimator: str) -> np.ndarray | None:
    p = Path(kp_root) / estimator / f"{clip_id}.npz"
    return load_npz(p)["kp"] if p.exists() else None


# ---------- pose quality

def agreement(kp_a: np.ndarray | None, kp_b: np.ndarray | None) -> float | None:
    """1 - mean torso-normalised disagreement between two estimators (A1's measure, 2 estimators).
    None when either is missing or nothing overlaps."""
    if kp_a is None or kp_b is None:
        return None
    T = min(len(kp_a), len(kp_b))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames (no person) -> nan, ignored
        d = disagreement({"a": kp_a[:T, :, :2].astype(np.float64), "b": kp_b[:T, :, :2].astype(np.float64)})
        if not np.isfinite(d).any():
            return None
        return clip_quality(d)


# ---------- overlay video

def preview_scale(height: int, max_h: int = 720) -> float:
    return min(1.0, max_h / height)


def encode_mp4(frames: list[np.ndarray], fps: float, out: Path) -> str:
    """Write browser-playable H.264 (ffmpeg if on PATH, else OpenCV's avc1). Returns the codec used.
    OpenCV's default mp4v does not play in browsers, so it is only the last resort."""
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    h, w = h - h % 2, w - w % 2  # yuv420p needs even dimensions
    fps = fps if fps and fps > 0 else 30.0
    ff = shutil.which("ffmpeg")
    if not ff:  # Windows without ffmpeg on PATH: use the binary bundled by imageio-ffmpeg (in the demo extra)
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001 - not installed / no binary: fall through to OpenCV
            ff = None
    if ff:
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{fps:.3f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f[:h, :w]).tobytes())
        _, err = p.communicate()
        if p.returncode == 0:
            return "h264 (ffmpeg)"
        warnings.warn(f"ffmpeg failed ({err.decode(errors='ignore')[-300:]}); falling back to OpenCV")
    for fourcc, name in (("avc1", "h264 (opencv)"), ("mp4v", "mp4v (may not play in browser)")):
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if wr.isOpened():
            for f in frames:
                wr.write(np.ascontiguousarray(f[:h, :w]))
            wr.release()
            return name
    raise RuntimeError("no working video encoder (install ffmpeg)")


def write_overlay(frames: list[np.ndarray], kp: np.ndarray, fps: float, out: Path,
                  max_h: int = 720, conf: float = 0.3) -> str:
    """RTMPose skeleton on a downscaled copy of the video (raw keypoints, before gap-fill:
    what the estimator actually saw)."""
    s = preview_scale(frames[0].shape[0], max_h)
    th = max(2, int(round(4 * s * frames[0].shape[0] / 1080)))  # readable over Zoom
    drawn = []
    for t in range(min(len(frames), len(kp))):
        f = frames[t]
        if s < 1:
            f = cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
        else:
            f = f.copy()
        draw_skeleton(f, kp[t], OUTLINE_BGR, conf=conf, thickness=th + 2, scale=s)
        drawn.append(draw_skeleton(f, kp[t], SKELETON_BGR, conf=conf, thickness=th, scale=s))
    return encode_mp4(drawn, fps, out)


# ---------- attribution heatmap (same style as figures/rq4_stroke_heatmaps.png)

def heatmap_png(att: np.ndarray, title: str, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from strokesense.interpret.attribution import GROUPS, group_time_map

    M = group_time_map(att)
    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=max(float(M.max()), 1e-9))
    ax.set_yticks(range(len(GROUPS)), list(GROUPS))
    ax.set_xticks([0, 3.5, 7], ["start", "mid", "end"])
    ax.set_xlabel("time through the swing", color=INK2, fontsize=11)
    ax.tick_params(colors=INK2, labelsize=11, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("attribution per joint (darker = more)", color=INK2, fontsize=10)
    cb.set_ticks([])  # per-clip IG units: the numbers mean nothing to an audience
    cb.outline.set_visible(False)
    ax.set_title(title, color=INK, fontsize=13, loc="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------- coaching checks (expert-defined, exploratory; strokesense.interpret.coach)

COACH_CAPTION = ("Coach-defined checks (P2), validated against his blind review (r ≈ 0.95). Exploratory: 2 players, "
                 "1 front camera; in 2D an arm reaching toward the camera can look bent.")
GAUGE_MAX = 150.0


def contact_confidence(conf64: np.ndarray, c64: int, half: int = 3) -> float:
    """Mean racket-wrist confidence around a contact frame on the 64-frame grid."""
    return float(np.mean(conf64[max(0, c64 - half):c64 + half + 1]))


def coach_values(stroke: str, x64: np.ndarray, raw_kp: np.ndarray, contact64: int | None,
                 contact_ok: bool = True) -> dict:
    """The panel's numbers, computed with the same functions as scripts/coach_measures.py.
    x64 = predict()'s model_input (normalized, right-handed); raw_kp = predict()'s keypoints (raw pixels)."""
    kind = panel_kind(stroke)
    out: dict = {"kind": kind, "stroke": stroke}
    T = len(raw_kp)
    if kind == "turn":
        if contact64 is None or not contact_ok:
            out["skipped"] = True
            return out
        deg, t64 = turn_deg(x64, int(contact64))
        mark, text = turn_verdict(deg)
        out.update(turn_deg=deg, turn_t64=t64, frame_raw=int(round(t64 * (T - 1) / 63)) if t64 >= 0 else -1,
                   mark=mark, text=text)
    elif kind == "serve":
        t, elbow, reach, arm = serve_contact_raw(raw_kp, False)
        mark, text = serve_verdict(elbow, arm)
        out.update(serve_contact_raw=t, elbow_deg=elbow, reach=reach, arm_from_vertical=arm, frame_raw=t,
                   mark=mark, text=text)
    return out


def coach_still(frame: np.ndarray, kp_t: np.ndarray, out: Path, max_h: int = 560) -> Path:
    """The measured frame with the sided skeleton (orange = player's right, blue = left, R/L tags)."""
    s = min(1.0, max_h / frame.shape[0])
    img = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    draw_sided(img, kp_t, s)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


def thetis_reference(coach_csv: str | Path) -> dict:
    """THETIS (lab) medians per stroke from results/coach_measures.csv: turn for groundstrokes, elbow for serves.
    THETIS contact comes from the pose (D2), not validated separately (DATA_FACTS s.4)."""
    import pandas as pd
    d = pd.read_csv(coach_csv)
    d = d[d.domain == "thetis"]
    ref = {}
    for stroke, g in d.groupby("stroke"):
        col = "turn_deg" if panel_kind(stroke) == "turn" else "elbow_deg" if panel_kind(stroke) == "serve" else None
        if col is None:
            continue
        ex, be = g[g.skill == 1][col].dropna(), g[g.skill == 0][col].dropna()
        ref[stroke] = {"measure": col, "expert": float(ex.median()), "beginner": float(be.median()),
                       "n_expert": int(len(ex)), "n_beginner": int(len(be))}
    return ref


def _gauge(deg: float, ref: dict | None = None) -> str:
    pct = lambda v: f"{100 * min(max(v, 0), GAUGE_MAX) / GAUGE_MAX:.1f}%"  # noqa: E731
    marks = ""
    if ref:
        marks = (f"<div class='gmark' style='left:{pct(ref['expert'])}' title='THETIS experts, median'><span>E</span></div>"
                 f"<div class='gmark' style='left:{pct(ref['beginner'])}' title='THETIS beginners, median'><span>B</span></div>")
    return (f"<div class='gauge' role='img' aria-label='shoulder turn {deg:.0f} degrees'>{marks}"
            f"<div class='gfill' style='width:{pct(deg)}'></div>"
            f"<div class='gball' style='left:{pct(deg)}'></div>"
            f"<div class='gtick' style='left:{pct(TURN_SIDE_ON)}'><span>{TURN_SIDE_ON:.0f}°</span></div>"
            f"<div class='gtick' style='left:{pct(TURN_BACK)}'><span>{TURN_BACK:.0f}°</span></div></div>"
            f"<div class='gscale'><span>0°</span><span>{GAUGE_MAX:.0f}°</span></div>"
            f"<p class='muted'>{TURN_SIDE_ON:.0f}° side-on · {TURN_BACK:.0f}° back showing</p>")


def _mark(m: str) -> str:
    """✔ / ✖ in colour; always next to a text verdict, so colour never carries the meaning alone."""
    return f"<span class='{'ok' if m == '✔' else 'bad' if m == '✖' else 'mid'}'>{m}</span>"


def coach_html(v: dict, footnote: str = "", ref: dict | None = None, caution: str = "") -> str:
    """Text carries every verdict (marks ✔ / – / ✖ are never the only signal; no colour-only meaning)."""
    kind = v.get("kind")
    if kind == "none":
        body = "<p>Coaching checks not validated for this stroke.</p>"
    elif kind == "turn" and v.get("skipped"):
        body = ("<p><b>Shoulder turn:</b> contact uncertain — turn check skipped.</p>"
                "<p class='muted'>The racket wrist is hidden around the detected contact (confidence &lt; 0.5), "
                "so the swing can't be split reliably.</p>")
    elif kind == "turn":
        deg, mark = v["turn_deg"], v["mark"]
        line = f"<span class='num'>{deg:.0f}°</span> — {v['text']}" + (f" {_mark(mark)}" if mark in ("✔", "✖") else "")
        body = f"<p class='big'><b>Shoulder turn:</b> {line}</p>{_gauge(deg, ref)}"
        if ref:
            body += (f"<p><b>THETIS (lab) median:</b> experts E {ref['expert']:.0f}° · beginners B "
                     f"{ref['beginner']:.0f}°</p>")
        if v.get("stroke") == "backhand":
            body += "<p class='muted'>coach: on a one-handed backhand most of the back should show.</p>"
    else:  # serve
        el, arm = v["elbow_deg"], v["arm_from_vertical"]
        ok_el = _mark("✔" if el >= ELBOW_TOO_BENT else "✖")
        ok_arm = _mark("✔" if arm < ARM_TOO_SIDEWAYS else "✖")
        body = (f"<p class='big'><b>Arm straight:</b> elbow <span class='num'>{el:.0f}°</span> {ok_el} "
                f"<span class='muted'>(&lt; {ELBOW_TOO_BENT:.0f}° = too bent)</span></p>"
                f"<p class='big'><b>Arm up:</b> <span class='num'>{arm:.0f}°</span> from vertical {ok_arm} "
                f"<span class='muted'>(≥ {ARM_TOO_SIDEWAYS:.0f}° = contact too low)</span></p>"
                f"<p class='big'><b>Verdict:</b> {v['text']} {_mark(v['mark'])}</p>")
        if ref:
            body += (f"<p><b>THETIS (lab) median elbow:</b> experts {ref['expert']:.0f}° · beginners "
                     f"{ref['beginner']:.0f}°</p>")
    foot = f"<p class='muted'>{footnote}</p>" if footnote else ""
    warn = f"<p class='caution'>⚠ {caution}</p>" if caution and kind in ("turn", "serve") else ""
    return f"<div class='coach'><h3>Coaching checks</h3>{warn}{body}{foot}</div>"
