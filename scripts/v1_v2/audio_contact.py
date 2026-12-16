"""Ball-strike time from the clip's sound: an independent contact reference for the real-ball clips.

    python scripts/audio_contact.py      # all court clips (shadow clips = no-ball control)

Racket-ball impact is a sharp broadband click. Per clip: decode mono 48 kHz with ffmpeg, high-pass
(first difference twice ≈ +12 dB/octave), 1 ms-smoothed absolute envelope, find peaks >= 120 ms apart.
Contact = loudest peak. Prominence = peak / median envelope (dB). Shadow clips should show no strong
click; their prominence distribution sets the threshold for "this clip has a usable click".
Video time of the click -> raw frame -> 64-frame index (same linear resample as preprocess).
Runs locally (audio never leaves the laptop). Writes results/audio_contact.csv.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

SR = 48000


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,avg_frame_rate,start_time,nb_frames", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    st = {s["codec_type"]: s for s in json.loads(out)["streams"] if s["codec_type"] in ("video", "audio")}
    num, den = st["video"]["avg_frame_rate"].split("/")
    return {"fps": float(num) / float(den), "v_start": float(st["video"].get("start_time", 0) or 0),
            "a_start": float(st["audio"].get("start_time", 0) or 0)}


def audio(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def clicks(a: np.ndarray, min_gap_s: float = 0.12, top: int = 3) -> tuple[list[tuple[float, float]], float]:
    hp = np.diff(a, n=2)
    env = np.convolve(np.abs(hp), np.ones(48) / 48, mode="same")  # 1 ms
    med = float(np.median(env)) + 1e-12
    peaks, e = [], env.copy()
    gap = int(min_gap_s * SR)
    for _ in range(top):
        i = int(np.argmax(e))
        if e[i] <= 0:
            break
        peaks.append(((i + 1) / SR, 20 * np.log10(env[i] / med)))
        e[max(0, i - gap):i + gap] = 0
    return peaks, med


def main() -> None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not on PATH")
    m = pd.read_csv("data/manifest_court.csv")
    m = m[m.status == "good"].reset_index(drop=True)
    rows = []
    for r in m.itertuples():
        path = (Path("data") / r.path).resolve()
        T = np.load(Path("data/keypoints/rtmpose") / f"{r.clip_id}.npz")["kp"].shape[0]
        pr = probe(path)
        pk, _ = clicks(audio(path))
        (t1, db1), (t2, db2) = pk[0], (pk[1] if len(pk) > 1 else (np.nan, -np.inf))
        t_video = t1 + pr["a_start"] - pr["v_start"]  # click time on the video clock
        f_raw = t_video * pr["fps"]
        rows.append({"clip_id": r.clip_id, "subject": r.subject, "stroke": r.stroke, "condition": r.condition,
                     "fault": r.fault, "fps": round(pr["fps"], 3), "T": T, "t_click": round(t_video, 4),
                     "frame_raw": round(f_raw, 2), "frame64": round(f_raw * 63 / max(T - 1, 1), 2),
                     "prom_db": round(db1, 1), "second_db": round(db2, 1),
                     "second_dt": round(t2 - t1, 3) if np.isfinite(t2) else np.nan,
                     "av_offset_s": round(pr["a_start"] - pr["v_start"], 4)})
    d = pd.DataFrame(rows)
    d.to_csv("results/audio_contact.csv", index=False)
    print(d.groupby("condition").prom_db.describe().round(1))
    print(f"wrote results/audio_contact.csv ({len(d)} clips)")


if __name__ == "__main__":
    main()
