"""Review the clips the expert comparison flagged (NOTES 2026-11-29 14:45) and record mo's verdicts.

    python scripts/review_clips.py          # opens http://127.0.0.1:7863

For each flagged clip: the video with the RTMPose skeleton and three marked moments
  BLUE   = contact found by the D2 detector (addendum 1)
  GREEN  = contact from the ball-strike sound (later of feeder/hitter clicks)
  YELLOW = deepest shoulder turn anywhere in the swing
plus a shoulder-width timeline, a frame scrubber, and a short form. Answers are saved to
data/review_discrepancies.csv after every clip (resumable; a backup is kept at each launch).

Local only: binds 127.0.0.1, no share link, Gradio analytics off. Video never leaves the laptop.
Port 7863 (7860 court labeller, 7861 gold labeller, 7862 demo).
"""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # fully offline: no telemetry

import logging

# Windows: the browser closes a video stream on every clip switch and asyncio logs a harmless
# ConnectionResetError traceback each time. Hide that noise; real errors still surface.
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
import argparse
import datetime as dt
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from strokesense.constants import FAULTS, J  # noqa: E402
from strokesense.demo.pipeline import encode_mp4  # noqa: E402
from strokesense.interpret.contact import audio_contact_time, d2  # noqa: E402
from strokesense.pose.normalize import preprocess, resample  # noqa: E402
from strokesense.viz import draw_skeleton  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "review_cache"
OUT = ROOT / "data" / "review_discrepancies.csv"
PORT = 7863
MAX_H = 720
BLUE, GREEN, YELLOW = (205, 112, 35), (148, 184, 0), (0, 166, 242)   # BGR of #2370cd, #00b894, #f2a600
SKEL, OUTLINE = (48, 114, 244), (25, 25, 25)
FIELDS = ["clip_id", "reason", "label", "label_ok", "corrected_condition", "corrected_fault",
          "shoulder_turn", "contact_choice", "contact_frame_mo", "contact_time_mo", "notes", "reviewed_at"]
TURN_CHOICES = ["Full turn", "Partial turn", "No turn", "Can't tell"]
CONTACT_CHOICES = ["GREEN (sound) is right", "BLUE (D2) is right", "Neither: I set it with the slider",
                   "Can't tell"]


def flagged(results: Path) -> pd.DataFrame:
    """The 11 clips listed in NOTES 2026-11-29 14:45, rebuilt from the D2 results (same rules)."""
    c = pd.read_csv(results / "expert_compare_clips_D2.csv")
    parts = [
        (c[(c.subject == "P2") & (c.stroke == "foreflat") & (c.condition == "ball") & (c.shoulder_turn > 0.3)],
         "Normal forehand, but measured as NOT turned. Did you turn? Is BLUE early?"),
        (c[(c.subject == "P1") & (c.stroke == "foreflat") & (c.fault == "no_unit_turn") & (c.shoulder_turn < 0.1)],
         "Labelled 'no unit turn', but measured as fully turned. Did P1 turn anyway, or is the label wrong?"),
        (c[(c.subject == "P2") & (c.stroke == "backhand2h") & (c.fault == "no_unit_turn")],
         "Labelled 'no unit turn' (2h backhand), but measured as turned. Did the shoulders turn anyway?"),
    ]
    return pd.concat([p.assign(reason=r) for p, r in parts]).reset_index(drop=True)


def read_small(path: Path, max_h: int = MAX_H) -> tuple[list[np.ndarray], float, float]:
    """Decode and downscale on the fly (full 1080p frames for a 5 s clip would be ~2 GB)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, s = [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if s is None:
            s = min(1.0, max_h / f.shape[0])
        frames.append(cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
                      if s < 1 else f)
    cap.release()
    return frames, float(fps), float(s or 1.0)


class Clip:
    def __init__(self, row: pd.Series, man: pd.DataFrame, audio: pd.DataFrame):
        self.id, self.reason = row.clip_id, row.reason
        m = man.loc[self.id]
        self.label = f"{m.subject} · {m.stroke} · {m.condition}" + ("" if m.fault == "none" else f" · {m.fault}")
        self.condition, self.fault = m.condition, m.fault
        self.kp = np.load(ROOT / "data" / "keypoints" / "rtmpose" / f"{self.id}.npz")["kp"]
        self.video_path = (ROOT / "data" / m.path).resolve()
        T = len(self.kp)
        x, _ = preprocess(self.kp)
        conf = resample(np.nan_to_num(self.kp[:, J["r_wrist"], 2]), 64)
        c64 = d2(x, conf)
        to_raw = lambda f: int(round(f * (T - 1) / 63))  # noqa: E731
        self.d2_frame = to_raw(c64)
        self.prep_end = to_raw(max(c64 - 6, 0))
        a = audio.loc[self.id]
        t = audio_contact_time(a.t_click, a.prom_db, a.second_dt, a.second_db)
        self.sound_frame = int(round(t * a.fps)) if a.condition != "shadow" else None
        sh = self.kp[:, [J["l_shoulder"], J["r_shoulder"]], :2]
        hip = self.kp[:, [J["l_hip"], J["r_hip"]], :2]
        torso = np.nanmedian(np.linalg.norm(sh.mean(1) - hip.mean(1), axis=-1))
        self.width = np.abs(sh[:, 1, 0] - sh[:, 0, 0]) / torso
        self.turn_frame = int(np.nanargmin(self.width))
        self.measured_turn = float(row.shoulder_turn)
        self.frames: list[np.ndarray] | None = None
        self.fps, self.scale = 30.0, 1.0

    def load(self):
        if self.frames is None:
            self.frames, self.fps, self.scale = read_small(self.video_path)
        return self

    def markers(self) -> list[tuple[int, str, tuple]]:
        out = [(self.d2_frame, "BLUE: D2 contact", BLUE), (self.turn_frame, "YELLOW: deepest turn", YELLOW)]
        if self.sound_frame is not None:
            out.append((self.sound_frame, "GREEN: sound contact", GREEN))
        return out

    def draw(self, i: int, banner: bool = True) -> np.ndarray:
        f = self.frames[i].copy()
        if i < len(self.kp):
            draw_skeleton(f, self.kp[i], OUTLINE, thickness=5, scale=self.scale)
            draw_skeleton(f, self.kp[i], SKEL, thickness=3, scale=self.scale)
        cv2.putText(f, f"frame {i}  {i / self.fps:.2f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if banner:
            y = 58
            for fr, text, col in self.markers():
                if abs(i - fr) <= 2:
                    cv2.rectangle(f, (0, y - 24), (f.shape[1], y + 8), col, -1)
                    cv2.putText(f, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    y += 36
        return f

    def video(self, slow: bool) -> str:
        self.load()
        out = CACHE / f"{self.id[6:]}{'_slow' if slow else ''}.mp4"
        if not out.exists():
            n = min(len(self.frames), len(self.kp))
            encode_mp4([self.draw(i) for i in range(n)], self.fps / 4 if slow else self.fps, out)
        return str(out)

    def timeline(self) -> str:
        out = CACHE / f"{self.id[6:]}_timeline.png"
        if out.exists():
            return str(out)
        t = np.arange(len(self.width))
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        ax.axvspan(0, self.prep_end, color="#e7e7e7", label="window the measure looks at (before BLUE − 6)")
        ax.plot(t, self.width, color="#191919", linewidth=1.6)
        for fr, text, col in self.markers():
            ax.axvline(fr, color="#%02x%02x%02x" % col[::-1], linewidth=2.2, label=text)
        ax.set_xlabel("frame", color="#666666")
        ax.set_ylabel("shoulder width\n(torso lengths)", color="#666666")
        ax.set_title(f"Shoulder width over the swing: low = turned side-on (measured {self.measured_turn:.2f})",
                     fontsize=10, loc="left", color="#191919")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        CACHE.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return str(out)


def load_saved() -> pd.DataFrame:
    if OUT.exists():
        return pd.read_csv(OUT, dtype=str).fillna("")
    return pd.DataFrame(columns=FIELDS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    results = ROOT / "results"
    man = pd.read_csv(ROOT / "data" / "manifest_court.csv").set_index("clip_id")
    audio = pd.read_csv(results / "audio_contact.csv").set_index("clip_id")
    clips = [Clip(r, man, audio) for _, r in flagged(results).iterrows()]
    ids = [c.id for c in clips]
    CACHE.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        (OUT.parent / f"review_discrepancies.backup-{dt.datetime.now():%Y%m%d-%H%M%S}.csv").write_bytes(OUT.read_bytes())
    print(f"{len(clips)} flagged clips: {[i[6:] for i in ids]}")

    def choices():
        saved = set(load_saved().clip_id)
        return [(f"{'✓ ' if c.id in saved else '   '}{c.id[6:]}  ·  {c.label}", c.id) for c in clips]

    def progress():
        n = len(set(load_saved().clip_id) & set(ids))
        return f"**{n} / {len(ids)} reviewed** · saved to `data/review_discrepancies.csv`"

    def show(cid, slow):
        c = next(x for x in clips if x.id == cid).load()
        saved = load_saved().set_index("clip_id")
        prev = saved.loc[cid] if cid in saved.index else None
        info = (f"### {cid[6:]} — {c.label}\n**Why it's flagged:** {c.reason}\n\n"
                f"Detected moments: **BLUE** D2 contact = frame {c.d2_frame} ({c.d2_frame / c.fps:.2f}s) · "
                + (f"**GREEN** sound contact = frame {c.sound_frame} ({c.sound_frame / c.fps:.2f}s) · "
                   if c.sound_frame is not None else "no sound contact (shadow) · ")
                + f"**YELLOW** deepest turn = frame {c.turn_frame} ({c.turn_frame / c.fps:.2f}s)")
        n = min(len(c.frames), len(c.kp)) - 1
        g = (lambda k, d: prev[k] if prev is not None and prev[k] != "" else d)
        return (info, c.video(slow), c.timeline(),
                gr.update(maximum=n, value=c.d2_frame), cv2.cvtColor(c.draw(c.d2_frame, banner=False), cv2.COLOR_BGR2RGB),
                g("label_ok", None), g("corrected_condition", c.condition), g("corrected_fault", c.fault),
                g("shoulder_turn", None), g("contact_choice", None), g("contact_frame_mo", ""), g("notes", ""))

    def scrub(cid, i):
        c = next(x for x in clips if x.id == cid).load()
        return cv2.cvtColor(c.draw(int(i), banner=False), cv2.COLOR_BGR2RGB)

    def save(cid, label_ok, cond, fault, turn, contact, contact_frame, notes):
        if not label_ok or not turn or not contact:
            raise gr.Error("Answer the three questions first (use \"Can't tell\" if unsure).")
        c = next(x for x in clips if x.id == cid)
        if contact.startswith("Neither") and str(contact_frame).strip() == "":
            raise gr.Error("You chose 'Neither': press 'Use this frame as contact' on the right frame first.")
        cf = str(contact_frame).strip()
        row = {"clip_id": cid, "reason": c.reason, "label": c.label, "label_ok": label_ok,
               "corrected_condition": cond if label_ok == "No" else "", "corrected_fault": fault if label_ok == "No" else "",
               "shoulder_turn": turn, "contact_choice": contact, "contact_frame_mo": cf,
               "contact_time_mo": f"{int(cf) / c.fps:.3f}" if cf else "", "notes": notes,
               "reviewed_at": dt.datetime.now().isoformat(timespec="seconds")}
        d = load_saved()
        d = pd.concat([d[d.clip_id != cid], pd.DataFrame([row])])[FIELDS]
        tmp = OUT.with_suffix(".tmp")
        d.to_csv(tmp, index=False)
        os.replace(tmp, OUT)  # atomic
        nxt = next((i for i in ids[ids.index(cid) + 1:] + ids if i not in set(d.clip_id)), cid)
        return gr.update(choices=choices(), value=nxt), progress()

    with gr.Blocks(title="StrokeSense · review flagged clips") as demo:
        gr.Markdown("# Review flagged clips\nCheck what the measurements say against what you see. "
                    "BLUE = detected contact, GREEN = contact from the ball sound, YELLOW = deepest shoulder turn.")
        prog = gr.Markdown(progress())
        pick = gr.Dropdown(choices(), value=ids[0], label="Clip (✓ = reviewed)")
        info = gr.Markdown()
        with gr.Row(equal_height=False):
            with gr.Column(scale=4):
                slow = gr.Checkbox(False, label="Slow motion (¼ speed)")
                vid = gr.Video(label="Video with skeleton and markers", autoplay=True, loop=True, height=560,
                               interactive=False)
            with gr.Column(scale=5):
                tl = gr.Image(label="Shoulder width over the swing", interactive=False, height=230)
                frame = gr.Slider(0, 100, step=1, label="Scrub frames (find the true contact)")
                still = gr.Image(label="Frame", interactive=False, height=360)
                use = gr.Button("Use this frame as contact")
        gr.Markdown("### Your verdict")
        with gr.Row():
            label_ok = gr.Radio(["Yes", "No"], label="1. Is the label right?")
            cond = gr.Dropdown(["shadow", "ball", "fault"], label="If no: correct condition")
            fault = gr.Dropdown(list(FAULTS), label="If no: correct fault")
        turn = gr.Radio(TURN_CHOICES, label="2. Shoulder turn before the swing, as you see it")
        with gr.Row():
            contact = gr.Radio(CONTACT_CHOICES, label="3. Where is the real contact?")
            contact_frame = gr.Textbox(label="Contact frame (from the slider)", interactive=True)
        notes = gr.Textbox(label="Notes (optional)", lines=2)
        go = gr.Button("Save + next", variant="primary")

        outs = [info, vid, tl, frame, still, label_ok, cond, fault, turn, contact, contact_frame, notes]
        pick.change(show, [pick, slow], outs)
        slow.change(lambda cid, s: next(x for x in clips if x.id == cid).video(s), [pick, slow], vid)
        frame.change(scrub, [pick, frame], still)
        use.click(lambda i: (str(int(i)), CONTACT_CHOICES[2]), frame, [contact_frame, contact])
        go.click(save, [pick, label_ok, cond, fault, turn, contact, contact_frame, notes], [pick, prog])
        demo.load(show, [pick, slow], outs)

    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
                allowed_paths=[str(CACHE)])


if __name__ == "__main__":
    main()
