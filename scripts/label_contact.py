"""Blind contact labelling for the clean run (specs/prd_clean_run.md §11).

    cd "D:\\UH\\691\\final run"
    python scripts\\label_contact.py           # opens http://127.0.0.1:7864
    python scripts\\label_contact.py --review  # second look at clips where mo's mark and the sound disagree

Review mode (§11.1): for each court clip (not serves) whose sound click sits more than 6 frames of 64 from
mo's mark, the two candidates are shown as A and B in a random order. mo picks A, B, or a third frame.
Saved to data/contact_review.csv; data/contact_gold.csv is never changed.

Shows one clip at a time, frame by frame, with no sound marker, no detector guess and no earlier marks.
mo marks the frame where the racket meets the ball (or would, with no ball) and presses Enter.
Queue: 366 court clips + 120 THETIS clips (10 per stroke, 5 beginners + 5 experts) + 49 hidden repeats,
shuffled with a fixed seed and stored in final run/data/contact_gold_queue.csv so the order never changes.
Every mark is saved to final run/data/contact_gold.csv straight away (atomic; a backup is kept at each launch), so the
app can be closed and reopened at any time and continues where it stopped.

Keys: <- / -> one frame, Shift+<- / -> five frames, Space play at 1/4 speed (again to stop),
Enter save + next, X can't tell, Backspace back to the previous clip.

Local only: binds 127.0.0.1, no share link, Gradio analytics off. Video never leaves the laptop.
Port 7864 (7860 court labeller, 7861 gold labeller, 7862 demo, 7863 review tool).
"""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # fully offline: no telemetry

import logging

logging.getLogger("asyncio").setLevel(logging.CRITICAL)  # Windows: harmless ConnectionResetError noise
import argparse
import datetime as dt
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "src"))
from finalrun.contact_label import (build_queue, build_review_queue, first_open, item_key,  # noqa: E402
                                    load_review, load_saved, make_row, review_row, saved_keys,
                                    upsert, upsert_review)
from finalrun.paths import DATA, MANIFEST_COURT, MANIFEST_THETIS, RESULTS, ROOT  # noqa: E402
from strokesense.viz import draw_skeleton  # noqa: E402

OUT = DATA / "contact_gold.csv"
QUEUE = DATA / "contact_gold_queue.csv"
REVIEW_OUT = DATA / "contact_review.csv"
REVIEW_QUEUE = DATA / "contact_review_queue.csv"
COMPARE = RESULTS / "contact" / "contact_gold_compare.csv"
PORT = 7864
H = 720                      # display height in px
SKEL, OUTLINE = (48, 114, 244), (25, 25, 25)
NAMES = {"backhand": "One-handed backhand", "backhand2h": "Two-handed backhand", "bslice": "Backhand slice",
         "bvolley": "Backhand volley", "foreflat": "Flat forehand", "foreopen": "Open-stance forehand",
         "fslice": "Forehand slice", "fvolley": "Forehand volley", "serflat": "Flat serve",
         "serkick": "Kick serve", "serslice": "Slice serve", "smash": "Smash"}
SERVES = {"serflat", "serkick", "serslice", "smash"}

INTRO = """# Mark the contact frame
Find the frame where the **racket meets the ball** and press **Enter**.
- **Serves and smashes:** the same moment, at the top.
- **No ball** (shadow swings and THETIS): the frame where the racket **would** meet the ball.
- Not sure: press **X** (can't tell).

Nothing here shows the sound, the detector or your earlier marks. Some clips come back later on purpose."""

KEYS = """**Keys** · ← / → one frame · Shift + ← / → five frames · Space play ¼× (again to stop) ·
Enter save + next · X can't tell · Backspace previous clip"""

KEY_JS = """() => {
  const click = (id) => {
    const el = document.getElementById(id);
    if (!el) return;
    const b = el.tagName === 'BUTTON' ? el : el.querySelector('button');
    if (b) b.click();
  };
  document.addEventListener('keydown', (e) => {
    const t = e.target;
    if (t && (t.tagName === 'TEXTAREA' ||
              (t.tagName === 'INPUT' && !['range', 'checkbox', 'button'].includes(t.type)))) return;
    let id = null;
    if (e.key === 'ArrowLeft') id = e.shiftKey ? 'k-prev5' : 'k-prev1';
    else if (e.key === 'ArrowRight') id = e.shiftKey ? 'k-next5' : 'k-next1';
    else if (e.key === 'Enter') id = 'k-save';
    else if (e.key === 'x' || e.key === 'X') id = 'k-cant';
    else if (e.key === 'Backspace') id = 'k-back';
    else if (e.key === ' ') id = 'k-play';
    else if (e.key === '1') id = 'k-goa';
    else if (e.key === '2') id = 'k-gob';
    else if (e.key === 'a' || e.key === 'A') id = 'k-pa';
    else if (e.key === 'b' || e.key === 'B') id = 'k-pb';
    if (!id) return;
    e.preventDefault();
    e.stopPropagation();
    if (t && t.blur) t.blur();
    click(id);
  }, true);
}"""


def decode(path: Path, h: int = H) -> tuple[list[np.ndarray], float, float]:
    """All frames of a clip, resized to h px high (court 1080x1920 down, THETIS 640x480 up)."""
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
            s = h / f.shape[0]
        frames.append(cv2.resize(f, (int(round(f.shape[1] * s)), h),
                                 interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
    cap.release()
    if not frames:
        raise IOError(f"no frames decoded from {path}")
    return frames, float(fps), float(s)


class Clips:
    """Decoded clips, kept for the current and next items (a 1080p clip is ~100-200 MB at 720 px)."""

    def __init__(self, paths: dict[str, Path], keep: int = 4):
        self.paths, self.keep = paths, keep
        self.data: OrderedDict[str, dict] = OrderedDict()
        self.lock = threading.Lock()
        self.loading: dict[str, threading.Event] = {}

    def get(self, cid: str) -> dict:
        with self.lock:
            if cid in self.data:
                self.data.move_to_end(cid)
                return self.data[cid]
            ev = self.loading.get(cid)
            mine = ev is None
            if mine:
                ev = self.loading[cid] = threading.Event()
        if not mine:
            ev.wait()
            return self.get(cid)
        try:
            frames, fps, s = decode(self.paths[cid])
            kp = np.load(ROOT / "data" / "keypoints" / "rtmpose" / f"{cid}.npz")["kp"]
            clip = {"frames": frames, "fps": fps, "scale": s, "kp": kp}
            with self.lock:
                self.data[cid] = clip
                while len(self.data) > self.keep:
                    self.data.popitem(last=False)
            return clip
        finally:
            with self.lock:
                self.loading.pop(cid, None)
            ev.set()

    def prefetch(self, cids: list[str]) -> None:
        for cid in cids:
            threading.Thread(target=self._quiet_get, args=(cid,), daemon=True).start()

    def _quiet_get(self, cid: str) -> None:
        try:
            self.get(cid)
        except Exception as e:  # noqa: BLE001  shown when the clip is opened
            print(f"prefetch failed for {cid}: {e}")


def load_queue() -> pd.DataFrame:
    if QUEUE.exists():
        q = pd.read_csv(QUEUE)
        q["is_repeat"] = q.is_repeat.astype(str).eq("True")
        return q
    court = pd.read_csv(MANIFEST_COURT)
    thetis = pd.read_csv(MANIFEST_THETIS)
    q = build_queue(court, thetis)
    q.to_csv(QUEUE, index=False)
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--review", action="store_true", help="second look: mo's mark vs the sound click, as A / B")
    args = ap.parse_args()
    if args.review:
        return run_review(args)

    q = load_queue()
    items = q.to_dict("records")
    N = len(items)
    man = pd.concat([pd.read_csv(MANIFEST_COURT),
                     pd.read_csv(MANIFEST_THETIS)]).set_index("clip_id")
    clips = Clips({cid: (ROOT / "data" / man.loc[cid, "path"]).resolve() for cid in q.clip_id.unique()})
    if OUT.exists():
        (OUT.parent / f"contact_gold.backup-{dt.datetime.now():%Y%m%d-%H%M%S}.csv").write_bytes(OUT.read_bytes())
    print(f"{N} items ({int(q.is_repeat.sum())} hidden repeats); "
          f"{len(saved_keys(load_saved(OUT)))} already saved in {OUT}")

    S = {"pos": None, "frame": 0, "t0": time.time(), "token": 0, "playing": False, "skel": False,
         "durations": []}

    def saved_row(it: dict) -> dict | None:
        d = load_saved(OUT)
        k = item_key(it["clip_id"], bool(it["is_repeat"]))
        hit = [r for r in d.to_dict("records") if item_key(r["clip_id"], r["is_repeat"] == "True") == k]
        return hit[0] if hit else None

    def render() -> np.ndarray | None:
        if S["pos"] is None:
            return None
        c = clips.get(items[S["pos"]]["clip_id"])
        i = int(np.clip(S["frame"], 0, len(c["frames"]) - 1))
        f = c["frames"][i].copy()
        if S["skel"] and i < len(c["kp"]):
            draw_skeleton(f, c["kp"][i], OUTLINE, thickness=5, scale=c["scale"])
            draw_skeleton(f, c["kp"][i], SKEL, thickness=3, scale=c["scale"])
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

    def frame_text() -> str:
        if S["pos"] is None:
            return ""
        c = clips.get(items[S["pos"]]["clip_id"])
        n = len(c["frames"])
        return f"Frame **{S['frame']}** of {n - 1} · {S['frame'] / c['fps']:.2f} s"

    def header() -> str:
        if S["pos"] is None:
            return "## All done ✓\nEvery item is saved. You can close the app."
        it = items[S["pos"]]
        where = "Court" if it["domain"] == "court" else "THETIS (lab)"
        ball = "ball" if it["domain"] == "court" and it["condition"] in ("ball", "fault") else "no ball"
        rule = ("Contact = racket meets ball at the top." if it["stroke"] in SERVES and ball == "ball" else
                "Contact = racket meets ball." if ball == "ball" else
                "No ball: mark where the racket **would** meet the ball.")
        prev = saved_row(it)
        note = ""
        if prev is not None:
            note = ("\n\n*Already saved: can't tell.*" if prev["status"] == "cant_tell"
                    else f"\n\n*Already saved: frame {prev['raw_frame']}. Enter overwrites it.*")
        return f"## Item {S['pos'] + 1} of {N}\n### {where} · {NAMES.get(it['stroke'], it['stroke'])} · {ball}\n{rule}{note}"

    def progress() -> str:
        done = len(saved_keys(load_saved(OUT)) & {item_key(i["clip_id"], i["is_repeat"]) for i in items})
        per = float(np.median(S["durations"])) if S["durations"] else 20.0
        left = (N - done) * per
        eta = f"{int(left // 3600)} h {int(left % 3600 // 60):02d} min" if left >= 3600 else f"{int(left // 60)} min"
        return f"**{done} / {N} done** · about {eta} left · saved to `final run/data/contact_gold.csv`"

    def open_item(pos: int | None):
        S["token"] += 1
        S["playing"] = False
        S["pos"] = pos
        if pos is not None:
            it = items[pos]
            c = clips.get(it["clip_id"])
            n = len(c["frames"])
            prev = saved_row(it)
            S["frame"] = int(prev["raw_frame"]) if prev is not None and prev["raw_frame"] != "" else n // 2
            S["t0"] = time.time()
            clips.prefetch([items[p]["clip_id"] for p in range(pos + 1, min(pos + 3, N))])
            sl = gr.update(minimum=0, maximum=n - 1, value=S["frame"], interactive=True)
        else:
            sl = gr.update(minimum=0, maximum=1, value=0, interactive=False)
        return render(), sl, frame_text(), header(), progress()

    def resume():
        return open_item(first_open(q, saved_keys(load_saved(OUT))))

    def step(d: int):
        S["token"] += 1
        S["playing"] = False
        if S["pos"] is None:
            return gr.update(), gr.update(), gr.update()
        n = len(clips.get(items[S["pos"]]["clip_id"])["frames"])
        S["frame"] = int(np.clip(S["frame"] + d, 0, n - 1))
        return render(), gr.update(value=S["frame"]), frame_text()

    def slide(v):
        S["token"] += 1
        S["playing"] = False
        if S["pos"] is None:
            return gr.update(), gr.update()
        S["frame"] = int(v)
        return render(), frame_text()

    def mark(status: str):
        if S["pos"] is None:
            return resume()
        it = items[S["pos"]]
        c = clips.get(it["clip_id"])
        secs = time.time() - S["t0"]
        upsert(OUT, make_row(it, status, S["frame"] if status == "ok" else None,
                             len(c["frames"]), len(c["kp"]), c["fps"], secs))
        S["durations"].append(min(secs, 120.0))
        return resume()

    def back():
        if S["pos"] is None:
            done = [p for p in range(N) if item_key(items[p]["clip_id"], items[p]["is_repeat"])
                    in saved_keys(load_saved(OUT))]
            return open_item(done[-1] if done else 0)
        return open_item(max(S["pos"] - 1, 0))

    def play():
        if S["pos"] is None:
            yield gr.update(), gr.update(), gr.update()
            return
        if S["playing"]:                      # second press = stop
            S["token"] += 1
            S["playing"] = False
            yield render(), gr.update(value=S["frame"]), frame_text()
            return
        S["token"] += 1
        tok = S["token"]
        S["playing"] = True
        c = clips.get(items[S["pos"]]["clip_id"])
        n, dt_frame = len(c["frames"]), 4.0 / c["fps"]
        if S["frame"] >= n - 1:
            S["frame"] = 0
        while S["token"] == tok and S["frame"] < n - 1:
            t = time.time()
            S["frame"] += 1
            yield render(), gr.update(value=S["frame"]), frame_text()
            time.sleep(max(0.0, dt_frame - (time.time() - t)))
        if S["token"] == tok:
            S["playing"] = False

    def toggle_skel(v: bool):
        S["skel"] = bool(v)
        return render()

    with gr.Blocks(title="StrokeSense · contact labelling") as demo:
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                img = gr.Image(interactive=False, height=H, show_label=False, format="jpeg",
                               buttons=["fullscreen"])  # no share/download: frames stay local
                sl = gr.Slider(0, 1, step=1, value=0, label="Frame", interactive=True)
            with gr.Column(scale=2):
                head = gr.Markdown()
                ftxt = gr.Markdown()
                with gr.Row():
                    p5 = gr.Button("◀◀ 5", elem_id="k-prev5")
                    p1 = gr.Button("◀ 1", elem_id="k-prev1")
                    n1 = gr.Button("1 ▶", elem_id="k-next1")
                    n5 = gr.Button("5 ▶▶", elem_id="k-next5")
                pl = gr.Button("Play ¼× / stop  (Space)", elem_id="k-play")
                sv = gr.Button("Save + next  (Enter)", variant="primary", elem_id="k-save")
                with gr.Row():
                    ct = gr.Button("Can't tell  (X)", elem_id="k-cant")
                    bk = gr.Button("Back  (Backspace)", elem_id="k-back")
                skel = gr.Checkbox(False, label="Show skeleton (pose only, no contact hint)")
                prog = gr.Markdown()
                gr.Markdown(KEYS)
                gr.Markdown(INTRO)

        frame_out = [img, sl, ftxt]
        item_out = [img, sl, ftxt, head, prog]
        quiet = {"show_progress": "hidden"}
        for b, d in ((p5, -5), (p1, -1), (n1, 1), (n5, 5)):
            b.click(lambda d=d: step(d), None, frame_out, **quiet)
        sl.input(slide, sl, [img, ftxt], **quiet)
        pl.click(play, None, frame_out, trigger_mode="multiple", concurrency_limit=2, **quiet)
        sv.click(lambda: mark("ok"), None, item_out, **quiet)
        ct.click(lambda: mark("cant_tell"), None, item_out, **quiet)
        bk.click(back, None, item_out, **quiet)
        skel.change(toggle_skel, skel, img, **quiet)
        demo.load(resume, None, item_out)

    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
                js=KEY_JS)



REVIEW_INTRO = """# Second look: which is the contact?
Each clip has two candidate contact frames, **A** and **B**, in a random order. One is your earlier mark,
the other comes from the ball sound. You aren't told which is which.
- Press **1** / **2** to jump to A / B, and step around them with the arrows.
- **A** or **B**: that frame is the contact.
- **Enter**: neither; use the frame you're on.
- **X**: can't tell.

Same rule as before: the frame where the racket meets the ball."""

REVIEW_KEYS = """**Keys** · 1 / 2 jump to A / B · ← / → one frame · Shift + ← / → five ·
Space play ¼× · A or B pick · Enter use this frame · X can't tell · Backspace previous clip"""


def run_review(args) -> None:
    if REVIEW_QUEUE.exists():
        q = pd.read_csv(REVIEW_QUEUE)
    else:
        q = build_review_queue(pd.read_csv(COMPARE))
        q.to_csv(REVIEW_QUEUE, index=False)
    items = q.to_dict("records")
    N = len(items)
    man = pd.read_csv(MANIFEST_COURT).set_index("clip_id")
    clips = Clips({cid: (ROOT / "data" / man.loc[cid, "path"]).resolve() for cid in q.clip_id})
    if REVIEW_OUT.exists():
        (REVIEW_OUT.parent / f"contact_review.backup-{dt.datetime.now():%Y%m%d-%H%M%S}.csv").write_bytes(
            REVIEW_OUT.read_bytes())
    print(f"{N} clips to review; {len(load_review(REVIEW_OUT))} already done in {REVIEW_OUT}")

    S = {"pos": None, "frame": 0, "t0": time.time(), "token": 0, "playing": False, "skel": False}

    def done_ids() -> set[str]:
        return set(load_review(REVIEW_OUT).clip_id)

    def img_at(i: int) -> np.ndarray | None:
        if S["pos"] is None:
            return None
        c = clips.get(items[S["pos"]]["clip_id"])
        i = int(np.clip(i, 0, len(c["frames"]) - 1))
        f = c["frames"][i].copy()
        if S["skel"] and i < len(c["kp"]):
            draw_skeleton(f, c["kp"][i], OUTLINE, thickness=5, scale=c["scale"])
            draw_skeleton(f, c["kp"][i], SKEL, thickness=3, scale=c["scale"])
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

    def frame_text() -> str:
        if S["pos"] is None:
            return ""
        it = items[S["pos"]]
        c = clips.get(it["clip_id"])
        tag = " (= A)" if S["frame"] == it["frame_a"] else " (= B)" if S["frame"] == it["frame_b"] else ""
        return f"Frame **{S['frame']}**{tag} of {len(c['frames']) - 1} · {S['frame'] / c['fps']:.2f} s"

    def header() -> str:
        if S["pos"] is None:
            return "## All done ✓\nEvery disputed clip is reviewed. You can close the app."
        it = items[S["pos"]]
        prev = load_review(REVIEW_OUT).set_index("clip_id")
        note = ""
        if it["clip_id"] in prev.index:
            r = prev.loc[it["clip_id"]]
            note = f"\n\n*Already answered: {r.choice}. A new answer overwrites it.*"
        return (f"## Clip {S['pos'] + 1} of {N}\n### Court · {NAMES.get(it['stroke'], it['stroke'])} · ball\n"
                f"A = frame {it['frame_a']} · B = frame {it['frame_b']}{note}")

    def progress() -> str:
        return f"**{len(done_ids() & set(q.clip_id))} / {N} reviewed** · saved to `final run/data/contact_review.csv`"

    def stills():
        if S["pos"] is None:
            return None, None
        it = items[S["pos"]]
        return img_at(it["frame_a"]), img_at(it["frame_b"])

    def open_item(pos):
        S["token"] += 1
        S["playing"] = False
        S["pos"] = pos
        if pos is None:
            return None, gr.update(interactive=False), "", header(), progress(), None, None
        it = items[pos]
        c = clips.get(it["clip_id"])
        n = len(c["frames"])
        S["frame"] = int(it["frame_a"])
        S["t0"] = time.time()
        clips.prefetch([items[p]["clip_id"] for p in range(pos + 1, min(pos + 3, N))])
        a, b = stills()
        return (img_at(S["frame"]), gr.update(minimum=0, maximum=n - 1, value=S["frame"], interactive=True),
                frame_text(), header(), progress(), a, b)

    def resume():
        d = done_ids()
        return open_item(next((p for p in range(N) if items[p]["clip_id"] not in d), None))

    def goto(f: int | None = None, d: int = 0):
        S["token"] += 1
        S["playing"] = False
        if S["pos"] is None:
            return gr.update(), gr.update(), gr.update()
        n = len(clips.get(items[S["pos"]]["clip_id"])["frames"])
        S["frame"] = int(np.clip((S["frame"] if f is None else f) + d, 0, n - 1))
        return img_at(S["frame"]), gr.update(value=S["frame"]), frame_text()

    def slide(v):
        S["token"] += 1
        S["playing"] = False
        if S["pos"] is None:
            return gr.update(), gr.update()
        S["frame"] = int(v)
        return img_at(S["frame"]), frame_text()

    def choose(choice: str):
        if S["pos"] is None:
            return resume()
        it = items[S["pos"]]
        c = clips.get(it["clip_id"])
        upsert_review(REVIEW_OUT, review_row(it, choice, S["frame"], len(c["frames"]), c["fps"],
                                             time.time() - S["t0"]))
        return resume()

    def back():
        if S["pos"] is None:
            d = done_ids()
            done = [p for p in range(N) if items[p]["clip_id"] in d]
            return open_item(done[-1] if done else 0)
        return open_item(max(S["pos"] - 1, 0))

    def play():
        if S["pos"] is None:
            yield gr.update(), gr.update(), gr.update()
            return
        if S["playing"]:
            S["token"] += 1
            S["playing"] = False
            yield img_at(S["frame"]), gr.update(value=S["frame"]), frame_text()
            return
        S["token"] += 1
        tok = S["token"]
        S["playing"] = True
        c = clips.get(items[S["pos"]]["clip_id"])
        n, dt_frame = len(c["frames"]), 4.0 / c["fps"]
        if S["frame"] >= n - 1:
            S["frame"] = 0
        while S["token"] == tok and S["frame"] < n - 1:
            t = time.time()
            S["frame"] += 1
            yield img_at(S["frame"]), gr.update(value=S["frame"]), frame_text()
            time.sleep(max(0.0, dt_frame - (time.time() - t)))
        if S["token"] == tok:
            S["playing"] = False

    def toggle_skel(v: bool):
        S["skel"] = bool(v)
        a, b = stills()
        return img_at(S["frame"]), a, b

    with gr.Blocks(title="StrokeSense · contact second look") as demo:
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                img = gr.Image(interactive=False, height=H, show_label=False, format="jpeg",
                               buttons=["fullscreen"])  # no share/download: frames stay local
                sl = gr.Slider(0, 1, step=1, value=0, label="Frame", interactive=True)
            with gr.Column(scale=3):
                head = gr.Markdown()
                ftxt = gr.Markdown()
                with gr.Row():
                    ia = gr.Image(interactive=False, height=380, label="A", format="jpeg", buttons=[])
                    ib = gr.Image(interactive=False, height=380, label="B", format="jpeg", buttons=[])
                with gr.Row():
                    ga = gr.Button("Go to A  (1)", elem_id="k-goa")
                    gb = gr.Button("Go to B  (2)", elem_id="k-gob")
                with gr.Row():
                    p5 = gr.Button("◀◀ 5", elem_id="k-prev5")
                    p1 = gr.Button("◀ 1", elem_id="k-prev1")
                    n1 = gr.Button("1 ▶", elem_id="k-next1")
                    n5 = gr.Button("5 ▶▶", elem_id="k-next5")
                    pl = gr.Button("Play ¼×  (Space)", elem_id="k-play")
                with gr.Row():
                    pa = gr.Button("A is right  (A)", variant="primary", elem_id="k-pa")
                    pb = gr.Button("B is right  (B)", variant="primary", elem_id="k-pb")
                with gr.Row():
                    nw = gr.Button("Neither: use this frame  (Enter)", elem_id="k-save")
                    ct = gr.Button("Can't tell  (X)", elem_id="k-cant")
                    bk = gr.Button("Back  (Backspace)", elem_id="k-back")
                skel = gr.Checkbox(False, label="Show skeleton (pose only)")
                prog = gr.Markdown()
                gr.Markdown(REVIEW_KEYS)
                gr.Markdown(REVIEW_INTRO)

        frame_out = [img, sl, ftxt]
        item_out = [img, sl, ftxt, head, prog, ia, ib]
        quiet = {"show_progress": "hidden"}
        for b, d in ((p5, -5), (p1, -1), (n1, 1), (n5, 5)):
            b.click(lambda d=d: goto(d=d), None, frame_out, **quiet)
        ga.click(lambda: goto(f=items[S["pos"]]["frame_a"]) if S["pos"] is not None else goto(), None, frame_out,
                 **quiet)
        gb.click(lambda: goto(f=items[S["pos"]]["frame_b"]) if S["pos"] is not None else goto(), None, frame_out,
                 **quiet)
        sl.input(slide, sl, [img, ftxt], **quiet)
        pl.click(play, None, frame_out, trigger_mode="multiple", concurrency_limit=2, **quiet)
        pa.click(lambda: choose("A"), None, item_out, **quiet)
        pb.click(lambda: choose("B"), None, item_out, **quiet)
        nw.click(lambda: choose("other"), None, item_out, **quiet)
        ct.click(lambda: choose("cant_tell"), None, item_out, **quiet)
        bk.click(back, None, item_out, **quiet)
        skel.change(toggle_skel, skel, [img, ia, ib], **quiet)
        demo.load(resume, None, item_out)

    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
                js=KEY_JS)

if __name__ == "__main__":
    main()
