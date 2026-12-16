"""Click-to-label the gold keypoints: 13 joints per frame, one click each.

    python scripts/label_gold.py          # opens http://127.0.0.1:7861

The app asks for one joint at a time ("click: LEFT WRIST"). Label the person AS THEY APPEAR in
the picture: if they face you, their RIGHT side is on YOUR LEFT. Ignore which hand holds the
racket (some THETIS videos are mirrored; the pose models label by appearance too). If a joint
is hidden, click your best guess; use "Can't tell" only when you truly have no idea.
Every click is saved to data/gold/gold_labels.csv; stop and resume any time.
"""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # local only, no telemetry

import argparse
import csv
import datetime as dt
import logging
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

logging.getLogger("asyncio").setLevel(logging.CRITICAL)  # Windows stream-reset noise

JOINTS = ["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
PRETTY = {j: j.replace("l_", "LEFT ").replace("r_", "RIGHT ").replace("_", " ").upper() for j in JOINTS}
FIELDS = ["frame_id", "joint", "x", "y", "visible", "labeled_at"]
COL = {"l": (255, 140, 0), "r": (0, 160, 255), "n": (0, 220, 0)}  # BGR: left orange, right blue


def load_labels(path: Path) -> dict[str, dict[str, tuple]]:
    out: dict[str, dict[str, tuple]] = {}
    if path.exists():
        for r in csv.DictReader(path.open(newline="")):
            out.setdefault(r["frame_id"], {})[r["joint"]] = (
                float(r["x"]) if r["x"] else np.nan, float(r["y"]) if r["y"] else np.nan, int(r["visible"]))
    return out


def save_labels(path: Path, labels: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for fid, js in labels.items():
            for j, (x, y, v) in js.items():
                w.writerow([fid, j, "" if np.isnan(x) else round(x, 1), "" if np.isnan(y) else round(y, 1),
                            v, dt.datetime.now().isoformat(timespec="seconds")])
    tmp.replace(path)


def draw(img: np.ndarray, js: dict) -> np.ndarray:
    out = img.copy()
    r = max(3, img.shape[0] // 220)
    for j, (x, y, v) in js.items():
        if np.isnan(x):
            continue
        c = COL["n"] if j == "nose" else COL[j[0]]
        cv2.circle(out, (int(x), int(y)), r, c, -1)
        cv2.circle(out, (int(x), int(y)), r, (255, 255, 255), 1)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=Path("data/gold"))
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    frames = pd.read_csv(args.gold / "frames.csv")
    out = args.gold / "gold_labels.csv"
    labels = load_labels(out)
    fids = list(frames["frame_id"])

    def next_joint(fid: str) -> str | None:
        done = labels.get(fid, {})
        return next((j for j in JOINTS if j not in done), None)

    def first_open() -> int:
        return next((k for k, f in enumerate(fids) if next_joint(f) is not None), len(fids) - 1)

    crops = {r.frame_id: (int(r.x0), int(r.y0), int(r.x1), int(r.y1)) for r in frames.itertuples()} \
        if "x0" in frames else {}

    def crop_of(fid: str, img: np.ndarray) -> tuple[int, int, int, int]:
        return crops.get(fid, (0, 0, img.shape[1], img.shape[0]))

    def view(i: int):
        fid = fids[i]
        full = cv2.imread(str(args.gold / "frames" / f"{fid}.jpg"))
        x0, y0, x1, y1 = crop_of(fid, full)
        # draw in full-frame coords, then show the zoomed crop (clicks are mapped back in click())
        img = full
        nj = next_joint(fid)
        n_done = sum(1 for f in fids if next_joint(f) is None)
        prompt = (f"### Click: **{PRETTY[nj]}**" if nj else "### ✓ Frame done — press Next frame")
        head = f"Frame {i + 1} / {len(fids)} · `{fid}` · {n_done} frames complete"
        shown = draw(img, labels.get(fid, {}))[y0:y1, x0:x1]
        return i, shown, head, prompt

    def click(i: int, evt: gr.SelectData):
        fid = fids[i]
        nj = next_joint(fid)
        if nj is not None:
            full = cv2.imread(str(args.gold / "frames" / f"{fid}.jpg"))
            x0, y0, _, _ = crop_of(fid, full)
            x, y = evt.index  # pixel coords in the shown (cropped) image
            labels.setdefault(fid, {})[nj] = (float(x) + x0, float(y) + y0, 1)
            save_labels(out, labels)
        if next_joint(fid) is None and i < len(fids) - 1:
            return view(i + 1)
        return view(i)

    def cant_tell(i: int):
        fid = fids[i]
        nj = next_joint(fid)
        if nj is not None:
            labels.setdefault(fid, {})[nj] = (np.nan, np.nan, 0)
            save_labels(out, labels)
        if next_joint(fid) is None and i < len(fids) - 1:
            return view(i + 1)
        return view(i)

    def undo(i: int):
        fid = fids[i]
        js = labels.get(fid, {})
        last = next((j for j in reversed(JOINTS) if j in js), None)
        if last is None and i > 0:  # nothing on this frame: go back and undo the previous frame's last
            return undo(i - 1)
        if last:
            del js[last]
            save_labels(out, labels)
        return view(i)

    with gr.Blocks(title="StrokeSense gold keypoints") as demo:
        idx = gr.State(first_open())
        head = gr.Markdown()
        prompt = gr.Markdown()
        gr.Markdown("Label the person **as they appear**: facing you, their RIGHT is on YOUR LEFT. "
                    "Ignore the racket hand. Hidden joint → best guess. Dots: left = orange, right = blue.")
        with gr.Row():
            image = gr.Image(interactive=False, height=780, show_label=False, type="numpy")
            with gr.Column(scale=0, min_width=220):
                cant = gr.Button("Can't tell (skip joint)")
                und = gr.Button("↶ Undo last click")
                nxt = gr.Button("Next frame →")
                prv = gr.Button("← Previous frame")
        outs = [idx, image, head, prompt]
        demo.load(view, idx, outs)
        image.select(click, idx, outs)
        cant.click(cant_tell, idx, outs)
        und.click(undo, idx, outs)
        nxt.click(lambda i: view(min(i + 1, len(fids) - 1)), idx, outs)
        prv.click(lambda i: view(max(i - 1, 0)), idx, outs)

    demo.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
