"""Label the court clips, one video per swing, in recording order. Labels carry over.

    python scripts/label_court.py            # opens http://127.0.0.1:7860

Each clip auto-plays and loops. The dropdowns start with the previous clip's labels, so
inside a take you just press "Save + next". Change a dropdown only when the take changes
(the app warns when there was a long pause before a clip). Saves after every clip to
data/court_labels.csv, so you can stop and resume any time.
"""
from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # keep the app fully offline: no telemetry

import logging

# Windows: the browser closes a video stream on every clip switch and asyncio logs a harmless
# ConnectionResetError traceback each time. Hide that noise; real errors still surface.
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
import datetime as dt
import json
import subprocess
from pathlib import Path

import gradio as gr

PLAYERS = ["P1", "P2"]
STROKES = ["foreflat", "foreopen", "fslice", "backhand", "backhand2h", "bslice",
           "fvolley", "bvolley", "serflat"]
CONDITIONS = ["shadow", "ball", "fault"]
FAULTS = ["none", "no_unit_turn", "late_contact", "short_follow_through"]
STATUS = ["good", "mishit", "discard"]  # discard = false start / not a swing
EXPECTED = {"shadow": 5, "ball": 10, "fault": 5}
FIELDS = ["file", "idx", "created", "player", "stroke", "condition", "fault", "status", "labeled_at"]


def created_time(path: Path) -> dt.datetime | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                              "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True,
                             timeout=10).stdout.strip()
        return dt.datetime.fromisoformat(out.replace("Z", "+00:00")) if out else None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, default=Path("videos"))
    ap.add_argument("--out", type=Path, default=Path("data/court_labels.csv"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--start", type=int, default=0,
                    help="clip number to open at (1 = first). Default: first unlabeled clip")
    args = ap.parse_args()

    files = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in (".mp4", ".mov"))
    if not files:
        raise SystemExit(f"no videos in {args.videos}")
    cache = args.out.with_suffix(".times.json")
    if cache.exists():
        times = json.loads(cache.read_text())
    else:
        print(f"reading recording times of {len(files)} clips (once)...")
        times = {p.name: (t.isoformat() if (t := created_time(p)) else "") for p in files}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(times))

    labels: dict[str, dict] = {}
    if args.out.exists():
        with args.out.open(newline="") as fh:
            labels = {r["file"]: r for r in csv.DictReader(fh)}
        backup = args.out.with_name(args.out.stem + f".backup-{dt.datetime.now():%Y%m%d-%H%M%S}.csv")
        backup.write_bytes(args.out.read_bytes())  # every launch keeps a copy of the labels as they were
        print(f"{len(labels)} existing labels loaded; backup at {backup}")

    def save() -> None:
        tmp = args.out.with_suffix(".tmp")
        with tmp.open("w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            for p in files:
                if p.name in labels:
                    w.writerow(labels[p.name])
        tmp.replace(args.out)

    def gap_before(i: int) -> float | None:
        if i == 0 or not times.get(files[i].name) or not times.get(files[i - 1].name):
            return None
        a = dt.datetime.fromisoformat(times[files[i - 1].name])
        b = dt.datetime.fromisoformat(times[files[i].name])
        return (b - a).total_seconds()

    def defaults(i: int) -> dict:
        if files[i].name in labels:
            return labels[files[i].name]
        for j in range(i - 1, -1, -1):  # carry over from the nearest labeled clip before
            if files[j].name in labels:
                return labels[files[j].name]
        return {"player": "P1", "stroke": "foreflat", "condition": "shadow", "fault": "none", "status": "good"}

    def tally(i: int) -> str:
        d = defaults(i)
        key = (d["player"], d["stroke"], d["condition"], d["fault"])
        n = sum(1 for r in labels.values()
                if (r["player"], r["stroke"], r["condition"], r["fault"]) == key and r["status"] != "discard")
        exp = EXPECTED.get(d["condition"], 0)
        flag = "  ⚠️ more than expected: check whether some of these belong to the next take" if exp and n > exp else ""
        return f"**This take so far:** {n} / {exp or '?'} swings  ({' · '.join(key)}){flag}"

    def view(i: int):
        i = max(0, min(i, len(files) - 1))
        d = defaults(i)
        g = gap_before(i)
        done = len(labels)
        warn = ""
        if g is not None and g >= 15:
            warn = f"### ⚠️ {int(g)} s pause before this clip: probably a NEW TAKE, check the labels"
        head = (f"**Clip {i + 1} / {len(files)}** · `{files[i].name}` · "
                f"{'already labeled' if files[i].name in labels else 'not labeled yet'} · {done} labeled total")
        return (i, str(files[i]), head, warn, d["player"], d["stroke"], d["condition"], d["fault"],
                "good" if files[i].name not in labels else d["status"], tally(i))

    def save_next(i, player, stroke, condition, fault, status):
        if condition != "fault":
            fault = "none"
        labels[files[i].name] = {"file": files[i].name, "idx": i, "created": times.get(files[i].name, ""),
                                 "player": player, "stroke": stroke, "condition": condition,
                                 "fault": fault, "status": status,
                                 "labeled_at": dt.datetime.now().isoformat(timespec="seconds")}
        save()
        return view(i + 1)

    first_unlabeled = next((k for k, p in enumerate(files) if p.name not in labels), len(files) - 1)
    if args.start:
        first_unlabeled = max(0, min(args.start - 1, len(files) - 1))

    with gr.Blocks(title="StrokeSense court labels") as demo:
        idx = gr.State(first_unlabeled)
        head = gr.Markdown()
        warn = gr.Markdown()
        with gr.Row():
            video = gr.Video(autoplay=True, loop=True, height=520, interactive=False, show_label=False)
            with gr.Column():
                player = gr.Radio(PLAYERS, label="Player (P1 = friend, pro · P2 = mo, semi-pro)")
                stroke = gr.Dropdown(STROKES, label="Stroke")
                condition = gr.Radio(CONDITIONS, label="Condition")
                fault = gr.Radio(FAULTS, label="Fault (picking one sets Condition = fault)")
                status = gr.Radio(STATUS, label="Status (discard = false start / no swing)")
                count = gr.Markdown()
                nxt = gr.Button("✓ Save + next", variant="primary", size="lg")
                with gr.Row():
                    back = gr.Button("← Previous")
                    skip = gr.Button("Next without saving →")

        outs = [idx, video, head, warn, player, stroke, condition, fault, status, count]
        demo.load(view, idx, outs)
        # Keep condition and fault consistent as you click (user input only, not programmatic updates).
        fault.input(lambda f, c: "fault" if f != "none" else ("ball" if c == "fault" else c),
                    [fault, condition], condition)
        condition.input(lambda c, f: f if c == "fault" else "none", [condition, fault], fault)
        nxt.click(save_next, [idx, player, stroke, condition, fault, status], outs)
        back.click(lambda i: view(i - 1), idx, outs)
        skip.click(lambda i: view(i + 1), idx, outs)

    demo.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=True,
                allowed_paths=[str(args.videos.resolve())])


if __name__ == "__main__":
    main()
