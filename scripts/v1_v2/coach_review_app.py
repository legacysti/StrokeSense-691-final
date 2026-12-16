"""Click-through app for the blind coaching review (fills data/coach_review_form.csv).

    python scripts/coach_review_app.py        -> http://127.0.0.1:7864

Shows results/coach_review/item_XX.jpg one at a time. Never reads key.csv (the review stays blind).

    python scripts/coach_review_app.py --check 1000014611,1000014614
adds "check" items for specific clips (not blind): the clip's video plays, and the question is whether the
serve was a full serve or held back. Added once; existing answers are never touched.
Local only (127.0.0.1, no share link, analytics off); saves after every item; resumes where you left off.
"""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # fully offline

import logging  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

logging.getLogger("asyncio").setLevel(logging.CRITICAL)  # Windows ConnectionResetError noise

ROOT = Path(__file__).resolve().parents[1]
SHEETS = ROOT / "results" / "coach_review"
FORM = ROOT / "data" / "coach_review_form.csv"
COLS = ["mo_category", "mo_degrees", "left_right_swapped_in_skeleton", "notes"]
TURN = ["A square (<45°)", "B partial (45-80°)", "C side-on (80-100°)", "D back starting to show (100-125°)",
        "E most of the back (>125°)", "can't tell"]
SERVE = ["straight", "slight bend", "clearly bent", "can't tell"]
SWAP = ["no", "yes", "not sure"]
CHECK = ["full serve", "held back (not a full serve)", "can't tell"]
VIDEOS = ROOT / "videos"


def load() -> pd.DataFrame:
    return pd.read_csv(FORM, dtype=str).fillna("")


def save(d: pd.DataFrame) -> None:
    tmp = FORM.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    os.replace(tmp, FORM)  # atomic


def add_checks(clips: list[str]) -> None:
    d = load()
    if "clip" not in d.columns:
        d["clip"] = ""
    have = set(d["clip"])
    new = [c for c in clips if c and c not in have]
    n0 = int((d.kind == "check").sum())
    rows = [{"item": f"C{n0 + k + 1}", "kind": "check", "clip": c,
             "question": "Shadow serve flagged as bent: full serve or held back?", **{k2: "" for k2 in COLS}}
            for k, c in enumerate(new)]
    if rows:
        save(pd.concat([d, pd.DataFrame(rows)], ignore_index=True).fillna(""))
        print(f"added check items for {new}")


def first_open(d: pd.DataFrame) -> int:
    empty = d.index[d.mo_category == ""]
    return int(empty[0]) if len(empty) else 0


def view(i: int):
    d = load()
    r = d.iloc[i]
    turn, check = r.kind == "turn", r.kind == "check"
    done = int((d.mo_category != "").sum())
    deg = float(r.mo_degrees) if r.mo_degrees not in ("", "nan") else None
    if check:
        q = (f"**Clip {r['clip']} (shadow serve, flagged as bent at contact).** "
             "Watch the video: was this a full serve, or held back?")
        return (gr.update(value=None, visible=False), gr.update(value=str(VIDEOS / f"{r['clip']}.mp4"), visible=True),
                f"### Check {r['item']} · {done}/{len(d)} answered\n{q}",
                gr.update(choices=CHECK, value=r.mo_category or None, label="This serve was"),
                gr.update(value=deg, label="Elbow at contact, your guess (optional)"),
                gr.update(value=r.left_right_swapped_in_skeleton or None, visible=False), r.notes, i)
    q = ("**How far are the shoulders turned in this frame?** (deepest turn before contact)" if turn
         else "**Racket arm at contact** (the highest, most extended point): straight, slight bend, or clearly bent?")
    return (gr.update(value=str(SHEETS / f"item_{r['item']}.jpg"), visible=True), gr.update(value=None, visible=False),
            f"### Item {r['item']} of {len(d)} · {done} answered\n{q}",
            gr.update(choices=TURN if turn else SERVE, value=r.mo_category or None,
                      label="Category" if turn else "Arm at contact"),
            gr.update(value=deg, label="Your degree guess" + (" (shoulder turn, 90 = side-on)" if turn
                                                                else " (elbow, 180 = straight)")),
            gr.update(value=r.left_right_swapped_in_skeleton or None, visible=True), r.notes, i)


def store(i, cat, deg, swap, notes, step):
    d = load()
    d.loc[i, COLS] = [cat or "", "" if deg is None else f"{deg:g}", swap or "", notes or ""]
    save(d)
    return view(max(0, min(len(d) - 1, i + step)))


def main() -> None:
    import sys
    if not FORM.exists():
        raise SystemExit("run python scripts\\coach_review_sheets.py first")
    if "--check" in sys.argv:
        add_checks(sys.argv[sys.argv.index("--check") + 1].split(","))
    start = first_open(load())
    with gr.Blocks(title="StrokeSense - blind coaching review") as app:
        idx = gr.State(start)
        head = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=3):
                img = gr.Image(type="filepath", show_label=False, height=620)
                vid = gr.Video(show_label=False, height=620, visible=False, loop=True)
            with gr.Column(scale=1):
                cat = gr.Radio(TURN, label="Category")
                deg = gr.Number(label="Your degree guess", precision=0)
                swap = gr.Radio(SWAP, label="Tracking error: is the ORANGE (right-side) arm NOT the racket arm? (a mislabel, not the natural turn)")
                notes = gr.Textbox(label="Notes (optional)", lines=2)
                with gr.Row():
                    back = gr.Button("◀ Save & back")
                    nxt = gr.Button("Save & next ▶", variant="primary")
                gr.Markdown("Saves to `data/coach_review_form.csv` on every click. "
                            "Don't open `results/coach_review/key.csv` until you're done.")
        outs = [img, vid, head, cat, deg, swap, notes, idx]
        app.load(lambda: view(start), outputs=outs)
        nxt.click(lambda i, c, g, s, n: store(i, c, g, s, n, +1), [idx, cat, deg, swap, notes], outs)
        back.click(lambda i, c, g, s, n: store(i, c, g, s, n, -1), [idx, cat, deg, swap, notes], outs)
    app.launch(server_name="127.0.0.1", server_port=7864, inbrowser=True, share=False)


if __name__ == "__main__":
    main()
