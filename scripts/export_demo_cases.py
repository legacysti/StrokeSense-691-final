"""Writes results/demo/demo_cases.json: the demo app's numbers only (no video, stills, overlays or keypoints).

    python scripts\\export_demo_cases.py                        (run from D:\\UH\\691\\final run)

Reads results/demo_cache_final/*/result.json (the 9 gallery clips) and the night-clip uploads in
results/demo_cache_final/uploads/. The cache itself stays on the laptop and is not part of the submission;
the notebook's demo section reads only the JSON written here. Labels, the acted-fault set and the
"uncertain" cut-off are read from scripts/demo_final.py, so they can't drift from the stage app.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
CACHE = RUN / "results" / "demo_cache_final"
OUT = RUN / "results" / "demo" / "demo_cases.json"
NIGHT_KEYS = {"z night test.mp4", "ScreenRecording_11-29-2026 23-44-43_1.mp4"}   # the same night clip, two file names


def app_constants() -> dict:
    tree = ast.parse((RUN / "scripts" / "demo_final.py").read_text(encoding="utf-8"))
    want, got = {"LOW_CONF", "GALLERY", "ACTED_FAULTS", "PORT"}, {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in want:
            got[node.targets[0].id] = ast.literal_eval(node.value)
    return got


def coach_numbers(c: dict | None) -> dict | None:
    if not c:
        return None
    return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in c.items()
            if k not in {"mark", "frame_raw", "turn_t64"} and not isinstance(v, (list, dict))}


def case(r: dict, low: float) -> dict:
    top = [(s, round(p, 4)) for s, p in r["top"][:3]]
    return {"truth": r.get("truth"), "pred": r["pred"], "top3": top, "confidence": top[0][1],
            "uncertain": top[0][1] < low, "style": round(r["skill"], 3), "pose_agreement": round(r["agreement"], 3),
            "fps": round(r["fps"], 1), "window_s": round(r["duration_s"], 2), "coach": coach_numbers(r.get("coach")),
            "contact": r.get("contact_note")}


def main() -> None:
    k = app_constants()
    low = k["LOW_CONF"]
    gallery = []
    for cid, label in k["GALLERY"]:
        r = json.loads((CACHE / cid.replace("/", "_") / "result.json").read_text(encoding="utf-8"))
        gallery.append({"clip": cid, "label": label, "acted_fault": cid in k["ACTED_FAULTS"], **case(r, low)})
    night, seen = [], set()
    for f in sorted((CACHE / "uploads").glob("*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("key") not in NIGHT_KEYS:
            continue
        c = case(r, low)
        sig = (c["pred"], c["confidence"], r.get("still_frame_raw"))
        if sig in seen:            # the same trim analysed again
            continue
        seen.add(sig)
        night.append({"run": f.parent.name, **c})
    out = {"source": "scripts/export_demo_cases.py from results/demo_cache_final (numbers only)",
           "app": {"file": "scripts/demo_final.py", "port": k.get("PORT"), "server": "127.0.0.1", "share": False,
                   "low_conf": low, "models": "models/final encoder_s0..s4, untuned, raw-probability ensemble"},
           "gallery": gallery, "night_clip_trims": night}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, "| gallery", len(gallery), "| night-clip trims", len(night))


if __name__ == "__main__":
    main()
