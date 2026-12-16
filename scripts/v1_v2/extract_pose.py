"""Extract keypoints for every clip in a manifest with one or more estimators. Resumable.

    python scripts/extract_pose.py --manifest data/manifest_thetis.csv --limit 20
    python scripts/extract_pose.py --manifest data/manifest_thetis.csv            # full run
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/keypoints"))
    ap.add_argument("--estimators", default="rtmpose,vitpose,mediapipe")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    ap.add_argument("--mp-model", type=Path, default=Path("models/pose_landmarker_heavy.task"))
    args = ap.parse_args()

    # On Windows, let onnxruntime-gpu use the CUDA/cuDNN DLLs that ship with the torch cu128 wheel.
    try:
        import torch  # noqa: F401
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        print("onnxruntime providers:", ort.get_available_providers())
    except ImportError:
        pass

    from strokesense.pose.extract import (MediaPipePose, TopDown, ensure_mediapipe_model,
                                          read_video, save_npz)

    names = [n.strip() for n in args.estimators.split(",") if n.strip()]
    df = pd.read_csv(args.manifest)
    if args.limit:
        # spread the smoke test across strokes and subjects instead of taking the first N
        df = df.sample(n=min(args.limit, len(df)), random_state=0)

    topdown = TopDown([n for n in names if n in ("rtmpose", "vitpose")], device=args.device) \
        if {"rtmpose", "vitpose"} & set(names) else None
    mp_pose = MediaPipePose(ensure_mediapipe_model(args.mp_model)) if "mediapipe" in names else None
    if topdown:
        for model, provs in topdown.providers().items():
            on = provs[0] if provs else "none"
            print(f"  {model:8s} runs on {on}")
            if args.device == "cuda" and on != "CUDAExecutionProvider":
                print(f"  WARNING: {model} fell back to {on}; extraction will be slow")
    if mp_pose:
        print("  mediapipe runs on CPU (MediaPipe has no Windows GPU path; expected)")

    failures, t0 = [], time.time()
    for row in tqdm(df.itertuples(), total=len(df)):
        targets = {n: args.out / n / f"{row.clip_id}.npz" for n in names}
        todo = [n for n, p in targets.items() if not p.exists()]
        if not todo:
            continue
        src = args.data_root / row.path
        try:
            video = read_video(src)
            results = {}
            if topdown and ({"rtmpose", "vitpose"} & set(todo)):
                results.update(topdown.run(video))
            if mp_pose and "mediapipe" in todo:
                results["mediapipe"] = mp_pose.run(video)
            for n in todo:
                save_npz(targets[n], results[n], video, n, row.path, src.stat().st_size)
        except Exception as e:  # log and keep going; failures are reported, not hidden
            failures.append({"clip_id": row.clip_id, "error": repr(e)})
            traceback.print_exc()

    print(f"done in {(time.time() - t0) / 60:.1f} min, {len(failures)} failures")
    if failures:
        log = args.out / "failures.csv"
        log.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(log, index=False)
        print(f"failure log: {log}")


if __name__ == "__main__":
    main()
