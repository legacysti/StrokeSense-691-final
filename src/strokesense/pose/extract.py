"""Run pose estimators over a video and save one .npz per (clip, estimator).

Estimators (different training lineages on purpose, see PRD Layer 1):
  rtmpose    RTMPose-m body7 (rtmlib), top-down on a shared YOLOX-m person box
  vitpose    ViTPose-B COCO (easy_ViTPose ONNX via rtmlib), same shared person box
  mediapipe  BlazePose heavy (MediaPipe Tasks), its own detector, 33 -> COCO-17

.npz contents: kp float32[T, 17, 3] (x_px, y_px, conf), box float32[T, 4],
fps, width, height, estimator, src (relative path), src_size (bytes).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from strokesense.constants import MEDIAPIPE33_TO_COCO17

RTM_DET_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
               "yolox_m_8xb8-300e_humanart-c2c7a14a.zip")
RTM_POSE_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip")
VITPOSE_URL = "https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/coco/vitpose-b-coco.onnx"
MEDIAPIPE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                 "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")


@dataclass
class Video:
    frames: list[np.ndarray]  # BGR
    fps: float
    width: int
    height: int


def read_video(path: str | os.PathLike, max_frames: int | None = None) -> Video:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise IOError(f"no frames decoded: {path}")
    h, w = frames[0].shape[:2]
    return Video(frames, float(fps), w, h)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def select_person(boxes: np.ndarray, prev: np.ndarray | None) -> np.ndarray | None:
    """Pick the hitter: largest box on the first frame, then the box best overlapping the
    previous one (falls back to largest). Keeps the tracker off a feeder/coach in frame."""
    if boxes is None or len(boxes) == 0:
        return None
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    if prev is not None:
        ious = np.array([_iou(b, prev) for b in boxes])
        if ious.max() > 0.1:
            return boxes[int(ious.argmax())]
    return boxes[int(areas.argmax())]


class TopDown:
    """YOLOX person detection shared by RTMPose and ViTPose, so they see the same box."""

    def __init__(self, names: list[str], device: str = "cuda"):
        from rtmlib import YOLOX, RTMPose, ViTPose  # imported lazily: heavy, GPU
        self.det = YOLOX(RTM_DET_URL, model_input_size=(640, 640), backend="onnxruntime", device=device)
        self.models = {}
        if "rtmpose" in names:
            self.models["rtmpose"] = RTMPose(RTM_POSE_URL, model_input_size=(192, 256),
                                             backend="onnxruntime", device=device)
        if "vitpose" in names:
            self.models["vitpose"] = ViTPose(VITPOSE_URL, model_input_size=(192, 256),
                                             backend="onnxruntime", device=device)

    def providers(self) -> dict[str, list[str]]:
        """Execution providers each ONNX session actually got (CUDA can silently fall back to CPU)."""
        out = {"yolox": self.det.session.get_providers()}
        out.update({n: m.session.get_providers() for n, m in self.models.items()})
        return out

    def run(self, video: Video) -> dict[str, dict]:
        T = len(video.frames)
        out = {n: {"kp": np.full((T, 17, 3), np.nan, np.float32),
                   "box": np.full((T, 4), np.nan, np.float32)} for n in self.models}
        prev = None
        for t, frame in enumerate(video.frames):
            box = select_person(self.det(frame), prev)
            if box is None:
                continue
            prev = box
            for name, model in self.models.items():
                k, s = model(frame, bboxes=[box.tolist()])
                out[name]["kp"][t, :, :2] = k[0]
                out[name]["kp"][t, :, 2] = s[0]
                out[name]["box"][t] = box
        return out


class MediaPipePose:
    def __init__(self, model_path: str | os.PathLike):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
        self._mp = mp
        self._opts = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._cls = PoseLandmarker

    def run(self, video: Video) -> dict:
        T = len(video.frames)
        kp = np.full((T, 17, 3), np.nan, np.float32)
        fps = video.fps if video.fps > 0 else 30.0
        # New landmarker per clip: VIDEO mode needs monotonically increasing timestamps.
        with self._cls.create_from_options(self._opts) as lm:
            for t, frame in enumerate(video.frames):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                res = lm.detect_for_video(img, int(round(t * 1000 / fps)))
                if not res.pose_landmarks:
                    continue
                lms = res.pose_landmarks[0]
                for c, m in enumerate(MEDIAPIPE33_TO_COCO17):
                    p = lms[m]
                    kp[t, c] = (p.x * video.width, p.y * video.height, p.visibility)
        return {"kp": kp, "box": np.full((T, 4), np.nan, np.float32)}


def ensure_mediapipe_model(dst: Path) -> Path:
    dst = Path(dst)
    if not dst.exists():
        import urllib.request
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading MediaPipe model -> {dst}")
        urllib.request.urlretrieve(MEDIAPIPE_URL, dst)
    return dst


def save_npz(path: Path, res: dict, video: Video, estimator: str, src_rel: str, src_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, kp=res["kp"], box=res["box"], fps=video.fps, width=video.width,
                        height=video.height, estimator=estimator, src=src_rel, src_size=src_size)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written file that looks done


def load_npz(path: str | os.PathLike) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
