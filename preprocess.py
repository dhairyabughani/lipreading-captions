"""Mouth-region extraction.

Lip detection backends (tried in this order, or force one with --backend / backend=):
  1. mediapipe "solutions" Face Mesh   (older mediapipe, < 0.10.21)
  2. mediapipe "tasks" FaceLandmarker  (current mediapipe; downloads a ~4 MB model file once)
  3. OpenCV Haar face detector         (no extra downloads; coarser mouth box, frontal faces only)

As a library:  extract_mouth_clip(frames) -> uint8 array (T, 64, 128)
As a script:   python preprocess.py --grid-root data/grid --out data/cache
               (crops every GRID video once and stores it as .npy for fast training)
"""
import argparse
import os
import re
import urllib.request
from glob import glob

import cv2
import numpy as np
from tqdm import tqdm

from utils import FPS, IMG_H, IMG_W

# Standard Face Mesh lip landmark indices (outer + inner lip contours).
LIP_IDS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
           78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "lipreading")


def read_frames(path: str, target_fps: int = FPS):
    """Read a video and resample it to target_fps. Returns a list of BGR frames and the source fps."""
      if not os.path.exists(path):
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"Could not read any frames from {path}")
    if abs(src_fps - target_fps) > 0.5:
        n_out = max(int(round(len(frames) * target_fps / src_fps)), 1)
        idx = np.linspace(0, len(frames) - 1, n_out).round().astype(int)
        frames = [frames[i] for i in idx]
    return frames, src_fps


# ----------------------------------------------------------------------------------------
# Detectors: each has .detect(bgr_frame) -> (cx, cy, lip_width_px) or None, and .close()
# ----------------------------------------------------------------------------------------
class _LegacyMeshDetector:
    def __init__(self):
        import mediapipe as mp
        self.mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                                    refine_landmarks=False, min_detection_confidence=0.3)

    def detect(self, frame):
        h, w = frame.shape[:2]
        res = self.mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None
        return _lip_box(res.multi_face_landmarks[0].landmark, w, h)

    def close(self):
        self.mesh.close()


class _TasksLandmarkerDetector:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        model_path = os.path.join(MODEL_DIR, "face_landmarker.task")
        if not os.path.exists(model_path):
            os.makedirs(MODEL_DIR, exist_ok=True)
            print(f"Downloading face landmarker model to {model_path} ...")
            urllib.request.urlretrieve(LANDMARKER_URL, model_path)
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def detect(self, frame):
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(img)
        if not res.face_landmarks:
            return None
        return _lip_box(res.face_landmarks[0], w, h)

    def close(self):
        self.landmarker.close()


class _HaarDetector:
    """Coarse fallback: detect the face, assume the mouth sits in its lower third."""

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        if self.cascade.empty():
            raise RuntimeError(
                "OpenCV Haar cascade file not found (OpenCV 5 no longer bundles it). "
                "Install MediaPipe (pip install mediapipe) or use OpenCV 4: pip install 'opencv-python<5'")

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return (x + w / 2, y + 0.76 * h, 0.43 * w)

    def close(self):
        pass


def _lip_box(landmarks, w, h):
    xs = np.array([landmarks[i].x * w for i in LIP_IDS])
    ys = np.array([landmarks[i].y * h for i in LIP_IDS])
    return ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.max() - xs.min())


def make_detector(backend: str = "auto"):
    if backend in ("auto", "mediapipe"):
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions"):
                return _LegacyMeshDetector()
            return _TasksLandmarkerDetector()
        except Exception as e:
            if backend == "mediapipe":
                raise
            print(f"[preprocess] mediapipe unavailable ({e}); falling back to OpenCV Haar detector")
    return _HaarDetector()


# ----------------------------------------------------------------------------------------
def _smooth(arr: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(arr.shape[1])], 1)


def extract_mouth_clip(frames, box_scale: float = 1.9, detector=None, backend: str = "auto") -> np.ndarray:
    """Detect lips in each frame, smooth the crop box over time, return grayscale 64x128 crops.

    Pass a pre-built `detector` (from make_detector) when processing many videos, so the
    detector is created only once.
    """
    own = detector is None
    detector = detector or make_detector(backend)
    try:
        boxes = []  # (cx, cy, lip_width) per frame, NaN when no face found
        for frame in frames:
            b = detector.detect(frame)
            boxes.append([np.nan] * 3 if b is None else list(b))
    finally:
        if own:
            detector.close()

    boxes = np.array(boxes, dtype=np.float64)
    if np.isnan(boxes).all():
        raise ValueError("No face detected in the video.")
    # fill gaps by interpolation, then smooth to avoid jitter
    for c in range(3):
        col = boxes[:, c]
        valid = ~np.isnan(col)
        boxes[:, c] = np.interp(np.arange(len(col)), np.flatnonzero(valid), col[valid])
    boxes = _smooth(boxes, 5)

    clip = []
    for frame, (cx, cy, lw) in zip(frames, boxes):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bw = max(lw * box_scale, 16.0)
        bh = bw * IMG_H / IMG_W
        patch = cv2.getRectSubPix(gray, (int(round(bw)), int(round(bh))), (float(cx), float(cy)))
        clip.append(cv2.resize(patch, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA))
    return np.stack(clip).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-root", required=True, help="folder containing s1/, s2/, ... with .mpg files")
    ap.add_argument("--out", required=True, help="cache folder for cropped .npy clips")
    ap.add_argument("--backend", default="auto", choices=["auto", "mediapipe", "haar"])
    args = ap.parse_args()

    detector = make_detector(args.backend)
    speakers = sorted(d for d in os.listdir(args.grid_root) if re.fullmatch(r"s\d+", d))
    for spk in speakers:
        os.makedirs(os.path.join(args.out, spk), exist_ok=True)
        for vid in tqdm(sorted(glob(os.path.join(args.grid_root, spk, "*.mpg"))), desc=spk):
            dst = os.path.join(args.out, spk, os.path.splitext(os.path.basename(vid))[0] + ".npy")
            if os.path.exists(dst):
                continue
            try:
                frames, _ = read_frames(vid)
                np.save(dst, extract_mouth_clip(frames, detector=detector))
            except Exception as e:  # skip broken clips but keep going
                print(f"skip {vid}: {e}")
    detector.close()


if __name__ == "__main__":
    main()
