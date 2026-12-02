"""Hardware & simulated 3D hand trackers (Controller input providers).

OakDDepthHandTracker fuses:
  1. MediaPipe 21-point Hand Landmarker on the OAK-D's mirrored RGB stream
     (locks cleanly onto your index fingertip #8 — never jumps to torso/desk).
  2. OAK-D's aligned hardware StereoDepth map sampled across the palm landmarks
     for rock-steady real-world Z distance in meters.

If `mediapipe` is not installed, it gracefully falls back to depth-only blob
tracking and prints the `pip install mediapipe` command.
"""

from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import depthai as dai
except ImportError:
    dai = None

try:
    import mediapipe as mp
except ImportError:
    mp = None


HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_CACHE_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# Palm landmark indices (wrist + 4 MCP knuckles) — stable flat surface for stereo depth
PALM_INDICES = (0, 5, 9, 13, 17)
THUMB_TIP = 4
INDEX_TIP = 8


@dataclass
class TrackerObservation:
    """Single-frame output from any hand tracker backend."""

    rgb_frame: np.ndarray                                    # Mirrored BGR frame (H, W, 3)
    depth_mm: Optional[np.ndarray]                           # Mirrored uint16 aligned depth map (H, W)
    detected: bool = False
    x: float = 0.5                                           # Normalized index fingertip X [0, 1]
    y: float = 0.5                                           # Normalized index fingertip Y [0, 1]
    z_m: float = 0.0                                         # Physical palm distance in meters
    confidence: float = 0.0
    landmarks: List[Tuple[float, float]] = field(default_factory=list)
    hand_pose: str = "NONE"                                  # "POINT", "OPEN", "FIST", "NONE"
    is_pinching: bool = False
    backend_name: str = "depth-only"


class BaseHandTracker:
    """Interface implemented by hardware and simulated trackers."""

    def start(self) -> None:
        raise NotImplementedError

    def read(self, min_valid_m: float, hover_max_m: float) -> Optional[TrackerObservation]:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# MediaPipe 21-Point Hand Detector (Supports Tasks API & Legacy Solutions API)
# ---------------------------------------------------------------------------

class MediaPipeHandDetector:
    """Wraps MediaPipe HandLandmarker (Tasks API) or legacy mp.solutions.hands."""

    def __init__(self) -> None:
        self.available: bool = False
        self.mode: str = "none"
        self._detector = None
        self._start_ms: int = int(time.monotonic() * 1000)

        if mp is None:
            return

        # 1. Try modern MediaPipe Tasks API (standard in mediapipe >= 0.10)
        if hasattr(mp, "tasks"):
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                model_path = self._ensure_model_file()
                options = mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=0.55,
                    min_hand_presence_confidence=0.55,
                    min_tracking_confidence=0.55,
                )
                self._detector = mp_vision.HandLandmarker.create_from_options(options)
                self.available = True
                self.mode = "mediapipe-tasks"
                return
            except Exception as exc:
                print(f"[WARN] MediaPipe Tasks HandLandmarker init failed: {exc}")

        # 2. Fallback to legacy mp.solutions.hands
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self._detector = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.55,
                    min_tracking_confidence=0.55,
                )
                self.available = True
                self.mode = "mediapipe-solutions"
            except Exception as exc:
                print(f"[WARN] MediaPipe legacy Hands init failed: {exc}")

    @staticmethod
    def _ensure_model_file() -> Path:
        if MODEL_CACHE_PATH.exists() and MODEL_CACHE_PATH.stat().st_size > 100_000:
            return MODEL_CACHE_PATH
        MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe hand_landmarker.task (~7.5 MB) to {MODEL_CACHE_PATH}...")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(MODEL_CACHE_PATH))
        return MODEL_CACHE_PATH

    def detect(self, bgr_frame: np.ndarray) -> List[Tuple[float, float]]:
        """Return 21 normalized (x, y) hand landmarks, or [] if no hand found."""
        if not self.available or self._detector is None:
            return []

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        if self.mode == "mediapipe-tasks":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(1, int(time.monotonic() * 1000) - self._start_ms)
            result = self._detector.detect_for_video(mp_image, ts_ms)
            if not result.hand_landmarks:
                return []
            return [(float(lm.x), float(lm.y)) for lm in result.hand_landmarks[0]]

        if self.mode == "mediapipe-solutions":
            result = self._detector.process(rgb)
            if not result.multi_hand_landmarks:
                return []
            return [(float(lm.x), float(lm.y)) for lm in result.multi_hand_landmarks[0].landmark]

        return []

    def close(self) -> None:
        if self._detector is not None and hasattr(self._detector, "close"):
            try:
                self._detector.close()
            except Exception:
                pass


def sample_palm_depth_m(
    depth_mm: np.ndarray,
    landmarks: List[Tuple[float, float]],
    min_valid_m: float,
    hover_max_m: float,
) -> float:
    """Sample robust median stereo depth (meters) across the palm landmarks."""
    h, w = depth_mm.shape[:2]
    min_mm = int(min_valid_m * 1000)
    max_mm = int((hover_max_m + 0.5) * 1000)
    samples = []

    for idx in PALM_INDICES:
        if idx >= len(landmarks):
            continue
        px = int(np.clip(landmarks[idx][0] * w, 0, w - 1))
        py = int(np.clip(landmarks[idx][1] * h, 0, h - 1))
        patch = depth_mm[max(0, py - 6) : min(h, py + 7), max(0, px - 6) : min(w, px + 7)]
        valid = patch[(patch >= min_mm) & (patch <= max_mm)]
        if valid.size > 0:
            samples.append(float(np.median(valid)))

    if not samples:
        # Fallback: sample around index fingertip
        ix = int(np.clip(landmarks[INDEX_TIP][0] * w, 0, w - 1))
        iy = int(np.clip(landmarks[INDEX_TIP][1] * h, 0, h - 1))
        patch = depth_mm[max(0, iy - 10) : min(h, iy + 11), max(0, ix - 10) : min(w, ix + 11)]
        valid = patch[(patch >= min_mm) & (patch <= max_mm)]
        if valid.size > 0:
            return float(np.median(valid)) / 1000.0
        return 0.0

    return float(np.median(samples)) / 1000.0


def detect_pinch(landmarks: List[Tuple[float, float]]) -> bool:
    """Return True if thumb tip (#4) and index fingertip (#8) are pinched together."""
    if len(landmarks) <= max(THUMB_TIP, INDEX_TIP, 9):
        return False
    wx, wy = landmarks[0]
    mx, my = landmarks[9]
    palm_size = math.hypot(mx - wx, my - wy)
    if palm_size < 0.02:
        return False

    tx, ty = landmarks[THUMB_TIP]
    ix, iy = landmarks[INDEX_TIP]
    pinch_dist = math.hypot(ix - tx, iy - ty)
    return (pinch_dist / palm_size) < 0.36


def classify_hand_pose(landmarks: List[Tuple[float, float]]) -> str:
    """Classify hand into POINT (index only), OPEN (2+ fingers), or FIST.

    Uses wrist-to-tip vs wrist-to-PIP knuckle distance ratio so it works
    reliably regardless of hand tilt or camera angle.
    """
    if len(landmarks) < 21:
        return "NONE"

    wx, wy = landmarks[0]

    def is_extended(tip_idx: int, pip_idx: int, margin: float = 1.12) -> bool:
        tx, ty = landmarks[tip_idx]
        px, py = landmarks[pip_idx]
        return math.hypot(tx - wx, ty - wy) > math.hypot(px - wx, py - wy) * margin

    index_up = is_extended(8, 6, margin=1.10)
    middle_up = is_extended(12, 10, margin=1.12)
    ring_up = is_extended(16, 14, margin=1.12)
    pinky_up = is_extended(20, 18, margin=1.12)

    if index_up and not middle_up and not ring_up:
        return "POINT"
    if index_up and (middle_up or ring_up or pinky_up):
        return "OPEN"
    if not index_up and not middle_up and not ring_up and not pinky_up:
        return "FIST"
    return "OPEN"


# ---------------------------------------------------------------------------
# Fallback: Depth-Only Hand Segmentation (used only if mediapipe is missing)
# ---------------------------------------------------------------------------

def extract_hand_from_depth(
    depth_mm: np.ndarray,
    min_valid_m: float,
    hover_max_m: float,
) -> Tuple[bool, float, float, float, float]:
    h, w = depth_mm.shape[:2]
    min_mm = int(min_valid_m * 1000)
    max_mm = int(hover_max_m * 1000)

    in_zone = (depth_mm >= min_mm) & (depth_mm <= max_mm)
    zone_pixels = depth_mm[in_zone]
    if zone_pixels.size < 250:
        return False, 0.5, 0.5, 0.0, 0.0

    nearest_mm = float(np.percentile(zone_pixels, 5))
    slice_mask = ((depth_mm >= max(min_mm, nearest_mm - 30)) & (depth_mm <= nearest_mm + 120)).astype(
        np.uint8
    ) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    slice_mask = cv2.morphologyEx(slice_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(slice_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, 0.5, 0.5, 0.0, 0.0

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < (h * w) * 0.0025:
        return False, 0.5, 0.5, 0.0, 0.0

    moments = cv2.moments(largest)
    if moments["m00"] <= 0:
        return False, 0.5, 0.5, 0.0, 0.0

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    z_m = nearest_mm / 1000.0
    return True, float(np.clip(cx / w, 0.0, 1.0)), float(np.clip(cy / h, 0.0, 1.0)), z_m, 0.6


# ---------------------------------------------------------------------------
# OAK-D Hardware Tracker
# ---------------------------------------------------------------------------

class OakDDepthHandTracker(BaseHandTracker):
    """Real-time OAK-D RGB + StereoDepth + MediaPipe 21-point Hand Tracker."""

    def __init__(self, width: int = 800, height: int = 500, flip_180: bool = False) -> None:
        self.width = width
        self.height = height
        self.flip_180 = flip_180
        self._pipeline = None
        self._q_rgb = None
        self._q_depth = None
        self._last_rgb: Optional[np.ndarray] = None
        self._last_depth: Optional[np.ndarray] = None
        self._mp_detector: Optional[MediaPipeHandDetector] = None

    def start(self) -> None:
        if dai is None:
            raise RuntimeError("depthai is not installed. Run: pip install depthai opencv-python")

        self._mp_detector = MediaPipeHandDetector()
        if self._mp_detector.available:
            print(f"[TRACKER] Using {self._mp_detector.mode} (21-point hand skeleton + OAK-D stereo depth)")
        else:
            print(
                "[TRACKER] 'mediapipe' not installed — falling back to depth-only blob tracking.\n"
                "          For rock-solid fingertip tracking, run: pip install mediapipe"
            )

        self._pipeline = dai.Pipeline()

        cam_rgb = self._pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        rgb_out = cam_rgb.requestOutput((640, 400), dai.ImgFrame.Type.BGR888p)

        mono_left = self._pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        mono_right = self._pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = self._pipeline.create(dai.node.StereoDepth)
        stereo.setRectification(True)
        stereo.setLeftRightCheck(True)
        stereo.setOutputSize(640, 400)
        try:
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        except Exception:
            pass

        try:
            mono_left.requestOutput((640, 400)).link(stereo.left)
            mono_right.requestOutput((640, 400)).link(stereo.right)
        except Exception:
            mono_left.requestFullResolutionOutput().link(stereo.left)
            mono_right.requestFullResolutionOutput().link(stereo.right)

        self._q_rgb = rgb_out.createOutputQueue(maxSize=2, blocking=False)
        self._q_depth = stereo.depth.createOutputQueue(maxSize=2, blocking=False)
        self._pipeline.start()

    def _orient_frame(self, frame: np.ndarray, is_depth: bool) -> np.ndarray:
        if self.flip_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        # Mirror horizontally so moving your hand right moves the cursor right
        frame = cv2.flip(frame, 1)
        interp = cv2.INTER_NEAREST if is_depth else cv2.INTER_LINEAR
        return cv2.resize(frame, (self.width, self.height), interpolation=interp)

    def read(self, min_valid_m: float, hover_max_m: float) -> Optional[TrackerObservation]:
        if self._pipeline is None or not self._pipeline.isRunning():
            return None

        in_rgb = self._q_rgb.tryGet()
        in_depth = self._q_depth.tryGet()

        if in_rgb is not None:
            self._last_rgb = self._orient_frame(in_rgb.getCvFrame(), is_depth=False)
        if in_depth is not None:
            self._last_depth = self._orient_frame(in_depth.getCvFrame(), is_depth=True)

        if self._last_rgb is None:
            return None

        # Primary path: MediaPipe 21-point hand skeleton + OAK-D hardware stereo depth
        if self._mp_detector is not None and self._mp_detector.available:
            landmarks = self._mp_detector.detect(self._last_rgb)
            if not landmarks:
                return TrackerObservation(
                    rgb_frame=self._last_rgb,
                    depth_mm=self._last_depth,
                    detected=False,
                    backend_name=self._mp_detector.mode,
                )

            ix, iy = landmarks[INDEX_TIP]
            z_m = (
                sample_palm_depth_m(self._last_depth, landmarks, min_valid_m, hover_max_m)
                if self._last_depth is not None
                else 0.75
            )
            pinching = detect_pinch(landmarks)
            pose = classify_hand_pose(landmarks)
            return TrackerObservation(
                rgb_frame=self._last_rgb,
                depth_mm=self._last_depth,
                detected=True,
                x=float(np.clip(ix, 0.0, 1.0)),
                y=float(np.clip(iy, 0.0, 1.0)),
                z_m=z_m,
                confidence=1.0,
                landmarks=landmarks,
                hand_pose=pose,
                is_pinching=pinching,
                backend_name=self._mp_detector.mode,
            )

        # Fallback path: depth-only segmentation
        if self._last_depth is None:
            return TrackerObservation(rgb_frame=self._last_rgb, depth_mm=None)

        detected, nx, ny, z_m, conf = extract_hand_from_depth(
            self._last_depth, min_valid_m=min_valid_m, hover_max_m=hover_max_m
        )
        return TrackerObservation(
            rgb_frame=self._last_rgb,
            depth_mm=self._last_depth,
            detected=detected,
            x=nx,
            y=ny,
            z_m=z_m,
            confidence=conf,
            backend_name="depth-only",
        )

    def stop(self) -> None:
        if self._mp_detector is not None:
            self._mp_detector.close()
            self._mp_detector = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None


class SimulatedHandTracker(BaseHandTracker):
    """Mouse-driven 3D hand simulator for testing or presentation backup."""

    def __init__(self, width: int = 800, height: int = 500) -> None:
        self.width = width
        self.height = height
        self._mx: float = 0.5
        self._my: float = 0.5
        self._z_m: float = 0.85
        self._pressed: bool = False
        self._active: bool = False

    def start(self) -> None:
        pass

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self._active = True
            self._mx = x / float(self.width)
            self._my = y / float(self.height)
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pressed = True
            self._z_m = 0.48
        elif event == cv2.EVENT_LBUTTONUP:
            self._pressed = False
            self._z_m = 0.85
        elif event == cv2.EVENT_MOUSEWHEEL:
            step = -0.05 if flags > 0 else 0.05
            self._z_m = float(np.clip(self._z_m + step, 0.30, 1.12))

    def read(self, min_valid_m: float, hover_max_m: float) -> Optional[TrackerObservation]:
        frame = np.full((self.height, self.width, 3), (22, 26, 34), dtype=np.uint8)
        for gx in range(0, self.width, 40):
            cv2.line(frame, (gx, 0), (gx, self.height), (32, 38, 48), 1)
        for gy in range(0, self.height, 40):
            cv2.line(frame, (0, gy), (self.width, gy), (32, 38, 48), 1)

        cv2.putText(
            frame,
            "SIMULATION MODE (Mouse Move = X/Y | Left-Click = Touch/Pinch | Wheel = Depth Z)",
            (18, self.height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (130, 155, 170),
            1,
            cv2.LINE_AA,
        )

        depth_mm = np.full((self.height, self.width), 1800, dtype=np.uint16)
        if self._active:
            cx, cy = int(self._mx * self.width), int(self._my * self.height)
            cv2.circle(depth_mm, (cx, cy), 34, int(self._z_m * 1000), -1)

        return TrackerObservation(
            rgb_frame=frame,
            depth_mm=depth_mm,
            detected=self._active,
            x=self._mx,
            y=self._my,
            z_m=self._z_m,
            confidence=1.0 if self._active else 0.0,
            hand_pose="POINT" if self._pressed else "OPEN",
            is_pinching=self._pressed,
            backend_name="simulator",
        )

    def stop(self) -> None:
        pass
