#!/usr/bin/env python3
"""
OAK-D 3D Spatial AI Radar & Depth Studio.

Demonstrates what makes the Luxonis OAK-D (Myriad X VPU + Stereo Depth + RGB)
fundamentally different from a standard webcam:
  - Real-time on-device neural object detection (YOLOv6-Nano on Myriad X VPU)
  - Fused with hardware stereo depth to compute true 3D (X, Y, Z) coordinates
  - Live Top-Down 2D Spatial Radar plotting every object's real position in the room
  - Interactive mouse Laser Rangefinder (hover anywhere to measure exact distance)
  - 4 instant visual modes using real stereo depth:
      [1] Spatial AI HUD (RGB + 3D bounding boxes & coordinates)
      [2] Depth X-Ray Fusion (RGB + live stereo depth heatmap overlay)
      [3] 3D Depth Bokeh (true optical-style background blur beyond focus plane)
      [4] Depth Hologram Slice (isolates foreground objects within depth range)

Controls:
    1 / 2 / 3 / 4 : Switch visual mode
    + / -         : Increase / decrease depth focus plane (Modes 3 & 4)
    r             : Clear radar motion trails
    q / ESC       : Quit

Dependencies:
    pip install depthai opencv-python
"""

from __future__ import annotations

import math
import sys
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import depthai as dai
import numpy as np


# ---------------------------------------------------------------------------
# Visual Constants & Palette (BGR)
# ---------------------------------------------------------------------------

PANEL_W = 768
PANEL_H = 432
RADAR_W = 432
RADAR_H = PANEL_H
HUD_H = 54

MAX_RADAR_DEPTH_M = 5.0
MAX_RADAR_X_M = 2.6
PROXIMITY_ALERT_M = 0.85

BG_DARK = (16, 18, 24)
BG_RADAR = (12, 16, 20)
GRID_COLOR = (38, 52, 58)
GRID_ACCENT = (55, 85, 92)
TEXT_PRIMARY = (235, 242, 245)
TEXT_MUTED = (145, 160, 170)
COLOR_CLOSE = (60, 70, 255)      # Red-orange (< 1.0 m)
COLOR_MID = (40, 195, 255)       # Amber (1.0 - 2.5 m)
COLOR_FAR = (220, 230, 60)       # Cyan (> 2.5 m)
COLOR_LASER = (120, 255, 120)    # Neon green

MODE_NAMES = {
    1: "Spatial AI HUD",
    2: "Depth X-Ray Fusion",
    3: "3D Depth Bokeh",
    4: "Depth Hologram Slice",
}


# ---------------------------------------------------------------------------
# State & Helpers
# ---------------------------------------------------------------------------

class MouseState:
    def __init__(self) -> None:
        self.x: int = -1
        self.y: int = -1
        self.in_camera_panel: bool = False

    def callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            self.x = x
            self.y = y
            self.in_camera_panel = (0 <= x < PANEL_W) and (0 <= y < PANEL_H)


class FpsTracker:
    def __init__(self, window: int = 30) -> None:
        self._times: Deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(time.monotonic())
        if len(self._times) < 2:
            return 0.0
        dt = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / dt if dt > 0 else 0.0


def proximity_color(z_m: float) -> Tuple[int, int, int]:
    if z_m <= 0.0:
        return TEXT_MUTED
    if z_m < 1.0:
        return COLOR_CLOSE
    if z_m < 2.5:
        return COLOR_MID
    return COLOR_FAR


def extract_bbox(det: object) -> Tuple[float, float, float, float]:
    """Read normalized bounding box coordinates across DepthAI versions."""
    if hasattr(det, "xmin"):
        return float(det.xmin), float(det.ymin), float(det.xmax), float(det.ymax)
    bbox = getattr(det, "boundingBox", None)
    if bbox is not None:
        return float(bbox.xmin), float(bbox.ymin), float(bbox.xmax), float(bbox.ymax)
    return 0.0, 0.0, 0.0, 0.0


def colorize_depth_map(depth_mm: np.ndarray) -> np.ndarray:
    """Turn a uint16 millimeter depth map into a vivid color heatmap."""
    valid = depth_mm > 0
    if not np.any(valid):
        return np.zeros((*depth_mm.shape, 3), dtype=np.uint8)

    min_mm, max_mm = 250.0, 5000.0
    clipped = np.clip(depth_mm.astype(np.float32), min_mm, max_mm)
    norm = ((max_mm - clipped) / (max_mm - min_mm) * 255.0).astype(np.uint8)
    cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    colored = cv2.applyColorMap(norm, cmap)
    colored[~valid] = (10, 12, 16)
    return colored


def draw_corner_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Draw a sleek sci-fi corner-bracket bounding box."""
    # Subtle translucent inner tint
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.08, img, 0.92, 0, img)

    # Thin outer border
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    # Bold corner brackets
    c = max(10, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
    cv2.line(img, (x1, y1), (x1 + c, y1), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + c), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - c, y1), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + c), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + c, y2), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - c), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - c, y2), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - c), color, thickness + 1, cv2.LINE_AA)


def sample_depth_patch_mm(depth_mm: np.ndarray, cx: int, cy: int, radius: int = 4) -> float:
    """Return median valid depth (mm) in a small patch around (cx, cy)."""
    h, w = depth_mm.shape[:2]
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = depth_mm[y1:y2, x1:x2]
    valid = patch[(patch > 150) & (patch < 10000)]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


# ---------------------------------------------------------------------------
# Visual Modes (Camera Panel)
# ---------------------------------------------------------------------------

def render_camera_mode(
    rgb: np.ndarray,
    depth_mm: Optional[np.ndarray],
    mode: int,
    focus_depth_m: float,
) -> np.ndarray:
    """Apply the selected depth-powered visual mode to the RGB frame."""
    canvas = rgb.copy()
    if depth_mm is None:
        return canvas

    if mode == 1:
        # Spatial AI HUD: crisp RGB
        return canvas

    if mode == 2:
        # Depth X-Ray Fusion: blend stereo depth heatmap with RGB
        depth_color = colorize_depth_map(depth_mm)
        return cv2.addWeighted(canvas, 0.55, depth_color, 0.45, 0)

    focus_mm = focus_depth_m * 1000.0
    # Smooth foreground mask from hardware stereo depth
    fg_mask = ((depth_mm > 150) & (depth_mm <= focus_mm)).astype(np.uint8) * 255
    fg_mask = cv2.medianBlur(fg_mask, 7)
    fg_mask = cv2.GaussianBlur(fg_mask, (15, 15), 0)
    alpha = (fg_mask.astype(np.float32) / 255.0)[..., None]

    if mode == 3:
        # 3D Depth Bokeh: real stereo-driven cinema background blur
        blurred = cv2.GaussianBlur(canvas, (31, 31), 0)
        blended = canvas.astype(np.float32) * alpha + blurred.astype(np.float32) * (1.0 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)

    if mode == 4:
        # Depth Hologram Slice: isolate foreground on a cyber grid
        grid_bg = np.full_like(canvas, (18, 22, 28))
        for gx in range(0, PANEL_W, 32):
            cv2.line(grid_bg, (gx, 0), (gx, PANEL_H), (30, 44, 52), 1)
        for gy in range(0, PANEL_H, 32):
            cv2.line(grid_bg, (0, gy), (PANEL_W, gy), (30, 44, 52), 1)
        # Subtle cyan rim on the depth boundary
        edges = cv2.Canny(fg_mask, 50, 150)
        blended = canvas.astype(np.float32) * alpha + grid_bg.astype(np.float32) * (1.0 - alpha)
        out = np.clip(blended, 0, 255).astype(np.uint8)
        out[edges > 0] = (230, 240, 80)
        return out

    return canvas


# ---------------------------------------------------------------------------
# Top-Down 3D Spatial Radar (Right Panel)
# ---------------------------------------------------------------------------

def world_to_radar(x_m: float, z_m: float) -> Tuple[int, int]:
    """Project real-world (X, Z) meters onto radar panel pixel coordinates."""
    origin_x = RADAR_W // 2
    origin_y = RADAR_H - 36
    usable_h = RADAR_H - 64
    usable_half_w = (RADAR_W // 2) - 20

    px = int(origin_x + (x_m / MAX_RADAR_X_M) * usable_half_w)
    py = int(origin_y - (z_m / MAX_RADAR_DEPTH_M) * usable_h)
    px = max(12, min(RADAR_W - 12, px))
    py = max(24, min(origin_y, py))
    return px, py


def render_radar_panel(
    detections_3d: List[Dict[str, object]],
    trails: Deque[List[Tuple[float, float, Tuple[int, int, int]]]],
    sweep_phase: float,
    laser_point_xz: Optional[Tuple[float, float]],
    focus_depth_m: float,
    mode: int,
) -> np.ndarray:
    """Render a live top-down bird's-eye radar of all 3D detected objects."""
    radar = np.full((RADAR_H, RADAR_W, 3), BG_RADAR, dtype=np.uint8)
    origin_x = RADAR_W // 2
    origin_y = RADAR_H - 36
    usable_h = RADAR_H - 64

    # Header
    cv2.putText(
        radar,
        "TOP-DOWN 3D SPATIAL RADAR",
        (16, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 225, 235),
        1,
        cv2.LINE_AA,
    )

    # Camera FOV cone (~70 deg horizontal)
    fov_half_rad = math.radians(35.0)
    cone_len = usable_h + 10
    left_x = int(origin_x - math.sin(fov_half_rad) * cone_len)
    right_x = int(origin_x + math.sin(fov_half_rad) * cone_len)
    cone_y = int(origin_y - math.cos(fov_half_rad) * cone_len)

    cone_overlay = radar.copy()
    pts = np.array([[origin_x, origin_y], [left_x, cone_y], [right_x, cone_y]], dtype=np.int32)
    cv2.fillPoly(cone_overlay, [pts], (26, 44, 48))
    cv2.addWeighted(cone_overlay, 0.45, radar, 0.55, 0, radar)
    cv2.line(radar, (origin_x, origin_y), (left_x, cone_y), GRID_ACCENT, 1, cv2.LINE_AA)
    cv2.line(radar, (origin_x, origin_y), (right_x, cone_y), GRID_ACCENT, 1, cv2.LINE_AA)

    # Center axis & distance rings (1m .. 5m)
    cv2.line(radar, (origin_x, origin_y), (origin_x, 28), GRID_COLOR, 1, cv2.LINE_AA)
    for meters in range(1, int(MAX_RADAR_DEPTH_M) + 1):
        radius = int((meters / MAX_RADAR_DEPTH_M) * usable_h)
        cv2.ellipse(
            radar,
            (origin_x, origin_y),
            (radius, radius),
            0,
            215,
            325,
            GRID_COLOR,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            radar,
            f"{meters}m",
            (origin_x + 4, origin_y - radius + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

    # If in depth bokeh or hologram mode, draw the active focus plane arc
    if mode in (3, 4):
        f_rad = int((min(focus_depth_m, MAX_RADAR_DEPTH_M) / MAX_RADAR_DEPTH_M) * usable_h)
        cv2.ellipse(
            radar,
            (origin_x, origin_y),
            (f_rad, f_rad),
            0,
            235,
            305,
            (220, 230, 70),
            2,
            cv2.LINE_AA,
        )

    # Subtle animated radar sweep line inside FOV
    sweep_angle = math.radians(-35.0 + 70.0 * (0.5 + 0.5 * math.sin(sweep_phase)))
    sx = int(origin_x + math.sin(sweep_angle) * usable_h)
    sy = int(origin_y - math.cos(sweep_angle) * usable_h)
    cv2.line(radar, (origin_x, origin_y), (sx, sy), (55, 115, 95), 1, cv2.LINE_AA)

    # Fading motion trails
    total_trails = len(trails)
    for idx, frame_pts in enumerate(trails):
        fade = (idx + 1) / max(1, total_trails)
        for tx, tz, col in frame_pts:
            px, py = world_to_radar(tx, tz)
            faded_col = tuple(int(c * fade * 0.6) for c in col)
            cv2.circle(radar, (px, py), 2, faded_col, -1, cv2.LINE_AA)

    # Laser pointer ray from mouse hover
    if laser_point_xz is not None:
        lx, lz = laser_point_xz
        if 0.15 <= lz <= MAX_RADAR_DEPTH_M:
            lpx, lpy = world_to_radar(lx, lz)
            cv2.line(radar, (origin_x, origin_y), (lpx, lpy), (45, 110, 55), 1, cv2.LINE_AA)
            cv2.circle(radar, (lpx, lpy), 5, COLOR_LASER, 1, cv2.LINE_AA)
            cv2.putText(
                radar,
                f"Laser {lz:.2f}m",
                (min(lpx + 7, RADAR_W - 85), max(lpy - 6, 36)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                COLOR_LASER,
                1,
                cv2.LINE_AA,
            )

    # Live 3D object blips
    closest_m = 999.0
    for obj in detections_3d:
        x_m = float(obj["x"])
        z_m = float(obj["z"])
        label = str(obj["label"])
        col = obj["color"]
        if z_m <= 0.05 or z_m > MAX_RADAR_DEPTH_M + 1.0:
            continue
        closest_m = min(closest_m, z_m)
        px, py = world_to_radar(x_m, min(z_m, MAX_RADAR_DEPTH_M))
        # Glowing halo + solid core
        cv2.circle(radar, (px, py), 12, tuple(int(c * 0.35) for c in col), -1, cv2.LINE_AA)
        cv2.circle(radar, (px, py), 6, col, -1, cv2.LINE_AA)
        cv2.circle(radar, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
        tag = f"{label} {z_m:.2f}m"
        tx = min(px + 10, RADAR_W - len(tag) * 7 - 6)
        cv2.putText(
            radar,
            tag,
            (max(8, tx), max(38, py + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )

    # Camera icon at bottom center
    cam_pts = np.array(
        [[origin_x, origin_y - 6], [origin_x - 10, origin_y + 8], [origin_x + 10, origin_y + 8]],
        dtype=np.int32,
    )
    cv2.fillPoly(radar, [cam_pts], (210, 235, 245))
    cv2.putText(
        radar,
        "OAK-D",
        (origin_x - 21, origin_y + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        TEXT_PRIMARY,
        1,
        cv2.LINE_AA,
    )

    # Proximity warning banner
    if closest_m < PROXIMITY_ALERT_M:
        cv2.rectangle(radar, (12, 32), (RADAR_W - 12, 56), (30, 30, 180), -1)
        cv2.putText(
            radar,
            f"PROXIMITY ALERT: OBJECT AT {closest_m:.2f}m",
            (58, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return radar


# ---------------------------------------------------------------------------
# Bottom Telemetry Bar
# ---------------------------------------------------------------------------

def render_hud_bar(
    total_w: int,
    fps: float,
    mode: int,
    focus_depth_m: float,
    obj_count: int,
) -> np.ndarray:
    bar = np.full((HUD_H, total_w, 3), BG_DARK, dtype=np.uint8)
    cv2.line(bar, (0, 0), (total_w, 0), GRID_ACCENT, 1)

    line1 = (
        f"OAK-D SPATIAL AI STUDIO (Myriad X VPU)  |  "
        f"Mode [{mode}]: {MODE_NAMES[mode]}  |  "
        f"Objects: {obj_count}  |  {fps:4.1f} FPS"
    )
    if mode in (3, 4):
        line1 += f"  |  Depth Plane: {focus_depth_m:.1f}m"

    line2 = (
        "Keys: [1] Spatial AI   [2] Depth X-Ray   [3] 3D Bokeh   [4] Hologram Slice   "
        "[+/-] Depth Plane   [R] Clear Trails   [Mouse] Laser Measure   [Q] Quit"
    )

    cv2.putText(bar, line1, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_PRIMARY, 1, cv2.LINE_AA)
    cv2.putText(bar, line2, (16, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
    return bar


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    print("Starting OAK-D 3D Spatial AI Radar & Depth Studio...")
    print("Loading 'yolov6-nano' + StereoDepth onto the OAK-D Myriad X VPU...")

    mouse = MouseState()
    fps_tracker = FpsTracker()
    trails: Deque[List[Tuple[float, float, Tuple[int, int, int]]]] = deque(maxlen=28)

    mode = 1
    focus_depth_m = 1.8
    win_name = "OAK-D 3D Spatial AI Radar & Depth Studio"

    try:
        with dai.Pipeline() as pipeline:
            # 1. Color camera (CAM_A)
            cam_rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)

            # 2. Stereo depth from left/right mono cameras (CAM_B, CAM_C)
            mono_left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
            mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
            stereo = pipeline.create(dai.node.StereoDepth)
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

            # 3. Spatial Detection Network (AI + 3D Depth Fusion on Myriad X VPU)
            spatial_net = pipeline.create(dai.node.SpatialDetectionNetwork).build(
                cam_rgb, stereo, dai.NNModelDescription("yolov6-nano")
            )
            spatial_net.setConfidenceThreshold(0.45)
            spatial_net.setBoundingBoxScaleFactor(0.5)
            spatial_net.setDepthLowerThreshold(150)
            spatial_net.setDepthUpperThreshold(6000)

            labels = spatial_net.getClasses() or []

            q_rgb = spatial_net.passthrough.createOutputQueue(maxSize=2, blocking=False)
            q_det = spatial_net.out.createOutputQueue(maxSize=2, blocking=False)
            q_depth = spatial_net.passthroughDepth.createOutputQueue(maxSize=2, blocking=False)

            pipeline.start()
            print("Running! Press 1-4 to switch modes, move mouse to measure depth, 'q' to quit.")

            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(win_name, mouse.callback)

            latest_rgb: Optional[np.ndarray] = None
            latest_depth: Optional[np.ndarray] = None
            latest_dets: List[Dict[str, object]] = []
            start_t = time.monotonic()

            while pipeline.isRunning():
                in_rgb = q_rgb.tryGet()
                in_depth = q_depth.tryGet()
                in_det = q_det.tryGet()

                if in_rgb is not None:
                    raw_rgb = in_rgb.getCvFrame()
                    latest_rgb = cv2.resize(raw_rgb, (PANEL_W, PANEL_H), interpolation=cv2.INTER_LINEAR)

                if in_depth is not None:
                    raw_depth = in_depth.getCvFrame()
                    latest_depth = cv2.resize(raw_depth, (PANEL_W, PANEL_H), interpolation=cv2.INTER_NEAREST)

                if in_det is not None:
                    parsed: List[Dict[str, object]] = []
                    trail_pts: List[Tuple[float, float, Tuple[int, int, int]]] = []
                    for det in in_det.detections:
                        xmin, ymin, xmax, ymax = extract_bbox(det)
                        idx = int(det.label)
                        label = labels[idx] if 0 <= idx < len(labels) else f"obj_{idx}"
                        coords = det.spatialCoordinates
                        x_m = coords.x / 1000.0
                        y_m = coords.y / 1000.0
                        z_m = coords.z / 1000.0
                        col = proximity_color(z_m)
                        parsed.append(
                            {
                                "label": label,
                                "conf": float(det.confidence),
                                "bbox": (xmin, ymin, xmax, ymax),
                                "x": x_m,
                                "y": y_m,
                                "z": z_m,
                                "color": col,
                            }
                        )
                        if 0.15 <= z_m <= MAX_RADAR_DEPTH_M:
                            trail_pts.append((x_m, z_m, col))
                    latest_dets = parsed
                    trails.append(trail_pts)

                if latest_rgb is None:
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                    continue

                fps = fps_tracker.tick()

                # Render left camera panel with active depth mode
                cam_panel = render_camera_mode(latest_rgb, latest_depth, mode, focus_depth_m)

                # Draw 3D spatial detections on camera panel
                for obj in latest_dets:
                    xmin, ymin, xmax, ymax = obj["bbox"]
                    x1 = max(0, int(xmin * PANEL_W))
                    y1 = max(0, int(ymin * PANEL_H))
                    x2 = min(PANEL_W - 1, int(xmax * PANEL_W))
                    y2 = min(PANEL_H - 1, int(ymax * PANEL_H))
                    col = obj["color"]
                    z_m = float(obj["z"])
                    x_m = float(obj["x"])
                    y_m = float(obj["y"])

                    draw_corner_box(cam_panel, x1, y1, x2, y2, col)

                    dist_str = f"{z_m:.2f}m" if z_m > 0.05 else "depth ?"
                    title = f"{str(obj['label']).upper()}  {dist_str}"
                    sub = f"X:{x_m:+.2f} Y:{y_m:+.2f} Z:{z_m:.2f}m"

                    # Pill header above box
                    tw = max(len(title) * 8, len(sub) * 6) + 12
                    py1 = max(0, y1 - 36)
                    cv2.rectangle(cam_panel, (x1, py1), (min(PANEL_W - 1, x1 + tw), py1 + 34), (14, 18, 24), -1)
                    cv2.rectangle(cam_panel, (x1, py1), (min(PANEL_W - 1, x1 + tw), py1 + 34), col, 1)
                    cv2.putText(
                        cam_panel, title, (x1 + 6, py1 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA
                    )
                    cv2.putText(
                        cam_panel, sub, (x1 + 6, py1 + 29),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_MUTED, 1, cv2.LINE_AA
                    )

                # Interactive mouse laser rangefinder
                laser_xz: Optional[Tuple[float, float]] = None
                if mouse.in_camera_panel and latest_depth is not None:
                    d_mm = sample_depth_patch_mm(latest_depth, mouse.x, mouse.y)
                    mx, my = mouse.x, mouse.y
                    # Crosshair
                    cv2.circle(cam_panel, (mx, my), 10, COLOR_LASER, 1, cv2.LINE_AA)
                    cv2.line(cam_panel, (mx - 15, my), (mx - 5, my), COLOR_LASER, 1, cv2.LINE_AA)
                    cv2.line(cam_panel, (mx + 5, my), (mx + 15, my), COLOR_LASER, 1, cv2.LINE_AA)
                    cv2.line(cam_panel, (mx, my - 15), (mx, my - 5), COLOR_LASER, 1, cv2.LINE_AA)
                    cv2.line(cam_panel, (mx, my + 5), (mx, my + 15), COLOR_LASER, 1, cv2.LINE_AA)

                    if d_mm > 0:
                        d_m = d_mm / 1000.0
                        # Approximate horizontal X using ~70 deg HFOV for radar projection
                        hfov_tan = math.tan(math.radians(35.0))
                        norm_x = (mx - PANEL_W / 2.0) / (PANEL_W / 2.0)
                        laser_xz = (norm_x * d_m * hfov_tan, d_m)
                        readout = f"{d_m:.2f}m ({int(d_mm)}mm)"
                    else:
                        readout = "out of range"

                    rx = min(mx + 14, PANEL_W - 135)
                    ry = max(my - 10, 22)
                    cv2.rectangle(cam_panel, (rx - 4, ry - 15), (rx + len(readout) * 7 + 8, ry + 5), (10, 14, 18), -1)
                    cv2.putText(
                        cam_panel, readout, (rx, ry),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_LASER, 1, cv2.LINE_AA
                    )

                # Render right top-down 3D radar panel
                sweep_phase = (time.monotonic() - start_t) * 2.2
                radar_panel = render_radar_panel(
                    latest_dets, trails, sweep_phase, laser_xz, focus_depth_m, mode
                )

                # Combine camera + radar + bottom HUD bar
                top_row = np.hstack([cam_panel, radar_panel])
                hud_bar = render_hud_bar(top_row.shape[1], fps, mode, focus_depth_m, len(latest_dets))
                composite = np.vstack([top_row, hud_bar])

                cv2.imshow(win_name, composite)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    mode = int(chr(key))
                elif key in (ord("+"), ord("=")):
                    focus_depth_m = min(5.0, round(focus_depth_m + 0.2, 1))
                elif key in (ord("-"), ord("_")):
                    focus_depth_m = max(0.4, round(focus_depth_m - 0.2, 1))
                elif key in (ord("r"), ord("R")):
                    trails.clear()

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
