"""MVC View layer: pure OpenCV renderer for Air-Touch 3D Controller.

Never mutates AppState. Renders:
  - Main mirrored camera panel with glowing 3D air-paint strokes OR interactive 3D cube
  - Floating Air-Touch toolbar dock with hover/active feedback
  - Depth-aware 3D cursor (hollow hover ring -> solid touch reticle)
  - Optional Stereo Depth Picture-in-Picture (PiP)
  - Side-Profile Depth-Plane Visualizer showing the hand crossing the invisible plane
  - Bottom telemetry & controls bar
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from model import AppMode, AppState, InteractionState

BG_DARK = (16, 18, 24)
BG_PANEL = (12, 16, 22)
BORDER_DIM = (50, 62, 72)
TEXT_MAIN = (235, 242, 246)
TEXT_MUTED = (145, 160, 170)
COLOR_HOVER = (235, 215, 60)   # Cyan-ish
COLOR_TOUCH = (90, 255, 120)   # Neon green
COLOR_PLANE = (70, 165, 255)   # Warm amber-orange

SIDE_W = 280
HUD_H = 50


def _colorize_depth(depth_mm: np.ndarray) -> np.ndarray:
    valid = depth_mm > 0
    if not np.any(valid):
        return np.zeros((*depth_mm.shape, 3), dtype=np.uint8)
    clipped = np.clip(depth_mm.astype(np.float32), 250.0, 2000.0)
    norm = ((2000.0 - clipped) / 1750.0 * 255.0).astype(np.uint8)
    cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    out = cv2.applyColorMap(norm, cmap)
    out[~valid] = (10, 12, 16)
    return out


class AirTouchRenderer:
    """Pure renderer that produces the composite Air-Touch HUD frame."""

    def render(
        self,
        rgb_frame: np.ndarray,
        depth_mm: Optional[np.ndarray],
        state: AppState,
    ) -> np.ndarray:
        h, w = rgb_frame.shape[:2]

        # Slightly dim camera feed so glowing strokes & UI pop on a projector
        canvas = cv2.convertScaleAbs(rgb_frame, alpha=0.88, beta=-4)

        if state.mode == AppMode.AIR_PAINT:
            self._draw_strokes(canvas, state)
        else:
            self._draw_3d_cube(canvas, state)

        self._draw_dock(canvas, state)

        if state.show_depth_pip and depth_mm is not None:
            self._draw_depth_pip(canvas, depth_mm)

        self._draw_hand_skeleton(canvas, state)
        self._draw_cursor(canvas, state)

        side_panel = self._render_side_depth_panel(h, state)
        top_row = np.hstack([canvas, side_panel])
        hud = self._render_hud(top_row.shape[1], state)
        return np.vstack([top_row, hud])

    # ------------------------------------------------------------------
    # Air-Paint Glowing 3D Strokes
    # ------------------------------------------------------------------

    def _draw_strokes(self, canvas: np.ndarray, state: AppState) -> None:
        if not state.strokes:
            return
        h, w = canvas.shape[:2]
        glow_layer = np.zeros_like(canvas)

        for stroke in state.strokes:
            pts = stroke.points
            if len(pts) == 1:
                px, py = int(pts[0].x * w), int(pts[0].y * h)
                cv2.circle(glow_layer, (px, py), stroke.base_thickness + 4, stroke.color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), stroke.base_thickness, (255, 255, 255), -1, cv2.LINE_AA)
                continue

            for i in range(1, len(pts)):
                p0, p1 = pts[i - 1], pts[i]
                x0, y0 = int(p0.x * w), int(p0.y * h)
                x1, y1 = int(p1.x * w), int(p1.y * h)
                # Closer strokes render thicker (true 3D depth feedback!)
                avg_z = 0.5 * (p0.z + p1.z)
                depth_factor = max(0.6, min(1.8, (state.plane.touch_enter_m - avg_z) * 3.0 + 1.0))
                thick = max(2, int(stroke.base_thickness * depth_factor))

                cv2.line(glow_layer, (x0, y0), (x1, y1), stroke.color, thick + 8, cv2.LINE_AA)
                cv2.line(canvas, (x0, y0), (x1, y1), stroke.color, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x0, y0), (x1, y1), (245, 250, 255), max(1, thick // 2), cv2.LINE_AA)

        # Soft neon bloom
        blurred_glow = cv2.GaussianBlur(glow_layer, (17, 17), 0)
        cv2.addWeighted(canvas, 1.0, blurred_glow, 0.55, 0, canvas)

    # ------------------------------------------------------------------
    # Interactive 3D Cube Mode
    # ------------------------------------------------------------------

    def _draw_3d_cube(self, canvas: np.ndarray, state: AppState) -> None:
        h, w = canvas.shape[:2]
        cx, cy = w // 2, int(h * 0.56)
        size = 115.0 * state.cube.scale

        # 8 vertices of a unit cube
        verts = np.array(
            [
                [-1, -1, -1],
                [+1, -1, -1],
                [+1, +1, -1],
                [-1, +1, -1],
                [-1, -1, +1],
                [+1, -1, +1],
                [+1, +1, +1],
                [-1, +1, +1],
            ],
            dtype=np.float32,
        )

        ax, ay = state.cube.rot_x, state.cube.rot_y
        rx = np.array(
            [
                [1, 0, 0],
                [0, math.cos(ax), -math.sin(ax)],
                [0, math.sin(ax), math.cos(ax)],
            ],
            dtype=np.float32,
        )
        ry = np.array(
            [
                [math.cos(ay), 0, math.sin(ay)],
                [0, 1, 0],
                [-math.sin(ay), 0, math.cos(ay)],
            ],
            dtype=np.float32,
        )
        rotated = verts @ ry.T @ rx.T

        # Perspective projection
        projected: List[Tuple[int, int]] = []
        for vx, vy, vz in rotated:
            f = 3.2 / (3.2 + vz * 0.6)
            px = int(cx + vx * size * f)
            py = int(cy + vy * size * f)
            projected.append((px, py))

        faces = [
            ([0, 1, 2, 3], (220, 180, 40)),
            ([4, 5, 6, 7], (200, 70, 230)),
            ([0, 1, 5, 4], (60, 200, 240)),
            ([2, 3, 7, 6], (80, 230, 120)),
            ([1, 2, 6, 5], (240, 120, 60)),
            ([0, 3, 7, 4], (120, 140, 240)),
        ]
        # Painter's algorithm: draw farthest faces first
        faces_sorted = sorted(
            faces,
            key=lambda item: float(np.mean([rotated[i, 2] for i in item[0]])),
            reverse=True,
        )

        overlay = canvas.copy()
        for idxs, col in faces_sorted:
            poly = np.array([projected[i] for i in idxs], dtype=np.int32)
            cv2.fillPoly(overlay, [poly], col)
        cv2.addWeighted(overlay, 0.34, canvas, 0.66, 0, canvas)

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        edge_col = COLOR_TOUCH if state.cursor.state == InteractionState.TOUCH else (235, 245, 255)
        for i, j in edges:
            cv2.line(canvas, projected[i], projected[j], edge_col, 2, cv2.LINE_AA)
        for pt in projected:
            cv2.circle(canvas, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)

        hint = "1 Finger: Spin Cube  |  Open Hand: Release  |  Move Closer/Farther: 3D Depth Zoom"
        cv2.putText(
            canvas, hint, (w // 2 - 275, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MAIN, 1, cv2.LINE_AA
        )

    # ------------------------------------------------------------------
    # Floating Air-Touch Toolbar Dock
    # ------------------------------------------------------------------

    def _draw_dock(self, canvas: np.ndarray, state: AppState) -> None:
        h, w = canvas.shape[:2]
        # Translucent top bar backdrop
        dock_bg = canvas.copy()
        cv2.rectangle(dock_bg, (0, 0), (w, int(h * 0.145)), (10, 14, 20), -1)
        cv2.addWeighted(dock_bg, 0.65, canvas, 0.35, 0, canvas)

        for btn in state.dock_buttons:
            x1, y1 = int(btn.x1 * w), int(btn.y1 * h)
            x2, y2 = int(btn.x2 * w), int(btn.y2 * h)
            is_hovered = state.hovered_button_id == btn.id
            is_flashing = state.flash_button_id == btn.id
            is_selected_color = btn.action == "set_color" and btn.value == state.active_color

            fill = (255, 255, 255) if is_flashing else btn.color
            cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)

            # Dwell-to-click progress fill bar across bottom of hovered button
            if is_hovered and state.dwell_progress > 0.0:
                prog_w = int((x2 - x1) * state.dwell_progress)
                cv2.rectangle(canvas, (x1, y2 - 8), (x1 + prog_w, y2), COLOR_TOUCH, -1)

            border_col = COLOR_TOUCH if is_hovered else ((255, 255, 255) if is_selected_color else (35, 42, 52))
            border_w = 3 if (is_hovered or is_selected_color) else 1
            cv2.rectangle(canvas, (x1, y1), (x2, y2), border_col, border_w, cv2.LINE_AA)

            brightness = 0.299 * fill[2] + 0.587 * fill[1] + 0.114 * fill[0]
            txt_col = (15, 18, 22) if brightness > 155 else (245, 248, 252)
            tw = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
            tx = x1 + max(4, (x2 - x1 - tw) // 2)
            ty = y1 + (y2 - y1) // 2 + 5
            cv2.putText(canvas, btn.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Stereo Depth Picture-in-Picture
    # ------------------------------------------------------------------

    def _draw_depth_pip(self, canvas: np.ndarray, depth_mm: np.ndarray) -> None:
        h, w = canvas.shape[:2]
        pip_w, pip_h = 176, 110
        depth_vis = _colorize_depth(depth_mm)
        small = cv2.resize(depth_vis, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)

        x0, y0 = 12, h - pip_h - 12
        canvas[y0 : y0 + pip_h, x0 : x0 + pip_w] = small
        cv2.rectangle(canvas, (x0, y0), (x0 + pip_w, y0 + pip_h), BORDER_DIM, 1)
        cv2.rectangle(canvas, (x0, y0), (x0 + 112, y0 + 18), (10, 14, 18), -1)
        cv2.putText(
            canvas, "STEREO DEPTH", (x0 + 6, y0 + 13),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_MAIN, 1, cv2.LINE_AA
        )

    # ------------------------------------------------------------------
    # 21-Point Hand Skeleton Overlay
    # ------------------------------------------------------------------

    def _draw_hand_skeleton(self, canvas: np.ndarray, state: AppState) -> None:
        lms = state.hand_landmarks
        if len(lms) < 21:
            return
        h, w = canvas.shape[:2]
        pts = [(int(x * w), int(y * h)) for x, y in lms]

        connections = (
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
        )
        bone_col = COLOR_TOUCH if state.cursor.state == InteractionState.TOUCH else (150, 220, 235)
        for a, b in connections:
            cv2.line(canvas, pts[a], pts[b], bone_col, 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts):
            r = 5 if idx in (4, 8) else 3
            col = (255, 255, 255) if idx == 8 else bone_col
            cv2.circle(canvas, pt, r, col, -1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 3D Depth-Aware Cursor
    # ------------------------------------------------------------------

    def _draw_cursor(self, canvas: np.ndarray, state: AppState) -> None:
        cur = state.cursor
        if cur.state == InteractionState.IDLE:
            return

        h, w = canvas.shape[:2]
        cx, cy = int(cur.x * w), int(cur.y * h)
        p = state.plane

        if cur.state == InteractionState.TOUCH:
            cv2.circle(canvas, (cx, cy), 18, COLOR_TOUCH, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 7, state.active_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 7, (255, 255, 255), 1, cv2.LINE_AA)
            badge = f"TOUCH {cur.z:.2f}m"
            badge_col = COLOR_TOUCH
        else:
            # Ring shrinks smoothly as hand approaches the invisible touch plane
            span = max(0.05, p.hover_max_m - p.touch_enter_m)
            proximity = max(0.0, min(1.0, (cur.z - p.touch_enter_m) / span))
            radius = int(12 + 22 * proximity)
            cv2.circle(canvas, (cx, cy), radius, COLOR_HOVER, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
            badge = f"HOVER {cur.z:.2f}m"
            badge_col = COLOR_HOVER

        # Dwell progress arc around cursor when hovering over a button
        if state.hovered_button_id and state.dwell_progress > 0.0:
            angle = int(360 * state.dwell_progress)
            cv2.ellipse(canvas, (cx, cy), (26, 26), -90, 0, angle, COLOR_TOUCH, 3, cv2.LINE_AA)

        bx = min(cx + 24, w - 125)
        by = max(cy - 10, 22)
        cv2.rectangle(canvas, (bx - 4, by - 14), (bx + 106, by + 5), (12, 16, 22), -1)
        cv2.putText(canvas, badge, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.42, badge_col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Side-Profile Depth-Plane Visualizer (Right Panel)
    # ------------------------------------------------------------------

    def _render_side_depth_panel(self, height: int, state: AppState) -> np.ndarray:
        panel = np.full((height, SIDE_W, 3), BG_PANEL, dtype=np.uint8)
        cv2.line(panel, (0, 0), (0, height), BORDER_DIM, 1)

        cv2.putText(
            panel, "3D DEPTH PLANE (SIDE VIEW)", (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 225, 240), 1, cv2.LINE_AA
        )

        # Big state badge
        st = state.cursor.state
        if st == InteractionState.TOUCH:
            pill_bg, pill_txt = (35, 130, 55), "STATE: TOUCH!"
        elif st == InteractionState.HOVER:
            pill_bg, pill_txt = (120, 105, 30), "STATE: HOVER"
        else:
            pill_bg, pill_txt = (45, 50, 60), "STATE: IDLE"

        cv2.rectangle(panel, (18, 42), (SIDE_W - 18, 76), pill_bg, -1)
        cv2.putText(
            panel, pill_txt, (56, 65),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA
        )

        # Side-view diagram box: X axis = distance from OAK-D (0.20m -> 1.20m)
        bx1, by1 = 22, 98
        bx2, by2 = SIDE_W - 22, 268
        min_d, max_d = 0.20, 1.20

        def z_to_x(z_m: float) -> int:
            t = max(0.0, min(1.0, (z_m - min_d) / (max_d - min_d)))
            return int(bx1 + t * (bx2 - bx1))

        plane_x = z_to_x(state.plane.touch_enter_m)
        hover_x = z_to_x(state.plane.hover_max_m)

        # Shaded TOUCH ZONE & HOVER ZONE
        cv2.rectangle(panel, (bx1, by1), (plane_x, by2), (20, 48, 30), -1)
        cv2.rectangle(panel, (plane_x, by1), (hover_x, by2), (28, 40, 48), -1)
        cv2.rectangle(panel, (bx1, by1), (bx2, by2), BORDER_DIM, 1)

        # Virtual Touch Plane vertical neon line
        cv2.line(panel, (plane_x, by1 - 6), (plane_x, by2 + 6), COLOR_PLANE, 3, cv2.LINE_AA)
        cv2.putText(
            panel, f"TOUCH PLANE ({state.plane.touch_enter_m:.2f}m)",
            (max(18, plane_x - 62), by1 - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_PLANE, 1, cv2.LINE_AA
        )

        cv2.putText(panel, "TOUCH", (bx1 + 8, by1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_TOUCH, 1, cv2.LINE_AA)
        cv2.putText(panel, "HOVER", (plane_x + 8, by1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_HOVER, 1, cv2.LINE_AA)

        # Distance ticks along bottom
        for dm in (0.3, 0.6, 0.9, 1.2):
            tx = z_to_x(dm)
            cv2.line(panel, (tx, by2), (tx, by2 + 5), TEXT_MUTED, 1)
            cv2.putText(
                panel, f"{dm:.1f}m", (tx - 14, by2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_MUTED, 1, cv2.LINE_AA
            )

        # OAK-D icon on left edge
        cv2.rectangle(panel, (bx1 - 10, (by1 + by2) // 2 - 18), (bx1, (by1 + by2) // 2 + 18), (200, 220, 235), -1)

        # Live hand dot in side profile (X = depth Z, Y = vertical hand Y)
        if state.cursor.state != InteractionState.IDLE and state.cursor.z > 0:
            hx = z_to_x(state.cursor.z)
            hy = int(by1 + 26 + state.cursor.y * (by2 - by1 - 40))
            dot_col = COLOR_TOUCH if state.cursor.state == InteractionState.TOUCH else COLOR_HOVER
            cv2.line(panel, (bx1, hy), (hx, hy), (70, 95, 105), 1, cv2.LINE_AA)
            cv2.circle(panel, (hx, hy), 13, tuple(int(c * 0.35) for c in dot_col), -1, cv2.LINE_AA)
            cv2.circle(panel, (hx, hy), 7, dot_col, -1, cv2.LINE_AA)
            cv2.circle(panel, (hx, hy), 7, (255, 255, 255), 1, cv2.LINE_AA)

        # Live Gesture Guide & Telemetry block
        y_info = 304
        z_str = f"{state.cursor.z:.2f} m ({int(state.cursor.z * 1000)} mm)" if state.cursor.z > 0 else "--"
        cv2.putText(panel, f"Hand Depth : {z_str}", (20, y_info), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT_MAIN, 1, cv2.LINE_AA)
        cv2.putText(panel, f"Trigger    : {state.trigger_mode}  [G]", (20, y_info + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, COLOR_PLANE, 1, cv2.LINE_AA)

        cv2.line(panel, (18, y_info + 38), (SIDE_W - 18, y_info + 38), BORDER_DIM, 1)
        cv2.putText(panel, "EASY CONTROLS:", (20, y_info + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 225, 240), 1, cv2.LINE_AA)

        is_point = state.hand_pose == "POINT"
        is_open = state.hand_pose == "OPEN"
        c_pt = COLOR_TOUCH if is_point else TEXT_MUTED
        c_op = COLOR_HOVER if is_open else TEXT_MUTED

        if state.trigger_mode == "POSE":
            cv2.putText(panel, "> 1 Finger   : Draw / Spin", (20, y_info + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.41, c_pt, 1, cv2.LINE_AA)
            cv2.putText(panel, "> Open Hand  : Hover / Aim", (20, y_info + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.41, c_op, 1, cv2.LINE_AA)
        elif state.trigger_mode == "PINCH":
            cv2.putText(panel, "> Pinch      : Draw / Spin", (20, y_info + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.41, COLOR_TOUCH if state.is_pinching else TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(panel, "> Open Hand  : Hover / Aim", (20, y_info + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.41, TEXT_MUTED, 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, f"> Push <{state.plane.touch_enter_m:.2f}m: Draw / Spin", (20, y_info + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.41, COLOR_TOUCH if st == InteractionState.TOUCH else TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(panel, f"> Pull >{state.plane.touch_exit_m:.2f}m: Hover / Aim", (20, y_info + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.41, TEXT_MUTED, 1, cv2.LINE_AA)

        cv2.putText(panel, "> Hold 0.5s  : Click Button", (20, y_info + 126), cv2.FONT_HERSHEY_SIMPLEX, 0.41, TEXT_MAIN, 1, cv2.LINE_AA)
        cv2.putText(panel, "> Closer/Far : 3D Size/Zoom", (20, y_info + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.41, TEXT_MUTED, 1, cv2.LINE_AA)

        return panel

    # ------------------------------------------------------------------
    # Bottom Telemetry & Controls Bar
    # ------------------------------------------------------------------

    def _render_hud(self, width: int, state: AppState) -> np.ndarray:
        bar = np.full((HUD_H, width, 3), BG_DARK, dtype=np.uint8)
        cv2.line(bar, (0, 0), (width, 0), BORDER_DIM, 1)

        mode_label = "Air-Paint" if state.mode == AppMode.AIR_PAINT else "3D Cube"
        line1 = (
            f"AIR-TOUCH 3D  |  Mode: {mode_label}  |  Trigger: {state.trigger_mode}  |  "
            f"{state.fps:4.1f} FPS  |  {state.last_event_text}"
        )
        line2 = "Keys: [G] Depth/Pinch Trigger   [M] Mode   [+/-] Touch Plane   [U] Undo   [C] Clear   [D] Depth PiP   [Q] Quit"

        cv2.putText(bar, line1, (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_MAIN, 1, cv2.LINE_AA)
        cv2.putText(bar, line2, (14, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_MUTED, 1, cv2.LINE_AA)
        return bar
