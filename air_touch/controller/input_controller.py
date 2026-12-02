"""MVC Input Controller: effortless 3D hand interaction & dwell-to-click UI.

Features:
  - Dwell-to-click on all toolbar buttons (hold finger over any button for 0.45s
    to select colors, Undo, Delete All, or switch Air-Paint / 3D Cube — no
    awkward pushing or pinching required!)
  - Three switchable trigger modes (`g` key):
      * POSE  (default): 1 Finger (POINT) = Draw/Spin, Open Hand = Hover
      * PINCH          : Thumb + Index pinch = Draw/Spin
      * DEPTH          : Push hand past invisible 3D touch plane = Draw/Spin
  - Smooth 3D Cube momentum/inertia + live OAK-D stereo depth zoom
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

from model import (
    AppMode,
    AppState,
    DockButton,
    Filter3D,
    InteractionState,
    Point3D,
)

from .oakd_tracker import TrackerObservation


class InputController:
    """Connects 3D tracker observations and keyboard commands to AppState."""

    DWELL_TIME_SEC = 0.45
    BUTTON_COOLDOWN_SEC = 0.65
    MAX_LOST_FRAMES = 8

    def __init__(self, state: AppState) -> None:
        self.state = state
        self._filter = Filter3D(
            xy_min_cutoff=1.5, xy_beta=0.9, z_min_cutoff=1.0, z_beta=0.3
        )
        self._lost_frames: int = 0
        self._dwell_button_id: Optional[str] = None
        self._dwell_start_time: float = 0.0
        self._last_button_time: float = 0.0
        self._prev_touch_xy: Optional[Tuple[float, float]] = None

    def update(self, obs: TrackerObservation, dt: float = 0.033, now: Optional[float] = None) -> None:
        """Process one tracker observation and update AppState."""
        ts = now if now is not None else time.monotonic()

        # Clear button flash once expired
        if self.state.flash_button_id and ts > self.state.flash_until:
            self.state.flash_button_id = None

        if not obs.detected:
            self._lost_frames += 1
            if self._lost_frames >= self.MAX_LOST_FRAMES:
                self._handle_hand_lost()
            self._step_cube_inertia(dt)
            return

        self._lost_frames = 0
        self.state.tracker_backend = obs.backend_name
        self.state.hand_landmarks = obs.landmarks
        self.state.hand_pose = obs.hand_pose
        self.state.is_pinching = obs.is_pinching

        z_in = obs.z_m if obs.z_m > 0.05 else (self.state.cursor.z if self.state.cursor.z > 0.05 else 0.75)
        fx, fy, fz = self._filter.filter(obs.x, obs.y, z_in, ts)
        fx = max(0.0, min(1.0, fx))
        fy = max(0.0, min(1.0, fy))

        prev_state = self.state.cursor.state
        next_state = self._compute_next_state(prev_state, fz, obs.hand_pose, obs.is_pinching)

        self.state.cursor.x = fx
        self.state.cursor.y = fy
        self.state.cursor.z = fz
        self.state.cursor.state = next_state
        self.state.cursor.confidence = obs.confidence

        # 1. Check toolbar dock — Dwell-to-Click works in BOTH Hover and Touch!
        hovered_btn = self._find_button(fx, fy)
        self.state.hovered_button_id = hovered_btn.id if hovered_btn else None

        if hovered_btn is not None:
            self.state.end_stroke()
            self._prev_touch_xy = None
            self.state.cube.grabbed = False
            self._update_dwell_click(hovered_btn, ts)
            self._step_cube_inertia(dt)
            return

        # Left toolbar area -> reset dwell timer
        self._dwell_button_id = None
        self.state.dwell_progress = 0.0

        # 2. Smooth OAK-D stereo depth zoom in 3D Cube mode (always live!)
        if self.state.mode == AppMode.CUBE_3D and fz > 0.15:
            # 0.35m (close) -> 1.55x scale, 1.05m (far) -> 0.70x scale
            target_scale = max(0.70, min(1.55, 1.55 - ((fz - 0.35) / 0.70) * 0.85))
            self.state.cube.scale += (target_scale - self.state.cube.scale) * 0.18

        # 3. Active TOUCH interaction (Draw or Spin 3D Cube)
        if next_state == InteractionState.TOUCH:
            if self.state.mode == AppMode.AIR_PAINT:
                pt = Point3D(x=fx, y=fy, z=fz)
                if prev_state != InteractionState.TOUCH:
                    self.state.start_stroke(pt)
                else:
                    self.state.extend_stroke(pt)
                self.state.last_event_text = f"Drawing (depth {fz:.2f}m)"
            elif self.state.mode == AppMode.CUBE_3D:
                self.state.cube.grabbed = True
                if self._prev_touch_xy is not None:
                    dx = fx - self._prev_touch_xy[0]
                    dy = fy - self._prev_touch_xy[1]
                    self.state.cube.rot_y += dx * 6.5
                    self.state.cube.rot_x += dy * 6.5
                    if dt > 1e-4:
                        self.state.cube.vel_y = (dx * 6.5) / dt
                        self.state.cube.vel_x = (dy * 6.5) / dt
                self._prev_touch_xy = (fx, fy)
                self.state.last_event_text = f"Spinning 3D Cube | Depth Zoom: {self.state.cube.scale:.2f}x"
        else:
            if prev_state == InteractionState.TOUCH:
                self.state.end_stroke()
                self._prev_touch_xy = None
                self.state.cube.grabbed = False
            self._step_cube_inertia(dt)

    def _update_dwell_click(self, btn: DockButton, ts: float) -> None:
        """Hold finger over any toolbar button for 0.45s to trigger it effortlessly."""
        if (ts - self._last_button_time) < self.BUTTON_COOLDOWN_SEC:
            self.state.dwell_progress = 0.0
            return

        if self._dwell_button_id != btn.id:
            self._dwell_button_id = btn.id
            self._dwell_start_time = ts
            self.state.dwell_progress = 0.0
            return

        elapsed = ts - self._dwell_start_time
        self.state.dwell_progress = min(1.0, elapsed / self.DWELL_TIME_SEC)
        if elapsed >= self.DWELL_TIME_SEC:
            self._trigger_button(btn, ts)
            self._dwell_button_id = None
            self.state.dwell_progress = 0.0

    def _step_cube_inertia(self, dt: float) -> None:
        if self.state.mode != AppMode.CUBE_3D or self.state.cube.grabbed:
            return
        c = self.state.cube
        c.rot_x += c.vel_x * dt
        c.rot_y += c.vel_y * dt
        # Gentle damping down to a slow idle spin
        damp = max(0.0, 1.0 - 2.2 * dt)
        c.vel_x *= damp
        c.vel_y = c.vel_y * damp + 0.35 * (1.0 - damp)

    def _compute_next_state(
        self, prev: InteractionState, z_m: float, hand_pose: str, is_pinching: bool
    ) -> InteractionState:
        mode = self.state.trigger_mode
        if mode == "POSE":
            if hand_pose == "POINT":
                return InteractionState.TOUCH
            return InteractionState.HOVER

        if mode == "PINCH":
            return InteractionState.TOUCH if is_pinching else InteractionState.HOVER

        # DEPTH plane mode with hysteresis
        p = self.state.plane
        if z_m < p.min_valid_m or z_m > p.hover_max_m:
            return InteractionState.HOVER if self.state.hand_landmarks else InteractionState.IDLE
        if prev == InteractionState.TOUCH:
            return InteractionState.TOUCH if z_m <= p.touch_exit_m else InteractionState.HOVER
        return InteractionState.TOUCH if z_m <= p.touch_enter_m else InteractionState.HOVER

    def _handle_hand_lost(self) -> None:
        self.state.cursor.state = InteractionState.IDLE
        self.state.cursor.z = 0.0
        self.state.hand_landmarks = []
        self.state.hand_pose = "NONE"
        self.state.is_pinching = False
        self.state.hovered_button_id = None
        self.state.dwell_progress = 0.0
        self._dwell_button_id = None
        self.state.end_stroke()
        self._prev_touch_xy = None
        self.state.cube.grabbed = False
        self._filter.reset()

    def _find_button(self, x: float, y: float) -> Optional[DockButton]:
        for btn in self.state.dock_buttons:
            if btn.contains(x, y):
                return btn
        return None

    def _trigger_button(self, btn: DockButton, ts: float) -> None:
        self._last_button_time = ts
        self.state.flash_button_id = btn.id
        self.state.flash_until = ts + 0.30

        if btn.action == "set_color" and btn.value is not None:
            self.state.active_color = btn.value  # type: ignore[assignment]
            self.state.last_event_text = f"Color changed to {btn.label}"
        elif btn.action == "toggle_mode":
            self.state.toggle_mode()
        elif btn.action == "undo":
            self.state.undo_stroke()
        elif btn.action == "clear":
            self.state.clear_canvas()

    def handle_key(self, key: int) -> bool:
        """Handle keyboard shortcuts. Returns False when the user requests quit."""
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (ord("c"), ord("C")):
            self.state.clear_canvas()
        elif key in (ord("z"), ord("Z"), ord("u"), ord("U")):
            self.state.undo_stroke()
        elif key in (ord("m"), ord("M")):
            self.state.toggle_mode()
        elif key in (ord("g"), ord("G")):
            self.state.cycle_trigger_mode()
        elif key in (ord("d"), ord("D")):
            self.state.show_depth_pip = not self.state.show_depth_pip
        elif key in (ord("+"), ord("=")):
            self.state.plane.adjust_plane(+0.05)
            self.state.last_event_text = f"Touch plane moved to {self.state.plane.touch_enter_m:.2f}m"
        elif key in (ord("-"), ord("_")):
            self.state.plane.adjust_plane(-0.05)
            self.state.last_event_text = f"Touch plane moved to {self.state.plane.touch_enter_m:.2f}m"
        return True
