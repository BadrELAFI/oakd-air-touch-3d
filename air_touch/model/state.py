"""Pure MVC Model layer for Air-Touch 3D Controller.

No OpenCV or DepthAI dependencies live here — only domain state,
geometry, tool definitions, and state mutation methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

ColorBGR = Tuple[int, int, int]


class InteractionState(Enum):
    IDLE = "IDLE"      # No hand detected
    HOVER = "HOVER"    # Aiming / hovering without drawing or grabbing
    TOUCH = "TOUCH"    # Active draw / grab / select


class AppMode(Enum):
    AIR_PAINT = "AIR_PAINT"    # Mid-air 3D neon drawing canvas
    CUBE_3D = "CUBE_3D"        # Grab, spin, and 3D-zoom a live cube in mid-air


@dataclass
class VirtualPlaneConfig:
    """Depth boundaries (in meters) with hysteresis to prevent flickering."""

    min_valid_m: float = 0.25
    touch_enter_m: float = 0.62
    touch_exit_m: float = 0.68
    hover_max_m: float = 1.25

    def adjust_plane(self, delta_m: float) -> None:
        new_enter = max(0.35, min(0.95, round(self.touch_enter_m + delta_m, 2)))
        self.touch_enter_m = new_enter
        self.touch_exit_m = round(min(self.hover_max_m - 0.05, new_enter + 0.06), 2)


@dataclass
class Point3D:
    """Normalized canvas coordinates (x, y in [0, 1]) + physical depth z (meters)."""

    x: float
    y: float
    z: float


@dataclass
class Stroke3D:
    color: ColorBGR
    base_thickness: int
    points: List[Point3D] = field(default_factory=list)


@dataclass
class Cursor3D:
    x: float = 0.5
    y: float = 0.5
    z: float = 0.0
    state: InteractionState = InteractionState.IDLE
    confidence: float = 0.0


@dataclass
class DockButton:
    """Large, easy-to-hit floating toolbar button in normalized coordinates."""

    id: str
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    color: ColorBGR
    action: str
    value: Optional[object] = None

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass
class Cube3D:
    """Interactive 3D object with smooth momentum/inertia and depth zoom."""

    rot_x: float = 0.45
    rot_y: float = 0.65
    vel_x: float = 0.0
    vel_y: float = 0.45
    scale: float = 1.0
    grabbed: bool = False


def build_default_dock() -> List[DockButton]:
    """Create a large, comfortable top Air-Touch toolbar (easy to hit by hovering)."""
    buttons: List[DockButton] = []
    palette = [
        ("col_cyan", "Cyan", (245, 225, 40)),
        ("col_magenta", "Pink", (220, 70, 255)),
        ("col_gold", "Gold", (40, 200, 255)),
        ("col_green", "Lime", (90, 255, 110)),
        ("col_white", "White", (245, 245, 245)),
    ]
    y1, y2 = 0.018, 0.145
    x = 0.015
    swatch_w = 0.088
    gap = 0.010

    for bid, label, bgr in palette:
        buttons.append(
            DockButton(
                id=bid,
                label=label,
                x1=x,
                y1=y1,
                x2=x + swatch_w,
                y2=y2,
                color=bgr,
                action="set_color",
                value=bgr,
            )
        )
        x += swatch_w + gap

    # Large, clearly separated action buttons on the right
    actions = [
        ("mode_toggle", "3D Cube", (65, 130, 225), "toggle_mode", None),
        ("undo", "Undo", (95, 100, 118), "undo", None),
        ("clear", "Delete All", (65, 55, 190), "clear", None),
    ]
    btn_w = 0.142
    x = 1.0 - (len(actions) * btn_w + (len(actions) - 1) * gap + 0.015)
    for bid, label, bgr, act, val in actions:
        buttons.append(
            DockButton(
                id=bid,
                label=label,
                x1=x,
                y1=y1,
                x2=x + btn_w,
                y2=y2,
                color=bgr,
                action=act,
                value=val,
            )
        )
        x += btn_w + gap

    return buttons


@dataclass
class AppState:
    """Single source of truth for the entire Air-Touch application."""

    mode: AppMode = AppMode.AIR_PAINT
    plane: VirtualPlaneConfig = field(default_factory=VirtualPlaneConfig)
    cursor: Cursor3D = field(default_factory=Cursor3D)
    cube: Cube3D = field(default_factory=Cube3D)
    dock_buttons: List[DockButton] = field(default_factory=build_default_dock)

    active_color: ColorBGR = (245, 225, 40)
    brush_size: int = 6
    strokes: List[Stroke3D] = field(default_factory=list)
    active_stroke: Optional[Stroke3D] = None

    hand_landmarks: List[Tuple[float, float]] = field(default_factory=list)
    hand_pose: str = "NONE"       # "POINT" (1 finger), "OPEN" (2+ fingers), "FIST", "NONE"
    is_pinching: bool = False
    trigger_mode: str = "PINCH"   # "PINCH" (default), "DEPTH", or "POSE"
    tracker_backend: str = "unknown"

    hovered_button_id: Optional[str] = None
    dwell_progress: float = 0.0   # 0.0 -> 1.0 while holding over a button
    flash_button_id: Optional[str] = None
    flash_until: float = 0.0

    last_event_text: str = "Pinch (Thumb + Index) = Draw/Spin | Open Hand = Hover | Hold over button to click"
    show_depth_pip: bool = True
    fps: float = 0.0

    def start_stroke(self, pt: Point3D) -> None:
        self.active_stroke = Stroke3D(
            color=self.active_color,
            base_thickness=self.brush_size,
            points=[pt],
        )
        self.strokes.append(self.active_stroke)

    def extend_stroke(self, pt: Point3D) -> None:
        if self.active_stroke is None:
            self.start_stroke(pt)
            return
        last = self.active_stroke.points[-1]
        if (pt.x - last.x) ** 2 + (pt.y - last.y) ** 2 >= 0.0035 ** 2:
            self.active_stroke.points.append(pt)

    def end_stroke(self) -> None:
        self.active_stroke = None

    def undo_stroke(self) -> None:
        self.active_stroke = None
        if self.strokes:
            self.strokes.pop()
            self.last_event_text = "Undid last stroke"
        else:
            self.last_event_text = "Nothing to undo"

    def clear_canvas(self) -> None:
        self.active_stroke = None
        self.strokes.clear()
        self.last_event_text = "Deleted all strokes"

    def toggle_mode(self) -> None:
        self.end_stroke()
        if self.mode == AppMode.AIR_PAINT:
            self.mode = AppMode.CUBE_3D
            self.last_event_text = "3D Cube Mode: 1 Finger to Spin | Move Closer/Farther to Zoom"
        else:
            self.mode = AppMode.AIR_PAINT
            self.last_event_text = "Air-Paint Mode: 1 Finger to Draw | Open Hand to Hover"
        for btn in self.dock_buttons:
            if btn.id == "mode_toggle":
                btn.label = "Air-Paint" if self.mode == AppMode.CUBE_3D else "3D Cube"

    def cycle_trigger_mode(self) -> None:
        self.end_stroke()
        order = ("POSE", "PINCH", "DEPTH")
        idx = order.index(self.trigger_mode) if self.trigger_mode in order else 0
        self.trigger_mode = order[(idx + 1) % len(order)]
        desc = {
            "POSE": "Trigger: POSE (1 Finger = Draw/Spin, Open Hand = Hover)",
            "PINCH": "Trigger: PINCH (Thumb + Index = Draw/Spin)",
            "DEPTH": f"Trigger: 3D DEPTH PLANE (Push < {self.plane.touch_enter_m:.2f}m)",
        }
        self.last_event_text = desc[self.trigger_mode]
