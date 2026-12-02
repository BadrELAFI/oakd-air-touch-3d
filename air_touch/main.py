#!/usr/bin/env python3
"""
Air-Touch 3D Controller & Mid-Air Sculpting Canvas — Entry Point.

Usage:
    python3 air_touch/main.py              # Run live with Luxonis OAK-D
    python3 air_touch/main.py --simulate   # Run with mouse simulator (demo fallback)
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2

# Ensure `air_touch/` is on sys.path whether run from repo root or inside `air_touch/`
_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from controller import InputController, OakDDepthHandTracker, SimulatedHandTracker
from model import AppMode, AppState
from view import AirTouchRenderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OAK-D Air-Touch 3D Controller (MVC MVP)")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Use mouse-driven 3D simulator instead of physical OAK-D hardware.",
    )
    parser.add_argument(
        "--plane",
        type=float,
        default=0.62,
        help="Initial virtual touch plane distance in meters (default: 0.62).",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Rotate camera & depth 180 degrees (use when standing the OAK-D upside-down).",
    )
    parser.add_argument(
        "--trigger",
        choices=("pinch", "depth", "pose"),
        default="pinch",
        help="Trigger mode: 'pinch' (default, thumb+index), 'depth', or 'pose'.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    state = AppState()
    state.plane.touch_enter_m = max(0.35, min(0.95, args.plane))
    state.plane.touch_exit_m = round(state.plane.touch_enter_m + 0.06, 2)
    state.trigger_mode = args.trigger.upper()

    controller = InputController(state)
    renderer = AirTouchRenderer()

    tracker = (
        SimulatedHandTracker()
        if args.simulate
        else OakDDepthHandTracker(flip_180=args.flip)
    )
    win_name = "OAK-D Air-Touch 3D Controller (MVC MVP)"

    print(
        f"Starting Air-Touch 3D ({'SIMULATION' if args.simulate else 'OAK-D LIVE'}) | "
        f"Touch Plane: {state.plane.touch_enter_m:.2f}m"
    )

    try:
        tracker.start()
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        if isinstance(tracker, SimulatedHandTracker):
            cv2.setMouseCallback(win_name, tracker.on_mouse)

        fps_times: deque[float] = deque(maxlen=30)
        last_t = time.monotonic()

        while True:
            obs = tracker.read(
                min_valid_m=state.plane.min_valid_m,
                hover_max_m=state.plane.hover_max_m,
            )
            now = time.monotonic()
            dt = now - last_t
            last_t = now

            if obs is not None:
                fps_times.append(now)
                if len(fps_times) >= 2:
                    span = fps_times[-1] - fps_times[0]
                    state.fps = (len(fps_times) - 1) / span if span > 0 else 0.0

                controller.update(obs, dt=dt, now=now)

                frame = renderer.render(obs.rgb_frame, obs.depth_mm, state)
                cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                if not controller.handle_key(key):
                    break

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERROR] {exc}")
        if not args.simulate:
            print("[TIP] You can test the MVC app without hardware using: python3 air_touch/main.py --simulate")
        return 1
    finally:
        tracker.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
