# OAK-D Air-Touch 3D

Real-time **3D Spatial AI & Touchless Mid-Air Controller** built for the **Luxonis OAK-D (BW1098OAK)** using **DepthAI v3**, hardware stereo depth, and 21-point hand landmark tracking in a clean **MVC architecture**.

---

## Highlights

- **Air-Touch 3D Controller (`air_touch/`):**
  - Fuses 21-point hand tracking (**MediaPipe Hand Landmarker**) with the OAK-D's aligned hardware **StereoDepth** map (`640×400`) to track your index fingertip in true 3D space `(X, Y, Z)`.
  - **Adaptive 3D One-Euro Filter** eliminates stereo-depth jitter while keeping fast hand gestures responsive.
  - **Dwell-to-Click Floating Toolbar:** Hold your finger over any color swatch (`Cyan`, `Pink`, `Gold`, `Lime`, `White`) or action (`3D Cube`, `Undo`, `Delete All`) for `0.45 s` to trigger it effortlessly.
  - **Two Interactive Modes:**
    1. **Air-Paint Canvas:** Draw glowing neon 3D strokes in mid-air whose thickness scales dynamically with real depth.
    2. **3D Object Studio:** Grab and spin a live perspective-projected 3D cube with momentum/inertia, and move closer/farther from the OAK-D to zoom it in 3D.
  - **Three Switchable Trigger Modes (`g` key):**
    - `PINCH` *(default)* — Pinch thumb + index finger to draw/spin; open hand to hover.
    - `DEPTH` — Push your hand forward past an adjustable invisible 3D touch plane (with hysteresis).
    - `POSE` — 1 finger up to draw/spin; open hand to hover.
  - **Live Side-Profile Depth-Plane Gauge** + toggleable **Stereo Depth PiP** + `--simulate` mouse fallback for laptop-only testing or presentation backup.
- **Bonus Demos Included:**
  - `oakd_diagnostics.py` — 4-step hardware verification suite (device identity, camera/VPU/memory capability report, live RGB + Stereo Depth streams, and on-device `yolov6-nano` VPU benchmark).
  - `oakd_spatial_radar.py` — On-device `SpatialDetectionNetwork` (`yolov6-nano`) + live top-down 2D bird's-eye radar, mouse laser rangefinder, Depth X-Ray fusion, 3D Depth Bokeh, and Depth Hologram Slice modes.

---

## Project Structure

```text
.
├── air_touch/                  # Main Air-Touch 3D application (MVC)
│   ├── main.py                 # Entry point (--flip, --trigger, --plane, --simulate)
│   ├── PLAN.md                 # Detailed design & 3-week roadmap
│   ├── model/
│   │   ├── state.py            # Pure domain state (AppState, Cursor3D, Stroke3D, Cube3D)
│   │   └── filters.py          # Adaptive 3D One-Euro smoothing filter
│   ├── controller/
│   │   ├── oakd_tracker.py     # OAK-D RGB+StereoDepth + MediaPipe 21-pt hand tracker & simulator
│   │   └── input_controller.py # Dwell-to-click, gesture state machine, 3D cube physics
│   └── view/
│       └── renderer.py         # Pure OpenCV HUD renderer & side-profile depth visualizer
├── oakd_diagnostics.py         # OAK-D hardware & VPU verification tool
├── oakd_spatial_radar.py       # 3D Spatial AI Radar & Depth Studio demo
├── requirements.txt
└── LICENSE
```

---

## Hardware & Requirements

- **Device:** Luxonis OAK-D (tested on original `BW1098OAK` / `RVC2` Myriad X VPU)
- **OS:** Linux, macOS, or Windows with Python 3.9+
- **Cable:** USB-C data cable (USB 3.0+ recommended for full 30 FPS bandwidth)

### Installation

```bash
pip install -r requirements.txt
```

#### Linux USB Permissions (udev rules)
If DepthAI reports `Insufficient permissions to communicate with X_LINK_UNBOOTED device`:

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```
Unplug and reconnect the OAK-D afterward.

---

## Quick Start

### 1. Run Air-Touch 3D (Main Project)
```bash
# Standard orientation
python3 air_touch/main.py

# Upside-down desk mount (USB-C cable on top)
python3 air_touch/main.py --flip

# Mouse-only simulator (no camera required)
python3 air_touch/main.py --simulate
```

*(On first run, MediaPipe's `hand_landmarker.task` (~7.5 MB) is downloaded automatically into `air_touch/models/`.)*

**Controls:**
- **Pinch (Thumb + Index)** → Draw / Spin 3D Cube *(press `g` to switch to `DEPTH` plane or `POSE` mode)*
- **Open Hand** → Hover / Aim
- **Hold over any top button (`0.45 s`)** → Select color, `3D Cube / Air-Paint`, `Undo`, or `Delete All`
- **Move hand closer / farther** → Dynamic 3D brush thickness & 3D Cube zoom
- **Keys:** `g` trigger mode | `m` Air-Paint / 3D Cube | `+`/`-` move touch plane | `u` undo | `c` clear | `d` depth PiP | `q` quit

### 2. Run Hardware Diagnostics
```bash
python3 oakd_diagnostics.py
```

### 3. Run 3D Spatial AI Radar Demo
```bash
python3 oakd_spatial_radar.py
```

---

## License

MIT — see [LICENSE](LICENSE).
