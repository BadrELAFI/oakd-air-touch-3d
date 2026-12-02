# Project #2 Plan: Air-Touch 3D Controller & Mid-Air Sculpting Canvas

**Target Hardware:** Luxonis OAK-D (BW1098OAK — IMX378 RGB + OV9282 Stereo Pair + RVC2 Myriad X VPU)  
**Architecture:** Strict **MVC (Model–View–Controller)** in Python 3 (`depthai` + `opencv-python` + `numpy`)

---

## 1. Vision & Demo Hook
Turn thin air in front of the OAK-D into an **invisible 3D touchscreen and sculpting canvas**.
- **Hover Zone (`0.62 m – 1.10 m`):** Move your hand freely to aim a glowing 3D cursor and preview buttons without triggering actions.
- **Touch Plane (`< 0.62 m`, adjustable live):** Push your hand forward *through* the invisible depth plane to paint glowing 3D strokes in mid-air, tap floating toolbar buttons, or grab and rotate a 3D object in real time.
- **Side-Profile Depth Visualizer:** A live side-view panel shows the hand crossing the invisible depth plane in real time so the audience immediately sees why stereo depth makes this impossible on a normal webcam.

---

## 2. MVC Architecture

```text
air_touch/
├── PLAN.md                      # This project plan & milestone tracker
├── main.py                      # Application loop wiring Model, View, Controller (+ --simulate fallback)
├── model/
│   ├── state.py                 # Pure domain state: Cursor3D, Stroke3D, ToolDock, Cube3D, AppState
│   └── filters.py               # Adaptive 3D One-Euro filter (low-latency + jitter-free depth)
├── controller/
│   ├── oakd_tracker.py          # Hardware interface: OAK-D RGB + aligned StereoDepth -> raw 3D fingertip
│   └── input_controller.py      # Gesture state machine (IDLE / HOVER / TOUCH) + tool/canvas/3D-cube actions
└── view/
    └── renderer.py              # OpenCV HUD: mirrored RGB, glowing 3D strokes, 3D cube, tool dock, side depth gauge
```

### Separation of Concerns
- **Model (`model/`):** Zero OpenCV/DepthAI imports. Holds 3D strokes, cursor state, virtual touch plane thresholds (with hysteresis so strokes don't flicker at the boundary), tool palette, and 3D cube orientation. Easily unit-testable.
- **Controller (`controller/`):** Owns the OAK-D DepthAI pipeline (or `--simulate` mouse input), extracts the 3D hand/fingertip position `(u, v, z_m)`, smooths it via the 3D One-Euro filter, and translates `(x, y, z)` transitions into semantic actions (`start_stroke`, `extend_stroke`, `select_tool`, `rotate_3d_object`).
- **View (`view/`):** Pure rendering from `(frame, depth_map, AppState)`. Never mutates model state. Renders the mirrored camera feed, glowing strokes with depth-scaled thickness, floating Air-Touch toolbar, live 3D object mode, and side-profile depth-plane gauge.

---

## 3. Phased Implementation Roadmap (3-Week Course Schedule)

### Phase 1 — MVC MVP (Current Milestone — Built Now)
- [x] Full MVC folder layout (`model/`, `controller/`, `view/`, `main.py`).
- [x] **Depth-based 3D Hand/Fingertip Tracker** using OAK-D aligned RGB + StereoDepth (works out of the box at 20–30 FPS with zero extra model dependencies).
- [x] **3D One-Euro Adaptive Filter** for rock-steady cursor tracking without sluggish lag.
- [x] **Hysteresis Touch-Plane State Machine** (`IDLE` → `HOVER` → `TOUCH`, separate enter/exit thresholds to prevent accidental double-triggers).
- [x] **Two Interactive Modes:**
  1. **Air-Paint Mode:** Draw glowing neon 3D strokes in mid-air + floating Air-Touch dock (colors, brush size, undo, clear).
  2. **3D Object Manipulation Mode:** Push into the touch plane and drag in mid-air to rotate/zoom a live 3D wireframe+shaded cube.
- [x] **Side-Profile Depth-Plane Gauge** showing hand Z position vs. touch plane live.
- [x] **Built-in Demo Fallback (`--simulate`):** Mouse `(X, Y)` + left-click / scroll wheel for `Z` so you can test or present even without the camera.

### Phase 2 — Neural Hand Landmarks & Multi-Gesture Upgrade (Week 2)
- Add a second tracker backend (`controller/nn_hand_tracker.py`) using `depthai-nodes` + `luxonis/mediapipe-palm-detection:192x192` + `mediapipe-hand-landmarker:224x224` behind the same tracker interface.
- Add **Pinch-to-Grab**, **Open-Palm-to-Erase**, and **Swipe Left/Right** gestures (plus optional `pyautogui` / keyboard hook to control PowerPoint/Google Slides during your live presentation!).

### Phase 3 — Visual Polish, Evaluation & Presentation Package (Week 3)
- Upgrade 3D Sculpting / Object view to a browser-based **Three.js** scene fed over WebSocket (or OBJ mesh loader) while keeping the exact same `Model` and `Controller`.
- **Quantitative Evaluation (great for course report & CV):**
  - Measure depth jitter (std-dev in mm) before vs. after One-Euro filtering.
  - Measure end-to-end latency (ms) and FPS on USB 2.0 vs. USB 3.0.
  - Measure touch-plane accuracy across 0.4 m, 0.6 m, 0.8 m, and 1.0 m.
- Record a 30-second synchronized RGB+Depth replay clip as a zero-risk presentation backup.

---

## 4. Presentation & CV Checklist
- **Live Demo Script (2 minutes):**
  1. Show the Side-Profile Depth Gauge and move your hand slowly across the virtual plane so the audience sees `HOVER` → `TOUCH` trigger cleanly.
  2. Draw a quick shape in mid-air, tap a color swatch in the floating dock, and switch to `3D Cube` mode to spin a 3D object in mid-air.
  3. Invite a volunteer from the audience to draw or spin the 3D object for 15 seconds.
- **CV Bullet Example:**
  > *Built an MVC real-time 3D Air-Touch controller and mid-air canvas on Luxonis OAK-D, fusing hardware stereo depth with adaptive One-Euro 3D filtering and hysteresis gesture state machines for low-latency touchless interaction.*
