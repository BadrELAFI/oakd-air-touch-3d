#!/usr/bin/env python3
"""
Luxonis OAK-D (BW1098OAK) Diagnostic & Capability Verification Tool.

Target: Python 3 on Windows, macOS, or Linux.

Install dependencies:
    pip install depthai opencv-python

Notes:
    - Works with DepthAI v3 (installed by default via `pip install depthai`)
      and includes a fallback path for legacy DepthAI v2 (`depthai<3`).
    - On legacy DepthAI v2, the on-device inference check also requires:
          pip install blobconverter
    - On Linux, if the device is not detected due to USB permissions, install
      the udev rules:
          echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
          sudo udevadm control --reload-rules && sudo udevadm trigger
"""

from __future__ import annotations

import platform
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

try:
    import depthai as dai
except ImportError as exc:
    print(
        "[FATAL] The 'depthai' package is not installed.\n"
        "        Run: pip install depthai opencv-python\n"
        f"        Details: {exc}"
    )
    sys.exit(1)

try:
    import cv2
    import numpy as np
except ImportError as exc:
    print(
        "[FATAL] OpenCV ('opencv-python') or NumPy is not installed.\n"
        "        Run: pip install depthai opencv-python\n"
        f"        Details: {exc}"
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Helpers & Data Structures
# ---------------------------------------------------------------------------

NOT_REPORTED = "Not reported by device"


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


class FpsCounter:
    """Rolling-window FPS tracker."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=window_size)
        self.total_frames: int = 0
        self._start_time: Optional[float] = None

    def tick(self) -> float:
        now = time.monotonic()
        if self._start_time is None:
            self._start_time = now
        self._timestamps.append(now)
        self.total_frames += 1
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    @property
    def average_fps(self) -> float:
        if self._start_time is None or self.total_frames < 2:
            return 0.0
        elapsed = time.monotonic() - self._start_time
        return self.total_frames / elapsed if elapsed > 0 else 0.0


def is_depthai_v3() -> bool:
    """Return True if the installed depthai package is v3.x or newer."""
    try:
        major = int(str(dai.__version__).split(".")[0])
        return major >= 3
    except Exception:
        return hasattr(dai.node, "Camera")


def print_header(title: str) -> None:
    line = "=" * 70
    print(f"\n{line}\n  {title}\n{line}")


def print_kv(label: str, value: Any, indent: int = 2) -> None:
    pad = " " * indent
    print(f"{pad}{label:<28}: {value}")


def safe_call(fn: Callable[[], Any], default: Any = None) -> Any:
    """Call a device query safely, returning default on any error."""
    try:
        result = fn()
        if result is None or (isinstance(result, str) and not result.strip()):
            return default
        return result
    except Exception:
        return default


def safe_attr(obj: Any, attr: str, default: Any = None) -> Any:
    """Read an attribute (or zero-arg method) safely."""
    try:
        val = getattr(obj, attr)
        if callable(val):
            val = val()
        if val is None or (isinstance(val, str) and not val.strip()):
            return default
        return val
    except Exception:
        return default


def format_bytes(num_bytes: Optional[int]) -> str:
    if num_bytes is None or num_bytes < 0:
        return NOT_REPORTED
    mb = num_bytes / (1024 * 1024)
    return f"{mb:.2f} MB ({num_bytes:,} bytes)"


def format_memory_info(mem_info: Any) -> str:
    if mem_info is None:
        return NOT_REPORTED
    used = safe_attr(mem_info, "used")
    total = safe_attr(mem_info, "total")
    remaining = safe_attr(mem_info, "remaining")
    if total is None:
        return NOT_REPORTED
    parts = [f"total {total / (1024 * 1024):.1f} MB"]
    if used is not None:
        parts.append(f"used {used / (1024 * 1024):.1f} MB")
    if remaining is not None:
        parts.append(f"free {remaining / (1024 * 1024):.1f} MB")
    return ", ".join(parts)


def get_device_id(device_info: Any) -> str:
    """Extract unique device ID across DepthAI v2 (getMxId) and v3 (deviceId)."""
    for attr in ("deviceId", "getMxId", "mxid"):
        val = safe_attr(device_info, attr)
        if val:
            return str(val)
    return NOT_REPORTED


def colorize_depth(depth_frame: np.ndarray) -> np.ndarray:
    """Convert a uint16 millimeter depth frame into a readable color heatmap."""
    valid_mask = depth_frame > 0
    if not np.any(valid_mask):
        return np.zeros((*depth_frame.shape, 3), dtype=np.uint8)

    # Clip to a practical indoor range (200 mm to 5000 mm) for stable contrast.
    min_mm, max_mm = 200.0, 5000.0
    clipped = np.clip(depth_frame.astype(np.float32), min_mm, max_mm)
    # Closer objects appear brighter/warmer; farther objects appear darker/cooler.
    normalized = ((max_mm - clipped) / (max_mm - min_mm) * 255.0).astype(np.uint8)

    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    colored = cv2.applyColorMap(normalized, colormap)
    colored[~valid_mask] = (0, 0, 0)
    return colored


def draw_fps_overlay(frame: np.ndarray, label: str, fps: float) -> np.ndarray:
    """Draw a readable FPS badge in the top-left corner of an OpenCV frame."""
    text = f"{label} | {fps:5.1f} FPS  (press 'q' to close)"
    cv2.rectangle(frame, (8, 8), (8 + len(text) * 9 + 12, 38), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return frame


def print_no_device_troubleshooting() -> None:
    print("\n  No DepthAI / OAK device was detected. Common causes to check:")
    print("    1. USB cable: Use a USB-C data cable (many charging cables lack data lines).")
    print("    2. USB port / power: Plug directly into a USB 3.0 port on the laptop.")
    print("       Note: Original OAK-D (BW1098OAK) draws significant power; if using")
    print("       a low-power port or unpowered hub, connect its 5V barrel power supply.")
    print("    3. Device busy: Close any other program or terminal currently using the OAK-D.")
    if platform.system() == "Linux":
        print("    4. Linux USB permissions (udev rules): Run:")
        print('         echo \'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"\' | sudo tee /etc/udev/rules.d/80-movidius.rules')
        print("         sudo udevadm control --reload-rules && sudo udevadm trigger")
        print("       Then unplug and reconnect the OAK-D.")
    elif platform.system() == "Windows":
        print("    4. Windows USB driver: Check Device Manager for 'Movidius MyriadX' or")
        print("       an unrecognized USB device; try a different USB 3.0 port.")
    elif platform.system() == "Darwin":
        print("    4. macOS adapter/hub: Some USB-C hubs drop USB 3.0 negotiation; try")
        print("       connecting directly to a Thunderbolt / USB-C port.")


# ---------------------------------------------------------------------------
# Check 1: Device Detection & Connection
# ---------------------------------------------------------------------------

def check_device_connection() -> Tuple[CheckResult, Optional[Any]]:
    """Discover connected DepthAI devices, connect, and print identity info."""
    print_header("1. Device Detection and Connection")
    print_kv("Host OS / Python", f"{platform.system()} {platform.release()} / Python {platform.python_version()}")
    print_kv("DepthAI Library Version", getattr(dai, "__version__", NOT_REPORTED))

    try:
        available = dai.Device.getAllAvailableDevices()
    except Exception as exc:
        msg = f"Failed to enumerate DepthAI devices: {exc}"
        print(f"\n  [ERROR] {msg}")
        print_no_device_troubleshooting()
        return CheckResult("Device Detection & Connection", False, msg), None

    if not available:
        print("\n  [ERROR] 0 DepthAI devices found.")
        print_no_device_troubleshooting()
        return (
            CheckResult(
                "Device Detection & Connection",
                False,
                "No DepthAI device detected (check USB cable, port/power, or permissions).",
            ),
            None,
        )

    print_kv("Detected Devices", len(available))
    for idx, info in enumerate(available):
        dev_id = get_device_id(info)
        state = safe_attr(info, "state", NOT_REPORTED)
        name = safe_attr(info, "name", NOT_REPORTED)
        print(f"    [{idx}] ID={dev_id} | Name={name} | State={state}")

    selected_info = available[0]
    selected_id = get_device_id(selected_info)
    print(f"\n  Connecting to device [{selected_id}]...")

    try:
        with dai.Device(selected_info) as device:
            dev_id = (
                safe_call(lambda: device.getDeviceId())
                or safe_call(lambda: device.getMxId())
                or selected_id
            )
            product_name = safe_call(lambda: device.getProductName())
            device_name = safe_call(lambda: device.getDeviceName())
            board_name = safe_call(lambda: device.getBoardName())
            bootloader_ver = safe_call(lambda: device.getBootloaderVersion())
            platform_name = safe_call(lambda: device.getPlatformAsString())

            # Query EEPROM metadata for board/product fields if available.
            eeprom = None
            calib = safe_call(lambda: device.readCalibration()) or safe_call(
                lambda: device.readCalibration2()
            )
            if calib is not None:
                eeprom = safe_call(lambda: calib.getEepromData())

            eeprom_product = safe_attr(eeprom, "productName") if eeprom else None
            eeprom_board = safe_attr(eeprom, "boardName") if eeprom else None
            eeprom_rev = safe_attr(eeprom, "boardRev") if eeprom else None

            print("\n  Connected Device Identity:")
            print_kv("Device ID", dev_id or NOT_REPORTED)
            print_kv("Product Name", product_name or eeprom_product or NOT_REPORTED)
            print_kv("Device / Model Name", device_name or NOT_REPORTED)
            print_kv("Board Name", board_name or eeprom_board or NOT_REPORTED)
            print_kv("Board Revision", eeprom_rev or NOT_REPORTED)
            print_kv("Hardware Platform", platform_name or NOT_REPORTED)
            print_kv(
                "Bootloader / Firmware",
                str(bootloader_ver) if bootloader_ver is not None else "Not flashed / USB boot (no onboard bootloader reported)",
            )

        summary_name = product_name or eeprom_product or device_name or "OAK device"
        return (
            CheckResult(
                "Device Detection & Connection",
                True,
                f"Connected to {summary_name} (ID: {dev_id})",
            ),
            selected_info,
        )
    except Exception as exc:
        msg = f"Device was detected ({selected_id}) but connection failed: {exc}"
        print(f"\n  [ERROR] {msg}")
        print_no_device_troubleshooting()
        return CheckResult("Device Detection & Connection", False, msg), None


# ---------------------------------------------------------------------------
# Check 2: Capability Report
# ---------------------------------------------------------------------------

def check_capabilities(device_info: Optional[Any]) -> CheckResult:
    """Query and report cameras, stereo depth support, USB speed, and onboard resources."""
    print_header("2. Device Capability Report")

    if device_info is None:
        msg = "Skipped: no connected device from Step 1."
        print(f"  [ERROR] {msg}")
        return CheckResult("Capability Report", False, msg)

    try:
        with dai.Device(device_info) as device:
            # --- Cameras ---
            print("  Cameras:")
            cam_features = safe_call(lambda: device.getConnectedCameraFeatures())
            sockets_found = set()

            if cam_features:
                for cam in cam_features:
                    socket = safe_attr(cam, "socket", NOT_REPORTED)
                    sockets_found.add(str(socket))
                    sensor = safe_attr(cam, "sensorName", NOT_REPORTED)
                    width = safe_attr(cam, "width")
                    height = safe_attr(cam, "height")
                    res = f"{width}x{height}" if (width and height) else NOT_REPORTED
                    supported_types = safe_attr(cam, "supportedTypes")
                    types_str = (
                        ", ".join(str(t).split(".")[-1] for t in supported_types)
                        if supported_types
                        else NOT_REPORTED
                    )
                    autofocus = safe_attr(cam, "hasAutofocus")
                    af_str = (
                        "Yes" if autofocus is True else ("No" if autofocus is False else NOT_REPORTED)
                    )
                    print(
                        f"    - Socket: {socket} | Sensor: {sensor} | "
                        f"Native Resolution: {res} | Types: {types_str} | Autofocus: {af_str}"
                    )
            else:
                # Fallback if getConnectedCameraFeatures() is unavailable.
                connected_cams = safe_call(lambda: device.getConnectedCameras())
                if connected_cams:
                    for sock in connected_cams:
                        sockets_found.add(str(sock))
                        print(f"    - Socket: {sock} | Details: {NOT_REPORTED}")
                else:
                    print(f"    - {NOT_REPORTED}")

            # --- Stereo Depth Capability ---
            print("\n  Stereo Depth:")
            calib = safe_call(lambda: device.readCalibration()) or safe_call(
                lambda: device.readCalibration2()
            )
            left_cam = safe_call(lambda: calib.getStereoLeftCameraId()) if calib else None
            right_cam = safe_call(lambda: calib.getStereoRightCameraId()) if calib else None
            baseline_cm = safe_call(lambda: calib.getBaselineDistance()) if calib else None

            has_stereo_sockets = any("CAM_B" in s or "LEFT" in s for s in sockets_found) and any(
                "CAM_C" in s or "RIGHT" in s for s in sockets_found
            )
            stereo_available = has_stereo_sockets or (left_cam is not None and right_cam is not None)
            print_kv("Stereo Depth Available", "Yes" if stereo_available else "No (stereo pair not detected)")
            print_kv(
                "Stereo Pair Sockets",
                f"Left={left_cam}, Right={right_cam}" if (left_cam and right_cam) else NOT_REPORTED,
            )
            print_kv(
                "Calibrated Baseline",
                f"{baseline_cm:.2f} cm" if isinstance(baseline_cm, (int, float)) else NOT_REPORTED,
            )

            # --- USB Connection ---
            print("\n  Connection & Bandwidth:")
            usb_speed = safe_call(lambda: device.getUsbSpeed())
            usb_speed_str = str(usb_speed) if usb_speed is not None else NOT_REPORTED
            print_kv("USB Speed", usb_speed_str)
            if usb_speed is not None and "HIGH" in usb_speed_str and "SUPER" not in usb_speed_str:
                print(
                    "    [NOTE] Device negotiated USB 2.0 (HIGH). For full bandwidth,\n"
                    "           use a USB 3.0+ cable and port (SUPER / SUPER_PLUS)."
                )

            # --- Onboard VPU, Memory & Storage ---
            print("\n  Onboard Resources (VPU, Memory, Storage, Thermal):")
            platform_str = safe_call(lambda: device.getPlatformAsString())
            if platform_str:
                vpu_label = (
                    f"{platform_str} (Intel Movidius Myriad X VPU)"
                    if platform_str.upper() == "RVC2"
                    else platform_str
                )
            else:
                vpu_label = NOT_REPORTED
            print_kv("VPU / Platform", vpu_label)

            ddr = safe_call(lambda: device.getDdrMemoryUsage())
            cmx = safe_call(lambda: device.getCmxMemoryUsage())
            leon_css = safe_call(lambda: device.getLeonCssHeapUsage())
            leon_mss = safe_call(lambda: device.getLeonMssHeapUsage())

            print_kv("DDR Memory", format_memory_info(ddr))
            print_kv("CMX Memory (VPU SRAM)", format_memory_info(cmx))
            print_kv("LEON CSS Heap", format_memory_info(leon_css))
            print_kv("LEON MSS Heap", format_memory_info(leon_mss))

            # EEPROM / Storage
            eeprom_data = safe_call(lambda: calib.getEepromData()) if calib else None
            eeprom_ver = safe_attr(eeprom_data, "version") if eeprom_data else None
            print_kv(
                "EEPROM Calibration Data",
                f"Present (schema v{eeprom_ver})" if eeprom_ver is not None else (
                    "Present" if eeprom_data is not None else NOT_REPORTED
                ),
            )
            # Standard DepthAI Device API does not expose raw flash/storage capacity on USB-booted OAK-D.
            flash_info = safe_call(lambda: device.getBootloaderVersion())
            print_kv(
                "Onboard Flash / Storage",
                f"Bootloader present ({flash_info}); capacity not reported by DepthAI API"
                if flash_info is not None
                else "Not reported by device (standard USB OAK-D boots firmware from host)",
            )

            # Chip temperature (if supported)
            temp = safe_call(lambda: device.getChipTemperature())
            if temp is not None:
                avg_t = safe_attr(temp, "average")
                css_t = safe_attr(temp, "css")
                mss_t = safe_attr(temp, "mss")
                upa_t = safe_attr(temp, "upa")
                dss_t = safe_attr(temp, "dss")
                if avg_t is not None:
                    print_kv(
                        "Chip Temperature",
                        f"avg {avg_t:.1f} C (CSS {css_t:.1f} C, MSS {mss_t:.1f} C, "
                        f"UPA {upa_t:.1f} C, DSS {dss_t:.1f} C)",
                    )
                else:
                    print_kv("Chip Temperature", NOT_REPORTED)
            else:
                print_kv("Chip Temperature", NOT_REPORTED)

            cam_count = len(cam_features) if cam_features else len(sockets_found)
            return CheckResult(
                "Capability Report",
                True,
                f"{cam_count} camera(s), stereo={'yes' if stereo_available else 'no'}, USB={usb_speed_str}",
            )
    except Exception as exc:
        msg = f"Failed to query device capabilities: {exc}"
        print(f"  [ERROR] {msg}")
        return CheckResult("Capability Report", False, msg)


# ---------------------------------------------------------------------------
# Check 3: Live Color & Stereo Depth Streams
# ---------------------------------------------------------------------------

def _run_live_streams_v3() -> Tuple[int, float, int, float]:
    """Run live RGB + Stereo Depth streams using DepthAI v3 API."""
    rgb_fps = FpsCounter()
    depth_fps = FpsCounter()

    with dai.Pipeline() as pipeline:
        # Color camera (CAM_A)
        rgb_cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        rgb_out = rgb_cam.requestOutput((640, 480), dai.ImgFrame.Type.BGR888p)

        # Stereo mono pair (CAM_B = left, CAM_C = right)
        mono_left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setRectification(True)
        stereo.setLeftRightCheck(True)

        try:
            mono_left.requestOutput((640, 400)).link(stereo.left)
            mono_right.requestOutput((640, 400)).link(stereo.right)
        except Exception:
            mono_left.requestFullResolutionOutput().link(stereo.left)
            mono_right.requestFullResolutionOutput().link(stereo.right)

        q_rgb = rgb_out.createOutputQueue(maxSize=4, blocking=False)
        q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        print("  Live streams started. Focus an OpenCV window and press 'q' to close.")

        while pipeline.isRunning():
            in_rgb = q_rgb.tryGet()
            in_depth = q_depth.tryGet()

            if in_rgb is not None:
                frame = in_rgb.getCvFrame()
                fps_val = rgb_fps.tick()
                draw_fps_overlay(frame, "Color", fps_val)
                cv2.imshow("OAK-D Color Camera", frame)

            if in_depth is not None:
                depth_raw = in_depth.getCvFrame()
                depth_vis = colorize_depth(depth_raw)
                fps_val = depth_fps.tick()
                draw_fps_overlay(depth_vis, "Depth", fps_val)
                cv2.imshow("OAK-D Stereo Depth", depth_vis)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    return rgb_fps.total_frames, rgb_fps.average_fps, depth_fps.total_frames, depth_fps.average_fps


def _run_live_streams_v2(device_info: Any) -> Tuple[int, float, int, float]:
    """Run live RGB + Stereo Depth streams using legacy DepthAI v2 API."""
    rgb_fps = FpsCounter()
    depth_fps = FpsCounter()

    pipeline = dai.Pipeline()

    # Color camera
    cam_rgb = pipeline.create(dai.node.ColorCamera)
    cam_rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    cam_rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam_rgb.setPreviewSize(640, 480)
    cam_rgb.setInterleaved(False)
    cam_rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)

    xout_rgb = pipeline.create(dai.node.XLinkOut)
    xout_rgb.setStreamName("rgb")
    cam_rgb.preview.link(xout_rgb.input)

    # Stereo mono pair
    mono_left = pipeline.create(dai.node.MonoCamera)
    mono_right = pipeline.create(dai.node.MonoCamera)
    mono_left.setBoardSocket(dai.CameraBoardSocket.CAM_B)
    mono_right.setBoardSocket(dai.CameraBoardSocket.CAM_C)
    mono_left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    mono_right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)

    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
    stereo.setLeftRightCheck(True)
    mono_left.out.link(stereo.left)
    mono_right.out.link(stereo.right)

    xout_depth = pipeline.create(dai.node.XLinkOut)
    xout_depth.setStreamName("depth")
    stereo.depth.link(xout_depth.input)

    with dai.Device(pipeline, device_info) as device:
        q_rgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        q_depth = device.getOutputQueue(name="depth", maxSize=4, blocking=False)

        print("  Live streams started. Focus an OpenCV window and press 'q' to close.")

        while True:
            in_rgb = q_rgb.tryGet()
            in_depth = q_depth.tryGet()

            if in_rgb is not None:
                frame = in_rgb.getCvFrame()
                fps_val = rgb_fps.tick()
                draw_fps_overlay(frame, "Color", fps_val)
                cv2.imshow("OAK-D Color Camera", frame)

            if in_depth is not None:
                depth_raw = in_depth.getCvFrame()
                depth_vis = colorize_depth(depth_raw)
                fps_val = depth_fps.tick()
                draw_fps_overlay(depth_vis, "Depth", fps_val)
                cv2.imshow("OAK-D Stereo Depth", depth_vis)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    return rgb_fps.total_frames, rgb_fps.average_fps, depth_fps.total_frames, depth_fps.average_fps


def check_live_streams(device_info: Optional[Any]) -> CheckResult:
    """Display real-time color and stereo depth streams with live FPS overlays."""
    print_header("3. Live Streams (Color + Stereo Depth)")

    if device_info is None:
        msg = "Skipped: no connected device from Step 1."
        print(f"  [ERROR] {msg}")
        return CheckResult("Live Streams", False, msg)

    try:
        if is_depthai_v3():
            rgb_frames, rgb_avg, depth_frames, depth_avg = _run_live_streams_v3()
        else:
            rgb_frames, rgb_avg, depth_frames, depth_avg = _run_live_streams_v2(device_info)

        print_kv("Color Stream", f"{rgb_frames} frames received (avg {rgb_avg:.1f} FPS)")
        print_kv("Stereo Depth Stream", f"{depth_frames} frames received (avg {depth_avg:.1f} FPS)")

        if rgb_frames == 0 or depth_frames == 0:
            msg = f"One or more streams produced 0 frames (color={rgb_frames}, depth={depth_frames})."
            print(f"  [ERROR] {msg}")
            return CheckResult("Live Streams", False, msg)

        return CheckResult(
            "Live Streams",
            True,
            f"Color {rgb_avg:.1f} FPS ({rgb_frames} frames), Depth {depth_avg:.1f} FPS ({depth_frames} frames)",
        )
    except KeyboardInterrupt:
        print("\n  Stream interrupted by user.")
        return CheckResult("Live Streams", False, "Interrupted by user (Ctrl+C).")
    except Exception as exc:
        msg = f"Live stream error: {exc}"
        print(f"  [ERROR] {msg}")
        return CheckResult("Live Streams", False, msg)
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Check 4: Basic On-Device Inference Check
# ---------------------------------------------------------------------------

def _run_inference_v3(duration_sec: float = 5.0) -> Tuple[str, int, float, list[str]]:
    """Run YOLOv6-Nano on the VPU using DepthAI v3's built-in Model Zoo."""
    model_name = "yolov6-nano"
    fps_counter = FpsCounter()
    sample_detections: list[str] = []

    print(f"  Loading '{model_name}' from DepthAI Model Zoo (first run downloads model)...")

    with dai.Pipeline() as pipeline:
        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        det_net = pipeline.create(dai.node.DetectionNetwork).build(
            cam, dai.NNModelDescription(model_name)
        )
        det_net.setConfidenceThreshold(0.5)
        labels = safe_call(lambda: det_net.getClasses(), default=[])

        q_det = det_net.out.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        print(f"  Running on-device VPU inference for {duration_sec:.0f} seconds...")
        deadline = time.monotonic() + duration_sec

        while pipeline.isRunning() and time.monotonic() < deadline:
            in_det = q_det.tryGet()
            if in_det is None:
                time.sleep(0.005)
                continue

            fps_counter.tick()
            for det in in_det.detections:
                if len(sample_detections) >= 5:
                    break
                label_idx = int(det.label)
                label_name = (
                    labels[label_idx]
                    if isinstance(labels, (list, tuple)) and 0 <= label_idx < len(labels)
                    else f"class_{label_idx}"
                )
                sample_detections.append(f"{label_name} ({det.confidence * 100:.1f}%)")

    return model_name, fps_counter.total_frames, fps_counter.average_fps, sample_detections


def _run_inference_v2(device_info: Any, duration_sec: float = 5.0) -> Tuple[str, int, float, list[str]]:
    """Run MobileNet-SSD on the VPU using legacy DepthAI v2 + blobconverter."""
    try:
        import blobconverter
    except ImportError as exc:
        raise RuntimeError(
            "DepthAI v2 requires 'blobconverter' to fetch model zoo blobs. "
            "Install it with `pip install blobconverter` or upgrade to `depthai>=3`."
        ) from exc

    model_name = "mobilenet-ssd"
    voc_labels = [
        "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
        "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
        "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
    ]
    fps_counter = FpsCounter()
    sample_detections: list[str] = []

    print(f"  Fetching '{model_name}' blob via blobconverter...")
    blob_path = blobconverter.from_zoo(name=model_name, shaves=6)

    pipeline = dai.Pipeline()
    cam_rgb = pipeline.create(dai.node.ColorCamera)
    cam_rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    cam_rgb.setPreviewSize(300, 300)
    cam_rgb.setInterleaved(False)

    nn = pipeline.create(dai.node.MobileNetDetectionNetwork)
    nn.setBlobPath(blob_path)
    nn.setConfidenceThreshold(0.5)
    cam_rgb.preview.link(nn.input)

    xout_nn = pipeline.create(dai.node.XLinkOut)
    xout_nn.setStreamName("nn")
    nn.out.link(xout_nn.input)

    with dai.Device(pipeline, device_info) as device:
        q_nn = device.getOutputQueue(name="nn", maxSize=4, blocking=False)
        print(f"  Running on-device VPU inference for {duration_sec:.0f} seconds...")
        deadline = time.monotonic() + duration_sec

        while time.monotonic() < deadline:
            in_nn = q_nn.tryGet()
            if in_nn is None:
                time.sleep(0.005)
                continue

            fps_counter.tick()
            for det in in_nn.detections:
                if len(sample_detections) >= 5:
                    break
                idx = int(det.label)
                label_name = voc_labels[idx] if 0 <= idx < len(voc_labels) else f"class_{idx}"
                sample_detections.append(f"{label_name} ({det.confidence * 100:.1f}%)")

    return model_name, fps_counter.total_frames, fps_counter.average_fps, sample_detections


def check_on_device_inference(device_info: Optional[Any]) -> CheckResult:
    """Run a short neural network inference benchmark on the OAK-D VPU."""
    print_header("4. Basic On-Device Inference Check (VPU)")

    if device_info is None:
        msg = "Skipped: no connected device from Step 1."
        print(f"  [ERROR] {msg}")
        return CheckResult("On-Device Inference", False, msg)

    try:
        if is_depthai_v3():
            model_name, total_inferences, avg_fps, samples = _run_inference_v3(duration_sec=5.0)
        else:
            model_name, total_inferences, avg_fps, samples = _run_inference_v2(
                device_info, duration_sec=5.0
            )

        print_kv("Model", model_name)
        print_kv("Completed Inferences", total_inferences)
        print_kv("Inference Throughput", f"{avg_fps:.1f} FPS")
        print_kv(
            "Sample Detections (>=50%)",
            ", ".join(samples) if samples else "None detected in view (VPU inference still succeeded)",
        )

        if total_inferences == 0:
            msg = "Pipeline ran, but 0 inference packets were returned by the VPU."
            print(f"  [ERROR] {msg}")
            return CheckResult("On-Device Inference", False, msg)

        return CheckResult(
            "On-Device Inference",
            True,
            f"{model_name} ran at {avg_fps:.1f} FPS ({total_inferences} inferences)",
        )
    except Exception as exc:
        msg = f"On-device inference failed: {exc}"
        print(f"  [ERROR] {msg}")
        print(
            "  [NOTE] Ensure internet access is available on first run to download\n"
            "         the model from the DepthAI Model Zoo."
        )
        return CheckResult("On-Device Inference", False, msg)


# ---------------------------------------------------------------------------
# Summary & Entry Point
# ---------------------------------------------------------------------------

def print_summary(results: list[CheckResult]) -> None:
    print_header("Final Diagnostic Summary")
    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)

    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"  [{status}] {res.name:<30} - {res.detail}")

    print("-" * 70)
    print(f"  Overall: {passed_count}/{total_count} checks passed.")
    print("=" * 70)


def main() -> int:
    results: list[CheckResult] = []

    conn_result, device_info = check_device_connection()
    results.append(conn_result)

    results.append(check_capabilities(device_info))
    results.append(check_live_streams(device_info))
    results.append(check_on_device_inference(device_info))

    print_summary(results)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
