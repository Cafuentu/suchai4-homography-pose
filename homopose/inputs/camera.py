"""Camera input for the Raspberry Pi Camera v2 (Sony IMX219).

We have no opportunity to calibrate before launch, so we build a *nominal*
intrinsic matrix K from the datasheet sensor geometry, scaled to the chosen
capture resolution. If a real calibration file is provided later (uplink or
ground), it overrides the nominal K.

Wiring
------
Pi Camera v2 connects to the RPi via the **CSI ribbon connector** (config:
``camera.csi_port``). On board we read frames through ``picamera2`` /
``libcamera``; on the ground (no hardware) we use a replay/simulation source so
the whole pipeline runs unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import yaml


@dataclass
class CameraModel:
    """Intrinsics + capture geometry for the active resolution."""
    K: np.ndarray              # 3x3 intrinsic matrix (pixels)
    dist: np.ndarray           # distortion coeffs (zeros for nominal)
    width: int
    height: int
    hfov_deg: float            # horizontal field of view
    nominal: bool              # True if K is the uncalibrated datasheet estimate

    def footprint_km(self, altitude_km: float) -> float:
        """Approx. ground swath width (km) for a nadir-looking camera."""
        return 2.0 * altitude_km * np.tan(np.radians(self.hfov_deg) / 2.0)


def build_nominal_K(cam_cfg: dict) -> CameraModel:
    """Build a nominal K for the IMX219 scaled to the capture resolution.

    Full-resolution focal length in pixels: f_px = focal_length / pixel_size.
    Binning/cropping to (capture_w, capture_h) scales f_px and the principal
    point by the resolution ratio.
    """
    f_mm = float(cam_cfg["focal_length_mm"])
    px_um = float(cam_cfg["pixel_size_um"])
    full_w = float(cam_cfg["sensor_full_width_px"])
    full_h = float(cam_cfg["sensor_full_height_px"])
    cap_w = int(cam_cfg["capture_width"])
    cap_h = int(cam_cfg["capture_height"])

    f_px_full = (f_mm * 1000.0) / px_um          # focal length, full-res pixels
    sx = cap_w / full_w
    sy = cap_h / full_h
    fx = f_px_full * sx
    fy = f_px_full * sy
    cx = cap_w / 2.0
    cy = cap_h / 2.0

    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    hfov = 2.0 * np.degrees(np.arctan(cap_w / (2.0 * fx)))
    return CameraModel(K=K, dist=np.zeros(5), width=cap_w, height=cap_h,
                       hfov_deg=hfov, nominal=True)


def load_calibration(path: str, cam_cfg: dict) -> CameraModel:
    """Load a real OpenCV-style calibration yaml (camera_matrix + dist_coeffs)."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    K = np.asarray(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(data.get("dist_coeffs", np.zeros(5)), dtype=np.float64).ravel()
    cap_w = int(cam_cfg["capture_width"])
    cap_h = int(cam_cfg["capture_height"])
    hfov = 2.0 * np.degrees(np.arctan(cap_w / (2.0 * K[0, 0])))
    return CameraModel(K=K, dist=dist, width=cap_w, height=cap_h,
                       hfov_deg=hfov, nominal=False)


def get_camera_model(cam_cfg: dict) -> CameraModel:
    calib = cam_cfg.get("calibration_file")
    if calib:
        return load_calibration(calib, cam_cfg)
    return build_nominal_K(cam_cfg)


# -----------------------------------------------------------------------------
# Frame sources
# -----------------------------------------------------------------------------
class FrameSource:
    """Abstract frame source. Yields grayscale uint8 frames."""

    def frames(self) -> Iterator[np.ndarray]:
        raise NotImplementedError


class FolderFrameSource(FrameSource):
    """Replay frames from a folder (ground processing / simulation)."""

    def __init__(self, folder: str):
        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        self.paths = sorted(p for p in Path(folder).iterdir()
                            if p.suffix.lower() in exts)

    def frames(self) -> Iterator[np.ndarray]:
        for p in self.paths:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                yield img


class SimFrameSource(FrameSource):
    """Deterministic synthetic source for ``--simulate`` (no hardware, no
    ``homopose.analysis`` dependency).

    Renders one seeded textured ground canvas and yields along-track crops at
    the configured capture resolution, shifted so consecutive frames keep
    ``overlap`` (default 0.7, the acquisition target). Brightness is normalized
    into the 90-120 trigger band so the burst gate passes.
    """

    def __init__(self, cam_cfg: dict, n_frames: int = 8,
                 overlap: float = 0.7, seed: int = 7):
        self.w = int(cam_cfg["capture_width"])
        self.h = int(cam_cfg["capture_height"])
        self.n = int(n_frames)
        self.shift = max(1, int(round((1.0 - overlap) * self.w)))
        self.seed = int(seed)

    def _canvas(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        w = self.w + (self.n - 1) * self.shift
        img = rng.integers(0, 255, (self.h, w), dtype=np.uint8)
        for _ in range(40 * self.n):          # structured blobs -> ORB corners
            c = (int(rng.integers(20, w - 20)), int(rng.integers(20, self.h - 20)))
            cv2.circle(img, c, int(rng.integers(5, 25)), int(rng.integers(0, 255)), -1)
            cv2.rectangle(img, (c[0] - 10, c[1] - 10), (c[0] + 10, c[1] + 10),
                          int(rng.integers(0, 255)), 2)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        scale = 105.0 / max(1.0, float(img.mean()))   # into the trigger band
        return np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    def frames(self) -> Iterator[np.ndarray]:
        canvas = self._canvas()
        for k in range(self.n):
            x0 = k * self.shift
            yield canvas[:, x0:x0 + self.w].copy()


class PiCameraFrameSource(FrameSource):
    """On-board source using picamera2 (CSI). STUB: wire this on the OBC.

    Colleagues: install ``picamera2`` on the flight RPi and complete the body.
    Kept import-lazy so the package runs on the ground without picamera2.
    """

    def __init__(self, cam_cfg: dict):
        self.cfg = cam_cfg
        self._cam = None

    def _open(self):
        # >>> INTEGRAR HARDWARE: cámara CSI Pi Camera v2 (IMX219) -> requiere
        # 'picamera2'; puerto = camera.csi_port (ribbon CSI en la RPi).
        from picamera2 import Picamera2          # noqa: import-outside-toplevel
        cam = Picamera2(camera_num=int(self.cfg.get("csi_port", 0)))
        config = cam.create_still_configuration(
            main={"size": (int(self.cfg["capture_width"]),
                           int(self.cfg["capture_height"]))})
        cam.configure(config)
        cam.start()
        self._cam = cam

    def frames(self) -> Iterator[np.ndarray]:
        if self._cam is None:
            self._open()
        while True:
            rgb = self._cam.capture_array()
            yield cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def make_frame_source(cam_cfg: dict, replay_folder: Optional[str] = None,
                      simulate: bool = False) -> FrameSource:
    """Factory: folder replay / synthetic sim on the ground, CSI camera on the OBC."""
    if replay_folder:
        return FolderFrameSource(replay_folder)
    if simulate:
        return SimFrameSource(cam_cfg)
    return PiCameraFrameSource(cam_cfg)
