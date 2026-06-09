"""GPS + IMU fusion and comparison against the homography pose.

Purpose: build the inertial *ground truth* (position from the Javad GNSS,
attitude from the IMU) and quantify how well the monocular homography pose
agrees with it. This is the precision comparison the experiment is about.

Scope note: monocular homography gives a scale-ambiguous translation, so we
compare translation *directions* (not magnitude) and rotation *angles*. A full
metric/temporal fusion (EKF) is intentionally left as a hook -- see
:class:`EkfFusion` -- since the Kalman tuning is its own task.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..inputs.gps import GpsFix
from ..inputs.imu import ImuSample
from .estimator import RelativePose, relative_rotation_deg

# WGS-84
_A = 6378137.0
_E2 = 6.69437999014e-3


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    s = np.sin(lat)
    N = _A / np.sqrt(1.0 - _E2 * s * s)
    x = (N + alt_m) * np.cos(lat) * np.cos(lon)
    y = (N + alt_m) * np.cos(lat) * np.sin(lon)
    z = (N * (1.0 - _E2) + alt_m) * s
    return np.array([x, y, z])


def quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz / (np.linalg.norm(q_wxyz) + 1e-12)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return float("nan")
    c = np.clip((u @ v) / (nu * nv), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


@dataclass
class GroundTruth:
    baseline_world: np.ndarray     # 3, GPS displacement k -> k+1 (m, ECEF)
    baseline_m: float
    rot_delta_deg: float           # IMU attitude change magnitude (deg)
    R_world_from_body: np.ndarray  # attitude at frame k (body->world)
    valid: bool


def ground_truth(gps_k: Optional[GpsFix], gps_k1: Optional[GpsFix],
                 imu_k: Optional[ImuSample], imu_k1: Optional[ImuSample]
                 ) -> Optional[GroundTruth]:
    if not (gps_k and gps_k1 and gps_k.valid and gps_k1.valid):
        return None
    p0 = geodetic_to_ecef(gps_k.lat_deg, gps_k.lon_deg, gps_k.alt_m)
    p1 = geodetic_to_ecef(gps_k1.lat_deg, gps_k1.lon_deg, gps_k1.alt_m)
    b = p1 - p0
    R0 = np.eye(3)
    rot_delta = float("nan")
    if imu_k and imu_k1 and imu_k.valid and imu_k1.valid:
        R0 = quat_to_rotmat(imu_k.quat_wxyz)
        R1 = quat_to_rotmat(imu_k1.quat_wxyz)
        dR = R0.T @ R1
        ang = np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)
        rot_delta = float(np.degrees(np.arccos(ang)))
    return GroundTruth(baseline_world=b, baseline_m=float(np.linalg.norm(b)),
                       rot_delta_deg=rot_delta, R_world_from_body=R0, valid=True)


@dataclass
class PoseComparison:
    translation_dir_error_deg: float
    rotation_error_deg: float
    baseline_m: float
    valid: bool


def compare(pose: RelativePose, gt: GroundTruth) -> PoseComparison:
    """Compare homography relative pose against GPS/IMU ground truth.

    Translation: rotate the camera-frame unit translation into the world frame
    with the IMU attitude, then measure its angle vs the GPS baseline direction
    (scale is unobservable from a single homography). Rotation: compare rotation
    magnitudes.
    """
    if pose is None or gt is None or not gt.valid:
        return PoseComparison(float("nan"), float("nan"), 0.0, False)
    t_world = gt.R_world_from_body @ pose.t_unit
    trans_err = _angle_between(t_world, gt.baseline_world)
    # direction sign ambiguity in monocular t: fold to [0, 90]
    if not np.isnan(trans_err) and trans_err > 90.0:
        trans_err = 180.0 - trans_err
    rot_err = abs(relative_rotation_deg(pose) - gt.rot_delta_deg) \
        if not np.isnan(gt.rot_delta_deg) else float("nan")
    return PoseComparison(translation_dir_error_deg=trans_err,
                          rotation_error_deg=rot_err,
                          baseline_m=gt.baseline_m, valid=True)


class EkfFusion:
    """Hook for a metric/temporal EKF fusing GPS + IMU + homography rates.

    Left as an interface on purpose: drop in a CV/CA process model and fuse the
    homography-derived velocity direction as a measurement. (See project docs.)
    """

    def __init__(self, *_, **__):
        raise NotImplementedError("EKF fusion is a planned extension; use compare() for now")
