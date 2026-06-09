"""Pose estimation from a homography.

For a (locally) planar ground patch viewed by a calibrated camera, the
inter-frame homography H relates to camera motion by
``H ~ K (R - t nᵀ/d) K⁻¹``. ``cv2.decomposeHomographyMat`` returns up to four
candidate (R, t, n) solutions; we disambiguate using the **nadir prior**: the
satellite points (close to) straight down, so the plausible plane normal is
near the camera's optical axis and the rotation is small. We pick the candidate
whose plane normal is closest to nadir and within the configured cone.

Output is a *relative* pose (frame k -> k+1), scale-ambiguous in translation as
usual for monocular homography. Absolute scale/anchoring comes from GPS/IMU in
``fusion.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class RelativePose:
    R: np.ndarray              # 3x3 rotation, frame k -> k+1
    t_unit: np.ndarray         # 3, unit translation direction (scale unknown)
    normal: np.ndarray         # 3, recovered plane normal
    nadir_angle_deg: float     # angle between normal and nadir prior
    valid: bool


def _rotation_angle_deg(R: np.ndarray) -> float:
    val = (np.trace(R) - 1.0) / 2.0
    val = np.clip(val, -1.0, 1.0)
    return float(np.degrees(np.arccos(val)))


def decompose(H: np.ndarray, K: np.ndarray, *,
              nadir_prior: bool = True,
              nadir_cone_deg: float = 25.0,
              ground_normal=(0.0, 0.0, 1.0)) -> Optional[RelativePose]:
    """Decompose H into a relative pose, disambiguated toward nadir."""
    if H is None:
        return None
    n_sol, Rs, ts, normals = cv2.decomposeHomographyMat(H, K)
    nadir = np.asarray(ground_normal, dtype=np.float64)
    nadir = nadir / np.linalg.norm(nadir)

    best: Optional[RelativePose] = None
    best_angle = np.inf
    for i in range(n_sol):
        nrm = np.asarray(normals[i]).ravel()
        nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        # plane should face the camera (point toward it): flip sign ambiguity
        angle = np.degrees(np.arccos(np.clip(abs(nrm @ nadir), -1.0, 1.0)))
        t = np.asarray(ts[i]).ravel()
        tn = np.linalg.norm(t)
        t_unit = t / tn if tn > 1e-9 else t
        cand = RelativePose(R=np.asarray(Rs[i]), t_unit=t_unit, normal=nrm,
                            nadir_angle_deg=float(angle), valid=True)
        if angle < best_angle:
            best_angle = angle
            best = cand

    if best is None:
        return None
    if nadir_prior and best.nadir_angle_deg > nadir_cone_deg:
        best.valid = False           # no candidate consistent with nadir-pointing
    return best


def relative_rotation_deg(pose: RelativePose) -> float:
    return _rotation_angle_deg(pose.R)
