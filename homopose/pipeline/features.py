"""Feature detection -- ORB.

ORB is fast, binary, rotation-aware and license-clean: a good fit for a power-
and CPU-constrained CubeSat OBC. Detector parameters are config-driven so they
can be retuned from the ground.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Features:
    keypoints: tuple
    descriptors: Optional[np.ndarray]

    @property
    def n(self) -> int:
        return 0 if self.descriptors is None else len(self.keypoints)


class OrbDetector:
    def __init__(self, orb_cfg: dict, roi_fraction: float = 1.0):
        self.orb = cv2.ORB_create(
            nfeatures=int(orb_cfg.get("n_features", 2000)),
            scaleFactor=float(orb_cfg.get("scale_factor", 1.2)),
            nlevels=int(orb_cfg.get("n_levels", 8)),
            fastThreshold=int(orb_cfg.get("fast_threshold", 20)),
        )
        # Onboard ROI: detect only inside the central roi_fraction box (mitigates
        # Earth-curvature parallax at the edges and saves compute). 1.0 = whole frame.
        self.roi_fraction = float(roi_fraction)

    def _roi_mask(self, gray: np.ndarray):
        f = self.roi_fraction
        if f >= 1.0:
            return None
        h, w = gray.shape[:2]
        cw, ch = int(w * f), int(h * f)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y0:y0 + ch, x0:x0 + cw] = 255
        return mask

    def detect(self, gray: np.ndarray) -> Features:
        kps, desc = self.orb.detectAndCompute(gray, self._roi_mask(gray))
        return Features(keypoints=tuple(kps) if kps else tuple(), descriptors=desc)
