"""Descriptor matching -- Brute-Force and FLANN, with optional GMS filtering.

Important for PROSAC: the returned matches are **sorted by descriptor distance
(best first)**. PROSAC requires quality-ordered correspondences, and OpenCV's
USAC_PROSAC assumes the input points are already sorted.

GMS (Grid-based Motion Statistics) is an optional geometric pre-filter that
removes outliers using local motion consistency before the robust stage. It
needs a reasonably large, dense match set, so we run it on the raw NN matches.
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .features import Features


def _bf_knn(desc1, desc2, ratio: float, cross_check: bool) -> List[cv2.DMatch]:
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=cross_check)
    if cross_check:
        matches = bf.match(desc1, desc2)
        return sorted(matches, key=lambda m: m.distance)
    knn = bf.knnMatch(desc1, desc2, k=2)
    good = [m for pair in knn if len(pair) == 2
            for m, n in [pair] if m.distance < ratio * n.distance]
    return sorted(good, key=lambda m: m.distance)


def _flann_knn(desc1, desc2, ratio: float) -> List[cv2.DMatch]:
    # LSH index params are the recommended choice for binary (ORB) descriptors.
    index_params = dict(algorithm=6, table_number=6, key_size=12,
                        multi_probe_level=1)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    knn = flann.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append(m)
    return sorted(good, key=lambda m: m.distance)


def _apply_gms(kp1, kp2, shape1, matches: List[cv2.DMatch]) -> List[cv2.DMatch]:
    """Filter matches with Grid-based Motion Statistics (OpenCV contrib)."""
    h, w = shape1[:2]
    gms = cv2.xfeatures2d.matchGMS((w, h), (w, h), kp1, kp2, matches,
                                   withRotation=True, withScale=False)
    return sorted(gms, key=lambda m: m.distance)


def match(f1: Features, f2: Features, shape1, *,
          matcher: str = "bf", gms: bool = False,
          lowe_ratio: float = 0.75, cross_check_bf: bool = False
          ) -> List[cv2.DMatch]:
    """Return quality-sorted DMatches for the chosen matcher (+ optional GMS)."""
    if f1.descriptors is None or f2.descriptors is None:
        return []
    if matcher == "flann":
        raw = _flann_knn(f1.descriptors, f2.descriptors, lowe_ratio)
    elif matcher == "bf":
        raw = _bf_knn(f1.descriptors, f2.descriptors, lowe_ratio, cross_check_bf)
    else:
        raise ValueError(f"unknown matcher: {matcher}")

    if gms and len(raw) >= 8:
        filtered = _apply_gms(f1.keypoints, f2.keypoints, shape1, raw)
        # GMS can over-prune on weak texture; fall back to raw if it collapses
        if len(filtered) >= 8:
            return filtered
    return raw


def matched_points(f1: Features, f2: Features, matches: List[cv2.DMatch]):
    """Return (pts1, pts2) Nx2 float32 arrays, in match order (quality-sorted)."""
    pts1 = np.float32([f1.keypoints[m.queryIdx].pt for m in matches])
    pts2 = np.float32([f2.keypoints[m.trainIdx].pt for m in matches])
    return pts1, pts2
