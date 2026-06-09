"""Evidence imagery -- flight layer.

Selection and annotated-pair encoding used BOTH by the on-board loop (``main.py``
-> storage ring buffer) and by the ground analysis (``analysis/report.py`` re-uses
these). Kept out of the ``analysis`` package so the flight import chain never
depends on it. Pure cv2/numpy drawing; deterministic.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np

# config-friendly name -> flat metrics_record key
_SELECT_KEY = {"inlier_ratio": "ir", "coverage": "cov"}


def select_best(rows: Sequence[dict], select_by: str, max_n: int) -> List[dict]:
    """Pick the best-evidence accepted pairs (distinct variant+pair) for a run."""
    key = _SELECT_KEY.get(select_by, select_by)
    acc = [r for r in rows if r.get("ok") and r.get(key) is not None]
    acc.sort(key=lambda r: r[key], reverse=True)
    return acc[:max_n]


def _draw_roi(vis: np.ndarray, w: int, h: int, roi_fraction: float, x_offset: int = 0):
    """Draw the central-ROI rectangle (the onboard detection window) for context."""
    if roi_fraction >= 1.0:
        return
    cw, ch = int(w * roi_fraction), int(h * roi_fraction)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    cv2.rectangle(vis, (x_offset + x0, y0), (x_offset + x0 + cw, y0 + ch),
                  (0, 215, 255), 2)


def encode_downlink_copy(jpeg: bytes, scale: float, quality: int) -> bytes:
    """Re-encode an annotated JPEG into a small downlink copy (layer 3 queue).

    The full-resolution original stays in the ring buffer (on-request); the
    auto-download queue carries this reduced version so one image fits in a
    single UHF pass. Deterministic: cv2 INTER_AREA resize + JPEG re-encode.
    Returns b'' on failure.
    """
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return b""
    s = float(scale)
    if 0.0 < s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return buf.tobytes() if ok else b""


def encode_annotated_pair(img1: np.ndarray, img2: np.ndarray, f1, f2,
                          matches: Sequence, inlier_mask: Optional[np.ndarray],
                          h_mat: Optional[np.ndarray], variant: str, label: str,
                          jpeg_quality: int = 85, roi_fraction: float = 1.0) -> bytes:
    """Render ONE annotated pair (full-frame): drawn inliers + projected H polygon
    + central-ROI border + label, and return the encoded JPEG bytes (b'' on fail).
    """
    mask = (inlier_mask.astype(bool) if inlier_mask is not None
            else np.ones(len(matches), bool))
    inliers = [m for m, keep in zip(matches, mask) if keep]
    drawn = inliers[:80]                          # cap drawn lines for readability
    vis = cv2.drawMatches(
        img1, list(f1.keypoints), img2, list(f2.keypoints), drawn, None,
        matchColor=(0, 200, 0), singlePointColor=(160, 160, 160),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    h, w = img1.shape[:2]
    if h_mat is not None:                         # project frame-1 border into frame 2
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(corners, h_mat / h_mat[2, 2])
        proj[:, :, 0] += w
        cv2.polylines(vis, [np.int32(proj)], True, (0, 0, 255), 2, cv2.LINE_AA)
    _draw_roi(vis, w, h, roi_fraction, x_offset=0)     # ROI on both halves
    _draw_roi(vis, w, h, roi_fraction, x_offset=w)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(vis, f"{variant} | {label} | inliers={len(inliers)} | "
                f"ROI={roi_fraction:g}", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    return buf.tobytes() if ok else b""
