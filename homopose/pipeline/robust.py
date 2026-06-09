"""Robust homography estimation -- the swappable stage.

This is the block the whiteboard marks as the experiment's pivot. Four options
share one interface so the experiment runner can compare them apples-to-apples:

* ``prosac``    -> cv2.findHomography(method=USAC_PROSAC). Needs quality-sorted
                   points (the matchers provide that). Probabilistic sampling.
* ``ransac``    -> classic RANSAC (baseline).
* ``lmeds``     -> least-median-of-squares (baseline, threshold-free).
* ``geometric`` -> a transparent, *deterministic* estimator built around a basic
                   geometric indicator (symmetric transfer error). No random
                   sampling: it seeds from a small set of best-quality matches,
                   fits a normalized (Hartley) DLT, then alternates inlier
                   reclassification with IRLS (Huber) reweighting so a few
                   outliers cannot bias the fit. This is the variant meant to be
                   **modelled later for the thesis** -- every number it uses
                   (median transfer error, inlier coverage, conditioning) is
                   interpretable.

All four return the same :class:`RobustResult`, including the geometric
indicators, so PROSAC and the geometric estimator are directly comparable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

_METHODS = {
    "prosac": cv2.USAC_PROSAC,
    "ransac": cv2.RANSAC,
    "lmeds": cv2.LMEDS,
}


@dataclass
class RobustResult:
    H: Optional[np.ndarray]
    inlier_mask: Optional[np.ndarray]
    method: str
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    median_transfer_err: float = float("nan")   # geometric indicator (px)
    coverage: float = 0.0                        # inlier spatial spread (0-1)
    condition_number: float = float("inf")
    extra: dict = field(default_factory=dict)


def _to_homog(pts: np.ndarray) -> np.ndarray:
    return np.hstack([pts, np.ones((len(pts), 1), dtype=pts.dtype)])


def _normalize_points(pts: np.ndarray):
    """Hartley isotropic normalization: centroid at origin, mean dist sqrt(2)."""
    c = pts.mean(axis=0)
    d = pts - c
    mean_dist = float(np.sqrt((d * d).sum(axis=1)).mean())
    if mean_dist < 1e-12:
        return None, None
    s = np.sqrt(2.0) / mean_dist
    t = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    ptsn = (t @ _to_homog(pts).T).T[:, :2]
    return ptsn, t


def _dlt_homography(pts1: np.ndarray, pts2: np.ndarray,
                    weights: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """(Optionally weighted) normalized-DLT homography pts1 -> pts2.

    Deterministic least-squares fit (no random sampling). Weights enable the
    IRLS reweighting used by the geometric estimator.
    """
    if len(pts1) < 4:
        return None
    n1, t1 = _normalize_points(pts1.astype(np.float64))
    n2, t2 = _normalize_points(pts2.astype(np.float64))
    if n1 is None or n2 is None:
        return None
    x, y = n1[:, 0], n1[:, 1]
    u, v = n2[:, 0], n2[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    a_odd = np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], axis=1)
    a_even = np.stack([x, y, o, z, z, z, -u * x, -u * y, -u], axis=1)
    a = np.empty((2 * len(x), 9))
    a[0::2], a[1::2] = a_odd, a_even
    if weights is not None:
        sw = np.sqrt(np.maximum(weights, 0.0))[:, None]
        a[0::2] *= sw
        a[1::2] *= sw
    _, _, vt = np.linalg.svd(a, full_matrices=False)
    h = np.linalg.inv(t2) @ vt[-1].reshape(3, 3) @ t1
    if abs(h[2, 2]) < 1e-12:
        return None
    return h / h[2, 2]


def _huber_weights(resid: np.ndarray, delta: float) -> np.ndarray:
    """Huber weights: 1 inside delta, delta/|r| outside (downweight outliers)."""
    a = np.maximum(resid, 1e-9)
    return np.where(a <= delta, 1.0, delta / a)


def _consensus_seed(pts1: np.ndarray, pts2: np.ndarray, shape) -> np.ndarray:
    """Deterministic robust seed: matches near the dominant translation.

    Descriptor-distance order is a weak inlier prior on repetitive terrain (look-
    alike features get low-distance but geometrically wrong matches). Instead we
    take the MODE of the inter-frame displacement field -- true matches cluster
    there, outliers scatter -- and seed from that consensus. No random sampling.
    """
    d = pts2 - pts1
    h, w = shape[:2]
    bin_sz = max(8.0, 0.02 * float(np.hypot(w, h)))    # ~2% of the image diagonal
    keys = np.round(d / bin_sz).astype(np.int64)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    mode = uniq[counts.argmax()]
    return np.all(np.abs(keys - mode) <= 1, axis=1)    # 3x3 bin window around mode


def symmetric_transfer_error(H: np.ndarray, pts1: np.ndarray,
                             pts2: np.ndarray) -> np.ndarray:
    """Per-match symmetric transfer error (forward + backward reprojection, px)."""
    H = H.astype(np.float64)
    p1 = _to_homog(pts1.astype(np.float64))
    proj2 = (H @ p1.T).T
    proj2 = proj2[:, :2] / proj2[:, 2:3]
    e_fwd = np.linalg.norm(proj2 - pts2, axis=1)
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(len(pts1), np.inf)
    p2 = _to_homog(pts2.astype(np.float64))
    proj1 = (Hinv @ p2.T).T
    proj1 = proj1[:, :2] / proj1[:, 2:3]
    e_bwd = np.linalg.norm(proj1 - pts1, axis=1)
    return e_fwd + e_bwd


def _coverage(pts: np.ndarray, shape) -> float:
    """Fraction of image area spanned by the inlier convex hull (0-1)."""
    if len(pts) < 3:
        return 0.0
    hull = cv2.convexHull(pts.astype(np.float32))
    area = cv2.contourArea(hull)
    h, w = shape[:2]
    return float(min(1.0, area / (w * h)))


def _condition_number(H: np.ndarray) -> float:
    try:
        return float(np.linalg.cond(H))
    except np.linalg.LinAlgError:
        return float("inf")


def _fill_metrics(res: RobustResult, pts1, pts2, mask, shape) -> RobustResult:
    if res.H is None or mask is None:
        return res
    mask = mask.ravel().astype(bool)
    res.inlier_mask = mask
    res.n_inliers = int(mask.sum())
    res.inlier_ratio = res.n_inliers / max(1, len(mask))
    if res.n_inliers >= 1:
        ste = symmetric_transfer_error(res.H, pts1[mask], pts2[mask])
        res.median_transfer_err = float(np.median(ste))
        res.coverage = _coverage(pts1[mask], shape)
    res.condition_number = _condition_number(res.H)
    return res


def _estimate_geometric(pts1, pts2, shape, thr: float,
                        iters: int = 6) -> RobustResult:
    """Deterministic geometric estimator (no random sampling).

    1. Seed from the dominant-translation consensus (mode of the displacement
       field) -- robust to outliers without random sampling, unlike a
       descriptor-distance top-k which a few look-alike mismatches can wreck.
    2. Normalized-DLT fit, then alternate: reclassify inliers by symmetric
       transfer error (with an annealed band, loose->tight) and refit with IRLS
       (Huber) weights so residual outliers are downweighted, not allowed to bias.
    Every step is deterministic, so the estimator is reproducible and modelable.
    """
    n = len(pts1)
    res = RobustResult(H=None, inlier_mask=None, method="geometric")
    if n < 4:
        return res
    band = 2.0 * thr                              # symmetric error ~ 2x reproj thr
    sel = _consensus_seed(pts1, pts2, shape)
    if sel.sum() < 4:                             # fallback: strongest matches
        sel = np.zeros(n, dtype=bool)
        sel[:min(30, n)] = True
    h_mat = _dlt_homography(pts1[sel], pts2[sel])
    if h_mat is None:
        return res
    inliers = sel
    # annealed thresholds: start loose to capture the inlier basin, then tighten
    schedule = [8.0 * thr, 4.0 * thr] + [band] * iters
    for b in schedule:
        ste = symmetric_transfer_error(h_mat, pts1, pts2)
        new_inliers = ste < b
        if new_inliers.sum() < 4:
            break
        # IRLS: Huber-weighted refit (delta fixed at the tight band)
        w = _huber_weights(ste[new_inliers], band)
        h_new = _dlt_homography(pts1[new_inliers], pts2[new_inliers], w)
        if h_new is None:
            break
        converged = np.array_equal(new_inliers, inliers) and b <= band
        h_mat, inliers = h_new, new_inliers
        if converged:
            break
    res.H = h_mat
    return _fill_metrics(res, pts1, pts2, inliers.astype(np.uint8), shape)


def estimate(pts1: np.ndarray, pts2: np.ndarray, shape, *,
             method: str = "prosac", reproj_threshold_px: float = 3.0,
             confidence: float = 0.999, max_iters: int = 2000) -> RobustResult:
    """Estimate a homography pts1 -> pts2 with the chosen robust method."""
    if pts1 is None or len(pts1) < 4:
        return RobustResult(H=None, inlier_mask=None, method=method)

    if method == "geometric":
        return _estimate_geometric(pts1, pts2, shape, reproj_threshold_px)

    cv_method = _METHODS.get(method)
    if cv_method is None:
        raise ValueError(f"unknown robust method: {method}")
    H, mask = cv2.findHomography(
        pts1, pts2, cv_method, reproj_threshold_px,
        maxIters=max_iters, confidence=confidence)
    res = RobustResult(H=H, inlier_mask=None, method=method)
    return _fill_metrics(res, pts1, pts2, mask, shape)
