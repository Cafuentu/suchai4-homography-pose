"""Single-pair homography pipeline orchestrator.

Runs detect -> match -> robust for one *variant* on an image pair, times each
stage, and applies the quality gate. The quality gate flags likely-false results
(too few inliers / low inlier ratio / degenerate H) but the record is always
returned so false positives can be analysed on the ground ("refilter to know").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import matchers, robust
from .features import OrbDetector, Features
from .robust import RobustResult


@dataclass
class Variant:
    name: str
    matcher: str = "bf"
    gms: bool = False
    robust: str = "prosac"


@dataclass
class PairResult:
    variant: str
    n_features1: int
    n_features2: int
    n_matches: int
    robust: RobustResult
    accepted: bool
    reject_reason: str = ""
    timings_ms: dict = field(default_factory=dict)
    # Matched coordinates (Nx2 float32, match order = robust.inlier_mask order).
    # Kept so comms can serialize the correspondences without recomputing them.
    pts1: Optional[np.ndarray] = None
    pts2: Optional[np.ndarray] = None

    @property
    def H(self) -> Optional[np.ndarray]:
        return self.robust.H


class HomographyPipeline:
    """Holds the (shared) ORB detector and per-variant pipeline config."""

    def __init__(self, pipeline_cfg: dict):
        self.cfg = pipeline_cfg
        self.detector = OrbDetector(pipeline_cfg.get("orb", {}),
                                    roi_fraction=float(pipeline_cfg.get("roi_fraction", 1.0)))
        self.match_cfg = pipeline_cfg.get("match", {})
        self.robust_cfg = pipeline_cfg.get("robust", {})
        self.gate_cfg = pipeline_cfg.get("quality_gate", {})

    def detect(self, gray: np.ndarray) -> Features:
        return self.detector.detect(gray)

    def _gate(self, r: RobustResult) -> tuple[bool, str]:
        if r.H is None:
            return False, "no_homography"
        if r.n_inliers < int(self.gate_cfg.get("min_inliers", 20)):
            return False, "few_inliers"
        if r.inlier_ratio < float(self.gate_cfg.get("min_inlier_ratio", 0.30)):
            return False, "low_inlier_ratio"
        if r.condition_number > float(self.gate_cfg.get("max_condition_number", 1e7)):
            return False, "degenerate_H"
        return True, ""

    def run(self, f1: Features, f2: Features, shape1, variant: Variant) -> PairResult:
        t = {}
        t0 = time.perf_counter()
        ms = matchers.match(
            f1, f2, shape1,
            matcher=variant.matcher, gms=variant.gms,
            lowe_ratio=float(self.match_cfg.get("lowe_ratio", 0.75)),
            cross_check_bf=bool(self.match_cfg.get("cross_check_bf", False)))
        t["match"] = (time.perf_counter() - t0) * 1e3

        pts1, pts2 = matchers.matched_points(f1, f2, ms)
        t0 = time.perf_counter()
        r = robust.estimate(
            pts1, pts2, shape1,
            method=variant.robust,
            reproj_threshold_px=float(self.robust_cfg.get("reproj_threshold_px", 3.0)),
            confidence=float(self.robust_cfg.get("confidence", 0.999)),
            max_iters=int(self.robust_cfg.get("max_iters", 2000)))
        t["robust"] = (time.perf_counter() - t0) * 1e3

        accepted, reason = self._gate(r)
        return PairResult(
            variant=variant.name, n_features1=f1.n, n_features2=f2.n,
            n_matches=len(ms), robust=r, accepted=accepted,
            reject_reason=reason, timings_ms=t, pts1=pts1, pts2=pts2)
