"""Experiment runner -- the comparative study.

Given a sequence of frames (+ optional GPS/IMU per frame), this sweeps every
configured variant over each consecutive pair and records, per (pair, variant):
matches, inliers, inlier ratio, geometric indicator (median symmetric transfer
error), spatial coverage, H conditioning, stage timings, the quality-gate
verdict, and -- when ground truth is available -- the translation/rotation error
vs GPS+IMU. Rejected pairs are still logged so false positives can be analysed.

Use this both offline (downloaded imagery on the ground) and as the core of the
on-board loop in ``main.py``.
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .comms import matches_blob, metrics_record
from .pipeline.homography import HomographyPipeline, Variant
from .pose import estimator, fusion
from .pose.estimator import RelativePose


@dataclass
class FrameRecord:
    t_unix: float
    gray: np.ndarray
    gps: object = None         # GpsFix or None
    imu: object = None         # ImuSample or None


@dataclass
class ExperimentLog:
    rows: List[dict] = field(default_factory=list)
    # Downlink layer 2: one binary matches blob per (pair, variant), built from
    # the correspondences the pipeline already computed (see comms.matches_blob).
    matches: List[bytes] = field(default_factory=list)

    def add(self, row: dict) -> None:
        self.rows.append(row)

    def to_csv(self, path: str) -> None:
        if not self.rows:
            return
        keys = sorted({k for r in self.rows for k in r})
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)

    def summary(self) -> dict:
        """Mean metrics per variant over accepted pairs -- the headline comparison."""
        out: dict = {}
        variants = sorted({r["v"] for r in self.rows})
        for v in variants:
            acc = [r for r in self.rows if r["v"] == v and r.get("ok")]
            if not acc:
                out[v] = {"n_accepted": 0}
                continue
            def mean(key):
                vals = [r[key] for r in acc if r.get(key) is not None]
                return round(float(np.mean(vals)), 3) if vals else None
            out[v] = {
                "n_accepted": len(acc),
                "inlier_ratio": mean("ir"),
                "median_transfer_err_px": mean("ste"),
                "coverage": mean("cov"),
                "condition_number": mean("cond"),
                "detect_ms": mean("td"),
                "robust_ms": mean("tr"),
                "match_ms": mean("tm"),
                "translation_err_deg": mean("te"),
                "rotation_err_deg": mean("re"),
            }
        return out


class Experiment:
    def __init__(self, cfg, K: np.ndarray):
        self.cfg = cfg
        self.K = K
        self.pipe = HomographyPipeline(cfg["pipeline"])
        self.variants = [Variant(**v) for v in cfg["pipeline"]["variants"]]
        self.pose_cfg = cfg.get("pose", {})
        # Downlink layer 2 (uplink-patchable): serialize per-pair matches.
        self.keep_matches = bool(cfg.get("comms.send_matches", True))

    def _pose(self, H) -> Optional[RelativePose]:
        return estimator.decompose(
            H, self.K,
            nadir_prior=bool(self.pose_cfg.get("nadir_prior", True)),
            nadir_cone_deg=float(self.pose_cfg.get("nadir_cone_deg", 25.0)),
            ground_normal=self.pose_cfg.get("ground_plane_normal", (0, 0, 1)))

    def run(self, frames: List[FrameRecord]) -> ExperimentLog:
        log = ExperimentLog()
        # Detect once per frame and time it -- the detect stage is shared by the
        # two pairs a frame belongs to, so per pair we report the mean of both.
        feats, detect_ms = [], []
        for fr in frames:
            t0 = time.perf_counter()
            feats.append(self.pipe.detect(fr.gray))
            detect_ms.append((time.perf_counter() - t0) * 1e3)
        for k in range(len(frames) - 1):
            fa, fb = frames[k], frames[k + 1]
            gt = fusion.ground_truth(fa.gps, fb.gps, fa.imu, fb.imu)
            td = 0.5 * (detect_ms[k] + detect_ms[k + 1])
            for var in self.variants:
                pr = self.pipe.run(feats[k], feats[k + 1], fa.gray.shape, var)
                pr.timings_ms["detect"] = td
                # decompose whenever accepted (the recovered pose is downlinked for
                # ground PPK comparison even with GPS/IMU off); compare only with GT.
                pose = self._pose(pr.H) if pr.accepted else None
                cmp = None
                if pose is not None and pose.valid and gt is not None:
                    cmp = fusion.compare(pose, gt)
                log.add(metrics_record(pr, cmp, fa.t_unix, k=k, pose=pose))
                if self.keep_matches:
                    blob = matches_blob(pr, fa.t_unix, k)
                    if blob:
                        log.matches.append(blob)
        return log
