"""Sequence acquisition (not video).

Rationale: at SUCHAI-4's orbital speed a video stream would (a) blow the storage
budget and (b) be highly redundant. Instead we keep a short *burst* of stills
chosen so consecutive frames keep a target overlap -- exactly the geometry the
homography pipeline needs. Two ways to control the burst:

1. **Cadence-based** (in flight): capture every ``dt`` seconds, where ``dt`` is
   computed by the orbit scheduler from altitude, FOV and target overlap.
2. **Overlap-checked** (replay/QA): estimate overlap between the last kept frame
   and the candidate and keep it only if it lies in [min_overlap, ~1).

The burst stops on any of: time cap, frame cap, or storage budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np


@dataclass
class KeptFrame:
    index: int
    t_unix: float
    grey: float
    image: np.ndarray
    bytes_est: int


@dataclass
class Burst:
    frames: List[KeptFrame] = field(default_factory=list)
    stop_reason: str = ""

    @property
    def n(self) -> int:
        return len(self.frames)

    @property
    def total_mb(self) -> float:
        return sum(f.bytes_est for f in self.frames) / 1e6


def estimate_overlap(prev: np.ndarray, cur: np.ndarray) -> float:
    """Rough fractional overlap between two frames via phase correlation shift.

    Returns a value in [0, 1]: 1 == identical framing, 0 == disjoint. Cheap and
    only used as a QA check; the homography stage does the precise geometry.
    """
    a = cv2.resize(prev, (256, 256)).astype(np.float32)
    b = cv2.resize(cur, (256, 256)).astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    # shift as a fraction of frame size -> overlap = 1 - normalized shift
    frac = np.hypot(dx / 256.0, dy / 256.0)
    return float(max(0.0, 1.0 - frac))


class Sequencer:
    def __init__(self, acq_cfg: dict, jpeg_quality: int = 85,
                 max_seconds: float = None):
        # Time cap = the orbit-derived burst window (N-1)*cadence + margin, passed
        # in by the caller (main) from the scheduler. The window must hold all N
        # cadence-spaced frames; a too-short cap (e.g. the old 3 s) would truncate
        # the burst to a single frame.
        self.max_frames = int(acq_cfg.get("frames_per_burst", 5))
        if max_seconds is not None:
            self.max_seconds = float(max_seconds)
        else:                                   # fallback when no plan is supplied
            self.max_seconds = float(acq_cfg.get("burst_seconds_margin", 15.0)) + 1e6
        self.min_overlap = float(acq_cfg.get("min_overlap", 0.40))
        self.budget_mb = float(acq_cfg.get("storage_budget_mb", 50.0))
        self.jpeg_quality = int(jpeg_quality)

    def _jpeg_bytes(self, img: np.ndarray) -> int:
        ok, buf = cv2.imencode(".jpg", img,
                               [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        return int(buf.nbytes) if ok else img.nbytes

    def collect(self, candidates) -> Burst:
        """Build a burst from an iterable of (t_unix, grey, gray_image).

        ``candidates`` is already brightness-gated upstream; here we enforce the
        overlap window and the time/frame/storage caps.
        """
        burst = Burst()
        t0 = None
        for idx, (t_unix, grey, img) in enumerate(candidates):
            if t0 is None:
                t0 = t_unix
            if t_unix - t0 > self.max_seconds:
                burst.stop_reason = "time_cap"
                break
            if burst.frames:
                ov = estimate_overlap(burst.frames[-1].image, img)
                if ov < self.min_overlap:
                    # too little overlap -> not useful, skip but keep scanning
                    continue
            b = self._jpeg_bytes(img)
            if (burst.total_mb + b / 1e6) > self.budget_mb:
                burst.stop_reason = "storage_budget"
                break
            burst.frames.append(KeptFrame(index=idx, t_unix=t_unix, grey=grey,
                                          image=img, bytes_est=b))
            if burst.n >= self.max_frames:
                burst.stop_reason = "frame_cap"
                break
        if not burst.stop_reason:
            burst.stop_reason = "exhausted"
        return burst
