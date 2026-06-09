"""Acquisition trigger.

The satellite does not know in advance what it is looking at, so we only spend
storage/CPU on frames whose global brightness falls inside a useful band:

    grey < grey_low   -> dark (ocean, terminator, space)  -> skip
    grey > grey_high  -> saturated cloud deck             -> skip
    otherwise         -> textured land/coast -> capturable

This is a cheap O(N) gate computed on a downscaled frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TriggerDecision:
    fire: bool
    grey: float


class BrightnessTrigger:
    def __init__(self, trigger_cfg: dict):
        self.low = float(trigger_cfg.get("grey_low", 90))
        self.high = float(trigger_cfg.get("grey_high", 120))
        self.metric = trigger_cfg.get("metric", "mean")

    def grey_level(self, gray: np.ndarray) -> float:
        # downscale for speed; brightness statistic is scale-robust
        small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        if self.metric == "median":
            return float(np.median(small))
        return float(np.mean(small))

    def evaluate(self, gray: np.ndarray) -> TriggerDecision:
        g = self.grey_level(gray)
        return TriggerDecision(fire=self.low <= g <= self.high, grey=g)
