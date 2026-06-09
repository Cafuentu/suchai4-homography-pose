"""Orbit calculator -> cycle -> capture timing.

Turns orbital parameters into the concrete numbers the acquisition needs:

* orbital period and ground-track speed (from altitude),
* camera ground footprint (from altitude + FOV),
* capture cadence ``dt`` so consecutive frames keep the target overlap,
* a coarse repeat-ground-track estimate (days to revisit near the start).

All of this is config-driven and can be retuned from the ground.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OrbitGeometry:
    altitude_km: float
    period_s: float
    period_min: float
    orbital_speed_km_s: float
    ground_speed_km_s: float


@dataclass
class CapturePlan:
    footprint_km: float
    target_overlap: float
    frame_shift_km: float       # ground distance between consecutive frames
    cadence_s: float            # time between captures to hit target overlap
    frames_per_burst: int
    burst_window_s: float       # (N-1)*cadence: time the burst must span
    burst_ground_km: float      # ground covered by one burst


@dataclass
class CyclePlan:
    revisit_days_estimate: float
    note: str


def orbit_geometry(orbit_cfg: dict) -> OrbitGeometry:
    Re = float(orbit_cfg.get("earth_radius_km", 6371.0))
    mu = float(orbit_cfg.get("mu_km3_s2", 398600.4418))
    h = float(orbit_cfg["altitude_km"])
    a = Re + h
    period = 2.0 * np.pi * np.sqrt(a ** 3 / mu)
    v_orb = np.sqrt(mu / a)
    v_ground = v_orb * Re / a            # sub-satellite point speed
    return OrbitGeometry(altitude_km=h, period_s=float(period),
                         period_min=float(period / 60.0),
                         orbital_speed_km_s=float(v_orb),
                         ground_speed_km_s=float(v_ground))


def capture_plan(geo: OrbitGeometry, footprint_km: float, acq_cfg: dict) -> CapturePlan:
    overlap = float(acq_cfg.get("target_overlap", 0.70))
    overlap = min(max(overlap, 0.0), 0.95)
    shift_km = footprint_km * (1.0 - overlap)         # ground gap per frame
    cadence = shift_km / geo.ground_speed_km_s        # seconds between frames
    # frames_per_burst is the design target (N frames -> N-1 consecutive pairs);
    # the burst must SPAN (N-1)*cadence so the frames are actually cadence-spaced.
    n = max(2, int(acq_cfg.get("frames_per_burst", 5)))
    window = cadence * (n - 1)
    return CapturePlan(footprint_km=footprint_km, target_overlap=overlap,
                       frame_shift_km=float(shift_km), cadence_s=float(cadence),
                       frames_per_burst=n, burst_window_s=float(window),
                       burst_ground_km=float(shift_km * (n - 1)))


def cycle_plan(geo: OrbitGeometry, orbit_cfg: dict) -> CyclePlan:
    """Coarse revisit estimate. Use config override when the team has TLE-based numbers."""
    override = orbit_cfg.get("repeat_days")
    if override is not None:
        return CyclePlan(revisit_days_estimate=float(override),
                         note="from config override (recommended: TLE-derived)")
    # Heuristic: integer number of orbits per day that brings the ground track
    # back near the start. For a ~96 min SSO this lands around 2 weeks.
    orbits_per_day = 86400.0 / geo.period_s
    frac = orbits_per_day - np.floor(orbits_per_day)
    days = 1.0 / frac if frac > 1e-3 else 1.0
    days = float(min(max(days, 1.0), 30.0))
    return CyclePlan(revisit_days_estimate=days,
                     note="coarse heuristic from period; replace with TLE/SGP4 for flight")


def summarize(orbit_cfg: dict, footprint_km: float, acq_cfg: dict) -> dict:
    geo = orbit_geometry(orbit_cfg)
    cap = capture_plan(geo, footprint_km, acq_cfg)
    cyc = cycle_plan(geo, orbit_cfg)
    return {
        "period_min": round(geo.period_min, 2),
        "orbital_speed_km_s": round(geo.orbital_speed_km_s, 3),
        "ground_speed_km_s": round(geo.ground_speed_km_s, 3),
        "footprint_km": round(footprint_km, 1),
        "capture_cadence_s": round(cap.cadence_s, 2),
        "frames_per_burst": cap.frames_per_burst,
        "n_pairs": cap.frames_per_burst - 1,
        "burst_window_s": round(cap.burst_window_s, 1),
        "burst_ground_km": round(cap.burst_ground_km, 1),
        "revisit_days_estimate": round(cyc.revisit_days_estimate, 1),
        "revisit_note": cyc.note,
    }
