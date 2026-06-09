"""Comms: 3-layer downlink (metrics+H / matches / imagery) and uplink decoding.

Downlink budget is tiny, so the payload sends three layers in strict priority
order, all automatic:

1. **Metrics + H** (``metrics_record`` -> ``packetize``): a few hundred bytes
   per pair, including the estimated homography -- the mission's science
   product (ground re-decomposes H with the nominal K for the PPK comparison).
2. **Matches** (``matches_blob``): the correspondences the pipeline already
   computed, as a compact binary blob (uint16 coords + inlier bitfield,
   ~2-8 KB/pair). Lets the ground rebuild the geometry without the imagery.
3. **Imagery**: best-evidence JPEGs auto-drain from the storage ring buffer
   (FIFO) via ``Downlink.send_blob``; freed only on radio ACK.

Packets are capped at ``comms.max_packet_bytes``. JSON/binary here; swap for
your CSP/AX.25 payload format on the radio side.
"""
from __future__ import annotations

import json
import struct
from dataclasses import asdict
from typing import Any, Iterable, List

import numpy as np

from .pipeline.homography import PairResult
from .pose.fusion import PoseComparison


def _sig(x: float, n: int = 6) -> float:
    """Round to n significant figures (keeps both the ~1e2 and ~1e-5 H terms)."""
    if not np.isfinite(x) or x == 0.0:
        return 0.0
    return float(round(x, -int(np.floor(np.log10(abs(x)))) + (n - 1)))


def _rotmat_to_quat(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z). numpy only (no scipy on flight)."""
    m = np.asarray(rot, dtype=np.float64)
    tr = np.trace(m)
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return np.array(q)


def metrics_record(pair: PairResult, cmp: PoseComparison | None,
                   t_unix: float, k: int | None = None, pose=None) -> dict:
    """Flat, small dict of the numbers worth downlinking for one result.

    Carries the RECOVERED POSE so the ground can do the GPS/IMU (PPK) comparison
    after downlink: ``H`` is the estimated homography (3x3, normalized h33=1 -> the
    other 8 entries); ground re-decomposes it with the nominal K. ``q`` (quat) and
    ``tdir`` (unit translation direction) are the decomposed pose -- redundant with
    H+K but handy; present only when a valid decomposition exists.
    """
    r = pair.robust
    cond = r.condition_number
    rec = {
        "t": round(t_unix, 1),
        "v": pair.variant,
        "nm": pair.n_matches,
        "ni": r.n_inliers,
        "ir": round(r.inlier_ratio, 3),
        "ste": round(r.median_transfer_err, 2) if r.median_transfer_err == r.median_transfer_err else None,
        "cov": round(r.coverage, 3),
        # H conditioning: interpretable degeneracy indicator (None if non-finite).
        "cond": round(float(cond), 1) if np.isfinite(cond) else None,
        "ok": int(pair.accepted),
        "rej": pair.reject_reason,
        "td": round(pair.timings_ms.get("detect", 0.0), 1),
        "tm": round(pair.timings_ms.get("match", 0.0), 1),
        "tr": round(pair.timings_ms.get("robust", 0.0), 1),
    }
    if k is not None:
        rec["k"] = int(k)          # pair index in the sequence (frame k -> k+1)
    # recovered pose: estimated homography H (normalized h33=1 -> 8 floats) so the
    # ground can run the pose comparison vs GPS/IMU (PPK) after downlink.
    h = r.H
    if h is not None and np.isfinite(h[2, 2]) and abs(h[2, 2]) > 1e-12:
        hn = (h / h[2, 2]).ravel()
        rec["H"] = [_sig(float(x)) for x in hn[:8]]
    if pose is not None and getattr(pose, "valid", False):
        rec["q"] = [round(float(x), 5) for x in _rotmat_to_quat(pose.R)]      # body rotation
        rec["tdir"] = [round(float(x), 5) for x in np.asarray(pose.t_unit).ravel()]
    if cmp is not None and cmp.valid:
        rec["te"] = round(cmp.translation_dir_error_deg, 2) \
            if cmp.translation_dir_error_deg == cmp.translation_dir_error_deg else None
        rec["re"] = round(cmp.rotation_error_deg, 2) \
            if cmp.rotation_error_deg == cmp.rotation_error_deg else None
    return rec


def _crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF). Pure python, no deps."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def matches_blob(pair: PairResult, t_unix: float, k: int) -> bytes:
    """Serialize one pair's correspondences (downlink layer 2). b'' if none.

    Nothing is recomputed: ``pair.pts1/pts2`` and the estimator's inlier mask
    are exactly what the robust stage consumed/produced, so the ground can
    replay the geometric analysis without waiting for the imagery.

    Layout (little-endian), ~8.1 B/match + 18 B header:

    ========  ====  =====================================================
    offset    type  field
    ========  ====  =====================================================
    0         2s    magic ``b"MX"``
    2         B     format version (2)
    3         B     flags: bit0 = pair accepted by the quality gate
    4         d     t_unix of the first frame (f64)
    12        H     k -- pair index in the burst (frame k -> k+1)
    14        H     n -- number of matches
    16        H     CRC-16/CCITT-FALSE of the payload (coords + bitfield)
    18        n*4H  x1, y1, x2, y2 per match, rounded px (uint16)
    18+8n     n/8B  inlier bitfield, match order, MSB first (np.packbits)
    ========  ====  =====================================================
    """
    pts1, pts2 = pair.pts1, pair.pts2
    if pts1 is None or pts2 is None or len(pts1) == 0:
        return b""
    n = len(pts1)
    coords = np.clip(np.rint(np.hstack([pts1, pts2])), 0, 65535).astype("<u2")
    mask = pair.robust.inlier_mask
    bits = (np.asarray(mask).ravel().astype(np.uint8) if mask is not None
            else np.zeros(n, dtype=np.uint8))
    payload = coords.tobytes() + np.packbits(bits).tobytes()
    head = struct.pack("<2sBBdHHH", b"MX", 2, int(bool(pair.accepted)),
                       float(t_unix), int(k) & 0xFFFF, n, _crc16_ccitt(payload))
    return head + payload


def packetize(records: Iterable[dict], max_bytes: int = 200) -> List[bytes]:
    """Pack records into size-capped packets (one or more records each)."""
    packets: List[bytes] = []
    buf: List[dict] = []
    for rec in records:
        candidate = json.dumps(buf + [rec], separators=(",", ":")).encode()
        if len(candidate) > max_bytes and buf:
            packets.append(json.dumps(buf, separators=(",", ":")).encode())
            buf = [rec]
        else:
            buf.append(rec)
    if buf:
        packets.append(json.dumps(buf, separators=(",", ":")).encode())
    return packets


def decode_uplink_patch(payload: bytes | str) -> dict[str, Any]:
    """Decode an uplinked config patch (JSON) -> dict for Config.apply_patch."""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", errors="ignore")
    return json.loads(payload)


def apply_uplink(payload: bytes | str, cfg, store=None) -> dict:
    """Decode and execute one uplink: config patch and/or commands.

    The reserved top-level key ``"cmd"`` carries commands (it is never applied
    as config); everything else goes to ``Config.apply_patch``. Commands:

    * ``{"cmd": {"requeue_images": "all"}}`` -- reset the ``sent`` flag of every
      queued image (recover a pass that was cut before any ACK).
    * ``{"cmd": {"requeue_images": ["ev_... .jpg"]}}`` -- (re-)enqueue specific
      files by name; also works on the full-resolution on-request originals.

    Returns a small ack dict (patched keys + per-command result) suitable for
    downlinking as telemetry.
    """
    patch = decode_uplink_patch(payload)
    cmds = patch.pop("cmd", None) or {}
    if patch:
        cfg.apply_patch(patch)
    ack: dict[str, Any] = {"patched": sorted(patch)}
    sel = cmds.get("requeue_images")
    if sel is not None and store is not None:
        ack["requeued"] = store.requeue(None if sel == "all" else list(sel))
    return ack


class Downlink:
    """Serial downlink stub. Wire to the radio/OBC bus on board."""

    def __init__(self, comms_cfg: dict):
        self.cfg = comms_cfg
        self._ser = None

    def send(self, packets: List[bytes]) -> int:
        # >>> INTEGRAR HARDWARE: radio downlink OBC->radio -> requiere 'pyserial'
        # (o tu stack CSP/AX.25); puerto = comms.downlink_port (p.ej. /dev/ttyS0).
        # Stub returns count so ground tests can run without hardware.
        return len(packets)

    def send_blob(self, name: str, data: bytes) -> tuple[int, bool]:
        """Send one binary blob (matches packet / evidence JPEG), fragmented.

        A JSON header packet announces the file name and byte count, then the
        payload follows in ``max_packet_bytes`` chunks. Returns
        ``(n_packets_sent, acked)``; the caller frees an image from the ring
        buffer only when ``acked`` is True.
        """
        max_b = int(self.cfg.get("max_packet_bytes", 400))
        head = json.dumps({"f": name, "b": len(data)},
                          separators=(",", ":")).encode()
        chunks = [data[i:i + max_b] for i in range(0, len(data), max_b)]
        n = self.send([head] + chunks)
        # >>> INTEGRAR HARDWARE: si el stack del radio confirma recepcion (p.ej.
        # CSP RDP), retornar ese ACK real. El stub usa comms.radio_ack (default
        # false): sin confirmacion, las imagenes quedan en el ring-buffer y la
        # eviccion por recencia manda.
        return n, bool(self.cfg.get("radio_ack", False))
