"""GPS input -- Javad TRE-G2P / TRIUMPH GNSS receiver.

This block is the position *ground truth* against which the homography-derived
pose is compared. Two implementations:

* :class:`JavadSerialGPS` -- on-board, reads the receiver over a serial link.
* :class:`SimGPS`         -- ground/replay, returns scripted or null fixes.

Wiring
------
The Javad receiver streams over a serial port (config ``gps.port``):
  * USB-serial adapter -> ``/dev/ttyUSB0``
  * direct to RPi UART header (GPIO14 TXD / GPIO15 RXD) -> ``/dev/ttyAMA0``
Default protocol here is NMEA (``$GPGGA`` / ``$GPRMC``). The Javad native GREIS
binary protocol gives higher rate / more fields -- add a parser in
``_parse_greis`` if the team enables it (config ``gps.protocol: greis``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class GpsFix:
    t_unix: float
    lat_deg: float
    lon_deg: float
    alt_m: float
    fix_quality: int          # 0 none, 1 GPS, 2 DGPS, 4 RTK fixed, 5 RTK float
    n_sats: int = 0
    valid: bool = True


def _nmea_to_deg(value: str, hemi: str) -> float:
    """Convert NMEA ddmm.mmmm to signed decimal degrees."""
    if not value:
        return float("nan")
    dot = value.find(".")
    deg_len = dot - 2
    deg = float(value[:deg_len])
    minutes = float(value[deg_len:])
    dec = deg + minutes / 60.0
    if hemi in ("S", "W"):
        dec = -dec
    return dec


def parse_gga(line: str, t_unix: float) -> Optional[GpsFix]:
    """Parse a $--GGA sentence into a GpsFix (None if not a valid GGA)."""
    if "GGA" not in line:
        return None
    f = line.split(",")
    if len(f) < 10:
        return None
    try:
        lat = _nmea_to_deg(f[2], f[3])
        lon = _nmea_to_deg(f[4], f[5])
        quality = int(f[6] or 0)
        nsats = int(f[7] or 0)
        alt = float(f[9] or 0.0)
    except (ValueError, IndexError):
        return None
    return GpsFix(t_unix=t_unix, lat_deg=lat, lon_deg=lon, alt_m=alt,
                  fix_quality=quality, n_sats=nsats, valid=quality > 0)


class GpsSource:
    def read(self, t_unix: float) -> Optional[GpsFix]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class JavadSerialGPS(GpsSource):
    """On-board Javad receiver over serial. STUB body uses pyserial."""

    def __init__(self, gps_cfg: dict):
        self.cfg = gps_cfg
        self._ser = None

    def _open(self):
        # >>> INTEGRAR HARDWARE: receptor GPS Javad (serial) -> requiere
        # 'pyserial'; puerto = gps.port (p.ej. /dev/ttyUSB0 o /dev/ttyAMA0).
        import serial                              # noqa: import-outside-toplevel
        self._ser = serial.Serial(
            port=self.cfg["port"],
            baudrate=int(self.cfg.get("baudrate", 115200)),
            timeout=float(self.cfg.get("read_timeout_s", 1.0)),
        )

    def read(self, t_unix: float) -> Optional[GpsFix]:
        if self._ser is None:
            self._open()
        raw = self._ser.readline().decode("ascii", errors="ignore").strip()
        if self.cfg.get("protocol", "nmea") == "nmea":
            return parse_gga(raw, t_unix)
        return self._parse_greis(raw, t_unix)

    def _parse_greis(self, raw: str, t_unix: float) -> Optional[GpsFix]:
        # Colleagues: implement Javad GREIS decoding here if enabled.
        raise NotImplementedError("GREIS parser not implemented; use protocol: nmea")

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()


class SimGPS(GpsSource):
    """Ground/replay GPS: returns a fixed fix or None. Useful for offline runs."""

    def __init__(self, fix: Optional[GpsFix] = None):
        self._fix = fix

    def read(self, t_unix: float) -> Optional[GpsFix]:
        if self._fix is None:
            return None
        return GpsFix(t_unix=t_unix, lat_deg=self._fix.lat_deg,
                      lon_deg=self._fix.lon_deg, alt_m=self._fix.alt_m,
                      fix_quality=self._fix.fix_quality, n_sats=self._fix.n_sats,
                      valid=self._fix.valid)


def make_gps(gps_cfg: dict, simulate: bool = False) -> GpsSource:
    if simulate or not gps_cfg.get("enabled", True):
        return SimGPS()
    return JavadSerialGPS(gps_cfg)
