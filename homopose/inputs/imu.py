"""IMU input -- inertial attitude source.

Provides the satellite attitude (and angular rate) that, together with the GPS
position, forms the inertial *ground truth* the homography pose is validated
against. The exact IMU model on board is TBC, so this block is deliberately a
clean interface with a clearly marked hardware stub.

Wiring
------
Default assumes an I2C IMU on the RPi 40-pin header (config ``imu.bus: i2c``):
  * bus  -> ``/dev/i2c-1``  (GPIO2 SDA / GPIO3 SCL)
  * addr -> ``imu.address`` (e.g. 0x68)
Set ``imu.bus: serial`` and ``imu.port`` if the unit is UART/SPI-bridged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ImuSample:
    t_unix: float
    quat_wxyz: np.ndarray      # body->inertial attitude quaternion (w,x,y,z)
    gyro_rad_s: np.ndarray     # angular rate (3,)
    accel_m_s2: np.ndarray     # specific force (3,)
    valid: bool = True

    @staticmethod
    def identity(t_unix: float) -> "ImuSample":
        return ImuSample(t_unix=t_unix,
                         quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
                         gyro_rad_s=np.zeros(3),
                         accel_m_s2=np.array([0.0, 0.0, 9.81]),
                         valid=True)


class ImuSource:
    def read(self, t_unix: float) -> Optional[ImuSample]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class I2CImu(ImuSource):
    """On-board I2C IMU. STUB: complete register reads for the chosen unit."""

    def __init__(self, imu_cfg: dict):
        self.cfg = imu_cfg
        self._bus = None

    def _open(self):
        # >>> INTEGRAR HARDWARE: IMU por I2C -> requiere 'smbus2'; puerto =
        # imu.port (p.ej. /dev/i2c-1) y dirección = imu.address (p.ej. 0x68).
        from smbus2 import SMBus                   # noqa: import-outside-toplevel
        bus_num = int(str(self.cfg["port"]).rsplit("-", 1)[-1])  # /dev/i2c-1 -> 1
        self._bus = SMBus(bus_num)

    def read(self, t_unix: float) -> Optional[ImuSample]:
        if self._bus is None:
            self._open()
        # Colleagues: read gyro/accel registers at self.cfg["address"], convert
        # to SI, run your attitude filter, and fill ImuSample. Stub for now:
        raise NotImplementedError("Fill I2C register reads for the flight IMU")

    def close(self) -> None:
        if self._bus is not None:
            self._bus.close()


class SimImu(ImuSource):
    """Ground/replay IMU: returns identity attitude (nadir-aligned)."""

    def read(self, t_unix: float) -> Optional[ImuSample]:
        return ImuSample.identity(t_unix)


def make_imu(imu_cfg: dict, simulate: bool = False) -> ImuSource:
    if simulate or not imu_cfg.get("enabled", True):
        return SimImu()
    if imu_cfg.get("bus", "i2c") == "i2c":
        return I2CImu(imu_cfg)
    raise NotImplementedError("Serial/SPI IMU bus not implemented; use bus: i2c or sim")
