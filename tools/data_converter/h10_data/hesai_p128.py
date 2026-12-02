# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Vectorized decoder for Hesai Pandar128E3X (P128) UDP point-cloud packets, protocol version 1.4.

Packet layout (bytes): pre-header 6 (``EE FF``, protocol 1.4, reserved 2); header 6 (laser count, block count,
first-block return, distance unit [mm], return count, flags); per block an azimuth (uint16, 0.01 deg) and one unit
per laser (distance uint16 in distance units, reflectivity uint8, plus a confidence byte with flag 0x10); body CRC 4;
functional-safety block 17 (flag 0x04); tail 26 (reserved 9, azimuth flag 2, operational state 1, return mode 1,
motor speed uint16 [rpm], date-time 6 [year - 1900, month, day, hour, minute, second], timestamp uint32 [us],
factory information 1); UDP sequence uint32 (flag 0x01); IMU 22 (flag 0x02); tail CRC 4; signature 32 (flag 0x08).
In dual-return mode both blocks of a packet are one firing.

Beam angles come from the recording's DriveWorks codec header (``beamAngles``: 128 elevations then 128 azimuth
offsets, float32 degrees). The point direction in the DriveWorks lidar frame (FLU, the frame of the rig calibration)
is ``azimuth = 180 deg - (block azimuth + azimuth offset)``, ``elevation = beam elevation`` (fitted on H10 clips:
it is the only one of the eight axis conventions under which LiDAR points fill the labelled boxes)."""

from __future__ import annotations

import base64

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

import numpy as np


PRE_HEADER = (0xEE, 0xFF, 1, 4)
FLAG_UDP_SEQUENCE, FLAG_IMU, FLAG_FUNCTIONAL_SAFETY, FLAG_SIGNATURE, FLAG_CONFIDENCE = 0x01, 0x02, 0x04, 0x08, 0x10
TAIL_SIZE = 26

# sensor-frame azimuth = AZIMUTH_ZERO_DEG + AZIMUTH_SIGN * (packet azimuth + beam azimuth offset)
AZIMUTH_ZERO_DEG = 180.0
AZIMUTH_SIGN = -1.0


@dataclass(frozen=True)
class P128Calibration:
    """Per-beam angles [deg] of one P128 unit, in beam (channel) order"""

    elevation_deg: np.ndarray  # (128,)
    azimuth_offset_deg: np.ndarray  # (128,)

    @staticmethod
    def from_codec_header(codec_header: Mapping[str, Any]) -> "P128Calibration":
        raw = base64.b64decode(codec_header["data"]["beamAngles"])
        angles = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        if angles.shape != (256,) or not np.all(np.isfinite(angles)):
            raise ValueError(
                f"expected 256 finite beam angles (128 elevations, 128 azimuth offsets), got {angles.shape}"
            )
        calibration = P128Calibration(elevation_deg=angles[:128], azimuth_offset_deg=angles[128:])
        if not (-30 < calibration.elevation_deg.min() < calibration.elevation_deg.max() < 20):
            raise ValueError(
                f"implausible P128 elevations {calibration.elevation_deg.min()}..{calibration.elevation_deg.max()}"
            )
        if np.abs(calibration.azimuth_offset_deg).max() > 15:
            raise ValueError(
                f"implausible P128 azimuth offsets (max {np.abs(calibration.azimuth_offset_deg).max()} deg)"
            )
        return calibration

    @property
    def rows_by_elevation(self) -> Optional[np.ndarray]:
        """Row index of each beam when rows are ordered by descending elevation, or None if two beams share an
        elevation (a structured lidar model needs strictly descending rows)"""
        order = np.argsort(-self.elevation_deg, kind="stable")
        if not np.all(np.diff(self.elevation_deg[order]) < 0):
            return None
        rows = np.empty_like(order)
        rows[order] = np.arange(len(order))
        return rows


@dataclass(frozen=True)
class P128Packets:
    """Decoded packets: P packets, B blocks (returns), L lasers"""

    timestamp_us: np.ndarray  # (P,) int64, sensor clock
    azimuth_deg: np.ndarray  # (P, B) float64
    distance_m: np.ndarray  # (P, B, L) float32, 0 = no return
    reflectivity: np.ndarray  # (P, B, L) uint8
    return_mode: np.ndarray  # (P,) uint8
    motor_rpm: np.ndarray  # (P,) uint16
    udp_sequence: Optional[np.ndarray]  # (P,) uint32
    lasers: int
    blocks: int
    first_block_return: int
    flags: int


def packet_size(lasers: int, blocks: int, flags: int) -> int:
    unit = 4 if flags & FLAG_CONFIDENCE else 3
    size = 12 + blocks * (2 + lasers * unit) + 4
    size += 17 if flags & FLAG_FUNCTIONAL_SAFETY else 0
    size += TAIL_SIZE
    size += 4 if flags & FLAG_UDP_SEQUENCE else 0
    size += 22 if flags & FLAG_IMU else 0
    size += 4  # tail CRC
    size += 32 if flags & FLAG_SIGNATURE else 0
    return size


def days_from_civil(year: np.ndarray, month: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Days since 1970-01-01 of proleptic Gregorian dates (vectorized)"""
    y = np.asarray(year, dtype=np.int64) - (np.asarray(month) <= 2)
    m = np.asarray(month, dtype=np.int64)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    doy = (153 * np.where(m > 2, m - 3, m + 9) + 2) // 5 + np.asarray(day, dtype=np.int64) - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _u16(buf: np.ndarray, offset: int) -> np.ndarray:
    return buf[:, offset].astype(np.uint16) | (buf[:, offset + 1].astype(np.uint16) << 8)


def _u32(buf: np.ndarray, offset: int) -> np.ndarray:
    return (
        buf[:, offset].astype(np.uint32)
        | (buf[:, offset + 1].astype(np.uint32) << 8)
        | (buf[:, offset + 2].astype(np.uint32) << 16)
        | (buf[:, offset + 3].astype(np.uint32) << 24)
    )


def decode_packets(packets: Sequence[bytes]) -> P128Packets:
    """Decode a batch of packets of one recording (all must share one layout)"""
    if not packets:
        raise ValueError("no packets")
    size = len(packets[0])
    if any(len(p) != size for p in packets):
        raise ValueError(f"packets of different sizes: {sorted({len(p) for p in packets})}")
    buf = np.frombuffer(b"".join(packets), dtype=np.uint8).reshape(len(packets), size)
    if not np.all(buf[:, :4] == np.array(PRE_HEADER, dtype=np.uint8)):
        raise ValueError(f"not Hesai UDP protocol 1.4 packets (pre-header {bytes(buf[0, :4]).hex()})")
    header = buf[0, 6:12]
    if not np.all(buf[:, 6:12] == header):
        raise ValueError("packet headers differ within one batch")
    lasers, blocks, first_block_return, distance_unit_mm, _, flags = (int(v) for v in header)
    if packet_size(lasers, blocks, flags) != size:
        raise ValueError(f"packet size {size} != layout size {packet_size(lasers, blocks, flags)} (flags {flags:#x})")
    unit = 4 if flags & FLAG_CONFIDENCE else 3

    azimuth = np.empty((len(buf), blocks), dtype=np.float64)
    distance = np.empty((len(buf), blocks, lasers), dtype=np.float32)
    reflectivity = np.empty((len(buf), blocks, lasers), dtype=np.uint8)
    offset = 12
    for b in range(blocks):
        azimuth[:, b] = _u16(buf, offset) / 100.0
        units = buf[:, offset + 2 : offset + 2 + lasers * unit].reshape(len(buf), lasers, unit)
        distance[:, b] = (units[..., 0].astype(np.uint16) | (units[..., 1].astype(np.uint16) << 8)) * (
            distance_unit_mm / 1000.0
        )
        reflectivity[:, b] = units[..., 2]
        offset += 2 + lasers * unit
    offset += 4 + (17 if flags & FLAG_FUNCTIONAL_SAFETY else 0)  # body CRC, functional safety

    tail = offset
    dt = buf[:, tail + 15 : tail + 21].astype(np.int64)
    seconds = days_from_civil(1900 + dt[:, 0], dt[:, 1], dt[:, 2]) * 86400 + dt[:, 3] * 3600 + dt[:, 4] * 60 + dt[:, 5]
    timestamp_us = seconds * 1_000_000 + _u32(buf, tail + 21).astype(np.int64)
    udp_sequence = _u32(buf, tail + TAIL_SIZE) if flags & FLAG_UDP_SEQUENCE else None
    return P128Packets(
        timestamp_us=timestamp_us,
        azimuth_deg=azimuth,
        distance_m=distance,
        reflectivity=reflectivity,
        return_mode=buf[:, tail + 12].copy(),
        motor_rpm=_u16(buf, tail + 13),
        udp_sequence=udp_sequence,
        lasers=lasers,
        blocks=blocks,
        first_block_return=first_block_return,
        flags=flags,
    )


def spin_starts(azimuth_deg: np.ndarray) -> List[int]:
    """Indices of the packets that start a new revolution (the azimuth wraps from ~360 to ~0 deg), including 0"""
    return [0] + (np.flatnonzero(np.diff(np.asarray(azimuth_deg, dtype=np.float64)) < -180.0) + 1).tolist()


def sensor_azimuth_deg(packet_azimuth_deg: np.ndarray, azimuth_offset_deg: np.ndarray) -> np.ndarray:
    """Azimuth [deg] in the DriveWorks lidar frame (FLU, counter-clockwise from +x) of every (packet, beam)"""
    return AZIMUTH_ZERO_DEG + AZIMUTH_SIGN * (
        np.asarray(packet_azimuth_deg, dtype=np.float64)[:, None] + np.asarray(azimuth_offset_deg)[None, :]
    )


def directions(packet_azimuth_deg: np.ndarray, calibration: P128Calibration) -> np.ndarray:
    """Unit ray directions (P, L, 3) in the DriveWorks lidar frame"""
    azimuth = np.deg2rad(sensor_azimuth_deg(packet_azimuth_deg, calibration.azimuth_offset_deg))
    elevation = np.deg2rad(calibration.elevation_deg)[None, :]
    return np.stack(
        [np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation) + 0 * azimuth],
        axis=-1,
    )
