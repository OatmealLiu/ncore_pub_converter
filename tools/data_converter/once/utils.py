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

"""ONCE-specific constants, readers and geometry helpers for the NCore V4 converter.

ONCE ships one folder per sequence, ``<root>/data/<seq>/`` with ``<seq>.json`` (calibration, per-frame
lidar poses and annotations), ``lidar_roof/<frame_id>.bin`` and ``cam0X/<frame_id>.jpg``. ``frame_id``
is an epoch timestamp in milliseconds shared by the lidar sweep and all seven camera images; frames
are released at 2 Hz and annotated at 1 Hz. The official devkit (``once_devkit``) is not required.

Frames (verified on the data):

- The lidar frame is x = left, y = backward, z = up. ``frames[i].pose`` is ``[qx, qy, qz, qw, tx,
  ty, tz]`` mapping lidar -> sequence-local world (not gravity aligned).
- Lidar points are raw (not motion compensated) and stored in firing order: 1800 blocks of 0.2 deg,
  clockwise seen from above, starting directly behind the vehicle (azimuth +90.94 deg).
- ``calib.<cam>.cam_to_velo`` maps camera (OpenCV axes) -> lidar.
"""

from __future__ import annotations

import json

from typing import Dict, List, Optional, Tuple

import numpy as np

from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation
from upath import UPath


# --- Splits (devkit ImageSets/*.txt) ---------------------------------------------------
TRAIN_SEQUENCES: List[str] = ["000076", "000080", "000092", "000104", "000113", "000121"]
VAL_SEQUENCES: List[str] = ["000027", "000028", "000112", "000201"]
TEST_SEQUENCES: List[str] = [
    "000034",
    "000077",
    "000168",
    "000200",
    "000273",
    "000275",
    "000303",
    "000318",
    "000322",
    "000334",
]
SPLIT_OF_SEQUENCE: Dict[str, str] = {
    **{s: "train" for s in TRAIN_SEQUENCES},
    **{s: "val" for s in VAL_SEQUENCES},
    **{s: "test" for s in TEST_SEQUENCES},
}
# Sequences with 3D box annotations (the test split's labels are withheld)
LABELED_SEQUENCES: List[str] = sorted(TRAIN_SEQUENCES + VAL_SEQUENCES)

# --- Sensor IDs ---------------------------------------------------------------------------
# NCore camera id -> ONCE camera folder (devkit tag in the comment)
CAMERA_MAP: Dict[str, str] = {
    "camera_front": "cam01",  # top: front, wide
    "camera_front_narrow": "cam03",  # top2: front, narrow
    "camera_back_left": "cam05",  # left_back
    "camera_front_left": "cam06",  # left_front
    "camera_front_right": "cam07",  # right_front
    "camera_back_right": "cam08",  # right_back
    "camera_back": "cam09",  # back
}
LIDAR_ID = "lidar_top"
LIDAR_FOLDER = "lidar_roof"
IMAGE_RESOLUTION = (1920, 1020)

# ONCE lidar frame (x left, y backward, z up) -> NCore rig (x forward, y left, z up). The rig is the
# lidar frame re-axed (same origin); this is the static lidar -> rig transform (p_rig = R p_lidar).
T_LIDAR_RIG = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# --- Lidar sweep geometry -------------------------------------------------------------------
# 10 Hz, 1800 firing blocks per revolution (0.2 deg / 55.56 us each), clockwise from above, first block
# directly behind the vehicle. The start azimuth is identical in every frame (measured, +90.94 deg).
SWEEP_DURATION_US = 100_000
SWEEP_N_BLOCKS = 1800
SWEEP_START_AZIMUTH_DEG = 90.94

# Lidar intensity: ONCE stores a calibrated reflectivity (percent, > 100 for retro-reflectors) quantized
# from the sensor's 8-bit code through this fixed lookup table (255 values, identical in all 20 released
# sequences). NCore intensity = LUT index / 254, which recovers the native code linearly in [0, 1].
# fmt: off
INTENSITY_LUT = np.array(
    [
        0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.11, 0.13, 0.15, 0.19, 0.23, 0.26, 0.29, 0.34, 0.39, 0.44, 0.5, 0.56,
        0.61, 0.67, 0.75, 0.81, 0.87, 0.95, 1.05, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65, 1.75, 1.85, 1.95, 2.06, 2.19,
        2.31, 2.44, 2.56, 2.69, 2.81, 2.94, 3.07, 3.21, 3.36, 3.5, 3.64, 3.79, 3.93, 4.08, 4.25, 4.42, 4.58, 4.75,
        4.92, 5.1, 5.3, 5.5, 5.7, 5.9, 6.1, 6.3, 6.5, 6.7, 6.9, 7.1, 7.3, 7.5, 7.7, 7.9, 8.12, 8.37, 8.62, 8.87, 9.1,
        9.3, 9.5, 9.7, 9.9, 10.17, 10.5, 10.83, 11.12, 11.37, 11.62, 11.87, 12.12, 12.37, 12.62, 12.87, 13.17, 13.5,
        13.83, 14.17, 14.5, 14.83, 15.12, 15.37, 15.62, 15.87, 16.17, 16.5, 16.83, 17.17, 17.5, 17.83, 18.17, 18.5,
        18.83, 19.17, 19.5, 19.83, 20.25, 20.75, 21.17, 21.5, 21.83, 22.17, 22.5, 22.83, 23.25, 23.75, 24.17, 24.5,
        24.83, 25.25, 25.75, 26.17, 26.5, 26.83, 27.25, 27.75, 28.17, 28.5, 28.83, 29.25, 29.75, 30.25, 30.75, 31.17,
        31.5, 31.83, 32.25, 32.75, 33.25, 33.75, 34.25, 34.75, 35.25, 35.75, 36.25, 36.75, 37.25, 37.75, 38.25,
        38.75, 39.17, 39.5, 39.83, 40.5, 41.25, 41.75, 42.25, 42.75, 43.25, 43.75, 44.25, 44.75, 45.25, 45.75, 46.25,
        46.75, 47.25, 47.75, 48.25, 48.75, 49.5, 50.25, 50.75, 51.25, 51.75, 52.25, 52.75, 53.5, 54.25, 54.75, 55.25,
        55.75, 56.5, 57.25, 57.75, 58.25, 58.75, 59.5, 60.25, 60.75, 61.25, 61.75, 62.5, 63.25, 63.75, 64.5, 65.25,
        65.75, 66.25, 66.75, 67.5, 68.25, 68.75, 69.5, 70.25, 70.75, 71.5, 72.25, 72.75, 73.5, 74.25, 74.75, 75.5,
        76.5, 77.25, 77.75, 78.5, 79.25, 79.75, 80.5, 81.25, 81.75, 82.5, 83.5, 84.25, 84.75, 85.5, 86.5, 87.25,
        87.75, 88.5, 89.25, 89.75, 90.5, 91.5, 92.5, 93.25, 93.75, 94.5, 95.5, 96.25, 96.75, 97.5, 98.5, 99.5, 132,
        196, 242,
    ],
    dtype=np.float32,
)
# fmt: on

# --- Labels ---------------------------------------------------------------------------------
ONCE_CATEGORY_MAP: Dict[str, str] = {
    "Car": "car",
    "Truck": "truck",
    "Bus": "bus",
    "Pedestrian": "pedestrian",
    "Cyclist": "cyclist",
}


# --- Readers ----------------------------------------------------------------------------------


# --- Sequence parts --------------------------------------------------------------------------
# Recording holes: the released 2 Hz frames have gaps of up to ~15 s without any data (no sweep, image or pose).
# Consecutive frames at least this far apart split a sequence into parts that are converted separately.
HOLE_MIN_US = 5_000_000


def split_at_holes(frame_ts_us: np.ndarray, hole_min_us: int) -> List[Tuple[int, int]]:
    """``[start, stop)`` frame index ranges of a sequence's parts between recording holes, in time order.

    A hole is a step of at least ``hole_min_us`` between consecutive (time-sorted) frames.
    """
    ts = np.asarray(frame_ts_us, dtype=np.int64)
    cuts = (np.flatnonzero(np.diff(ts) >= hole_min_us) + 1).tolist()
    bounds = [0, *cuts, len(ts)]
    return list(zip(bounds[:-1], bounds[1:]))


def part_sequence_id(sequence_id: str, part: int) -> str:
    """Id of part ``part`` of a sequence split at recording holes: ``<sequence>_<part:02d>``."""
    return f"{sequence_id}_{part:02d}"


def parse_part_sequence_id(clip_id: str) -> Tuple[str, Optional[int]]:
    """``000076_03`` -> (``000076``, 3); an unsplit sequence id -> (the id, ``None``)."""
    base, sep, part = clip_id.partition("_")
    return (base, int(part)) if sep and part.isdigit() else (clip_id, None)


def sequence_dir(root_dir: UPath, sequence_id: str) -> UPath:
    return root_dir / "data" / sequence_id


def list_sequences(root_dir: UPath) -> List[str]:
    """Sequence folders under ``<root>/data`` that carry their ``<seq>.json``."""
    data_dir = root_dir / "data"
    return sorted(p.name for p in data_dir.iterdir() if p.is_dir() and (p / f"{p.name}.json").exists())


def read_sequence_json(root_dir: UPath, sequence_id: str) -> Dict:
    with (sequence_dir(root_dir, sequence_id) / f"{sequence_id}.json").open("r") as f:
        return json.load(f)


def read_lidar_bin(path: UPath) -> np.ndarray:
    """Read a ``lidar_roof/<frame_id>.bin`` sweep as ``[N, 4]`` float32 (x, y, z, intensity)."""
    with path.open("rb") as f:
        return np.frombuffer(f.read(), dtype=np.float32).reshape(-1, 4)


# --- Geometry ---------------------------------------------------------------------------------


def pose_to_matrix(pose: List[float]) -> np.ndarray:
    """ONCE ``[qx, qy, qz, qw, tx, ty, tz]`` (scalar-last quaternion) -> 4x4 float64 transform."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat(pose[:4]).as_matrix()
    T[:3, 3] = pose[4:7]
    return T


def sweep_block_index(xyz: np.ndarray) -> np.ndarray:
    """Firing-block index (0 .. 1799) of every point of a raw ONCE sweep given in firing order.

    The block azimuth is ``SWEEP_START_AZIMUTH_DEG - 0.2 * block``. Individual lasers carry azimuth offsets
    of up to +-4.17 deg within a block, so the raw point azimuth is smoothed with a running median over
    about one block of points (the median laser has no offset) and forced non-decreasing along the firing
    order before snapping to the 0.2 deg grid.
    """
    if not len(xyz):
        return np.zeros(0, dtype=np.int64)
    azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    phase = (SWEEP_START_AZIMUTH_DEG - azimuth) % 360.0  # clockwise angle since the sweep start
    n = len(phase)
    # points of the first / last blocks may wrap around because of the per-laser offsets
    index = np.arange(n)
    phase[(index < n // 20) & (phase > 300.0)] -= 360.0
    phase[(index > n - n // 20) & (phase < 60.0)] += 360.0
    smoothed = median_filter(phase, size=min(39, n), mode="nearest")
    smoothed = np.maximum.accumulate(smoothed)
    block_deg = 360.0 / SWEEP_N_BLOCKS
    return np.clip(np.rint(smoothed / block_deg), 0, SWEEP_N_BLOCKS - 1).astype(np.int64)


def sweep_offsets_us(xyz: np.ndarray) -> np.ndarray:
    """Per-point time offset since the sweep start [us], from the firing-block index (int64)."""
    block_us = SWEEP_DURATION_US / SWEEP_N_BLOCKS
    return np.rint(sweep_block_index(xyz) * block_us).astype(np.int64)


def azimuth_sweep_offset_us(direction_lidar: np.ndarray) -> float:
    """Time offset since the sweep start [us] at which the lidar beam passes a lidar-frame direction."""
    azimuth = np.degrees(np.arctan2(direction_lidar[1], direction_lidar[0]))
    phase = (SWEEP_START_AZIMUTH_DEG - azimuth) % 360.0
    return float(phase / 360.0 * SWEEP_DURATION_US)


def camera_trigger_offset_us(optical_axis_lidar: np.ndarray) -> float:
    """Camera exposure time relative to the sweep start [us] for a lidar-phase-locked trigger.

    The camera fires as the lidar beam passes its optical axis. A camera looking (almost) straight back sits
    on the sweep boundary; its trigger belongs to the start of the sweep (measured), so phases in the last 5%
    of the revolution wrap to just before the sweep start.
    """
    offset = azimuth_sweep_offset_us(optical_axis_lidar)
    return offset - SWEEP_DURATION_US if offset > 0.95 * SWEEP_DURATION_US else offset


def intensity_from_reflectivity(reflectivity: np.ndarray) -> np.ndarray:
    """Map ONCE's LUT-quantized reflectivity to NCore intensity in [0, 1] (LUT index / 254).

    Values not in the LUT (not observed in the released data) map to the nearest LUT entry.
    """
    reflectivity = np.asarray(reflectivity, dtype=np.float32)
    idx = np.searchsorted(INTENSITY_LUT, reflectivity).clip(1, len(INTENSITY_LUT) - 1)
    lower_closer = (reflectivity - INTENSITY_LUT[idx - 1]) <= (INTENSITY_LUT[idx] - reflectivity)
    idx = np.where(lower_closer, idx - 1, idx)
    return (idx / (len(INTENSITY_LUT) - 1)).astype(np.float32)


def once_box_to_rig_bbox3_array(box: List[float]) -> np.ndarray:
    """ONCE ``[cx, cy, cz, l, w, h, yaw]`` (lidar frame) -> NCore ``BBox3`` array in the rig frame.

    ``l`` lies along the heading and ``yaw`` is counter-clockwise about +z from lidar +x. The rig is the lidar
    frame rotated by +90 deg about z (rig x = lidar -y), so the heading becomes ``yaw + pi/2``.
    """
    center_rig = T_LIDAR_RIG[:3, :3] @ np.asarray(box[:3], dtype=np.float64)
    yaw = float(box[6]) + np.pi / 2
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    return np.array([*center_rig, box[3], box[4], box[5], 0.0, 0.0, yaw], dtype=np.float32)
