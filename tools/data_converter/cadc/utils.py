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

"""CADC-specific constants, readers and geometry helpers for the NCore V4 converter.

The labeled CADC (Canadian Adverse Driving Conditions) release is organised as
``<root>/<date>/{calib/, <drive>/{3d_ann.json, labeled/{image_00..07, lidar_points, novatel}}}``.
The official devkit (``cadc_devkit``) is not required; files are read directly.

Conventions (verified on the data, see ``tmp_reports/cadc_raw_format.md``):

- Transforms are named ``T_A_B`` and map points from frame B to frame A (devkit README).
- The lidar frame is x forward, y left, z up; ``T_BASELINK_LIDAR`` is a pure translation.
- NovAtel attitude: body x right, y forward, z up; azimuth is clockwise from north (yaw = -azimuth).
- Lidar points are already motion-compensated to the frame timestamp.
- Cuboids live in the lidar frame: ``dimensions.x`` is the width, ``dimensions.y`` the length along the
  box heading (box-local +x), ``yaw`` is about lidar +z, ``position`` is the geometric centre.
"""

from __future__ import annotations

import calendar
import json
import re

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import yaml

from upath import UPath


# --- Sensor IDs ------------------------------------------------------------------------------
# NCore camera id -> (CADC camera index / folder suffix, CADC camera name from the calib yaml)
CAMERA_MAP: Dict[str, Tuple[str, str]] = {
    "camera_front": ("00", "camera_F"),
    "camera_front_right": ("01", "camera_FR"),  # forward-looking, mounted right of camera_F
    "camera_right_front": ("02", "camera_RF"),
    "camera_right_back": ("03", "camera_RB"),
    "camera_back": ("04", "camera_B"),
    "camera_left_back": ("05", "camera_LB"),
    "camera_left_front": ("06", "camera_LF"),
    "camera_front_left": ("07", "camera_FL"),  # forward-looking, mounted left of camera_F
}

LIDAR_ID = "lidar_top"
LIDAR_SENSOR_MODEL = "Velodyne VLP-32C"

# VLP-32C spins at 10 Hz (600 rpm); the labeled release keeps every third sweep.
LIDAR_ROTATION_PERIOD_US = 100_000

# CADC cuboid label -> NCore class id (the native 10-class taxonomy, snake_cased).
CADC_CATEGORY_MAP: Dict[str, str] = {
    "Animals": "animals",
    "Bicycle": "bicycle",
    "Bus": "bus",
    "Car": "car",
    "Garbage_Containers_on_Wheels": "garbage_containers_on_wheels",
    "Horse_and_Buggy": "horse_and_buggy",
    "Pedestrian": "pedestrian",
    "Pedestrian_With_Object": "pedestrian_with_object",
    "Traffic_Guidance_Objects": "traffic_guidance_objects",
    "Truck": "truck",
}

# NovAtel INSPVAX-style record fields (labeled/novatel/dataformat.txt)
NOVATEL_FIELDS: List[str] = [
    "latitude_deg",
    "longitude_deg",
    "altitude_m",
    "undulation_m",
    "latitude_std_m",
    "longitude_std_m",
    "altitude_std_m",
    "roll_deg",
    "pitch_deg",
    "azimuth_deg",
    "roll_std_deg",
    "pitch_std_deg",
    "azimuth_std_deg",
    "ins_status",
    "position_type",
]

_DATE_RE = re.compile(r"^\d{4}_\d{2}_\d{2}$")
_DRIVE_RE = re.compile(r"^\d{4}$")


# --- Sequences --------------------------------------------------------------------------------


def split_sequence_id(sequence_id: str) -> Tuple[str, str]:
    """``2019_02_27_0033`` -> (``2019_02_27``, ``0033``)."""
    date, drive = sequence_id[:10], sequence_id[11:]
    if not (_DATE_RE.match(date) and _DRIVE_RE.match(drive) and sequence_id[10] == "_"):
        raise ValueError(f"Not a CADC sequence id (<YYYY_MM_DD>_<NNNN>): {sequence_id}")
    return date, drive


def list_sequences(root_dir: UPath) -> List[str]:
    """Drives that carry everything needed for conversion (calibration, annotations, lidar and NovAtel poses)."""
    out: List[str] = []
    for date_dir in sorted(p for p in root_dir.iterdir() if p.is_dir() and _DATE_RE.match(p.name)):
        if not (date_dir / "calib" / "extrinsics.yaml").exists():
            continue
        for drive_dir in sorted(p for p in date_dir.iterdir() if p.is_dir() and _DRIVE_RE.match(p.name)):
            labeled = drive_dir / "labeled"
            if (
                (drive_dir / "3d_ann.json").exists()
                and (labeled / "lidar_points" / "timestamps.txt").exists()
                and (labeled / "novatel" / "timestamps.txt").exists()
            ):
                out.append(f"{date_dir.name}_{drive_dir.name}")
    return out


# --- Readers ----------------------------------------------------------------------------------


def load_cadc_yaml(text: str) -> Dict:
    """Parse a CADC calibration yaml.

    The files are OpenCV-style YAML 1.0 (``%YAML 1.0`` directive) and the extrinsics carry trailing commas
    inside flow sequences (``[0.0, 0.0, 0.0, 1.0,]``), neither of which PyYAML accepts as-is.
    """
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("%")]
    cleaned = re.sub(r",\s*\]", "]", "\n".join(lines))
    return yaml.safe_load(cleaned)


def read_cadc_yaml(path: UPath) -> Dict:
    with path.open("r") as f:
        return load_cadc_yaml(f.read())


@dataclass
class CameraCalibration:
    name: str
    width: int
    height: int
    K: np.ndarray  # [3, 3]
    distortion: np.ndarray  # plumb_bob [k1, k2, p1, p2(, k3)]
    T_lidar_camera: np.ndarray  # [4, 4] camera -> lidar


@dataclass
class Calibration:
    cameras: Dict[str, CameraCalibration]  # keyed by CADC camera index "00".."07"
    T_lidar_gpsimu: np.ndarray  # [4, 4] GPS/IMU -> lidar
    T_baselink_lidar: np.ndarray  # [4, 4] lidar -> base_link


def read_calibration(calib_dir: UPath) -> Calibration:
    """Read a date's ``calib/`` directory (camera intrinsics ``00..07.yaml`` + ``extrinsics.yaml``)."""
    extrinsics = {k: np.asarray(v, dtype=np.float64) for k, v in read_cadc_yaml(calib_dir / "extrinsics.yaml").items()}
    cameras: Dict[str, CameraCalibration] = {}
    for index, _ in CAMERA_MAP.values():
        intr = read_cadc_yaml(calib_dir / f"{index}.yaml")
        cameras[index] = CameraCalibration(
            name=str(intr["camera_name"]),
            width=int(intr["image_width"]),
            height=int(intr["image_height"]),
            K=np.asarray(intr["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3),
            distortion=np.asarray(intr["distortion_coefficients"]["data"], dtype=np.float64),
            T_lidar_camera=extrinsics[f"T_LIDAR_CAM{index}"],
        )
    return Calibration(
        cameras=cameras,
        T_lidar_gpsimu=extrinsics["T_LIDAR_GPSIMU"],
        T_baselink_lidar=extrinsics["T_BASELINK_LIDAR"],
    )


def parse_timestamp_us(line: str) -> int:
    """``YYYY-MM-DD hh:mm:ss.nnnnnnnnn`` (treated as UTC) -> integer microseconds, rounded."""
    date_part, time_part = line.strip().split(" ")
    hms, _, frac = time_part.partition(".")
    y, mo, d = (int(x) for x in date_part.split("-"))
    h, mi, s = (int(x) for x in hms.split(":"))
    seconds = calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0))
    frac_ns = int((frac + "000000000")[:9]) if frac else 0
    return seconds * 1_000_000 + (frac_ns + 500) // 1000


def read_timestamps_us(path: UPath) -> np.ndarray:
    with path.open("r") as f:
        return np.array([parse_timestamp_us(line) for line in f if line.strip()], dtype=np.uint64)


def read_novatel(novatel_data_dir: UPath, n_frames: int) -> np.ndarray:
    """Read ``novatel/data/<frame>.txt`` (one line, 15 numbers each) -> [n_frames, 15] float64."""
    rows = []
    for frame in range(n_frames):
        with (novatel_data_dir / f"{frame:010d}.txt").open("r") as f:
            rows.append([float(x) for x in f.readline().split()])
    return np.asarray(rows, dtype=np.float64)


def read_annotations(path: UPath) -> List[Dict]:
    with path.open("r") as f:
        return json.load(f)


def read_lidar(path: UPath) -> np.ndarray:
    """``lidar_points/data/<frame>.bin`` -> [N, 4] float32 (x, y, z, intensity in [0, 1]) in the lidar frame."""
    with path.open("rb") as f:
        return np.frombuffer(f.read(), dtype=np.float32).reshape(-1, 4)


# --- Geometry -------------------------------------------------------------------------------------

_WGS84_A = 6378137.0
_WGS84_E2 = 6.69437999014e-3


def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, h_m: np.ndarray) -> np.ndarray:
    """WGS84 geodetic (degrees, ellipsoidal height) -> ECEF [N, 3] metres."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * np.sin(lat) ** 2)
    return np.stack(
        [
            (n + h_m) * np.cos(lat) * np.cos(lon),
            (n + h_m) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - _WGS84_E2) + h_m) * np.sin(lat),
        ],
        axis=-1,
    )


def ecef_to_enu_rotation(lat0_deg: float, lon0_deg: float) -> np.ndarray:
    """Rotation mapping ECEF vectors into the local ENU frame (true north) at the given origin."""
    lat, lon = np.radians(lat0_deg), np.radians(lon0_deg)
    return np.array(
        [
            [-np.sin(lon), np.cos(lon), 0.0],
            [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        ]
    )


def novatel_attitude_matrix(roll_deg: float, pitch_deg: float, azimuth_deg: float) -> np.ndarray:
    """NovAtel SPAN body (x right, y forward, z up) -> local level ENU rotation.

    Same as the devkit (``convert_novatel_to_pose.py``, NovAtel APN-037) with yaw = -azimuth.
    """
    phi, theta, psi = np.radians(roll_deg), np.radians(pitch_deg), np.radians(-azimuth_deg)
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array(
        [
            [cp * cf - sp * st * sf, -sp * ct, cp * sf + sp * st * cf],
            [sp * cf + cp * st * sf, cp * ct, sp * sf - cp * st * cf],
            [-ct * sf, st, ct * cf],
        ]
    )


def novatel_to_T_enu_imu(rows: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """NovAtel records -> GPS/IMU -> local ENU poses [N, 4, 4] (float64), ENU origin = the first record.

    The devkit uses UTM easting/northing with a true-north azimuth, which is inconsistent by the UTM grid
    convergence (~0.34 deg at Waterloo). Here positions are mapped through ECEF into a true-north ENU frame.

    Returns:
        poses and the ENU origin (lat_deg, lon_deg, ellipsoidal height_m)
    """
    lat, lon = rows[:, 0], rows[:, 1]
    h = rows[:, 2] + rows[:, 3]  # ellipsoidal height = MSL altitude + undulation
    origin = (float(lat[0]), float(lon[0]), float(h[0]))
    ecef = geodetic_to_ecef(lat, lon, h)
    enu = (
        ecef - geodetic_to_ecef(np.array(origin[0]), np.array(origin[1]), np.array(origin[2]))
    ) @ ecef_to_enu_rotation(origin[0], origin[1]).T
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    for i, r in enumerate(rows):
        T[i, :3, :3] = novatel_attitude_matrix(r[7], r[8], r[9])
        T[i, :3, 3] = enu[i]
    return T, origin


def sweep_point_times_us(xyz: np.ndarray, reference_timestamp_us: int) -> np.ndarray:
    """Per-point capture times of a CADC lidar file from its clockwise azimuth progression.

    Points are stored in firing order and the VLP-32C spins clockwise (azimuth decreasing) at 10 Hz. Each
    file starts behind the car; the frame timestamp (the camera trigger time, to which the points are also
    motion-compensated) is taken as the instant the scan faces forward (azimuth 0), so
    ``t_i = t_ref + (progress_i - progress_forward) * 100 ms`` with ``progress`` the unwrapped clockwise
    azimuth travelled since the first point, in revolutions.
    """
    if not len(xyz):
        return np.empty((0,), dtype=np.uint64)
    azimuth = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
    start = float(np.median(azimuth[: min(64, len(azimuth))]))
    progress = np.clip((start - azimuth) / (2.0 * np.pi), 0.0, None)  # clockwise -> azimuth decreases
    progress_forward = (np.degrees(start) % 360.0) / 360.0  # clockwise distance from the start to azimuth 0
    offsets_us = np.rint((progress - progress_forward) * LIDAR_ROTATION_PERIOD_US).astype(np.int64)
    return (np.int64(reference_timestamp_us) + offsets_us).astype(np.uint64)


def cadc_box_to_bbox3_array(cuboid: Dict, T_rig_lidar: np.ndarray) -> np.ndarray:
    """CADC cuboid (lidar frame) -> NCore ``BBox3`` array ``[cx, cy, cz, dx, dy, dz, rx, ry, rz]`` in the rig frame.

    CADC (Scale AI) stores ``dimensions.x`` as the width and ``dimensions.y`` as the length along the box heading;
    ``yaw`` rotates the box about the lidar z axis. ``T_rig_lidar`` must be a rotation about z plus translation.
    """
    p = np.array([cuboid["position"]["x"], cuboid["position"]["y"], cuboid["position"]["z"], 1.0])
    c = T_rig_lidar @ p
    yaw = float(cuboid["yaw"]) + float(np.arctan2(T_rig_lidar[1, 0], T_rig_lidar[0, 0]))
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    d = cuboid["dimensions"]
    return np.array([c[0], c[1], c[2], d["y"], d["x"], d["z"], 0.0, 0.0, yaw], dtype=np.float32)
