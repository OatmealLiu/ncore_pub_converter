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
``<root>/<date>/{calib/, <drive>/{3d_ann.json, labeled/{image_00..07, lidar_points, novatel}}}``; the raw
release (``raw.zip``, extracted to ``<drive>/raw``) adds the 10 Hz streams
``raw/{image_00..07, lidar_points, lidar_points_corrected, novatel, novatel_rtk, ...}``: distorted images, the
uncorrected and the corrected sweeps, real-time INSPVAX (20 Hz) and post-processed RTK poses (100 Hz). Labelled
frames are raw records at equal timestamps (every third 10 Hz frame). The official devkit (``cadc_devkit``) is not
required; files are read directly.

Conventions (verified on the data, see ``tmp_reports/cadc_raw_format.md``):

- Transforms are named ``T_A_B`` and map points from frame B to frame A (devkit README).
- The lidar frame is x forward, y left, z up; ``T_BASELINK_LIDAR`` is a pure translation.
- NovAtel attitude: body x right, y forward, z up; azimuth is clockwise from north (yaw = -azimuth).
- Lidar points (labelled and ``lidar_points_corrected``) are motion-compensated to the frame timestamp, the
  instant the sweep passes the phase-lock angle (forward, lidar +x; CADC paper Sec. III-A.3).
- ``timestamps.txt`` holds local time strings (EST, UTC-5), parsed as if they were UTC.
- Cuboids live in the lidar frame: ``dimensions.x`` is the width, ``dimensions.y`` the length along the
  box heading (box-local +x), ``yaw`` is about lidar +z, ``position`` is the geometric centre.
"""

from __future__ import annotations

import calendar
import io
import json
import re

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from PIL import Image
from upath import UPath

from ncore.impl.data.types import (
    CameraModelParameters,
    IdealPinholeCameraModelParameters,
    OpenCVPinholeCameraModelParameters,
    ShutterType,
)
from tools.data_converter.converter_utils import FrameAccounting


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

# Object classes that do not move (validator static_object_drift)
STATIC_CLASSES: Tuple[str, ...] = ("traffic_guidance_objects",)

# Cameras whose labelled images turn out to be distorted (undistortion check, check_undistortion.py): stored with
# the calibration's OpenCV pinhole model instead of the ideal pinhole. Empty: all labelled images are undistorted.
DISTORTED_LABELLED_CAMERAS: FrozenSet[str] = frozenset()

LIDAR_PER_POINT_TIME = (
    "derived: clockwise azimuth progression, forward (phase lock angle) at the frame timestamp, cut angle behind the "
    "car (CADC paper Sec. III-A.3)"
)
TIMESTAMPS_NOTE = (
    "timestamps.txt local time strings (EST, UTC-5 on all three dates) parsed as UTC; add 18000 s for UTC "
    "(inferred, see spec 05_cadc 1.4)"
)
LABEL_PERIOD_US = 300_000
# Camera component meta "cadc_image_geometry": the camera model decision and its evidence (check_undistortion.py)
IMAGE_GEOMETRY_NOTE = (
    "undistorted (new camera matrix K) as the CADC paper states; stored as IdealPinhole(K), accepted by the user "
    "2026-11-05. Not confirmed by the data: the LiDAR-edge check (2026-11-05) found no camera DISTORTED (8/8 "
    "UNDISTORTED on 2019_02_27_0070; 6/16 UNDISTORTED and 10 INCONCLUSIVE on all 8 cameras of 6 low-snow drives, "
    "alpha -0.35..+0.40); the raw-identity check (CADC-V3) was not run (no raw release)"
)
# lidar -> base_link: a pure translation, identical in the calib extrinsics.yaml of all three dates
T_BASELINK_LIDAR_TRANSLATION_M: Tuple[float, float, float] = (1.036723, 0.0, 1.927344)

# Raw streams a raw10hz conversion needs (folders of the extracted raw.zip)
RAW_REQUIRED_STREAMS: Tuple[str, ...] = ("lidar_points_corrected", "novatel_rtk") + tuple(
    f"image_{i:02d}" for i in range(8)
)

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


def list_sequences(root_dir: UPath, frames: str = "labelled", raw_subdir: str = "raw") -> List[str]:
    """Drives that carry everything needed for conversion (calibration, annotations, lidar and NovAtel poses);
    ``frames="raw10hz"`` also needs the raw streams (corrected sweeps, RTK poses, the eight cameras)."""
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
                and (
                    frames != "raw10hz"
                    or all((drive_dir / raw_subdir / name / "timestamps.txt").exists() for name in RAW_REQUIRED_STREAMS)
                )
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


class LabelledFrameDropped(RuntimeError):
    """A sensor frame of a label instant would be dropped while decoding: its cuboids would lose their data"""


def drop_decoded_frame(accounting: FrameAccounting, reason: str, labelled_index: int, what: str) -> None:
    """Count a frame dropped while decoding (``non_monotonic_window``, ``outside_interval``, ...). A frame of a label
    instant (``labelled_index >= 0``) raises ``LabelledFrameDropped`` instead: its cuboids would be written without it."""
    if labelled_index >= 0:
        raise LabelledFrameDropped(f"{what}: the frame of label instant {labelled_index} would be dropped ({reason})")
    accounting.kept -= 1
    accounting.drop(reason)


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


def novatel_to_T_enu_imu(rows: np.ndarray, origin_index: int = 0) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """NovAtel records -> GPS/IMU -> local ENU poses [N, 4, 4] (float64), ENU origin = record ``origin_index``.

    The devkit uses UTM easting/northing with a true-north azimuth, which is inconsistent by the UTM grid
    convergence (~0.34 deg at Waterloo). Here positions are mapped through ECEF into a true-north ENU frame.

    Returns:
        poses and the ENU origin (lat_deg, lon_deg, ellipsoidal height_m)
    """
    lat, lon = rows[:, 0], rows[:, 1]
    h = rows[:, 2] + rows[:, 3]  # ellipsoidal height = MSL altitude + undulation
    origin = (float(lat[origin_index]), float(lon[origin_index]), float(h[origin_index]))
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
    file starts at the cut angle behind the car; the frame timestamp (the camera trigger time, to which the points
    are also motion-compensated) is the instant the scan passes the phase-lock angle, forward along lidar +x (CADC
    paper Sec. III-A.3-4), so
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


# --- Raw release (10 Hz) -----------------------------------------------------------------------------


# NOVATEL_FIELDS name -> accepted (normalised: lower case, alphanumerics only) names in a raw dataformat.txt
RTK_FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "latitude_deg": ("latitude", "lat", "latitudedeg"),
    "longitude_deg": ("longitude", "lon", "long", "longitudedeg"),
    "altitude_m": ("altitude", "alt", "height", "hgt", "altitudem", "heightm"),
    "undulation_m": ("undulation", "undulationm"),
    "latitude_std_m": ("latitudestd", "latstd", "latitudestdm", "latitudestddev", "latstddev"),
    "longitude_std_m": ("longitudestd", "lonstd", "longstd", "longitudestdm", "longitudestddev", "lonstddev"),
    "altitude_std_m": ("altitudestd", "heightstd", "hgtstd", "altitudestdm", "heightstddev", "hgtstddev"),
    "roll_deg": ("roll", "rolldeg"),
    "pitch_deg": ("pitch", "pitchdeg"),
    "azimuth_deg": ("azimuth", "azi", "azimuthdeg", "heading", "yaw"),
    "roll_std_deg": ("rollstd", "rollstddev", "rollstddeg"),
    "pitch_std_deg": ("pitchstd", "pitchstddev", "pitchstddeg"),
    "azimuth_std_deg": ("azimuthstd", "azimuthstddev", "azistd", "azimuthstddeg"),
    "ins_status": ("insstatus", "status"),
    "position_type": ("positiontype", "postype"),
}
_RTK_REQUIRED = ("latitude_deg", "longitude_deg", "altitude_m", "roll_deg", "pitch_deg", "azimuth_deg")


@dataclass(frozen=True)
class RawStream:
    """One raw stream: record timestamps and the data files (``data/<10-digit index>.<extension>``)"""

    name: str
    timestamps_us: np.ndarray  # [N] uint64, file order (not necessarily increasing)
    data_dir: UPath
    extension: str  # e.g. ".png", ".bin", ".txt"
    files: FrozenSet[str]  # names present in data/

    def path(self, index: int) -> UPath:
        return self.data_dir / f"{index:010d}{self.extension}"

    def has_file(self, index: int) -> bool:
        return f"{index:010d}{self.extension}" in self.files


def read_raw_stream(raw_dir: UPath, name: str) -> RawStream:
    """``<raw_dir>/<name>/{timestamps.txt, data/}``; raises when the data-file count differs from the timestamps."""
    stream_dir = raw_dir / name
    timestamps_us = read_timestamps_us(stream_dir / "timestamps.txt")
    files = frozenset(p.name for p in (stream_dir / "data").iterdir())
    extensions = {f[f.rfind(".") :] for f in files if "." in f}
    if len(files) != len(timestamps_us) or len(extensions) != 1:
        raise ValueError(
            f"{stream_dir}: {len(files)} data files ({sorted(extensions)}) for {len(timestamps_us)} timestamps"
        )
    return RawStream(name, timestamps_us, stream_dir / "data", extensions.pop(), files)


def read_dataformat(path: UPath) -> List[str]:
    """Field names of a ``dataformat.txt`` (one per line; ``name: description`` / ``name description`` allowed)"""
    names = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                names.append(re.split(r"[:\s]", line, maxsplit=1)[0])
    return names


def read_novatel_records(stream_dir: UPath) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """NovAtel stream (``novatel`` / ``novatel_rtk``: one ``data/<index>.txt`` line per record) ->
    (rows [M, F] float64, timestamps [M] uint64, field names of ``dataformat.txt``)"""
    field_names = read_dataformat(stream_dir / "dataformat.txt")
    timestamps_us = read_timestamps_us(stream_dir / "timestamps.txt")
    rows = []
    for i in range(len(timestamps_us)):
        with (stream_dir / "data" / f"{i:010d}.txt").open("r") as f:
            tokens = f.readline().split()
        try:
            values = [float(x) for x in tokens]
        except ValueError as e:
            raise ValueError(f"{stream_dir} record {i}: {e}; dataformat.txt: {field_names}") from e
        if len(values) != len(field_names):
            raise ValueError(
                f"{stream_dir} record {i}: {len(values)} values for {len(field_names)} fields: {field_names}"
            )
        rows.append(values)
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(field_names)), timestamps_us, field_names


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def novatel_records_to_inspvax_layout(rows: np.ndarray, field_names: Sequence[str]) -> np.ndarray:
    """Rows of any NovAtel record layout -> the 15-field ``NOVATEL_FIELDS`` layout, mapped by name
    (``RTK_FIELD_ALIASES``). Without an undulation the height is taken as ellipsoidal (undulation 0); missing
    standard deviations are NaN, missing status fields 0. Missing position / attitude fields raise."""
    index = {_normalise(n): i for i, n in enumerate(field_names)}
    out = np.zeros((len(rows), len(NOVATEL_FIELDS)), dtype=np.float64)
    for k, field in enumerate(NOVATEL_FIELDS):
        candidates = (_normalise(field),) + RTK_FIELD_ALIASES[field]
        column = next((index[c] for c in candidates if c in index), None)
        if column is not None:
            out[:, k] = rows[:, column]
        elif field in _RTK_REQUIRED:
            raise ValueError(f"NovAtel record has no {field} field; dataformat.txt: {list(field_names)}")
        elif field.endswith("_std_m") or field.endswith("_std_deg"):
            out[:, k] = np.nan
    return out


def match_timestamps(labelled_us: np.ndarray, raw_us: np.ndarray, tol_us: int) -> np.ndarray:
    """Raw index of each labelled timestamp (nearest raw record within ``tol_us``); raises naming the first miss"""
    labelled = np.asarray(labelled_us, dtype=np.int64)
    raw = np.asarray(raw_us, dtype=np.int64)
    order = np.argsort(raw, kind="stable")
    sorted_raw = raw[order]
    pos = np.clip(np.searchsorted(sorted_raw, labelled), 1, max(len(sorted_raw) - 1, 1))
    left, right = sorted_raw[pos - 1], sorted_raw[np.minimum(pos, len(sorted_raw) - 1)]
    nearest = np.where(np.abs(labelled - left) <= np.abs(labelled - right), pos - 1, pos)
    nearest = np.minimum(nearest, len(sorted_raw) - 1)
    delta = np.abs(sorted_raw[nearest] - labelled)
    misses = np.flatnonzero(delta > tol_us)
    if len(misses):
        k = int(misses[0])
        raise ValueError(
            f"labelled timestamp {k} ({int(labelled[k])} us) has no raw record within {tol_us} us "
            f"(nearest {int(delta[k])} us away; {len(misses)} misses)"
        )
    return order[nearest].astype(np.int64)


def select_label_span(stream: RawStream, matched: np.ndarray) -> Tuple[List[int], FrameAccounting]:
    """Raw indices from the first to the last matched index (inclusive) with strictly increasing timestamps and a
    data file; every other record is counted (``window: "label_window"``)."""
    n = len(stream.timestamps_us)
    accounting = FrameAccounting(source_frames=n, window="label_window")
    first, last = int(np.min(matched)), int(np.max(matched))
    kept: List[int] = []
    last_ts: Optional[int] = None
    ts = stream.timestamps_us.astype(np.int64)
    for i in range(n):
        if i < first or i > last:
            accounting.drop("outside_window")
        elif not stream.has_file(i):
            accounting.drop("missing_file")
        elif last_ts is not None and int(ts[i]) == last_ts:
            accounting.drop("repeated_timestamp")
        elif last_ts is not None and int(ts[i]) < last_ts:
            accounting.drop("non_increasing_timestamp")
        else:
            kept.append(i)
            accounting.keep()
            last_ts = int(ts[i])
    return kept, accounting


# --- Camera models and undistortion ---------------------------------------------------------------


def ideal_params_from_calib(cam: CameraCalibration) -> IdealPinholeCameraModelParameters:
    """The stored (undistorted) camera: ideal pinhole with the calibration ``K`` (skew dropped)"""
    return IdealPinholeCameraModelParameters(
        resolution=np.array([cam.width, cam.height], dtype=np.uint64),
        shutter_type=ShutterType.GLOBAL,
        external_distortion_parameters=None,
        principal_point=np.array([cam.K[0, 2], cam.K[1, 2]], dtype=np.float32),
        focal_length=np.array([cam.K[0, 0], cam.K[1, 1]], dtype=np.float32),
    )


def opencv_params_from_calib(cam: CameraCalibration) -> OpenCVPinholeCameraModelParameters:
    """The raw (distorted) camera: OpenCV pinhole with the plumb_bob coefficients ``k1, k2, p1, p2[, k3]``"""
    d = np.zeros(5, dtype=np.float64)
    d[: min(5, len(cam.distortion))] = cam.distortion[:5]
    k1, k2, p1, p2, k3 = (float(x) for x in d)
    return OpenCVPinholeCameraModelParameters(
        resolution=np.array([cam.width, cam.height], dtype=np.uint64),
        shutter_type=ShutterType.GLOBAL,
        external_distortion_parameters=None,
        principal_point=np.array([cam.K[0, 2], cam.K[1, 2]], dtype=np.float32),
        focal_length=np.array([cam.K[0, 0], cam.K[1, 1]], dtype=np.float32),
        radial_coeffs=np.array([k1, k2, k3, 0.0, 0.0, 0.0], dtype=np.float32),
        tangential_coeffs=np.array([p1, p2], dtype=np.float32),
        thin_prism_coeffs=np.zeros(4, dtype=np.float32),
    )


def stored_camera_params(
    cam: CameraCalibration, camera_id: str, image_mode: str, distorted_cameras: Optional[FrozenSet[str]] = None
) -> CameraModelParameters:
    """Stored camera model: the ideal pinhole with ``K``, except for labelled images (``passthrough``) of cameras
    found distorted (``DISTORTED_LABELLED_CAMERAS``), which keep the calibration's OpenCV pinhole"""
    distorted = DISTORTED_LABELLED_CAMERAS if distorted_cameras is None else distorted_cameras
    if image_mode == "passthrough" and camera_id in distorted:
        return opencv_params_from_calib(cam)
    return ideal_params_from_calib(cam)


class CadcUndistorter:
    """Undistorts raw CADC images into the labelled geometry: ``Rectificator(OpenCV pinhole(K, D) -> ideal
    pinhole(K))`` on the CPU (float32). Every target pixel must have a source pixel (``valid_mask`` all true)."""

    def __init__(self, cam: CameraCalibration) -> None:
        import torch

        from ncore.impl.sensors.camera import camera_model_from_parameters
        from ncore.impl.sensors.rectification import Rectificator

        device = torch.device("cpu")
        self.rectificator = Rectificator(
            camera_model_from_parameters(opencv_params_from_calib(cam), device, torch.float32),
            camera_model_from_parameters(ideal_params_from_calib(cam), device, torch.float32),
        )
        self.size = (cam.width, cam.height)
        self.valid_mask = self.rectificator.valid_mask.cpu().numpy()
        if not bool(self.valid_mask.all()):
            raise ValueError(f"{cam.name}: {int((~self.valid_mask).sum())} undistorted pixels have no raw source")

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """[H, W, 3] uint8 raw image -> [H, W, 3] uint8 undistorted image (bilinear)"""
        if rgb.shape[:2] != (self.size[1], self.size[0]):
            raise ValueError(f"raw image is {rgb.shape[1]}x{rgb.shape[0]}, expected {self.size[0]}x{self.size[1]}")
        return self.rectificator.apply(rgb, mode="bilinear").cpu().numpy().astype(np.uint8)


def read_rgb(path: UPath) -> np.ndarray:
    """Image file -> [H, W, 3] uint8 RGB"""
    with path.open("rb") as f:
        return np.asarray(Image.open(io.BytesIO(f.read())).convert("RGB"))


def encode_png(rgb: np.ndarray, compress_level: int = 3) -> bytes:
    """[H, W, 3] uint8 RGB -> PNG bytes"""
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()
