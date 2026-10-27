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

"""PandaSet-specific constants, readers and calibration helpers for the NCore V4 converter.

PandaSet ships per-sequence folders ``<seq>/{lidar,camera/<cam>,annotations/{cuboids,semseg},meta}``
with gzip-pickled pandas DataFrames for lidar / labels and JSON for poses and timestamps. The
public devkit (github.com/scaleapi/pandaset-devkit) is not required; the data is read directly.

Frames (verified on the data, see the converter docstring):

- ``lidar/poses.json`` is a *vehicle* pose (x right, y forward, z up; origin ~0.25 m above the road),
  not the Pandar64 pose.
- Lidar points (both sensors) are in the sequence-local world frame, already motion-compensated
  with per-point poses (column ``t`` holds each point's time).
- The static sensor calibration is not part of the dataset download but of the devkit
  (``docs/static_extrinsic_calibration.yaml``); its values are reproduced below. Each entry maps
  points from the Pandar64 ("main_pandar64") frame into the sensor frame.
"""

from __future__ import annotations

import gzip
import json
import pickle

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from scipy.spatial.transform import Rotation
from upath import UPath


# --- Sensor IDs ------------------------------------------------------------------
# NCore sensor id -> PandaSet folder name
CAMERA_MAP: Dict[str, str] = {
    "camera_front": "front_camera",
    "camera_front_left": "front_left_camera",
    "camera_front_right": "front_right_camera",
    "camera_left": "left_camera",
    "camera_right": "right_camera",
    "camera_back": "back_camera",
}

# NCore sensor id -> value of the lidar DataFrame column ``d``
LIDAR_MAP: Dict[str, int] = {
    "lidar_top": 0,  # Hesai Pandar64, 360 deg mechanical
    "lidar_front": 1,  # Hesai PandarGT, forward-facing
}
LIDAR_SENSOR_MODELS: Dict[str, str] = {
    "lidar_top": "Hesai Pandar64",
    "lidar_front": "Hesai PandarGT",
}

# PandaSet vehicle pose frame (x right, y forward, z up) -> NCore rig frame (x forward, y left, z up).
# Columns are the rig axes expressed in the PandaSet pose frame.
T_POSE_RIG = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# --- Static calibration (pandaset-devkit docs/static_extrinsic_calibration.yaml) --------
# (x, y, z, qw, qx, qy, qz); each maps main-Pandar64-frame points into the sensor frame. The
# direction was verified on the data: all six cameras then agree on the Pandar64 world pose to
# ~1-3 cm / 0.03 deg, and de-skewed Pandar64 points form sharp elevation rings.
CAMERA_FROM_MAIN_LIDAR: Dict[str, Tuple[float, ...]] = {
    "back_camera": (
        -0.0004217634029916384,
        -0.21683144949675118,
        -1.0553445472201475,
        0.713789231075861,
        0.7003585531940812,
        -0.001595758695393934,
        -0.0005330311533742299,
    ),
    "front_camera": (
        0.0002585796504896516,
        -0.03907777167811011,
        -0.0440125762408362,
        0.016213200031258722,
        0.0030578899383849464,
        0.7114721800418571,
        -0.7025205466606356,
    ),
    "front_left_camera": (
        -0.25842240863267835,
        -0.3070654284505582,
        -0.9244245686318884,
        0.33540022607039827,
        0.3277491469609924,
        -0.6283486651480494,
        0.6206973014480826,
    ),
    "front_right_camera": (
        0.2546935700219631,
        -0.24929449717803095,
        -0.8686597280810242,
        0.3537633879725252,
        0.34931795852655334,
        0.6120314641083645,
        -0.6150170047424814,
    ),
    "left_camera": (
        0.23864835336611942,
        -0.2801448284013492,
        -0.5376795959387791,
        0.5050391917998245,
        0.49253073152800625,
        -0.4989265501075421,
        0.503409565706149,
    ),
    "right_camera": (
        -0.23097163411257893,
        -0.30843497058841024,
        -0.6850441215571058,
        0.5087448402081216,
        0.4947520981649951,
        0.4977829953071897,
        -0.49860920419297333,
    ),
}
FRONT_GT_FROM_MAIN_LIDAR: Tuple[float, ...] = (
    -0.000451117754,
    -0.605646431446,
    -0.301525235176,
    0.021475754959146356,
    -0.002060907279494794,
    0.01134678181520767,
    0.9997028534282365,
)

# Lens distortion from the same calibration file. The released images are already undistorted
# (the devkit projects with a plain pinhole), so these are kept as provenance only.
CAMERA_ORIGINAL_DISTORTION: Dict[str, Tuple[float, ...]] = {
    "back_camera": (-0.1619, 0.0113, -0.00028815, -7.9827e-05, 0.0067),
    "front_camera": (-0.5894, 0.66, 0.0011, -0.001, -1.0088),
    "front_left_camera": (-0.165, 0.0099, -0.00075376, 5.3699e-05, 0.01),
    "front_right_camera": (-0.1614, -0.0027, -0.00029662, -0.00028927, 0.0181),
    "left_camera": (-0.1582, -0.0266, -0.00015221, 0.00059011, 0.0449),
    "right_camera": (-0.1648, 0.0191, 0.0027, -8.5282e-07, -9.6983e-05),
}

IMAGE_RESOLUTION = (1920, 1080)

# --- Labels -----------------------------------------------------------------------
# PandaSet cuboid label -> NCore class id (the native 27-class taxonomy, snake_cased).
PANDASET_CATEGORY_MAP: Dict[str, str] = {
    "Animals - Bird": "animals_bird",
    "Animals - Other": "animals_other",
    "Bicycle": "bicycle",
    "Bus": "bus",
    "Car": "car",
    "Cones": "cones",
    "Construction Signs": "construction_signs",
    "Emergency Vehicle": "emergency_vehicle",
    "Medium-sized Truck": "medium_sized_truck",
    "Motorcycle": "motorcycle",
    "Motorized Scooter": "motorized_scooter",
    "Other Vehicle - Construction Vehicle": "other_vehicle_construction_vehicle",
    "Other Vehicle - Pedicab": "other_vehicle_pedicab",
    "Other Vehicle - Uncommon": "other_vehicle_uncommon",
    "Pedestrian": "pedestrian",
    "Pedestrian with Object": "pedestrian_with_object",
    "Personal Mobility Device": "personal_mobility_device",
    "Pickup Truck": "pickup_truck",
    "Pylons": "pylons",
    "Road Barriers": "road_barriers",
    "Rolling Containers": "rolling_containers",
    "Semi-truck": "semi_truck",
    "Signs": "signs",
    "Temporary Construction Barriers": "temporary_construction_barriers",
    "Towed Object": "towed_object",
    "Train": "train",
    "Tram / Subway": "tram_subway",
}


# --- Geometry helpers ----------------------------------------------------------------


def se3_from_xyz_qwxyz(x: float, y: float, z: float, qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """4x4 float64 transform from a translation and a scalar-first quaternion."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = [x, y, z]
    return T


def pose_from_json(entry: Dict) -> np.ndarray:
    """PandaSet ``{position{x,y,z}, heading{w,x,y,z}}`` entry -> 4x4 float64 source -> world transform."""
    p, h = entry["position"], entry["heading"]
    return se3_from_xyz_qwxyz(p["x"], p["y"], p["z"], h["w"], h["x"], h["y"], h["z"])


def seconds_to_us(t_s) -> np.ndarray:
    """Unix seconds (float64) -> integer microseconds (uint64), rounded to the nearest microsecond."""
    return np.rint(np.asarray(t_s, dtype=np.float64) * 1e6).astype(np.uint64)


def pandaset_box_to_bbox3_array(row: Dict) -> np.ndarray:
    """PandaSet cuboid row -> NCore ``BBox3`` array ``[cx, cy, cz, dx, dy, dz, rx, ry, rz]``.

    PandaSet's ``dimensions.x`` is the width and ``dimensions.y`` the length (box-local x / y), and
    ``yaw = 0`` faces world +y (counter-clockwise). NCore's ``dim.x`` is the extent along the box
    heading, so length goes first and the heading becomes ``yaw + pi/2``.
    """
    rz = float(np.arctan2(np.sin(row["yaw"] + np.pi / 2), np.cos(row["yaw"] + np.pi / 2)))
    return np.array(
        [
            row["position.x"],
            row["position.y"],
            row["position.z"],
            row["dimensions.y"],
            row["dimensions.x"],
            row["dimensions.z"],
            0.0,
            0.0,
            rz,
        ],
        dtype=np.float32,
    )


# --- Readers ---------------------------------------------------------------------------


def read_json(path: UPath):
    with path.open("r") as f:
        return json.load(f)


def read_pickle_gz(path: UPath) -> pd.DataFrame:
    """Read a gzip-pickled pandas DataFrame (works with local and remote UPaths)."""
    with path.open("rb") as f:
        with gzip.GzipFile(fileobj=f) as gz:
            return pickle.load(gz)


def list_sequences(root_dir: UPath) -> List[str]:
    """Sequence folders that carry the data required for conversion (ego poses and cuboids)."""
    return sorted(
        p.name
        for p in root_dir.iterdir()
        if p.is_dir() and (p / "lidar" / "poses.json").exists() and (p / "annotations" / "cuboids").exists()
    )


@dataclass
class CameraStream:
    """Deduplicated camera frames of one PandaSet camera."""

    frame_indices: np.ndarray  # [K] source frame index (``NN.jpg``)
    timestamps_us: np.ndarray  # [K] uint64, strictly increasing
    T_world_camera: np.ndarray  # [K, 4, 4] float64 camera -> PandaSet world at each timestamp
    dropped: int  # number of source frames dropped as duplicates / out of order


def read_camera_stream(seq_dir: UPath, camera_name: str) -> CameraStream:
    """Read a camera's timestamps + poses and drop repeated frames.

    Some sequences repeat a camera frame: frame k carries the same timestamp (and image) as frame k+1,
    i.e. a dropped frame was filled with the next image. Only the first occurrence of each timestamp is
    kept and timestamps are forced strictly increasing (the V4 writer requires it).
    """
    cam_dir = seq_dir / "camera" / camera_name
    timestamps_us = seconds_to_us(read_json(cam_dir / "timestamps.json"))
    poses = np.stack([pose_from_json(e) for e in read_json(cam_dir / "poses.json")])
    keep = []
    last = -1
    for i, t in enumerate(timestamps_us.tolist()):
        if t > last:
            keep.append(i)
            last = t
    keep_arr = np.asarray(keep, dtype=np.int64)
    return CameraStream(
        frame_indices=keep_arr,
        timestamps_us=timestamps_us[keep_arr],
        T_world_camera=poses[keep_arr],
        dropped=len(timestamps_us) - len(keep_arr),
    )


def select_cuboids(df: pd.DataFrame, drop_pandargt_duplicates: bool) -> pd.DataFrame:
    """Drop the PandarGT-timed duplicate of objects that also have a Pandar64-timed cuboid.

    Moving objects in the overlap of the two lidars are annotated twice (``cuboids.sensor_id`` 0 and 1,
    linked via ``cuboids.sibling_id``). With ``drop_pandargt_duplicates`` the ``sensor_id == 1`` cuboid is
    removed whenever its sibling is present in the same frame; PandarGT-only objects are kept.
    """
    if not drop_pandargt_duplicates or "cuboids.sensor_id" not in df.columns:
        return df
    uuids = set(df["uuid"])
    is_gt = df["cuboids.sensor_id"] == 1
    has_sibling = df["cuboids.sibling_id"].isin(uuids)
    return df[~(is_gt & has_sibling)]


def estimate_T_pose_sensor(
    T_world_pose: np.ndarray,
    pose_timestamps_us: np.ndarray,
    T_world_sensor: np.ndarray,
    sensor_timestamps_us: np.ndarray,
) -> Optional[np.ndarray]:
    """Static pose-frame <- sensor transform from time-varying sensor poses and the vehicle trajectory.

    Interpolates the vehicle pose at each sensor timestamp (inside the pose time range) and averages
    ``inv(T_world_pose(t)) @ T_world_sensor(t)``. Returns ``None`` if no sample is inside the range.
    """
    from ncore.impl.common.transformations import PoseInterpolator, se3_inverse
    from tools.data_converter.converter_utils import static_pose_mean

    inside = (sensor_timestamps_us >= pose_timestamps_us[0]) & (sensor_timestamps_us <= pose_timestamps_us[-1])
    if not inside.any():
        return None
    interpolator = PoseInterpolator(T_world_pose, pose_timestamps_us)
    T_world_pose_at = interpolator.interpolate_to_timestamps(sensor_timestamps_us[inside], dtype=np.float64)
    T_pose_sensor = se3_inverse(T_world_pose_at, unbatch=False) @ T_world_sensor[inside]
    return static_pose_mean(T_pose_sensor)
