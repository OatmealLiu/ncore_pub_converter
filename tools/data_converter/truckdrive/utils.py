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

"""TruckDrive-specific constants, readers and helpers for the NCore V4 converter.

TruckDrive (Torc Robotics, CVPR 2026) ships one folder per scene with one zip per modality
(``calibrations``, ``poses``, ``lidar``, ``camera``, ``radar``, ``annotations``, ...). Members are read
directly from the zips; nothing is extracted. All file names are ``<sync_key>_<t_ns>.<ext>`` where ``t_ns``
counts nanoseconds since the first sample of the scene (no absolute time is released).

Frames (see the converter docstring for the evidence):

- ``calib_tf_tree_full.json`` is a ROS TF tree; each entry maps child-frame points to the parent frame.
  ``vehicle`` / ``cab`` are FRD, ``velodyne`` / ``base_link`` FLU, cameras optical.
- ``poses/gt_trajectory.txt`` holds ``sync_key t_sec x y z qx qy qz qw`` poses of
  ``lidar_aeva_forward_center_wide`` in a scene-local world frame, one per Aeva frame.
- The Aeva joint cloud is expressed in ``lidar_aeva_forward_center_wide`` and the radar joint cloud in
  ``radar_conti542_forward_left_high``; Ouster clouds are in their own sensor frames.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zipfile

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from tools.data_converter.converter_utils import FrameAccounting


if TYPE_CHECKING:
    from PIL import Image

    from tools.data_converter.converter_utils import RigOrigin


# --- Frames / sensors ----------------------------------------------------------------------

RIG_FRAME = "velodyne"  # FLU frame on the cab; the frame of the 3D boxes
AEVA_REFERENCE_FRAME = "lidar_aeva_forward_center_wide"  # frame of the trajectory and the Aeva joint cloud
RADAR_REFERENCE_FRAME = "radar_conti542_forward_left_high"  # frame of the radar joint cloud

# Aeva joint-cloud ``sensor_id`` -> TF frame. Ids 3-7 were verified by boresight azimuth; 1 / 2 (the two
# forward narrow units, 0.43 m apart with ~identical boresight) follow the odd = left / even = right pattern of
# ids 3/4 and 5/6 (inferred).
AEVA_SENSOR_FRAMES: Dict[int, str] = {
    1: "lidar_aeva_forward_left_narrow",
    2: "lidar_aeva_forward_right_narrow",
    3: "lidar_aeva_rearward_left_narrow",
    4: "lidar_aeva_rearward_right_narrow",
    5: "lidar_aeva_sideward_left_wide",
    6: "lidar_aeva_sideward_right_wide",
    7: "lidar_aeva_forward_center_wide",
}

# Radar joint-cloud ``sensor_id`` -> TF frame (exact: reproduces the native range / azimuth / elevation).
# Ids 9 and 10 have no TF frame and are not converted.
RADAR_SENSOR_FRAMES: Dict[int, str] = {
    1: "radar_conti542_forward_left_high",
    2: "radar_conti542_forward_right_high",
    3: "radar_conti542_rearward_left_top",
    4: "radar_conti542_rearward_right_top",
    5: "radar_conti542_rearward_left_bottom",
    6: "radar_conti542_rearward_right_bottom",
    7: "radar_conti542_sideward_left",
    8: "radar_conti542_sideward_right",
}

# Zip member folders
CAMERA_DIR = "leopard"
AEVA_DIR = "aeva/joint_lidars/points"
OUSTER_DIR = "ouster"
RADAR_DIR = "conti542/joint_radars/detections"
BBOX_DIR = "bounding_boxes"

# Binary layouts
AEVA_N_COLUMNS = 11  # float64: x y z intensity velocity reflectivity time_offset_ns sensor_id vx vy vz
OUSTER_N_COLUMNS = 7  # float32: x y z intensity rel_time_ns reflectivity ring
RADAR_N_COLUMNS = 33  # float64, see RADAR_COLUMNS
AEVA_COL = {"intensity": 3, "velocity": 4, "reflectivity": 5, "time_offset_ns": 6, "sensor_id": 7, "vxyz": slice(8, 11)}
OUSTER_COL = {"intensity": 3, "rel_time_ns": 4, "reflectivity": 5, "ring": 6}
RADAR_COL = {
    "rangerate": 3,
    "rcs": 4,
    "amplitude": 5,
    "range_radar": 6,
    "azimuth": 7,
    "elevation": 8,
    "detection_id": 10,
    "sensor_id": 26,
    "vxyz": slice(27, 30),
    "vxyz0": slice(30, 33),
}

# Timing
# TruckDrive timestamps start at 0 at the first sample of each scene; shift them so that boundary
# extrapolation and per-point times before the first sample stay representable as unsigned integers.
TIME_OFFSET_US = 1_000_000
# Camera file timestamps are the start of the rolling-shutter readout; the Aeva frame time (= mid readout,
# the reference time of the dataset) is 27.9 ms later in every batch checked, hence a 2 x 27.9 ms readout.
CAMERA_READOUT_US = 55_800

# Trajectory sanity. A pose is judged by its distance to a quadratic fit (per axis, over time) of its
# POSE_RESIDUAL_HALF_WINDOW neighbours on either side; clean trajectories stay below ~0.2 m (1,073 of the 1,539
# sequential train / val scenes). Poses farther off than POSE_MAX_RESIDUAL_M at either end of a scene are trimmed
# (253 scenes start or end 1-10 poses 0.5-5 m off); scenes still above it inside are not converted (97 scenes, all
# with a "refined" trajectory, 0.5-4 m glitches; see excluded_scenes.txt).
POSE_RESIDUAL_HALF_WINDOW = 5
POSE_MAX_RESIDUAL_M = 0.5
MIN_TRAJECTORY_POSES = 12

# Box geometry time behind the Aeva timestamp of the sync key (see box_time_lag_us), and the spread (5th-95th
# percentile) of a scene's annotation file-name lags up to which they count as steady
BOX_TIME_LAG_US = 27_900
FILE_LAG_STEADY_SPREAD_US = 5_000

# Label filtering
MAX_BOX_RANGE_M = 1000.0
INVALID_BOX_VALUE = -999.0  # boxes without valid 3D carry -1000 / NaN / "nan"

# --- Classes -------------------------------------------------------------------------------
# Fine-grained ``class-id`` -> coarse class index, vendored from the devkit's metainfo.json
# (``label_mapping``). -1 is DontCare (which includes the ego cab and trailer).
LABEL_MAPPING: Dict[str, int] = {
    "Animal": 2,
    "DelineatorGroupDontCare": -1,
    "DynamicTrafficSign": 7,
    "GeneralTrafficSign": 7,
    "GeneralTrafficSign-Regulatory": 7,
    "GeneralTrafficSign-School": 7,
    "LaneUseSignal": 7,
    "LaneUseSignal-Green": 7,
    "LaneUseSignal-Off": 7,
    "LaneUseSignal-Red": 7,
    "OutOfLidarRangeVehicleGroup": -1,
    "ParkingLotVehicleGroup": -1,
    "Person": 2,
    "Person-Other": 2,
    "Person-Pedestrian": 2,
    "Person-Rider": 2,
    "Person-Skater": 2,
    "Person-TrafficControl": 2,
    "RoadDebris": 3,
    "RoadDebris-Other": 3,
    "RoadDebris-Pothole": 3,
    "RoadDebris-RoadKill": 3,
    "RoadDebris-Tire": 3,
    "RoadDebris-Vegetation": 3,
    "RoadObstruction": 3,
    "RoadObstruction-Barrel": 3,
    "RoadObstruction-Barricade": 3,
    "RoadObstruction-Cone": 3,
    "RoadObstruction-Delineator": 3,
    "RoadObstruction-Other": 3,
    "RoadObstruction-VerticalPanel": 3,
    "TrafficSign": 7,
    "TrafficSign-Advisory": 7,
    "TrafficSign-Informational": 7,
    "TrafficSign-LaneEnds-Right": 7,
    "TrafficSign-Merge": 7,
    "TrafficSign-Merge-Right": 7,
    "TrafficSign-Other": 7,
    "TrafficSign-RoadworkAhead": 7,
    "TrafficSign-SpeedLimit": 7,
    "TrafficSign-SpeedLimit-Exit": 7,
    "TrafficSign-SpeedLimit-HardLimit": 7,
    "TrafficSign-SpeedLimit-Upcoming": 7,
    "TrafficSign-Yield": 7,
    "TrafficSignal": 7,
    "TrafficSignal-GreenForwardArrow": 7,
    "TrafficSignal-GreenLeftArrow": 7,
    "TrafficSignal-GreenRightArrow": 7,
    "TrafficSignal-GreenSolid": 7,
    "TrafficSignal-MultiState": 7,
    "TrafficSignal-Off": 7,
    "TrafficSignal-Other": 7,
    "TrafficSignal-RedLeftArrow": 7,
    "TrafficSignal-RedRightArrow": 7,
    "TrafficSignal-RedSolid": 7,
    "TrafficSignal-YellowLeftArrow": 7,
    "TrafficSignal-YellowRightArrow": 7,
    "TrafficSignal-YellowSolid": 7,
    "VRUvehicle": 6,
    "VRUvehicle-Bicycle": 0,
    "VRUvehicle-Motorcycle": 0,
    "VRUvehicle-Other": 6,
    "VRUvehicle-StandingScooter": 0,
    "VRUvehicle-Trailer": 6,
    "VRUvehicle-Wheelchair": 0,
    "Vehicle": 6,
    "Vehicle-Bicycle": 0,
    "Vehicle-Bus": 6,
    "Vehicle-DeliveryVan": 6,
    "Vehicle-EgoVehicle-Cab": -1,
    "Vehicle-EgoVehicle-Trailer": -1,
    "Vehicle-Emergency": 8,
    "Vehicle-Equipment": 6,
    "Vehicle-HeavyVehicle": 6,
    "Vehicle-Motorcycle": 0,
    "Vehicle-Other": 6,
    "Vehicle-Passenger": 1,
    "Vehicle-Police": 8,
    "Vehicle-RV": 6,
    "Vehicle-SchoolBus": 6,
    "Vehicle-SemiTruck-Cab": 4,
    "Vehicle-SemiTruck-Trailer": 5,
    "Vehicle-SingleUnitTruck": 6,
    "Vehicle-Trailer": 6,
    "Vehicle-Unibody": 6,
    "WalkSignal": 7,
}
# Coarse class index -> NCore class id (metainfo.json ``mapped_categories``, snake_cased)
VEHICLE_COARSE_ID = 6  # coarse class "vehicle" (incl. VRUvehicle / VRUvehicle-Other / VRUvehicle-Trailer)
COARSE_CLASS_NAMES: Dict[int, str] = {
    0: "bike",
    1: "passenger_car",
    2: "person",
    3: "road_obstruction",
    4: "semi_truck_cab",
    5: "semi_truck_trailer",
    6: "vehicle",
    7: "traffic_sign",
    8: "emergency_vehicle",
}
# The recording truck's own cab / trailer (DontCare in the devkit taxonomy), optionally kept
EGO_CLASS_NAMES: Dict[str, str] = {
    "Vehicle-EgoVehicle-Cab": "ego_cab",
    "Vehicle-EgoVehicle-Trailer": "ego_trailer",
}


def snake_case(label: str) -> str:
    """``SemiTruck-Cab`` -> ``semi_truck_cab``; ``GeneralTrafficSign-School`` -> ``general_traffic_sign_school``."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", label)
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def map_class(class_id: str, taxonomy: str, keep_ego: bool) -> Optional[str]:
    """Map a TruckDrive ``class-id`` to an NCore class id (``None``: drop the object)."""
    if class_id in EGO_CLASS_NAMES:
        return EGO_CLASS_NAMES[class_id] if keep_ego else None
    coarse = LABEL_MAPPING.get(class_id)
    if coarse is None or coarse < 0:
        return None
    if taxonomy == "fine":
        return snake_case(class_id)
    return COARSE_CLASS_NAMES[coarse]


def box_to_bbox3_array(obj: Dict) -> Optional[np.ndarray]:
    """TruckDrive box (velodyne frame; geometric centre, l/w/h, yaw in rad) -> ``BBox3`` array, or ``None``.

    Objects without valid 3D (-1000 / NaN / "nan" placeholders, non-positive size) or farther than
    ``MAX_BOX_RANGE_M`` are rejected.
    """
    try:
        values = [float(obj[k]) for k in ("x", "y", "z", "l", "w", "h", "yaw")]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and v > INVALID_BOX_VALUE for v in values):
        return None
    x, y, z, length, width, height, yaw = values
    if min(length, width, height) <= 0 or math.hypot(x, y) > MAX_BOX_RANGE_M:
        return None
    return np.array([x, y, z, length, width, height, 0.0, 0.0, yaw], dtype=np.float32)


# --- Names / parsing ---------------------------------------------------------------------------


def ncore_sensor_id(frame: str) -> str:
    """TF frame name -> NCore sensor id (``camera_leopard_x`` -> ``camera_x``, ``radar_conti542_x`` -> ``radar_x``)."""
    if frame.startswith("camera_leopard_"):
        return "camera_" + frame[len("camera_leopard_") :]
    if frame.startswith("radar_conti542_"):
        return "radar_" + frame[len("radar_conti542_") :]
    return frame  # lidar_aeva_* / lidar_ouster_*


def parse_member_stem(member: str) -> Tuple[int, int]:
    """``.../<sync_key>_<t_ns>.<ext>`` -> ``(sync_key, t_ns)``."""
    stem = member.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    sync_key, t_ns = stem.split("_")
    return int(sync_key), int(t_ns)


def ns_to_us(t_ns) -> np.ndarray:
    """Scene-relative nanoseconds -> NCore microseconds (``TIME_OFFSET_US`` added), uint64."""
    return (np.asarray(t_ns, dtype=np.int64) // 1000 + TIME_OFFSET_US).astype(np.uint64)


def parse_trajectory(text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse ``gt_trajectory.txt`` -> ``(sync_keys [N], t_ns [N], T_world_aeva [N, 4, 4])`` sorted by time.

    Rows are ``sync_key t_sec x y z qx qy qz qw``. The files carry one or two header lines in different
    variants (``# SYNC_KEY, ...``, ``refined_gt_trajectory t_sec ...``, ``SYNC_KEY, TIMESTAMP, ...``), so every
    line that does not parse as nine numbers is skipped (the devkit's ``loadtxt(skiprows=1)`` fails on these).
    """
    rows: List[List[float]] = []
    for line in text.splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 9:
            continue
        try:
            rows.append([float(p) for p in parts[:9]])
        except ValueError:
            continue
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 4, 4))
    arr = np.asarray(rows, dtype=np.float64)
    arr = arr[np.argsort(arr[:, 1], kind="stable")]
    t_ns = np.rint(arr[:, 1] * 1e9).astype(np.int64)
    keep = np.concatenate([[True], np.diff(t_ns) > 0])
    arr, t_ns = arr[keep], t_ns[keep]
    T = np.tile(np.eye(4), (len(arr), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(arr[:, 5:9]).as_matrix()
    T[:, :3, 3] = arr[:, 2:5]
    return arr[:, 0].astype(np.int64), t_ns, T


def pose_residuals(t_s: np.ndarray, xyz: np.ndarray, half_window: int = POSE_RESIDUAL_HALF_WINDOW) -> np.ndarray:
    """Distance [m] of each position to the quadratic fit (over time, per axis) of its ``half_window`` neighbours
    on either side, itself excluded."""
    n = len(t_s)
    res = np.zeros(n)
    for i in range(n):
        nb = [k for k in range(max(0, i - half_window), min(n, i + half_window + 1)) if k != i]
        pred = [np.polyval(np.polyfit(t_s[nb] - t_s[i], xyz[nb, d], 2), 0.0) for d in range(3)]
        res[i] = float(np.linalg.norm(np.asarray(pred) - xyz[i]))
    return res


def trim_trajectory(t_s: np.ndarray, xyz: np.ndarray, max_residual_m: float) -> Tuple[int, int, float]:
    """``(start, stop, max_residual)``: the pose range left after trimming end poses whose residual (see
    ``pose_residuals``) exceeds ``max_residual_m`` (recomputed after every trim), and the largest residual inside it."""
    lo, hi = 0, len(t_s)
    while hi - lo > MIN_TRAJECTORY_POSES:
        res = pose_residuals(t_s[lo:hi], xyz[lo:hi])
        if res[0] > max_residual_m:
            lo += 1
        elif res[-1] > max_residual_m:
            hi -= 1
        else:
            break
    return lo, hi, float(pose_residuals(t_s[lo:hi], xyz[lo:hi]).max())


def box_time_lag_us(file_lags_us: Sequence[int]) -> int:
    """How far a scene's box geometry time lies before the Aeva timestamp of each box's sync key, from the lags of
    its annotation file-name (camera) timestamps behind those Aeva timestamps.

    The annotations' own ``velodyne2global`` pose is the trajectory pose at the Aeva timestamp, but the geometry is
    earlier. Static boxes (signs, obstructions) of fast scenes hold the Aeva points of their sync key best at Aeva
    - 30..40 ms wherever the file lags are steady: at a steady ~28 ms (most batches; 0-50 % of them at the Aeva time,
    100 % at -30 ms) and equally at a steady ~-1.5 ms (21 scenes of batches 6-10 whose cameras fire with the Aeva:
    0-84 % -> 100 %). These use ``BOX_TIME_LAG_US``, the camera-to-Aeva lag of most batches. In batch 1 the file
    lags cycle through ~-6 / 11 / 27 ms (the names copy out-of-phase cameras) and the boxes fit best at -10..-20 ms
    (-30 ms is worse), so the median file lag (~11 ms) is used there.
    """
    lags = np.asarray(file_lags_us, dtype=np.float64)
    if not len(lags) or np.percentile(lags, 95) - np.percentile(lags, 5) <= FILE_LAG_STEADY_SPREAD_US:
        return BOX_TIME_LAG_US
    return int(np.median(lags))


class TFTree:
    """Static transform tree from ``calib_tf_tree_full.json`` (entries map child points to the parent frame)."""

    def __init__(self, tf_json: Dict) -> None:
        self._graph: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)
        for entry in tf_json.values():
            parent, child = entry["header"]["frame_id"], entry["child_frame_id"]
            t, r = entry["transform"]["translation"], entry["transform"]["rotation"]
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
            T[:3, 3] = [t["x"], t["y"], t["z"]]
            self._graph[child][parent] = T
            self._graph[parent][child] = np.linalg.inv(T)

    @property
    def frames(self) -> List[str]:
        return sorted(self._graph)

    def __contains__(self, frame: str) -> bool:
        return frame in self._graph

    def transform(self, source: str, target: str) -> np.ndarray:
        """4x4 float64 transform mapping ``source``-frame points into the ``target`` frame."""
        queue = deque([(source, np.eye(4))])
        seen = {source}
        while queue:
            node, T = queue.popleft()
            if node == target:
                return T
            for neighbor, T_step in self._graph[node].items():
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, T_step @ T))
        raise KeyError(f"No TF path from {source} to {target}")


def read_points(data: bytes, n_columns: int, dtype) -> np.ndarray:
    """Decode a TruckDrive ``.bin`` point file (row-major ``[N, n_columns]``)."""
    arr = np.frombuffer(data, dtype=dtype)
    if arr.size % n_columns:
        raise ValueError(f"Point buffer of {arr.size} values is not divisible by {n_columns} columns")
    return arr.reshape(-1, n_columns)


def aeva_intensity(reflectivity: np.ndarray) -> np.ndarray:
    """Aeva ``reflectivity`` (positive, heavy-tailed, ~0.2..2e5, median ~10-20) -> [0, 1] via log scaling.

    ``log1p(r) / log1p(1e4)``: median returns land around 0.3, saturation only above 1e4.
    """
    return np.clip(np.log1p(np.maximum(reflectivity, 0.0)) / np.log1p(1.0e4), 0.0, 1.0).astype(np.float32)


# --- Scene access ---------------------------------------------------------------------------

REQUIRED_ZIPS = ("poses.zip", "annotations.zip", "lidar.zip", "camera.zip", "calibrations.zip")


def list_scenes(root_dir: UPath) -> List[str]:
    """Scene folders that carry the zips required for conversion (ego poses, boxes, lidar, cameras)."""
    return sorted(
        p.name
        for p in root_dir.iterdir()
        if p.is_dir() and p.name.startswith("scene_") and all((p / z).exists() for z in REQUIRED_ZIPS)
    )


class SceneArchive:
    """Lazy access to the per-modality zips of one scene."""

    def __init__(self, scene_dir: UPath) -> None:
        self.scene_dir = scene_dir
        self._zips: Dict[str, Optional[zipfile.ZipFile]] = {}

    def zip(self, name: str) -> Optional[zipfile.ZipFile]:
        if name not in self._zips:
            path = self.scene_dir / f"{name}.zip"
            self._zips[name] = zipfile.ZipFile(path.open("rb")) if path.exists() else None
        return self._zips[name]

    def members(self, name: str, prefix: str, suffix: str) -> List[Tuple[int, int, str]]:
        """``(t_ns, sync_key, member)`` of a zip's files below ``prefix`` with ``suffix``, sorted by time."""
        zf = self.zip(name)
        if zf is None:
            return []
        out = []
        for member in zf.namelist():
            if member.startswith(prefix) and member.endswith(suffix):
                sync_key, t_ns = parse_member_stem(member)
                out.append((t_ns, sync_key, member))
        return sorted(out)

    def read(self, name: str, member: str) -> bytes:
        zf = self.zip(name)
        assert zf is not None, f"{name}.zip missing in {self.scene_dir}"
        return zf.read(member)

    def read_json(self, name: str, member: str):
        return json.loads(self.read(name, member))

    def subfolders(self, name: str, prefix: str) -> List[str]:
        """Immediate sub-folder names below ``prefix`` in a zip."""
        zf = self.zip(name)
        if zf is None:
            return []
        names = {
            m[len(prefix) :].split("/", 1)[0] for m in zf.namelist() if m.startswith(prefix) and "/" in m[len(prefix) :]
        }
        return sorted(n for n in names if n)

    def close(self) -> None:
        for zf in self._zips.values():
            if zf is not None:
                zf.close()
        self._zips.clear()


# --- Sensor sets (2.0: the 21 sensors common to batches 21-44) -------------------------------------

# The 11 cameras of every target scene, in TD-R2 order (Leopard names, without the "camera_" prefix)
CAMS11: Tuple[str, ...] = (
    "forward_center_medium",
    "forward_left_narrow",
    "forward_right_narrow",
    "forward_left_wide",
    "forward_right_wide",
    "rearward_left_bottom_medium",
    "rearward_right_bottom_medium",
    "sideward_left_back_wide",
    "sideward_left_front_wide",
    "sideward_right_back_wide",
    "sideward_right_front_wide",
)
# The 4 cameras of the 15-camera batches that the v2 sensor sets never write
CAMS15_EXTRA: Tuple[str, ...] = (
    "forward_left_medium",
    "forward_right_medium",
    "rearward_left_top_medium",
    "rearward_right_top_medium",
)
# The 7 Aeva units (NCore ids == TF frames), in TD-R2 order
AEVA7: Tuple[str, ...] = (
    "lidar_aeva_forward_center_wide",
    "lidar_aeva_forward_left_narrow",
    "lidar_aeva_forward_right_narrow",
    "lidar_aeva_rearward_left_narrow",
    "lidar_aeva_rearward_right_narrow",
    "lidar_aeva_sideward_left_wide",
    "lidar_aeva_sideward_right_wide",
)
# The 3 Ouster units of batches 21-44 (raw sweeps; batches 2-18 store 3 ms packets), NCore ids == TF frames
OUSTER3: Tuple[str, ...] = (
    "lidar_ouster_forward_center",
    "lidar_ouster_sideward_left",
    "lidar_ouster_sideward_right",
)
SENSOR_SETS: Dict[str, Optional[Tuple[str, ...]]] = {
    "all": None,  # every camera, Aeva unit, Ouster sweep and radar found (no coverage rule)
    "cams11_aeva7": tuple(f"camera_{n}" for n in CAMS11) + AEVA7,
    # the 2.0 production set (round-1 review M3): 11 cameras, 7 Aeva, 3 Ouster; no radar, no extra cameras
    "cams11_aeva7_ouster3": tuple(f"camera_{n}" for n in CAMS11) + AEVA7 + OUSTER3,
}
OUSTER_SWEEP_PERIOD_US = 100_000  # 10 Hz rotation: the Ouster coverage is counted at this period
OUSTER_PACKET_MAX_PERIOD_US = 20_000  # files closer than this are 3 ms packets, not sweeps
# Shift added to an Ouster unit's per-point times (file timestamp + rel_time) where truckdrive-timing-check
# --mode ouster finds the unit's time base off; unit -> shift, or unit -> {batch: shift}. Empty: on the 103 selected
# scenes (2026-11-05; 3 runs: 3 / 5 / all clips >= 10 m/s per batch) the best shift is 0 or +10 ms in every
# unit-batch cell, except sideward_left batch 38 in the 5-clip run (+30 ms, contrast 0.845), which is 0 ms with all
# 15 clips; no cell is near one sweep (-100 ms). The contrast criterion misses (0.80-0.85) in 1-2 cells per run.
# Accepted as is by the user on 2026-11-05 (round-1 review M3 c). Clips that fail the per-clip check are skipped
# (OUSTER_TIME_SCENES), never shifted (user decision D1, 2026-11-06).
OUSTER_TIME_SHIFT_US: Dict[str, Any] = {}
# Named waivers of the per-clip Ouster time-base check (round-2 review R2-M3). A unit that is not measured FAILs its
# batch cell and its clip unless waived here: (unit, batch) -> reason, and (clip, unit) -> reason. User decision
# 2026-11-06 (R2-M3 option 3, then 1): with the labelled ego boxes (--raw-root; run
# _td_ego_all2_merged_20261106_061500, every Aeva frame at >= 5 m/s) all 27 unit x batch cells of the 101 selected
# scenes are measured and PASS, so no cell needs a waiver, and the clip-units the check cannot measure (too few vertical
# surfaces facing along track, mostly left of the highway, or a truck below 5 m/s) are waived on their cell. 70 clips
# PASS, the 30 below have unmeasured units, 1 FAILs (OUSTER_TIME_SCENES).
OUSTER_BATCH_WAIVERS: Dict[Tuple[str, int], str] = {}
_OUSTER_UNMEASURED: Dict[str, Tuple[Tuple[str, ...], str]] = {  # clip -> (units not measured, usable instants)
    "scene_28_2": (("sideward_left",), "1 usable of 193 instants"),
    "scene_28_3": (("sideward_left",), "0 usable of 193 instants"),
    "scene_28_6": (("sideward_left",), "0 usable of 193 instants"),
    "scene_28_15": (("sideward_left",), "0 usable of 193 instants"),
    "scene_28_18": (("sideward_left", "sideward_right"), "sideward_left 0, sideward_right 2 usable of 193 instants"),
    "scene_28_21": (("sideward_left",), "1 usable of 193 instants"),
    "scene_35_3": (("sideward_left",), "0 usable of 193 instants"),
    "scene_35_4": (("sideward_left",), "0 usable of 193 instants"),
    "scene_35_5": (("sideward_left",), "0 usable of 193 instants"),
    "scene_35_20": (("sideward_left",), "0 usable of 193 instants"),
    "scene_35_23": (("sideward_left",), "0 usable of 193 instants"),
    "scene_35_26": (("sideward_left",), "0 usable of 193 instants"),
    "scene_35_31": (("sideward_left",), "0 usable of 193 instants"),
    "scene_36_5": (("sideward_left", "sideward_right"), "sideward_left 0, sideward_right 0 usable of 139 instants"),
    "scene_36_33": (("sideward_left",), "0 usable of 109 instants"),
    "scene_38_2": (("sideward_left",), "0 usable of 193 instants"),
    "scene_38_7": (("sideward_left",), "0 usable of 193 instants"),
    "scene_38_14": (("sideward_left",), "0 usable of 193 instants"),
    "scene_38_61": (("sideward_left",), "0 usable of 193 instants"),
    "scene_40_2": (("sideward_left",), "0 usable of 193 instants"),
    "scene_40_9": (("sideward_left",), "0 usable of 193 instants"),
    "scene_40_26": (("sideward_left",), "0 usable of 193 instants"),
    "scene_42_12": (("sideward_left",), "0 usable of 14 instants"),
    "scene_44_21": (("forward_center", "sideward_left", "sideward_right"), "no Aeva frame at >= 5 m/s"),
    "scene_44_23": (("forward_center",), "1 usable of 15 instants"),
    "scene_44_28": (("forward_center", "sideward_left", "sideward_right"), "no Aeva frame at >= 5 m/s"),
    "scene_44_38": (("forward_center", "sideward_left", "sideward_right"), "no Aeva frame at >= 5 m/s"),
    "scene_44_48": (("forward_center",), "0 usable of 10 instants"),
    "scene_44_50": (("forward_center", "sideward_left", "sideward_right"), "no Aeva frame at >= 5 m/s"),
    "scene_44_53": (("forward_center", "sideward_left", "sideward_right"), "no Aeva frame at >= 5 m/s"),
}
OUSTER_CLIP_WAIVERS: Dict[Tuple[str, str], str] = {
    (clip, f"lidar_ouster_{unit}"): f"not measured per clip ({why}); its unit x batch cell is measured and PASSes "
    "(user decision 2026-11-06)"
    for clip, (units, why) in _OUSTER_UNMEASURED.items()
    for unit in units
}
# Ego labels the depth / occupancy export removes self-returns with (round-1 review M4)
MIN_EGO_LABEL_SHARE = 0.95
# Scenes the v2 sensor sets skip for their labels (reason bad_labels): scene_41_3 by user decision of 2026-11-05. The
# label-sanity rule of the round-2 review R2-M4 (a track within 50 m whose box floor lies more than 1.5 m below the road
# and holds no LiDAR point; truckdrive-inventory) is reported, not applied: it flags 18 of the 101 selected scenes,
# mostly vehicles on a lower road beside or under the elevated road the truck drives on (user decision 2026-11-06,
# option 1; the validator's cuboid_floor_vs_road judges every box against the ground around it). scene -> evidence
EXCLUDED_SCENES: Dict[str, str] = {
    "scene_41_3": "8 vehicle tracks labelled 6.5-7 m below the road with no LiDAR points (cuboid_floor_vs_road -6.5 m); "
    "the old clip has the same boxes",
}
# Scenes the v2 sensor sets skip because the per-clip Ouster time-base check (truckdrive-timing-check --mode ouster
# --raw-root) FAILs them (reason ouster_time; not shifted, decision D1; user decision 2026-11-06: skip the clips that
# still FAIL with the labelled ego boxes, run _td_ego_all2_merged_20261106_061500): scene -> evidence
OUSTER_TIME_SCENES: Dict[str, str] = {
    "scene_28_9": "sideward_left FAILs the per-clip check: r(-100 ms) 0.3747 < r(0) 0.4176 over 94 usable instants "
    "(30-94 returns each, mean 50; best -150 ms with contrast 0.987, a flat curve); no ego return to drop",
}


def scene_exclusion(scene: str) -> Optional[Tuple[str, str]]:
    """``(reason, evidence)`` of a scene the v2 sensor sets skip by name (``bad_labels``, ``ouster_time``), else None"""
    if scene in EXCLUDED_SCENES:
        return "bad_labels", EXCLUDED_SCENES[scene]
    if scene in OUSTER_TIME_SCENES:
        return "ouster_time", OUSTER_TIME_SCENES[scene]
    return None


DEFAULT_MIN_SENSOR_COVERAGE = 0.95
KNOWN_CAMERA_PERIODS_US = (66_667, 100_000, 200_000)  # sanity only (warning)
AEVA_MIN_RANGE_M = 1.0  # returns closer than this (self returns of the truck) are dropped

# Object classes that do not move (validator static_object_drift), coarse taxonomy
STATIC_CLASSES: Tuple[str, ...] = ("road_obstruction", "traffic_sign")


@dataclass(frozen=True)
class SensorCoverage:
    """Frames of a sensor in the sequence interval against the frames expected at its period"""

    sensor_id: str
    kept: Optional[int]  # None when not measured at this stage
    expected: int
    period_us: int
    # "" | "no_tf" | "no_calib" | "no_images" | "no_returns" | "no_sweeps" | "packets" | "not_measured"
    reason: str = ""

    @property
    def value(self) -> Optional[float]:
        if self.reason in ("no_tf", "no_calib", "no_images", "no_returns", "no_sweeps", "packets"):
            return 0.0
        if self.kept is None or self.expected <= 0:
            return None
        return min(1.0, self.kept / self.expected)

    def to_meta(self, threshold: Optional[float] = None) -> Dict[str, Any]:
        value = self.value
        out: Dict[str, Any] = {
            "kept": self.kept,
            "expected": self.expected,
            "period_us": self.period_us,
            "value": None if value is None else round(value, 4),
        }
        if threshold is not None:
            out["threshold"] = threshold
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass(frozen=True)
class SensorSelection:
    sensors: Tuple[str, ...]  # ids to write
    cameras: Tuple[str, ...]  # camera ids to write
    aeva: Tuple[str, ...]  # Aeva ids to write
    dropped: Tuple[str, ...]  # found in the source, not written
    coverage: Dict[str, SensorCoverage]
    threshold: float
    ouster: Tuple[str, ...] = ()  # Ouster ids to write

    @property
    def failing(self) -> Tuple[str, ...]:
        """Selected sensors below the threshold; a sensor without frames to expect fails too (only a coverage that
        is not measured yet, ``not_measured``, passes)"""
        out = []
        for sensor_id in self.sensors:
            c = self.coverage.get(sensor_id)
            value = c.value if c is not None else 0.0
            if value is None:
                if c is not None and c.reason != "not_measured" and self.threshold > 0:
                    out.append(sensor_id)
            elif value < self.threshold:
                out.append(sensor_id)
        return tuple(out)

    @property
    def complete(self) -> bool:
        return not self.failing


def camera_frames_in_interval(
    ts_us: np.ndarray, interval: HalfClosedInterval, readout_us: int = CAMERA_READOUT_US
) -> Tuple[List[Tuple[int, Tuple[int, int]]], FrameAccounting]:
    """(index, (start, end)) of the camera frames the converter writes (unique increasing file timestamps, readout
    window inside the interval, strictly after the previous frame) and their frame accounting (COM-R11)."""
    ts = np.asarray(ts_us, dtype=np.int64)
    accounting = FrameAccounting(source_frames=len(ts), window="label_window")
    frames: List[Tuple[int, Tuple[int, int]]] = []
    last: Optional[Tuple[int, int]] = None
    order = np.argsort(ts, kind="stable")
    previous: Optional[int] = None
    for idx in order.tolist():
        t = int(ts[idx])
        window = (t, t + readout_us)
        if window[0] not in interval or window[1] not in interval:
            accounting.drop("outside_window")
            continue
        if previous is not None and t == previous:
            accounting.drop("repeated_timestamp")
            continue
        previous = t
        if last is not None and not (window[0] > last[0] and window[1] > last[1]):
            accounting.drop("non_increasing_timestamp")
            continue
        frames.append((idx, window))
        accounting.keep()
        last = window
    return frames, accounting


def nominal_period_us(per_sensor_timestamps_us: Sequence[np.ndarray]) -> int:
    """Median over sensors of each sensor's median positive timestamp spacing (sensors with < 3 timestamps
    ignored); 0 without any"""
    medians = []
    for ts in per_sensor_timestamps_us:
        t = np.unique(np.asarray(ts, dtype=np.int64))
        if len(t) >= 3:
            medians.append(float(np.median(np.diff(t))))
    return int(round(float(np.median(medians)))) if medians else 0


def expected_frames(interval: HalfClosedInterval, period_us: int, readout_us: int = 0) -> int:
    """floor((end - readout - start) / period + 0.01) + 1: the most frames at that period whose whole readout fits"""
    if period_us <= 0:
        return 0
    span = int(interval.end) - readout_us - int(interval.start)
    if span < 0:
        return 0
    return int(math.floor(span / period_us + 0.01)) + 1


def aeva_unit_frames(
    archive: "SceneArchive", tf: "TFTree", interval: HalfClosedInterval, *, exact: bool
) -> Tuple[Dict[str, Optional[int]], int, int]:
    """(frames per Aeva unit with >= 1 return beyond AEVA_MIN_RANGE_M in its own frame, joint-cloud files in the
    interval, T_aeva). ``exact=False`` reads only the zip listing and returns None per unit."""
    members = archive.members("lidar", f"{AEVA_DIR}/", ".bin")
    ts_all = ns_to_us([m[0] for m in members]) if members else np.zeros(0, dtype=np.uint64)
    period = nominal_period_us([ts_all])
    inside = [m for m, t in zip(members, ts_all.tolist()) if int(t) in interval]
    counts: Dict[str, Optional[int]] = {u: None for u in AEVA7}
    if exact:
        counts = {u: 0 for u in AEVA7}
        frames = {sid: frame for sid, frame in AEVA_SENSOR_FRAMES.items() if frame in tf}
        T_unit = {frame: tf.transform(AEVA_REFERENCE_FRAME, frame) for frame in frames.values()}
        for _, _, member in inside:
            cloud = read_points(archive.read("lidar", member), AEVA_N_COLUMNS, np.float64)
            sensor_column = cloud[:, AEVA_COL["sensor_id"]].astype(np.int64)
            for sid, frame in frames.items():
                pts = cloud[sensor_column == sid, :3]
                if not len(pts):
                    continue
                T = T_unit[frame]
                xyz = pts @ T[:3, :3].T + T[:3, 3]
                if bool((np.linalg.norm(xyz, axis=1) > AEVA_MIN_RANGE_M).any()):
                    counts[frame] = (counts[frame] or 0) + 1
    return counts, len(inside), period


def ouster_unit_coverage(
    unit: str, file_ts_us: Sequence[int], interval: HalfClosedInterval, in_tf: bool
) -> SensorCoverage:
    """Pre-write coverage of an Ouster unit from its file listing: sweeps (files about OUSTER_SWEEP_PERIOD_US apart)
    in the interval against the frames expected at OUSTER_SWEEP_PERIOD_US; 3 ms packet files count as 0 (``packets``).
    An upper bound: the converter counts the full sweeps it writes (the >= 20 ms span rule) at the post-check."""
    expected = expected_frames(interval, OUSTER_SWEEP_PERIOD_US)
    if not in_tf:
        return SensorCoverage(unit, 0, expected, OUSTER_SWEEP_PERIOD_US, "no_tf")
    ts = np.asarray(file_ts_us, dtype=np.int64)
    if not len(ts):
        return SensorCoverage(unit, 0, expected, OUSTER_SWEEP_PERIOD_US, "no_sweeps")
    if nominal_period_us([ts]) < OUSTER_PACKET_MAX_PERIOD_US:
        return SensorCoverage(unit, 0, expected, OUSTER_SWEEP_PERIOD_US, "packets")
    inside = int(sum(1 for t in ts.tolist() if int(t) in interval))
    return SensorCoverage(unit, inside, expected, OUSTER_SWEEP_PERIOD_US)


def ouster_time_shift_us(unit: str, batch: int) -> int:
    """OUSTER_TIME_SHIFT_US entry of a unit (per batch where it varies), 0 if none"""
    entry = OUSTER_TIME_SHIFT_US.get(unit, 0)
    if isinstance(entry, Mapping):
        return int(entry.get(int(batch), entry.get(str(batch), 0)))
    return int(entry)


def select_sensors(
    cameras: Mapping[str, SensorCoverage],
    aeva: Mapping[str, SensorCoverage],
    found: Sequence[str],
    sensor_set: str,
    threshold: float,
    ouster: Optional[Mapping[str, SensorCoverage]] = None,
) -> SensorSelection:
    """The sensors to write and their coverage; ``found`` = every sensor id present in the source"""
    wanted = SENSOR_SETS[sensor_set]
    coverage: Dict[str, SensorCoverage] = {**dict(cameras), **dict(aeva), **dict(ouster or {})}
    if wanted is None:
        sensors = tuple(found)
        return SensorSelection(
            sensors=sensors,
            cameras=tuple(s for s in sensors if s.startswith("camera_")),
            aeva=tuple(s for s in sensors if s.startswith("lidar_aeva_")),
            dropped=(),
            coverage=coverage,
            threshold=0.0,
        )
    return SensorSelection(
        sensors=tuple(wanted),
        cameras=tuple(s for s in wanted if s.startswith("camera_")),
        aeva=tuple(s for s in wanted if s.startswith("lidar_aeva_")),
        dropped=tuple(s for s in found if s not in wanted),
        coverage=coverage,
        threshold=threshold,
        ouster=tuple(s for s in wanted if s.startswith("lidar_ouster_")),
    )


def base_link_anchor(tf: "TFTree") -> Tuple[np.ndarray, np.ndarray]:
    """(``base_link`` origin in RIG_FRAME [3], its rotation against RIG_FRAME as xyz Euler deg); KeyError without
    ``base_link``"""
    if "base_link" not in tf:
        raise KeyError("no base_link frame in the TF tree")
    T = tf.transform("base_link", RIG_FRAME)
    return T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)


def chassis_hash(tf: "TFTree") -> str:
    """sha1[:8] of vehicle->cab, cab->velodyne, vehicle->base_link (1 mm, 1e-4 quaternion, w >= 0); QA only"""
    parts = []
    for child, parent in (("cab", "vehicle"), ("velodyne", "cab"), ("base_link", "vehicle")):
        if child not in tf or parent not in tf:
            parts.append("none")
            continue
        try:
            T = tf.transform(child, parent)
        except KeyError:
            parts.append("none")
            continue
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        if q[3] < 0:
            q = -q
        parts.append(",".join(f"{v:.3f}" for v in T[:3, 3]) + ";" + ",".join(f"{v:.4f}" for v in q))
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:8]


def rig_origin_for_scene(
    tf: "TFTree", batch: int, config: Mapping[str, Any], config_sha256: Optional[str] = None
) -> "RigOrigin":
    """COM-R7 per-scene origin: ``base_link`` x, y, z in RIG_FRAME minus the axle height (per batch if listed),
    RIG_FRAME axes kept (the ``base_link`` rotation is recorded, not applied). KeyError without ``base_link``."""
    from tools.data_converter.converter_utils import RigOrigin

    origin, rotation_deg = base_link_anchor(tf)
    by_batch = {int(k): float(v) for k, v in (config.get("axle_height_m_by_batch") or {}).items()}
    axle = by_batch.get(int(batch), float(config["axle_height_m"]))
    offset = (float(origin[0]), float(origin[1]), float(origin[2]) - axle)
    return RigOrigin.from_offset(
        offset,
        source_frame=str(config.get("source_frame", "truckdrive:velodyne")),
        definition=str(config.get("definition", "road plane below the TF base_link (rear axle); velodyne axes kept")),
        method="tf_frame_on_road",
        extra={
            "tf_frame": "base_link",
            "tf_base_link_in_source_m": [float(v) for v in origin],
            "tf_base_link_rotation_deg": [round(float(v), 4) for v in rotation_deg],
            "axle_height_m": axle,
            "axle_height_source": "batch" if int(batch) in by_batch else "dataset",
            "batch": int(batch),
            "chassis_hash": chassis_hash(tf),
        },
        config_file_sha256=config_sha256,
    )


# --- Invalid-pixel masks (black borders of the provider's undistortion) ----------------------------

MASK_NAME_INVALID = "invalid"
MASK_FRAMES = 16
MASK_BLACK_MAX = 10
MASK_DILATE_PX = 4
MASK_EXPECTED_SHARE: Dict[str, Tuple[float, float]] = {
    "wide": (0.145, 0.185),
    "medium": (0.045, 0.065),
    "narrow": (0.008, 0.016),
}


def camera_kind(name: str) -> str:
    """ "wide" | "medium" | "narrow" by the camera name's suffix"""
    for kind in ("wide", "medium", "narrow"):
        if name.endswith(kind):
            return kind
    raise ValueError(f"camera {name}: no wide / medium / narrow suffix")


def border_caps(black: np.ndarray) -> np.ndarray:
    """[H, W] bool -> [H, W] bool: the leading True runs per column from the top and the bottom row, and per row
    from the left and the right column; interior black pixels never enter"""
    b = np.asarray(black, dtype=bool)

    def leading(a: np.ndarray, axis: int) -> np.ndarray:
        return np.logical_and.accumulate(a, axis=axis)

    caps = leading(b, 0) | np.flip(leading(np.flip(b, 0), 0), 0)
    caps |= leading(b, 1) | np.flip(leading(np.flip(b, 1), 1), 1)
    return caps


def black_border_mask(
    max_channel: np.ndarray, black_max: int = MASK_BLACK_MAX, dilate_px: int = MASK_DILATE_PX
) -> np.ndarray:
    """max_channel [K, H, W] uint8 (per-pixel max over RGB of K frames) -> [H, W] bool, True = no image content:
    the border caps of the pixels black in every frame, dilated by ``dilate_px``"""
    from scipy import ndimage

    caps = border_caps((np.asarray(max_channel) <= black_max).all(axis=0))
    if dilate_px > 0 and caps.any():
        caps = ndimage.binary_dilation(caps, iterations=dilate_px)
    return caps


def mask_image(mask: np.ndarray) -> "Image.Image":
    """[H, W] bool -> PIL mode "L", 255 where True"""
    from PIL import Image

    return Image.fromarray(np.where(np.asarray(mask, dtype=bool), 255, 0).astype(np.uint8), mode="L")


# --- Labels -------------------------------------------------------------------------------------

EGO_CLASSES = frozenset(EGO_CLASS_NAMES.values())  # track id == class id
# Fixed box around the recording truck's own cab and trailer in the velodyne frame (min / max corners [m]), from the
# labelled ego tracks of the 101 selected scenes (inventory 2026-11-05, per-scene median boxes: ego_cab x -4.59..7.24,
# y -1.63..1.92, z -3.11..0.84; ego_trailer x -19.63..0.02, y -1.82..2.05, z -3.29..1.07), padded by 0.5 m in x, to
# |y| <= 2.8 m (about 3 deg of trailer swing at its rear end; the median |trailer yaw| is 0.3 deg) and by 0.3 / 0.5 m
# in z. Returns inside it are the truck itself; the Ouster time-base check ignores them (the old clips hold no ego
# tracks, and self-returns move with the rig, which pulls the best time shift toward positive values).
EGO_RIG_BOX_VELODYNE: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = (
    (-20.2, -2.8, -3.6),
    (7.8, 2.8, 1.6),
)
UNKNOWN_VEHICLE_CLASS = "unknown_vehicle"
TEMPLATE_DIMS_TOL_M = 0.005

# Box geometry time behind the Aeva timestamp per batch, where truckdrive-timing-check shows another lag than
# BOX_TIME_LAG_US (median eps beyond +-5 ms over >= 3 clips, IQR <= 5 ms). Empty: on 3 old clips of each of the 21
# batches of the 443 candidates (2026-11-05) every batch median lies within -0.9..+4.5 ms (all clips: median +0.4 ms,
# p10 / p90 -0.4 / +2.1 ms).
BOX_TIME_LAG_US_BY_BATCH: Dict[int, int] = {}

AEVA_SNAPSHOT_VERIFICATION: Dict[str, Any] = {
    "method": "sign-plate along-track position vs aeva_time_offset_us (truckdrive-timing-check)",
    "scenes": ["scene_6_62", "3 old clips per batch of the 443 candidates (63 clips, 21 batches, 2026-11-05)"],
    "median_slope_m_s": -0.43,
    "batch_median_abs_slope_m_s_max": 0.47,
    "batch_median_plate_thickness_m": [0.25, 0.49],
    "plate_thickness_m": 0.42,
    "across_frame_plate_std_m": 0.18,
    "date": "2026-11-03",
}

BoxFrames = List[Tuple[int, List[Tuple[Dict[str, Any], str, np.ndarray]]]]


def dedupe_ego_boxes(box_frames: BoxFrames) -> Tuple[BoxFrames, Dict[str, int]]:
    """At most one box per ego class per annotation file: the one nearest the class's median centre over the
    scene; returns the frames and the dropped counts per class"""
    centres: Dict[str, List[np.ndarray]] = defaultdict(list)
    for _, boxes in box_frames:
        for _, class_id, bbox in boxes:
            if class_id in EGO_CLASSES:
                centres[class_id].append(np.asarray(bbox[:3], dtype=np.float64))
    median = {c: np.median(np.stack(v), axis=0) for c, v in centres.items()}
    dropped: Dict[str, int] = {c: 0 for c in median}
    out: BoxFrames = []
    for ts, boxes in box_frames:
        kept: List[Tuple[Dict[str, Any], str, np.ndarray]] = []
        best: Dict[str, Tuple[float, Tuple[Dict[str, Any], str, np.ndarray]]] = {}
        for box in boxes:
            class_id = box[1]
            if class_id not in EGO_CLASSES:
                kept.append(box)
                continue
            d = float(np.linalg.norm(np.asarray(box[2][:3], dtype=np.float64) - median[class_id]))
            if class_id in best:
                dropped[class_id] += 1
                if d >= best[class_id][0]:
                    continue
            best[class_id] = (d, box)
        out.append((ts, kept + [b for _, b in best.values()]))
    return out, dropped


def load_template_dims(path: UPath) -> Dict[str, FrozenSet[Tuple[float, float, float]]]:
    """``template_dims.tsv`` (header ``class_id  l  w  h ...``) -> raw class-id -> dims rounded to 1 cm"""
    table: Dict[str, set] = defaultdict(set)
    if not path.exists():
        return {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#") or line.startswith("class_id"):
            continue
        parts = line.split("\t")
        table[parts[0]].add(tuple(round(float(v), 2) for v in parts[1:4]))
    return {k: frozenset(v) for k, v in table.items()}


def matches_template(
    raw_class: str, lwh: Sequence[float], table: Mapping[str, FrozenSet[Tuple[float, float, float]]],
    tol_m: float = TEMPLATE_DIMS_TOL_M,
) -> bool:  # fmt: skip
    """Whether a box of ``raw_class`` has template dims (within ``tol_m`` per side)"""
    return any(all(abs(float(a) - float(b)) <= tol_m for a, b in zip(lwh, dims)) for dims in table.get(raw_class, ()))


def box_time_lag_for_scene(file_lags_us: Sequence[int], batch: int) -> Tuple[int, str]:
    """(lag, source): the batch table ("batch_table"), else ``box_time_lag_us`` ("default" / "file_lag_median")"""
    if int(batch) in BOX_TIME_LAG_US_BY_BATCH:
        return BOX_TIME_LAG_US_BY_BATCH[int(batch)], "batch_table"
    lag = box_time_lag_us(file_lags_us)
    return lag, "default" if lag == BOX_TIME_LAG_US else "file_lag_median"


# --- Skip records / done markers -----------------------------------------------------------------

DONE_DIR = "_done"
STAGING_DIR = ".staging"
SKIP_REASONS = (
    "sensor_coverage",
    "sensor_set_mismatch",
    "no_base_link",
    "pose_residual",
    "short_labelled_run",
    "ego_labels_incomplete",
    "bad_labels",
    "ouster_time",
)


class SceneSkipped(Exception):
    """A scene that is deliberately not converted (recorded in a done marker, the run continues)"""

    def __init__(
        self,
        scene: str,
        reason: str,
        *,
        coverage: Optional[Mapping[str, SensorCoverage]] = None,
        threshold: Optional[float] = None,
        details: Any = None,
        stage: str = "pre_check",
    ) -> None:
        super().__init__(f"{scene}: skipped ({reason}) {details or ''}".strip())
        self.scene = scene
        self.reason = reason
        self.coverage = dict(coverage or {})
        self.threshold = threshold
        self.details = details
        self.stage = stage
        self.removed_clip = False  # an existing (stale) clip of the scene was removed

    def missing(self, prefix: str) -> List[str]:
        out = []
        for sensor_id, c in self.coverage.items():
            value = c.value
            if sensor_id.startswith(prefix) and value is not None and self.threshold is not None:
                if value < self.threshold:
                    out.append(sensor_id)
        return out

    def to_meta(self) -> Dict[str, Any]:
        return {
            "reason": self.reason,
            "stage": self.stage,
            "threshold": self.threshold,
            "missing_cameras": self.missing("camera_"),
            "missing_lidars": self.missing("lidar_"),
            "coverage": {k: c.to_meta() for k, c in self.coverage.items()},
            "details": self.details,
            **({"removed_clip": True} if self.removed_clip else {}),
        }


def write_done_marker(
    output_dir: UPath, scene: str, produced: Sequence[str], skip: Optional[SceneSkipped], extra: Mapping[str, Any]
) -> UPath:
    """``<out>/_done/<scene>.json`` (COM-R22 marker): produced sequences, the skip record, ``extra`` keys"""
    import datetime

    done = output_dir / DONE_DIR
    done.mkdir(parents=True, exist_ok=True)
    batch = scene.split("_")[1] if scene.count("_") >= 2 else None
    payload = {
        "source_id": scene,
        "produced": list(produced),
        "batch": int(batch) if batch is not None and batch.isdigit() else None,
        "skipped": None if skip is None else skip.to_meta(),
        **dict(extra),
        "time_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path = done / f"{scene}.json"
    tmp = done / f".{scene}.json.tmp"
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    tmp.rename(path)
    return path


def read_done_markers(output_dir: UPath) -> List[Dict[str, Any]]:
    done = output_dir / DONE_DIR
    if not done.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(done.iterdir()) if p.name.endswith(".json")]


def coverage_text(coverage: Mapping[str, Mapping[str, Any]], sensors: Sequence[str]) -> str:
    """``id=value`` (3 decimals, ``na`` when not measured) for the given sensors, comma-joined"""
    out = []
    for sensor_id in sensors:
        value = (coverage.get(sensor_id) or {}).get("value")
        out.append(f"{sensor_id}={'na' if value is None else f'{float(value):.3f}'}")
    return ",".join(out)


SKIPPED_TSV_COLUMNS = ("scene", "batch", "reason", "missing_cameras", "missing_lidars", "coverage", "details")


def write_skipped_tsv(output_dir: UPath, sensors: Sequence[str] = SENSOR_SETS["cams11_aeva7_ouster3"] or ()) -> UPath:
    """``<out>/skipped_scenes.tsv`` from the markers with ``produced == []`` (tmp file, then rename)"""
    rows: List[str] = ["\t".join(SKIPPED_TSV_COLUMNS)]
    for marker in read_done_markers(output_dir):
        if marker.get("produced"):
            continue
        skip = marker.get("skipped") or {}
        rows.append(
            "\t".join(
                str(v)
                for v in (
                    marker.get("source_id"),
                    marker.get("batch"),
                    skip.get("reason"),
                    ",".join(skip.get("missing_cameras") or []),
                    ",".join(skip.get("missing_lidars") or []),
                    coverage_text(skip.get("coverage") or {}, sensors),
                    json.dumps(skip.get("details")) if skip.get("details") is not None else "",
                )
            )
        )
    path = output_dir / "skipped_scenes.tsv"
    tmp = output_dir / f".skipped_scenes.tsv.{os.getpid()}.tmp"  # parallel scene processes rewrite it
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(rows) + "\n")
    tmp.rename(path)
    return path
