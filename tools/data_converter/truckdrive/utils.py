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

import json
import math
import re
import zipfile

from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath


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
