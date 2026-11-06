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

- ``lidar/poses.json`` is a *vehicle* pose (x right, y forward, z up; origin ~0.3 m above the road),
  not the Pandar64 pose.
- Camera timestamps are locked to the Pandar64 sweep (``TriggerModel``); some sequences fill a missing
  capture with a byte-identical copy of the next one, timestamp included (``assign_camera_captures``
  stores one frame per distinct image).
- Lidar points (both sensors) are in the sequence-local world frame, already motion-compensated
  with per-point poses (column ``t`` holds each point's time).
- The static sensor calibration is not part of the dataset download but of the devkit
  (``docs/static_extrinsic_calibration.yaml``); its values are reproduced below. Each entry maps
  points from the Pandar64 ("main_pandar64") frame into the sensor frame.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import pickle

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from PIL import Image
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, is_within_3d_bboxes
from tools.data_converter.converter_utils import FrameAccounting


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


# Static object classes (the validator's static_object_drift check)
STATIC_CLASSES: Tuple[str, ...] = (
    "cones",
    "construction_signs",
    "pylons",
    "road_barriers",
    "signs",
    "temporary_construction_barriers",
)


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
    """Legacy camera frame selection (``--camera-repeats legacy``): timestamps + poses, repeats dropped.

    Keeps a frame only if its timestamp is strictly greater than the last kept one, assuming a repeated
    timestamp means a repeated image; no image is compared. ``assign_camera_captures`` (policy ``auto``)
    replaces it: it groups identical images and recovers stale timestamps.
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


def estimate_T_pose_sensor_with_spread(
    T_world_pose: np.ndarray,
    pose_timestamps_us: np.ndarray,
    T_world_sensor: np.ndarray,
    sensor_timestamps_us: np.ndarray,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """``estimate_T_pose_sensor`` plus the fit spread: the largest translation [m] and rotation [deg] deviation of
    the per-capture estimates from the mean. ``None`` if no sample is inside the pose time range."""
    from ncore.impl.common.transformations import PoseInterpolator, se3_inverse
    from tools.data_converter.converter_utils import static_pose_mean

    inside = (sensor_timestamps_us >= pose_timestamps_us[0]) & (sensor_timestamps_us <= pose_timestamps_us[-1])
    if not inside.any():
        return None
    interpolator = PoseInterpolator(T_world_pose, pose_timestamps_us)
    T_world_pose_at = interpolator.interpolate_to_timestamps(sensor_timestamps_us[inside], dtype=np.float64)
    T_pose_sensor = se3_inverse(T_world_pose_at, unbatch=False) @ T_world_sensor[inside]
    mean = static_pose_mean(T_pose_sensor)
    dt = float(np.linalg.norm(T_pose_sensor[:, :3, 3] - mean[:3, 3], axis=1).max())
    R = np.einsum("ji,njk->nik", mean[:3, :3], T_pose_sensor[:, :3, :3])
    dr = float(np.degrees(Rotation.from_matrix(R).magnitude()).max())
    return mean, dt, dr


# --- Camera captures (one stored frame per distinct image) -----------------------------


@dataclass(frozen=True)
class CameraFrameRecord:
    """One source frame of a PandaSet camera"""

    source_index: int  # NN of NN.jpg
    timestamp_us: int  # seconds_to_us(timestamps.json[NN])
    md5: str  # MD5 of the JPEG bytes
    T_world_camera: np.ndarray  # [4, 4] float64, poses.json[NN]


@dataclass(frozen=True)
class CameraCapture:
    """One stored camera frame: a distinct image and the source frames that carry it"""

    source_indices: Tuple[int, ...]  # ascending; [0] is written as pandaset_frame_index (legacy meaning)
    timestamp_us: int
    timestamp_source: str  # "pandaset" | "recovered_trigger"
    pose_index: Optional[int]  # member whose pose may feed the extrinsics, else None


@dataclass(frozen=True)
class TriggerModel:
    """Camera trigger relative to the Pandar64 frame times: a camera frame of sweep k is at ``t_L[k] + offset_us``"""

    offset_us: int  # camera time minus t_L of its sweep, in (-period, 0]
    period_us: int  # median diff(t_L)
    on_grid_share: float  # over unique timestamps
    residual_max_us: int  # over on-grid timestamps
    ok: bool
    tolerance_us: int = 2000

    def sweep_of(self, t_us: int, lidar_frame_ts_us: np.ndarray) -> int:
        """Index k of the sweep whose trigger time ``t_L[k] + offset_us`` is nearest to ``t_us``"""
        return int(np.argmin(np.abs(int(t_us) - (np.asarray(lidar_frame_ts_us, dtype=np.int64) + self.offset_us))))

    def to_meta(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "offset_us": self.offset_us,
            "period_us": self.period_us,
            "on_grid_share": round(self.on_grid_share, 4),
            "residual_max_us": self.residual_max_us,
            "tolerance_us": self.tolerance_us,
        }


def read_camera_frames(seq_dir: UPath, camera_name: str, n_expected: int) -> List[CameraFrameRecord]:
    """Timestamps, poses and image MD5s of every source frame of a camera; ``ValueError`` (naming the camera) unless
    ``timestamps.json``, ``poses.json`` and the JPEGs all have ``n_expected`` entries."""
    cam_dir = seq_dir / "camera" / camera_name
    timestamps_us = seconds_to_us(read_json(cam_dir / "timestamps.json"))
    poses = read_json(cam_dir / "poses.json")
    jpegs = sorted(p.name for p in cam_dir.iterdir() if p.name.endswith(".jpg"))
    if not (len(timestamps_us) == len(poses) == len(jpegs) == n_expected):
        raise ValueError(
            f"{camera_name}: {len(timestamps_us)} timestamps, {len(poses)} poses, {len(jpegs)} images, "
            f"expected {n_expected}"
        )
    frames = []
    for i in range(n_expected):
        with (cam_dir / f"{i:02d}.jpg").open("rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        frames.append(CameraFrameRecord(i, int(timestamps_us[i]), md5, pose_from_json(poses[i])))
    return frames


def estimate_trigger_model(
    timestamps_us: Sequence[int],
    lidar_frame_ts_us: np.ndarray,
    tolerance_us: int = 2000,
    min_on_grid_share: float = 0.8,
) -> TriggerModel:
    """Per-camera offset of the camera timestamps from the Pandar64 frame times (``t_L``).

    The circular mean of the timestamps' phase within the sweep period avoids the wrap points (``camera_back``
    fires about 100 ms, ``camera_front`` about 50 ms before ``t_L``); two median refinements on the on-grid
    timestamps follow. ``ok`` with at least 5 unique timestamps of which ``min_on_grid_share`` lie within
    ``tolerance_us`` of the grid.
    """
    t = np.unique(np.asarray(timestamps_us, dtype=np.int64))
    t_L = np.asarray(lidar_frame_ts_us, dtype=np.int64)
    P = int(np.median(np.diff(t_L)))
    nearest = np.abs(t[:, None] - t_L[None, :]).argmin(axis=1)
    theta = 2.0 * np.pi * (t - t_L[nearest]) / P
    o = P * float(np.arctan2(np.mean(np.sin(theta)), np.mean(np.cos(theta)))) / (2.0 * np.pi)
    if o > 0:
        o -= P

    def residuals(offset: float) -> np.ndarray:
        s = np.abs(t[:, None] - (t_L[None, :] + offset)).argmin(axis=1)
        return t - (t_L[s] + offset)

    for _ in range(2):
        r = residuals(o)
        within = np.abs(r) <= tolerance_us
        if within.any():
            o += float(np.median(r[within]))
    r = residuals(o)
    on_grid = np.abs(r) <= tolerance_us
    share = float(on_grid.mean()) if len(t) else 0.0
    return TriggerModel(
        offset_us=int(round(o)),
        period_us=P,
        on_grid_share=share,
        residual_max_us=int(np.abs(r[on_grid]).max()) if on_grid.any() else 0,
        ok=len(t) >= 5 and share >= min_on_grid_share,
        tolerance_us=tolerance_us,
    )


def _poses_agree(poses: Sequence[np.ndarray], max_m: float = 0.01, max_deg: float = 0.05) -> bool:
    ref = poses[0]
    for T in poses[1:]:
        if np.linalg.norm(T[:3, 3] - ref[:3, 3]) > max_m:
            return False
        if np.degrees(Rotation.from_matrix(ref[:3, :3].T @ T[:3, :3]).magnitude()) > max_deg:
            return False
    return True


@dataclass
class _Group:
    members: List[int]  # source indices, ascending
    t: int = 0
    source: str = "pandaset"
    dropped: Optional[str] = None


def _union_groups_by_pixels(
    groups: List[_Group], frames: Sequence[CameraFrameRecord], load_gray: Callable[[int], np.ndarray]
) -> List[_Group]:
    """Merge groups sharing a timestamp whose (4x downsampled) grayscale images differ by < 0.5 on average"""
    parent = list(range(len(groups)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    timestamp_of = {f.source_index: f.timestamp_us for f in frames}
    by_t: Dict[int, List[int]] = {}
    for gi, g in enumerate(groups):
        for m in g.members:
            by_t.setdefault(timestamp_of[m], []).append(gi)
    cache: Dict[int, np.ndarray] = {}

    def gray(gi: int) -> np.ndarray:
        if gi not in cache:
            cache[gi] = np.asarray(load_gray(groups[gi].members[0]), dtype=np.float32)[::4, ::4]
        return cache[gi]

    for gis in by_t.values():
        unique = sorted(set(gis))
        for a in range(len(unique)):
            for b in range(a + 1, len(unique)):
                ga, gb = unique[a], unique[b]
                if find(ga) != find(gb) and np.mean(np.abs(gray(ga) - gray(gb))) < 0.5:
                    parent[find(gb)] = find(ga)
    merged: Dict[int, List[int]] = {}
    for gi, g in enumerate(groups):
        merged.setdefault(find(gi), []).extend(g.members)
    return [_Group(sorted(m)) for m in merged.values()]


def assign_camera_captures(
    frames: Sequence[CameraFrameRecord],
    lidar_frame_ts_us: np.ndarray,
    trigger: TriggerModel,
    interval: HalfClosedInterval,
    policy: str = "auto",
    image_compare: str = "md5",
    load_gray: Optional[Callable[[int], np.ndarray]] = None,
) -> Tuple[List[CameraCapture], FrameAccounting, Dict[str, Any]]:
    """One stored frame per distinct image (``auto``) or the legacy strictly-increasing rule (``legacy``).

    ``auto``: identical images (same MD5, or with ``image_compare="pixels"`` near-identical decoded images sharing a
    timestamp) form one capture; it keeps its source timestamp (the last member's if they differ). Distinct images
    that share a timestamp: the one with a member at the timestamp's sweep keeps it, the others get the recovered
    time ``t_L[first member] + offset`` (or are dropped as ``uncertain_time`` without a usable trigger model).
    Recovered times within 1 ms of another capture are dropped (``uncertain_time``), captures outside the interval
    too (``outside_interval``). Returns the captures sorted by time, the COM frame accounting and the
    ``pandaset_camera_frames`` detail block.
    """
    t_L = np.asarray(lidar_frame_ts_us, dtype=np.int64)
    accounting = FrameAccounting(source_frames=len(frames))
    if policy == "legacy":
        captures: List[CameraCapture] = []
        last = -1
        for f in frames:
            if f.timestamp_us > last:
                last = f.timestamp_us
                if f.timestamp_us not in interval:
                    accounting.drop("outside_interval")
                    continue
                captures.append(CameraCapture((f.source_index,), f.timestamp_us, "pandaset", f.source_index))
                accounting.keep()
            else:
                accounting.drop("repeated_timestamp" if f.timestamp_us == last else "non_increasing_timestamp")
        return captures, accounting, {"policy": "legacy", "image_compare": None}
    if policy != "auto":
        raise ValueError(f"Unknown camera repeats policy {policy!r} (auto | legacy)")

    by_md5: Dict[str, List[int]] = {}
    for f in frames:
        by_md5.setdefault(f.md5, []).append(f.source_index)
    groups = [_Group(sorted(m)) for m in by_md5.values()]
    if image_compare == "pixels":
        if load_gray is None:
            raise ValueError("image_compare='pixels' needs load_gray")
        groups = _union_groups_by_pixels(groups, frames, load_gray)
    elif image_compare != "md5":
        raise ValueError(f"Unknown image compare mode {image_compare!r} (md5 | pixels)")
    index = {f.source_index: f for f in frames}
    conflicts = 0
    for g in groups:
        g.t = index[g.members[-1]].timestamp_us
        if len({index[m].timestamp_us for m in g.members}) > 1:
            conflicts += 1

    # distinct images sharing one timestamp: the owner (a member at the timestamp's sweep) keeps it
    by_t: Dict[int, List[_Group]] = {}
    for g in groups:
        by_t.setdefault(g.t, []).append(g)
    for t, shared in by_t.items():
        if len(shared) < 2:
            continue
        s = trigger.sweep_of(t, t_L)
        owner = next((g for g in shared if s in g.members), None)
        for g in shared:
            if g is owner:
                continue
            if trigger.ok:
                g.t = int(t_L[g.members[0]]) + trigger.offset_us
                g.source = "recovered_trigger"
            else:
                g.dropped = "uncertain_time"
    alive = [g for g in groups if g.dropped is None]
    for g in alive:
        if g.source == "recovered_trigger" and any(
            h is not g and h.dropped is None and abs(h.t - g.t) <= 1000 for h in alive
        ):
            g.dropped = "uncertain_time"
    for g in groups:
        if g.dropped is None and g.t not in interval:
            g.dropped = "outside_interval"

    kept = sorted((g for g in groups if g.dropped is None), key=lambda g: g.t)
    assert all(a.t < b.t for a, b in zip(kept, kept[1:])), "capture times not strictly increasing"
    captures = []
    for g in kept:
        pose_index: Optional[int] = None
        if g.source == "pandaset":
            s = trigger.sweep_of(g.t, t_L)
            if trigger.ok and s in g.members:
                pose_index = s
            elif _poses_agree([index[m].T_world_camera for m in g.members]):
                pose_index = g.members[0]
        captures.append(CameraCapture(tuple(g.members), int(g.t), g.source, pose_index))

    accounting.keep(len(kept))
    accounting.drop("duplicate_image", len(frames) - len(groups))
    for g in groups:
        if g.dropped is not None:
            accounting.drop(g.dropped)
    detail = {
        "policy": "auto",
        "image_compare": image_compare,
        "distinct_images": len(groups),
        "recovered_frames": sum(1 for g in kept if g.source == "recovered_trigger"),
        "timestamp_conflicts": conflicts,
        "trigger": trigger.to_meta(),
    }
    return captures, accounting, detail


def pose_implied_time_us(
    T_world_pose: np.ndarray,
    pose_timestamps_us: np.ndarray,
    T_pose_camera: np.ndarray,
    camera_xyz_world: np.ndarray,
    center_us: int,
    window_us: int = 300_000,
    step_us: int = 1000,
) -> Optional[Tuple[int, float, float]]:
    """Time within ``center_us +- window_us`` at which the camera (vehicle pose @ extrinsic) is nearest to a
    ``poses.json`` camera position: ``(tau_us, distance_m, ego_speed_m_s)``; None outside the trajectory."""
    from ncore.impl.common.transformations import PoseInterpolator

    ts = np.asarray(pose_timestamps_us, dtype=np.int64)
    grid = np.arange(center_us - window_us, center_us + window_us + 1, step_us, dtype=np.int64)
    grid = grid[(grid >= ts[0]) & (grid <= ts[-1])]
    if len(grid) < 3:
        return None
    T = PoseInterpolator(np.asarray(T_world_pose, dtype=np.float64), ts).interpolate_to_timestamps(grid, np.float64)
    cam = (T @ np.asarray(T_pose_camera, dtype=np.float64))[:, :3, 3]
    d = np.linalg.norm(cam - np.asarray(camera_xyz_world, dtype=np.float64), axis=1)
    k = int(np.argmin(d))
    k0, k1 = max(k - 1, 0), min(k + 1, len(grid) - 1)
    speed = float(np.linalg.norm(T[k1, :3, 3] - T[k0, :3, 3]) / max((grid[k1] - grid[k0]) / 1e6, 1e-6))
    return int(grid[k]), float(d[k]), speed


def recovered_time_inconsistent(recovered_us: int, implied: Optional[Tuple[int, float, float]]) -> bool:
    """A recovered capture time contradicted by its ``poses.json`` entry: the pose is matched (<= 0.10 m) while the
    ego moves (>= 1 m/s) at a time more than max(20 ms, 0.05 m / speed) away from the recovered one."""
    if implied is None:
        return False
    tau, distance, speed = implied
    if speed < 1.0 or distance > 0.10:
        return False
    return abs(tau - recovered_us) > max(20_000, int(0.05 / speed * 1e6))


def cuboid_lidar(row: Mapping[str, Any]) -> int:
    """The LiDAR (``d``) a cuboid row is timed by: PandarGT (1) for ``cuboids.sensor_id`` 1, else Pandar64 (0)"""
    return 1 if row.get("cuboids.sensor_id", 0) == 1 else 0


def cuboid_capture_times_us(
    lidar_df: pd.DataFrame,
    cuboid_df: pd.DataFrame,
    lidar_xyz_world: np.ndarray,
    min_points: int = 5,
    sector_deg: float = 3.0,
) -> Tuple[np.ndarray, List[str]]:
    """Capture time of each cuboid row: the median time of its own LiDAR's returns inside the box (``points``),
    else of the returns in a +-``sector_deg`` azimuth sector around the box centre seen from the Pandar64
    (``sector``), else of the whole frame (``frame``). Pandar64 for ``cuboids.sensor_id`` 0 / -1, PandarGT for 1."""
    times = np.zeros(len(cuboid_df), dtype=np.int64)
    sources: List[str] = []
    xyz_all = lidar_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    t_all = lidar_df["t"].to_numpy(dtype=np.float64)
    d_all = lidar_df["d"].to_numpy()
    origin = np.asarray(lidar_xyz_world, dtype=np.float64)
    azimuth_all = np.arctan2(xyz_all[:, 1] - origin[1], xyz_all[:, 0] - origin[0])
    for i, row in enumerate(cuboid_df.to_dict("records")):
        d = cuboid_lidar(row)
        rows = d_all == d
        xyz, t, azimuth = xyz_all[rows], t_all[rows], azimuth_all[rows]
        box = pandaset_box_to_bbox3_array(row).astype(np.float64)
        # only points inside the box's bounding cube can be inside the box
        near = np.flatnonzero(np.all(np.abs(xyz - box[:3]) <= 0.5 * float(np.linalg.norm(box[3:6])), axis=1))
        inside = np.zeros(len(xyz), dtype=bool)
        if len(near):
            inside[near] = is_within_3d_bboxes(xyz[near], box[None])[:, 0]
        if inside.sum() >= min_points:
            value, source = float(np.median(t[inside])), "points"
        else:
            az_box = np.arctan2(box[1] - origin[1], box[0] - origin[0])
            wrapped = np.abs(np.arctan2(np.sin(azimuth - az_box), np.cos(azimuth - az_box)))
            sector = wrapped <= np.radians(sector_deg)
            if sector.sum() >= min_points:
                value, source = float(np.median(t[sector])), "sector"
            else:
                value, source = (float(np.median(t)) if len(t) else float(np.median(t_all))), "frame"
        times[i] = int(round(value * 1e6))
        sources.append(source)
    return times, sources


def after_previous_stamp(
    track_ids: Sequence[str],
    stamps: Sequence[int],
    last: Dict[str, int],
    steps: Optional[List[Optional[int]]] = None,
) -> List[bool]:
    """Whether each box's capture stamp is after its track's last kept stamp (``last``: track -> stamp, updated in
    place with the kept ones); ``steps``, if given, receives each box's stamp minus that last kept stamp (None for a
    track's first box).

    Consecutive Pandar64 sweeps overlap by about 3 ms at the seam, so a box on the seam is seen at the end of frame
    k's sweep and at the start of frame k+1's: both capture times fall within a fraction of a millisecond and the
    second can come out earlier (048: 0.18 ms). Such a box observes the same instant again and is not kept."""
    keep: List[bool] = []
    for track_id, stamp in zip(track_ids, stamps):
        step = int(stamp) - last[track_id] if track_id in last else None
        if steps is not None:
            steps.append(step)
        ok = step is None or step > 0
        if ok:
            last[track_id] = int(stamp)
        keep.append(ok)
    return keep


def pandargt_rows_fingerprint(rows: pd.DataFrame) -> Tuple[int, str]:
    """(row count, SHA-1 over the sorted per-point times) of one LiDAR's rows of a frame: identifies the sweep.

    PandaSet repeats a PandarGT sweep in the next frame (054: frames 1 and 79) with identical points and per-point
    times but re-compensated world coordinates (they move by 4-8 cm with the frame's pose), so the coordinates are
    left out of the fingerprint.
    """
    t = np.sort(rows["t"].to_numpy(dtype=np.float64))
    return len(t), hashlib.sha1(np.ascontiguousarray(t).tobytes()).hexdigest()


def check_image_size(image_bytes: bytes, expected: Tuple[int, int], name: str) -> None:
    """``ValueError`` unless the JPEG is ``expected`` (width, height) pixels (reads the header only)"""
    with Image.open(io.BytesIO(image_bytes)) as image:
        size = tuple(image.size)
    if size != tuple(expected):
        raise ValueError(f"{name}: image is {size[0]}x{size[1]}, expected {expected[0]}x{expected[1]}")


def classify_lidar_skip(
    fingerprint: Tuple[int, str], previous_fingerprint: Optional[Tuple[int, str]], inside_interval: bool
) -> str:
    """Frame accounting reason of a LiDAR frame the window rule skips: ``duplicate_window`` if its rows equal the
    previous stored frame's, else ``outside_interval`` or ``non_monotonic_window``."""
    if previous_fingerprint is not None and fingerprint == previous_fingerprint:
        return "duplicate_window"
    return "non_monotonic_window" if inside_interval else "outside_interval"
