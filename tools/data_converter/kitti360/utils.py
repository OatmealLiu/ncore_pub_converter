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

"""KITTI-360-specific constants, readers and helpers for the NCore V4 converter.

KITTI-360 splits a sequence over ``data_2d_raw/<seq>``, ``data_3d_raw/<seq>``, ``data_poses/<seq>`` and
``data_3d_bboxes/{train,train_full}/<seq>.xml``, with the static calibration in ``calibration/``.

Frames (verified on the data):

- ``data_poses/<seq>/poses.txt`` rows are ``frame_index`` + a 3x4 transform from the GPS/IMU "pose" frame
  (x forward, y right, z down) to the KITTI-360 world, for a subset of frames.
- ``calibration/calib_cam_to_pose.txt`` maps each *unrectified* camera frame to the pose frame;
  ``calib_cam_to_velo.txt`` maps the unrectified ``image_00`` frame to the Velodyne frame.
- 3D boxes are world-frame transforms of a unit cube (rotation x scale + translation).
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.linalg import polar
from scipy.spatial.transform import Rotation
from upath import UPath


# --- Sensor IDs ------------------------------------------------------------------
# NCore camera id -> KITTI-360 camera folder: the rectified perspective stereo pair ...
CAMERA_MAP: Dict[str, str] = {
    "camera_stereo_left": "image_00",
    "camera_stereo_right": "image_01",
}
# ... and the side-looking MEI fisheyes (converted by default, approximated by an OpenCV fisheye model, see
# ``fit_opencv_fisheye_to_mei``)
FISHEYE_CAMERA_MAP: Dict[str, str] = {
    "camera_fisheye_left": "image_02",
    "camera_fisheye_right": "image_03",
}
LIDAR_ID = "lidar_top"  # Velodyne HDL-64E

# One Velodyne revolution (10 Hz). The KITTI-360 Velodyne timestamp is the camera trigger time, i.e. when
# the scanner faces forward, half-way through a clockwise revolution that starts at the rear (as in
# KITTI Raw; verified by frame-to-frame consistency, see the converter docstring).
VELODYNE_SWEEP_US = 100_000

# KITTI-360 pose frame (x forward, y right, z down) -> NCore rig (x forward, y left, z up).
# Columns are the rig axes in the pose frame (cf. py123d kitti360_helper.py:13-21).
T_POSE_RIG = np.diag([1.0, -1.0, -1.0, 1.0])

# Pose rows whose down axis is tilted by more than this from world down are discarded (the first
# poses.txt row of 2013_05_28_drive_0004_sync is ~73 deg off its successor; py123d
# kitti360_parser.py:598-599 special-cases it).
MAX_POSE_TILT_DEG = 30.0

# A camera image belongs to its frame only if the camera timestamp lies within this of the frame's Velodyne timestamp
# (the camera trigger time): a line offset in a timestamps.txt would otherwise shift every camera time silently.
# Measured over all frames: <= 3.4 ms on 8 drives; drive 0009 exceeds 5 ms only on the first frame after a recording
# hole (8843: 5.0 ms, 8874: 7.3 ms, both in segments; 10634: 13.6 ms after an 847 ms hole, outside every segment)
CAMERA_FRAME_SYNC_US = 10_000

# --- Labels ------------------------------------------------------------------------
# KITTI-360 kittiId (the XML ``semanticId``) -> (label name, label id) for the classes py123d treats
# as box-detection classes (py123d kitti360_labels.py: ``labels`` and ``KITTI360_DETECTION_NAME_DICT``).
DETECTION_LABELS: Dict[int, Tuple[str, int]] = {
    13: ("car", 26),
    14: ("truck", 27),
    15: ("trailer", 30),
    16: ("caravan", 29),
    17: ("motorcycle", 32),
    18: ("bicycle", 33),
    19: ("person", 24),
    20: ("rider", 25),
    21: ("pole", 17),
    22: ("smallpole", 37),
    23: ("traffic light", 19),
    24: ("traffic sign", 20),
    25: ("lamp", 38),
    26: ("trash bin", 39),
    27: ("vending machine", 40),
    28: ("box", 41),
    29: ("stop", 36),
    33: ("train", 31),
    34: ("bus", 28),
}

# Label text (XML ``label``) -> label name, for box files without ``semanticId`` (py123d
# kitti360_labels.py: ``BBOX_LABELS_TO_DETECTION_NAME_DICT``).
LABEL_TEXT_TO_NAME: Dict[str, str] = {
    "car": "car",
    "truck": "truck",
    "bicycle": "bicycle",
    "trafficLight": "traffic light",
    "trailer": "trailer",
    "bus": "bus",
    "pedestrian": "person",
    "motorcycle": "motorcycle",
    "stop": "stop",
    "trafficSign": "traffic sign",
    "rider": "rider",
    "caravan": "caravan",
    "box": "box",
    "lamp": "lamp",
    "pole": "pole",
    "smallpole": "smallpole",
    "train": "train",
    "trashBin": "trash bin",
    "vendingMachine": "vending machine",
}
NAME_TO_LABEL_ID: Dict[str, int] = {name: label_id for name, label_id in DETECTION_LABELS.values()}


def class_id_from_name(name: str) -> str:
    """KITTI-360 label name -> NCore class id (snake_case)."""
    return name.replace(" ", "_")


# --- Readers ------------------------------------------------------------------------
# KITTI-360 shares the KITTI Raw timestamp / Velodyne formats; the following helpers mirror
# tools/data_converter/kitti/utils.py (that target is not visible outside its package).

# Raw OXTS record fields (KITTI / KITTI-360 dataformat.txt).
OXTS_FIELD_NAMES: List[str] = [
    "lat",
    "lon",
    "alt",
    "roll",
    "pitch",
    "yaw",
    "vn",
    "ve",
    "vf",
    "vl",
    "vu",
    "ax",
    "ay",
    "az",
    "af",
    "al",
    "au",
    "wx",
    "wy",
    "wz",
    "wf",
    "wl",
    "wu",
    "pos_accuracy",
    "vel_accuracy",
    "navstat",
    "numsats",
    "posmode",
    "velmode",
    "orimode",
]


def read_timestamps_us(path: UPath) -> np.ndarray:
    """KITTI ``timestamps.txt`` (``YYYY-MM-DD hh:mm:ss.nnnnnnnnn``, UTC) -> int64 epoch microseconds."""
    out: List[int] = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            date_part, time_part = line.split(" ")
            time_main, frac = time_part.split(".")
            dt = datetime.strptime(f"{date_part} {time_main}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            out.append(int(dt.timestamp()) * 1_000_000 + int(frac.ljust(9, "0")[:9]) // 1000)
    return np.asarray(out, dtype=np.int64)


def read_velodyne_scan(path: UPath) -> np.ndarray:
    """Velodyne ``.bin`` -> [N, 4] float32 (x, y, z, reflectance)."""
    with path.open("rb") as f:
        return np.frombuffer(f.read(), dtype=np.float32).reshape(-1, 4)


def velodyne_point_timestamps_us(points: np.ndarray, start_us: int, end_us: int) -> np.ndarray:
    """Per-point times of a clockwise HDL-64E revolution that starts (and ends) at the rear.

    The azimuth fraction ``(pi - atan2(y, x)) / 2pi`` is 0 at the rear, 0.5 facing forward; identical to
    the KITTI Raw converter's ``compute_velodyne_timestamps_us``.
    """
    fraction = np.clip((np.pi - np.arctan2(points[:, 1], points[:, 0])) / (2.0 * np.pi), 0.0, 1.0)
    offsets_us = (fraction.astype(np.float64) * float(end_us - start_us)).astype(np.uint64)
    return np.uint64(start_us) + offsets_us


def read_perspective_calibration(path: UPath) -> Dict[str, np.ndarray]:
    """``perspective.txt`` -> ``{"P_rect_00": [3, 4], "R_rect_00": [3, 3], "S_rect_00": [2], ...}``."""
    shapes = {"P_rect_": (3, 4), "R_rect_": (3, 3), "S_rect_": (2,), "K_": (3, 3), "R_": (3, 3)}
    out: Dict[str, np.ndarray] = {}
    with path.open("r") as f:
        for line in f:
            key, _, value = line.partition(":")
            key = key.strip()
            if not value.strip() or key in ("calib_time", "corner_dist"):
                continue
            values = np.array([float(v) for v in value.split()], dtype=np.float64)
            shape = next((s for prefix, s in shapes.items() if key.startswith(prefix)), values.shape)
            out[key] = values.reshape(shape)
    return out


@dataclass
class MeiCalibration:
    """MEI (unified omnidirectional) fisheye calibration of ``calibration/image_0{2,3}.yaml``."""

    width: int
    height: int
    xi: float
    k1: float
    k2: float
    p1: float
    p2: float
    gamma1: float
    gamma2: float
    u0: float
    v0: float

    def radial_image_distance(self, theta: np.ndarray) -> np.ndarray:
        """Normalized radial image distance of a ray at angle ``theta`` from the optical axis.

        Mirrors the official kitti360Scripts fisheye projection (``CameraFisheye.cam2image``): unit
        sphere -> ``m = sin(theta) / (cos(theta) + xi)`` -> ``m * (1 + k1 m^2 + k2 m^4)``; the tangential
        terms p1/p2 are not applied by the devkit either.
        """
        m = np.sin(theta) / (np.cos(theta) + self.xi)
        return m * (1.0 + self.k1 * m**2 + self.k2 * m**4)


def read_mei_yaml(path: UPath) -> MeiCalibration:
    """Parse the flat OpenCV YAML of a KITTI-360 MEI fisheye (``key: value`` lines)."""
    values: Dict[str, str] = {}
    with path.open("r") as f:
        for line in f:
            key, sep, value = line.strip().partition(":")
            if sep and value.strip():
                values[key.strip()] = value.strip()
    return MeiCalibration(
        width=int(values["image_width"]),
        height=int(values["image_height"]),
        xi=float(values["xi"]),
        k1=float(values["k1"]),
        k2=float(values["k2"]),
        p1=float(values["p1"]),
        p2=float(values["p2"]),
        gamma1=float(values["gamma1"]),
        gamma2=float(values["gamma2"]),
        u0=float(values["u0"]),
        v0=float(values["v0"]),
    )


@dataclass
class FisheyeFit:
    """OpenCV fisheye (Kannala-Brandt) approximation of a MEI fisheye."""

    focal_length: np.ndarray  # [2] pixels
    principal_point: np.ndarray  # [2] pixels
    radial_coeffs: np.ndarray  # [4] k1..k4
    max_angle: float  # [rad] largest ray angle covered (the image corners)
    max_residual_px: float  # largest radial deviation from the MEI projection within max_angle


def fit_opencv_fisheye_to_mei(mei: MeiCalibration, n_samples: int = 2000) -> FisheyeFit:
    """Fit ``theta * (1 + k1 theta^2 + ... + k4 theta^8) = m_d(theta) / c`` to the MEI radial map.

    The fit covers ray angles up to the image corners (the farthest corner from the principal point).
    """
    from scipy.optimize import least_squares

    corner_radius_px = max(
        np.hypot(x - mei.u0, y - mei.v0) for x in (0.0, float(mei.width)) for y in (0.0, float(mei.height))
    )
    gamma = 0.5 * (mei.gamma1 + mei.gamma2)
    theta = np.linspace(0.0, np.radians(150.0), 15001)
    r_px = gamma * mei.radial_image_distance(theta)
    monotonic = np.concatenate([[True], np.diff(r_px) > 0])
    reach = np.nonzero(monotonic & (r_px <= corner_radius_px))[0]
    max_angle = float(theta[reach[-1]])

    t = np.linspace(0.0, max_angle, n_samples)
    target = mei.radial_image_distance(t)

    def residual(p: np.ndarray) -> np.ndarray:
        c, k1, k2, k3, k4 = p
        t2 = t * t
        return c * t * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4) - target

    sol = least_squares(residual, np.array([1.0 / (1.0 + mei.xi), 0.0, 0.0, 0.0, 0.0]))
    c = float(sol.x[0])
    return FisheyeFit(
        focal_length=np.array([mei.gamma1 * c, mei.gamma2 * c], dtype=np.float32),
        principal_point=np.array([mei.u0, mei.v0], dtype=np.float32),
        radial_coeffs=np.asarray(sol.x[1:], dtype=np.float32),
        max_angle=max_angle,
        max_residual_px=float(np.max(np.abs(sol.fun)) * gamma),
    )


def rigid_from_values(values: List[float]) -> np.ndarray:
    """12 row-major values of a 3x4 [R|t] -> 4x4 float64 transform."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :] = np.asarray(values, dtype=np.float64).reshape(3, 4)
    return T


def read_calib_cam_to_pose(path: UPath) -> Dict[str, np.ndarray]:
    """``calib_cam_to_pose.txt``: ``image_0X: <12 values>`` -> unrectified camera -> pose frame."""
    out: Dict[str, np.ndarray] = {}
    with path.open("r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, values = line.split(":", 1)
            out[key.strip()] = rigid_from_values([float(v) for v in values.split()])
    return out


def read_calib_cam_to_velo(path: UPath) -> np.ndarray:
    """``calib_cam_to_velo.txt``: 12 values -> unrectified image_00 camera -> Velodyne frame."""
    with path.open("r") as f:
        return rigid_from_values([float(v) for v in f.read().split()])


def read_poses(path: UPath) -> Tuple[np.ndarray, np.ndarray]:
    """``poses.txt`` -> (frame indices [N] int64, pose -> world transforms [N, 4, 4] float64)."""
    data = np.loadtxt(str(path), dtype=np.float64, ndmin=2)
    frames = data[:, 0].astype(np.int64)
    T = np.tile(np.eye(4, dtype=np.float64), (len(data), 1, 1))
    T[:, :3, :] = data[:, 1:13].reshape(-1, 3, 4)
    return frames, T


def plausible_pose_mask(T_world_pose: np.ndarray, max_tilt_deg: float = MAX_POSE_TILT_DEG) -> np.ndarray:
    """Poses whose down axis (pose z) is within ``max_tilt_deg`` of world down."""
    down_z = -T_world_pose[:, 2, 2]  # world-z component of the pose z axis, negated (z points down)
    return down_z >= np.cos(np.radians(max_tilt_deg))


def read_oxts_rows(oxts_data_dir: UPath, frames: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Raw 30-field OXTS rows for the given frames (missing files skipped) -> (frames, rows [K, 30])."""
    kept: List[int] = []
    rows: List[np.ndarray] = []
    for frame in frames:
        path = oxts_data_dir / f"{frame:010d}.txt"
        if not path.exists():
            continue
        with path.open("r") as f:
            values = np.array([float(v) for v in f.readline().split()], dtype=np.float64)
        if len(values) != 30:
            continue
        kept.append(frame)
        rows.append(values)
    return np.asarray(kept, dtype=np.int64), (np.stack(rows) if rows else np.empty((0, 30), dtype=np.float64))


def list_frame_indices(folder: UPath, suffix: str) -> List[int]:
    """Sorted integer frame indices of ``<10-digit index><suffix>`` files in a folder."""
    if not folder.exists():
        return []
    out = []
    for p in folder.iterdir():
        name = p.name
        if name.endswith(suffix) and name[: -len(suffix)].isdigit():
            out.append(int(name[: -len(suffix)]))
    return sorted(out)


def list_sequences(root_dir: UPath) -> List[str]:
    """Sequences with raw 2D / 3D data, poses and 3D boxes (the converter's validity rule)."""
    raw_2d = root_dir / "data_2d_raw"
    if not raw_2d.exists():
        return []
    out = []
    for p in raw_2d.iterdir():
        seq = p.name
        if not (p.is_dir() and seq.endswith("_sync")):
            continue
        if (
            (root_dir / "data_3d_raw" / seq).exists()
            and (root_dir / "data_poses" / seq / "poses.txt").exists()
            and (root_dir / "data_3d_bboxes" / "train" / f"{seq}.xml").exists()
        ):
            out.append(seq)
    return sorted(out)


def crop_trajectory(
    T: np.ndarray, timestamps_us: np.ndarray, start_us: int, end_us: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Restrict a trajectory to ``[start_us, end_us]``, adding interpolated boundary poses where the
    trajectory brackets a boundary (remaining gaps are left to ``extend_pose_timeline``)."""
    from ncore.impl.common.transformations import PoseInterpolator

    timestamps_us = np.asarray(timestamps_us, dtype=np.uint64)
    interpolator = PoseInterpolator(T, timestamps_us)
    inside = (timestamps_us > start_us) & (timestamps_us < end_us)
    T_out, ts_out = T[inside], timestamps_us[inside]
    for boundary, at_front in ((start_us, True), (end_us, False)):
        if interpolator.in_range(boundary):
            T_b = interpolator.interpolate_to_timestamps(np.array([boundary], dtype=np.uint64), dtype=T.dtype)
            ts_b = np.array([boundary], dtype=np.uint64)
            T_out = np.concatenate([T_b, T_out] if at_front else [T_out, T_b])
            ts_out = np.concatenate([ts_b, ts_out] if at_front else [ts_out, ts_b])
    return T_out, ts_out


# --- 3D boxes ------------------------------------------------------------------------


def parse_opencv_matrix(node: ET.Element) -> np.ndarray:
    """OpenCV-XML matrix (``rows``, ``cols``, ``data``) -> float64 array.

    Adapted from py123d (Apache-2.0), parser/kitti360/utils/kitti360_helper.py:239-251.
    """
    rows = int(node.findtext("rows") or 0)
    cols = int(node.findtext("cols") or 0)
    data = [float(v) for v in (node.findtext("data") or "").split()]
    return np.asarray(data, dtype=np.float64).reshape(rows, cols)


@dataclass
class Kitti360Box:
    """One ``<objectN>`` entry of a KITTI-360 3D box file (world frame)."""

    name: str  # KITTI-360 label name, e.g. "car", "traffic sign"
    global_id: int  # stable per object instance (label id * 1000 + instance id)
    frame: int  # frame index for dynamic boxes, -1 for static ones
    start_frame: int  # visibility window of the object (frames)
    end_frame: int
    centroid: np.ndarray  # [3]
    dim: np.ndarray  # [3] extent along the box-local x (heading), y, z axes
    rotation: np.ndarray  # [3, 3] proper rotation, box-local -> world


def decompose_box_transform(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split a box transform's 3x3 block (rotation x scale) into a proper rotation and extents.

    The box is a unit cube scaled per local axis, so ``M = R @ diag(dim)`` up to numerical shear; the
    polar decomposition recovers ``R`` and ``dim``. A few boxes come with a mirrored (det -1)
    transform; flipping the box-local y axis restores a proper rotation without changing the box's
    vertex set (the cube is symmetric) and keeps the heading (local x) and up (local z) axes.
    (py123d instead negates the first matrix *row*, which mirrors the box in the world.)
    """
    U, P = polar(M[:3, :3])
    dim = np.abs(np.diag(P))
    if np.linalg.det(U) < 0:
        U = U.copy()
        U[:, 1] = -U[:, 1]
    return U, dim


def parse_box(node: ET.Element, dynamic_seq_counter: Dict[str, int]) -> Optional[Kitti360Box]:
    """Parse one box entry; returns ``None`` for non-detection classes or malformed entries."""
    transform = node.find("transform")
    if transform is None:
        return None
    semantic_id = node.findtext("semanticId")
    if semantic_id is not None:
        label = DETECTION_LABELS.get(int(semantic_id))
        if label is None:
            return None
        name, label_id = label
        instance_id = int(node.findtext("instanceId") or 0)
        global_id = label_id * 1000 + instance_id
    else:
        # label-text schema: no instance ids; dynamic objects carry a ``dynamicSeq``
        name = LABEL_TEXT_TO_NAME.get(node.findtext("label") or "")
        if name is None:
            return None
        key = f"{name}:{node.findtext('dynamicSeq') or node.findtext('index')}"
        global_id = dynamic_seq_counter.setdefault(key, 2_000_000 + len(dynamic_seq_counter))

    M = parse_opencv_matrix(transform)
    rotation, dim = decompose_box_transform(M)
    frame = int(node.findtext("timestamp") or -1)
    start_frame = int(node.findtext("start_frame") or frame)
    end_frame = int(node.findtext("end_frame") or frame)
    return Kitti360Box(
        name=name,
        global_id=global_id,
        frame=frame,
        start_frame=start_frame,
        end_frame=end_frame,
        centroid=M[:3, 3].copy(),
        dim=dim,
        rotation=rotation,
    )


def read_boxes(path: UPath) -> List[Kitti360Box]:
    """All detection-class boxes of a ``data_3d_bboxes`` XML file."""
    with path.open("rb") as f:
        root = ET.parse(f).getroot()
    counter: Dict[str, int] = {}
    boxes = [parse_box(node, counter) for node in root]
    return [b for b in boxes if b is not None]


def box_to_bbox3_array(box: Kitti360Box) -> np.ndarray:
    """``Kitti360Box`` -> NCore ``BBox3`` array ``[cx, cy, cz, dx, dy, dz, rx, ry, rz]`` (xyz Euler)."""
    rx, ry, rz = Rotation.from_matrix(box.rotation).as_euler("xyz")
    return np.array([*box.centroid, *box.dim, rx, ry, rz], dtype=np.float32)


# --- Segments (~20 s clips of a drive) -----------------------------------------------

SEGMENT_ID_PATTERN = re.compile(r"^(?P<drive>\d{4}_\d{2}_\d{2}_drive_\d{4}_sync)_(?P<frame>\d{6})$")
DRIVE_ID_PATTERN = re.compile(r"^\d{4}_\d{2}_\d{2}_drive_\d{4}_sync$")
SEMANTIC_WINDOW_PATTERN = re.compile(r"^(\d{10})_(\d{10})\.ply$")

# Object classes that do not move (validator static_object_drift); NCore class ids of the static KITTI-360 objects
STATIC_CLASSES: Tuple[str, ...] = (
    "box",
    "lamp",
    "pole",
    "smallpole",
    "stop",
    "traffic_light",
    "traffic_sign",
    "trash_bin",
    "vending_machine",
)


def segment_id(drive: str, first_frame: int) -> str:
    """``<drive>_<first frame:06d>``"""
    return f"{drive}_{first_frame:06d}"


def parse_segment_id(value: str) -> Tuple[str, Optional[int]]:
    """Segment ID -> (drive, first frame); a drive ID -> (drive, None); anything else raises"""
    match = SEGMENT_ID_PATTERN.match(value)
    if match:
        return match.group("drive"), int(match.group("frame"))
    if DRIVE_ID_PATTERN.match(value):
        return value, None
    raise ValueError(f"Not a KITTI-360 drive or segment ID: {value}")


def frame_period_us(frame_ts_us: np.ndarray) -> int:
    """Median Velodyne timestamp step, ignoring holes (steps > 1.5 x the provisional median)"""
    d = np.diff(np.asarray(frame_ts_us, dtype=np.int64))
    d = d[d > 0]
    m = float(np.median(d))
    return int(round(float(np.median(d[d <= 1.5 * m]))))


def segment_time_limits(frame_ts_us: np.ndarray, f0: int, f1: int, period_us: int) -> Tuple[int, List[List[int]]]:
    """(gap limit, time holes) of the frames f0..f1: the limit is max(1.5 P, the largest frame step + 1 us), so a
    sub-second recording hole inside a segment (a Velodyne frame missing between posed frames) is a declared gap, not
    a label-coverage failure; holes = [[frame, next frame, step_us]] for every step above 1.5 P"""
    ts = np.asarray(frame_ts_us[f0 : f1 + 1], dtype=np.int64)
    base = int(1.5 * period_us)
    if len(ts) < 2:
        return base, []
    steps = np.diff(ts)
    holes = [[f0 + int(i), f0 + int(i) + 1, int(steps[i])] for i in np.flatnonzero(steps > base)]
    return max(base, int(steps.max()) + 1), holes


@dataclass(frozen=True)
class SegmentPlanParams:
    segment_us: int = 20_000_000  # 0: one segment per run
    min_segment_us: int = 10_000_000
    max_pose_gap_us: int = 1_000_000

    def __post_init__(self) -> None:
        # windows shorter than the minimum would give segments below it (segments last [min, segment + min))
        if 0 < self.segment_us < self.min_segment_us:
            raise ValueError(
                f"segment length {self.segment_us / 1e6} s is below the minimum segment {self.min_segment_us / 1e6} s"
            )


@dataclass(frozen=True, eq=False)
class DriveFrames:
    """Everything the planner needs about a drive (listings only, no sensor data)"""

    drive: str
    frame_ts_us: np.ndarray  # [N] int64, index = frame index
    lidar: np.ndarray  # [N] bool: .bin present
    cameras: Dict[str, np.ndarray]  # camera_id -> [N] bool: image + timestamp line (increasing, synced) present
    posed_frames: np.ndarray  # [P] int64 sorted, after the plausibility / increasing-time filters
    labelled: Optional[np.ndarray]  # [N] bool, None = no label trimming
    coverage_source: str  # "semantic-windows" | "static-boxes" | "none"
    camera_max_dt_us: Dict[str, int] = field(default_factory=dict)  # camera_id -> max |camera - Velodyne time|


def camera_frame_mask(
    present: np.ndarray, camera_ts_us: np.ndarray, frame_ts_us: np.ndarray, max_dt_us: Optional[int] = None
) -> Tuple[np.ndarray, int]:
    """[N] bool: frames with an image and a timestamp line whose camera time increases and lies within ``max_dt_us``
    (default ``CAMERA_FRAME_SYNC_US``) of the frame's Velodyne time; and the largest |camera - Velodyne time| over the
    frames with both"""
    max_dt_us = CAMERA_FRAME_SYNC_US if max_dt_us is None else max_dt_us
    n = len(frame_ts_us)
    m = min(n, len(camera_ts_us))
    cam = np.asarray(camera_ts_us[:m], dtype=np.int64)
    ok = np.zeros(n, dtype=bool)
    ok[:m] = True  # a timestamp line
    ok[1:m] &= np.diff(cam) > 0
    dt = np.abs(cam - np.asarray(frame_ts_us[:m], dtype=np.int64))
    ok[:m] &= dt <= max_dt_us
    return np.asarray(present, dtype=bool) & ok, int(dt.max()) if m else 0


@dataclass(frozen=True)
class Kitti360Segment:
    segment_id: str
    drive: str
    run: int
    index_in_run: int
    segments_in_run: int
    first_frame: int
    last_frame: int  # inclusive
    first_ts_us: int
    last_ts_us: int
    duration_us: int  # last_ts - first_ts + period
    bridged_gaps: Tuple[Tuple[int, int, int], ...]  # (posed a, posed b, t_b - t_a) with a < last, b > first
    cut_before: str  # drive_start | segment_length | <drop reason of frame first - 1>
    cut_after: str  # drive_end | segment_length | <drop reason of frame last + 1>


@dataclass(frozen=True)
class DroppedRange:
    drive: str
    first_frame: int
    last_frame: int
    reason: str


def _set_if_empty(reason: np.ndarray, mask: np.ndarray, value: str) -> None:
    reason[mask & (reason == "")] = value


def _ranges(values: np.ndarray) -> List[Tuple[int, int, str]]:
    """Runs of equal non-empty values: (first, last, value)"""
    out: List[Tuple[int, int, str]] = []
    for i, v in enumerate(values.tolist()):
        if not v:
            continue
        if out and out[-1][1] == i - 1 and out[-1][2] == v:
            out[-1] = (out[-1][0], i, v)
        else:
            out.append((i, i, v))
    return out


def plan_drive_segments(
    frames: DriveFrames, params: SegmentPlanParams
) -> Tuple[List[Kitti360Segment], List[DroppedRange], int]:
    """Segments of a drive, the dropped frame ranges (with reasons) and the frame period P.

    A frame is usable when its timestamp increases, it is posed or inside a bridged pose gap (consecutive posed
    frames at most ``max_pose_gap_us`` apart), its scan and every camera image exist, and it is label-covered.
    Runs of consecutive usable frames (a split pose gap also ends a run) are cut into windows of ``segment_us``
    from the run start; a last window shorter than ``min_segment_us`` merges into the previous one, a run shorter
    than ``min_segment_us`` is dropped (``short_run``). Segments and dropped ranges partition the drive's frames.
    """
    drive = frames.drive
    ts = np.asarray(frames.frame_ts_us, dtype=np.int64)
    n = len(ts)
    period = frame_period_us(ts) if n > 1 else 0
    posed = np.asarray(frames.posed_frames, dtype=np.int64)
    if len(posed) < 2:
        return [], ([DroppedRange(drive, 0, n - 1, "before_first_pose")] if n else []), period
    reason = np.full(n, "", dtype=object)
    start_run = np.zeros(n, dtype=bool)
    order_bad = np.zeros(n, dtype=bool)
    order_bad[1:] = np.diff(ts) <= 0
    _set_if_empty(reason, order_bad, "no_timestamp_order")
    idx = np.arange(n)
    _set_if_empty(reason, idx < posed[0], "before_first_pose")
    _set_if_empty(reason, idx > posed[-1], "after_last_pose")
    gaps: List[Tuple[int, int, int]] = []
    for a, b in zip(posed[:-1].tolist(), posed[1:].tolist()):
        if ts[b] - ts[a] > params.max_pose_gap_us:
            _set_if_empty(reason, (idx > a) & (idx < b), "pose_gap")
            start_run[b] = True
        elif b - a > 1:
            gaps.append((a, b, int(ts[b] - ts[a])))
    _set_if_empty(reason, ~np.asarray(frames.lidar, dtype=bool), "missing_lidar")
    for camera_id in sorted(frames.cameras):
        _set_if_empty(reason, ~np.asarray(frames.cameras[camera_id], dtype=bool), f"missing_camera:{camera_id}")
    if frames.labelled is not None:
        _set_if_empty(reason, ~np.asarray(frames.labelled, dtype=bool), "unlabelled")

    usable = np.flatnonzero(reason == "")
    runs: List[np.ndarray] = []
    if len(usable):
        breaks = np.flatnonzero((np.diff(usable) > 1) | start_run[usable[1:]]) + 1
        runs = np.split(usable, breaks)

    plan: List[Tuple[int, List[np.ndarray]]] = []  # (run index, groups)
    for r, run in enumerate(runs):
        t0 = int(ts[run[0]])
        if int(ts[run[-1]]) - t0 + period < params.min_segment_us:
            reason[run] = "short_run"
            continue
        if params.segment_us <= 0:
            groups = [run]
        else:
            k = (ts[run] - t0) // params.segment_us
            groups = [run[k == j] for j in np.unique(k)]
            if len(groups) > 1 and int(ts[groups[-1][-1]] - ts[groups[-1][0]]) + period < params.min_segment_us:
                tail = groups.pop()
                groups[-1] = np.concatenate([groups[-1], tail])
        plan.append((r, groups))

    def neighbour_reason(f: int) -> str:
        return str(reason[f]) if reason[f] else "pose_gap"  # usable neighbour in another run: split gap

    segments: List[Kitti360Segment] = []
    for r, groups in plan:
        for i, g in enumerate(groups):
            f0, f1 = int(g[0]), int(g[-1])
            cut_before = "drive_start" if f0 == 0 else ("segment_length" if i > 0 else neighbour_reason(f0 - 1))
            cut_after = (
                "drive_end" if f1 == n - 1 else ("segment_length" if i < len(groups) - 1 else neighbour_reason(f1 + 1))
            )
            segments.append(
                Kitti360Segment(
                    segment_id=segment_id(drive, f0),
                    drive=drive,
                    run=r,
                    index_in_run=i,
                    segments_in_run=len(groups),
                    first_frame=f0,
                    last_frame=f1,
                    first_ts_us=int(ts[f0]),
                    last_ts_us=int(ts[f1]),
                    duration_us=int(ts[f1] - ts[f0]) + period,
                    bridged_gaps=tuple(x for x in gaps if x[0] < f1 and x[1] > f0),
                    cut_before=cut_before,
                    cut_after=cut_after,
                )
            )
    dropped = [DroppedRange(drive, a, b, v) for a, b, v in _ranges(reason)]
    return segments, dropped, period


def read_semantic_windows(static_dir: UPath) -> Optional[List[Tuple[int, int]]]:
    """``data_3d_semantics/train/<drive>/static/<a:010d>_<b:010d>.ply`` -> [(a, b)], None without the folder"""
    if not static_dir.exists():
        return None
    out = []
    for p in static_dir.iterdir():
        match = SEMANTIC_WINDOW_PATTERN.match(p.name)
        if match:
            out.append((int(match.group(1)), int(match.group(2))))
    return sorted(out)


def static_box_coverage(boxes: Sequence[Kitti360Box]) -> List[Tuple[int, int]]:
    """Visibility windows of the static boxes"""
    return sorted({(b.start_frame, b.end_frame) for b in boxes if b.frame < 0 and b.start_frame <= b.end_frame})


def coverage_mask(windows: Sequence[Tuple[int, int]], n: int) -> np.ndarray:
    """[n] bool: frame inside the union of the windows (inclusive)"""
    mask = np.zeros(n, dtype=bool)
    for a, b in windows:
        mask[max(a, 0) : min(b, n - 1) + 1] = True
    return mask


def valid_pose_rows(
    pose_frames: np.ndarray, T_world_pose: np.ndarray, frame_ts_us: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Pose rows kept by the converter: plausible tilt, frame inside the timestamps, strictly increasing time"""
    keep = plausible_pose_mask(T_world_pose) & (pose_frames < len(frame_ts_us)) & (pose_frames >= 0)
    pose_frames, T_world_pose = pose_frames[keep], T_world_pose[keep]
    ts = np.asarray(frame_ts_us, dtype=np.int64)[pose_frames]
    increasing = np.concatenate([[True], np.diff(ts) > 0]) if len(ts) else np.zeros(0, dtype=bool)
    return pose_frames[increasing], T_world_pose[increasing]


def gap_fill_poses(
    T_a: np.ndarray,
    T_b: np.ndarray,
    t: np.ndarray,
    t_a: int,
    t_b: int,
    speeds_m_s: Optional[np.ndarray],
) -> Tuple[np.ndarray, str]:
    """Poses at times ``t`` (t_a < t < t_b) between ``T_a`` and ``T_b`` (float64): translation lerp, rotation slerp
    at the fraction s of the OXTS distance travelled (trapezoid of ``speeds_m_s`` at [t_a, *t, t_b]), else of the
    time. Returns (poses [K, 4, 4], "oxts_speed" | "linear")."""
    from scipy.spatial.transform import Slerp

    t = np.asarray(t, dtype=np.float64)
    s = (t - t_a) / float(t_b - t_a)
    method = "linear"
    if speeds_m_s is not None and len(speeds_m_s) == len(t) + 2 and bool(np.all(np.isfinite(speeds_m_s))):
        tt = np.concatenate([[t_a], t, [t_b]]) / 1e6
        v = np.asarray(speeds_m_s, dtype=np.float64)
        d = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tt))])
        if d[-1] > 1e-3:
            s, method = np.maximum.accumulate(np.clip(d[1:-1] / d[-1], 0.0, 1.0)), "oxts_speed"
    s = np.clip(s, 0.0, 1.0)
    T_a = np.asarray(T_a, dtype=np.float64)
    T_b = np.asarray(T_b, dtype=np.float64)
    out = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, 3] = T_a[:3, 3][None, :] + s[:, None] * (T_b[:3, 3] - T_a[:3, 3])[None, :]
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([T_a[:3, :3], T_b[:3, :3]])))
    out[:, :3, :3] = slerp(s).as_matrix()
    return out, method


def static_box_frames(box: Kitti360Box, frames: np.ndarray, ego_xy: np.ndarray, radius_m: float) -> np.ndarray:
    """Frames (of a segment) at which a static box is emitted: inside its window and within ``radius_m``"""
    frames = np.asarray(frames)
    in_window = (frames >= box.start_frame) & (frames <= box.end_frame)
    near = np.linalg.norm(np.asarray(ego_xy) - box.centroid[:2], axis=1) <= radius_m
    return frames[in_window & near]


SEGMENT_TABLE_COLUMNS = (
    "segment_id",
    "drive",
    "run",
    "index_in_run",
    "first_frame",
    "last_frame",
    "frames",
    "first_ts_us",
    "last_ts_us",
    "duration_s",
    "bridged_gaps",
    "max_bridged_gap_ms",
    "cut_before",
    "cut_after",
)


def segment_table_rows(segments: Sequence[Kitti360Segment]) -> List[str]:
    """Tab-separated table rows (no header) in plan order"""
    rows = []
    for s in segments:
        max_gap = max((g[2] for g in s.bridged_gaps), default=0)
        values = [
            s.segment_id,
            s.drive,
            s.run,
            s.index_in_run,
            s.first_frame,
            s.last_frame,
            s.last_frame - s.first_frame + 1,
            s.first_ts_us,
            s.last_ts_us,
            f"{s.duration_us / 1e6:.3f}",
            len(s.bridged_gaps),
            f"{max_gap / 1e3:.1f}",
            s.cut_before,
            s.cut_after,
        ]
        rows.append("\t".join(str(v) for v in values))
    return rows


def plan_sha1(segments: Sequence[Kitti360Segment]) -> str:
    """SHA-1 of a drive's segment rows (tab-joined, newline-terminated, table order)"""
    return hashlib.sha1("".join(row + "\n" for row in segment_table_rows(segments)).encode()).hexdigest()


def write_segment_table(
    path: UPath, segments: Sequence[Kitti360Segment], dropped: Sequence[DroppedRange], plan: Dict[str, object],
    frame_ts_us: Dict[str, np.ndarray],
) -> None:  # fmt: skip
    """Segments TSV (``# kitti360 segment plan`` + plan parameters, header, rows) and ``<path>.dropped.tsv``"""
    lines = [
        "# kitti360 segment plan " + " ".join(f"{k}={v}" for k, v in plan.items()),
        "\t".join(SEGMENT_TABLE_COLUMNS),
    ]
    path.write_text("\n".join(lines + segment_table_rows(segments)) + "\n")
    dropped_lines = ["drive\tfirst_frame\tlast_frame\tframes\tseconds\treason"]
    for d in dropped:
        ts = frame_ts_us[d.drive]
        seconds = (int(ts[d.last_frame]) - int(ts[d.first_frame])) / 1e6 if len(ts) else 0.0
        dropped_lines.append(
            f"{d.drive}\t{d.first_frame}\t{d.last_frame}\t{d.last_frame - d.first_frame + 1}\t{seconds:.3f}\t{d.reason}"
        )
    UPath(str(path) + ".dropped.tsv").write_text("\n".join(dropped_lines) + "\n")


def read_segment_table(path: UPath) -> List[Kitti360Segment]:
    """Segments of a table written by ``write_segment_table`` (bridged gaps: count only, not the gap list)"""
    out = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#") or line.startswith("segment_id\t"):
            continue
        v = line.split("\t")
        out.append(
            Kitti360Segment(
                segment_id=v[0],
                drive=v[1],
                run=int(v[2]),
                index_in_run=int(v[3]),
                segments_in_run=-1,
                first_frame=int(v[4]),
                last_frame=int(v[5]),
                first_ts_us=int(v[7]),
                last_ts_us=int(v[8]),
                duration_us=int(round(float(v[9]) * 1e6)),
                bridged_gaps=(),
                cut_before=v[12],
                cut_after=v[13],
            )
        )
    return out


def read_drive_frames(
    root_dir: UPath,
    drive: str,
    cameras: Dict[str, Tuple[str, str]],
    label_coverage: str = "auto",
    bbox_set: str = "train",
) -> DriveFrames:
    """``DriveFrames`` of a drive from listings and text files only.

    Args:
        cameras: camera_id -> (KITTI-360 folder ``image_0X``, image subfolder ``data_rect`` / ``data_rgb``)
        label_coverage: ``auto`` (semantic windows, else static-box windows), ``semantic-windows``,
            ``static-boxes`` or ``none``
    """
    velodyne = root_dir / "data_3d_raw" / drive / "velodyne_points"
    frame_ts = read_timestamps_us(velodyne / "timestamps.txt")
    n = len(frame_ts)

    def present(indices: Sequence[int]) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        idx = np.asarray([i for i in indices if 0 <= i < n], dtype=np.int64)
        mask[idx] = True
        return mask

    lidar = present(list_frame_indices(velodyne / "data", ".bin"))
    camera_masks: Dict[str, np.ndarray] = {}
    camera_max_dt: Dict[str, int] = {}
    for camera_id, (folder, subdir) in cameras.items():
        cam_dir = root_dir / "data_2d_raw" / drive / folder
        images = present(list_frame_indices(cam_dir / subdir, ".png"))
        camera_masks[camera_id], camera_max_dt[camera_id] = camera_frame_mask(
            images, read_timestamps_us(cam_dir / "timestamps.txt"), frame_ts
        )

    pose_frames, T_world_pose = read_poses(root_dir / "data_poses" / drive / "poses.txt")
    posed, _ = valid_pose_rows(pose_frames, T_world_pose, frame_ts)

    labelled: Optional[np.ndarray] = None
    source = "none"
    if label_coverage != "none":
        windows = None
        if label_coverage in ("auto", "semantic-windows"):
            windows = read_semantic_windows(root_dir / "data_3d_semantics" / "train" / drive / "static")
            source = "semantic-windows"
            if windows is None and label_coverage == "semantic-windows":
                raise ValueError(f"{drive}: no data_3d_semantics/train/{drive}/static folder")
        if windows is None:
            windows = static_box_coverage(read_boxes(root_dir / "data_3d_bboxes" / bbox_set / f"{drive}.xml"))
            source = "static-boxes"
        labelled = coverage_mask(windows, n)
    return DriveFrames(drive, frame_ts, lidar, camera_masks, posed, labelled, source, camera_max_dt)
