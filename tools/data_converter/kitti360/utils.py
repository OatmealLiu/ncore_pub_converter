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

import xml.etree.ElementTree as ET

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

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
