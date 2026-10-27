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

"""aiMotive Multimodal Dataset specific constants, readers and calibration helpers for the NCore V4 converter.

A clip lives in ``<root>/<split>/<category>/<clip>`` with ``sensor/`` (calibration, cameras, radars,
GNSS/INS) and ``dynamic/`` (lidar windows, 3D/2D boxes). Every per-frame file is keyed by a 15 Hz camera
frame id; ``sensor/camera/sync_frame2host.json`` maps frame ids to the common host clock (ns). The
public devkit (aimotive-dataset-loader) is not required; the files are read directly.
"""

from __future__ import annotations

import json

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath


# --- Sensor IDs ------------------------------------------------------------------
# NCore sensor id -> aiMotive sensor label (= folder name)
CAMERA_MAP: Dict[str, str] = {
    "camera_front_stereo_left": "F_MIDLONGRANGECAM_CL",
    "camera_front_stereo_right": "F_MIDLONGRANGECAM_CR",
    "camera_rear": "B_MIDRANGECAM_C",
    "camera_fisheye_left": "M_FISHEYE_L",
    "camera_fisheye_right": "M_FISHEYE_R",
}
LIDAR_ID = "lidar_top"
LIDAR_LABEL = "M_LIDAR_M"
# F_LRR_C_FW4 (other firmware, every 6th frame of 18 clips) is not converted
RADAR_MAP: Dict[str, str] = {
    "radar_front": "F_LRR_C",
    "radar_rear": "B_LRR_C",
}

# aiMotive ObjectType -> NCore class id (the 14 native classes, snake_cased)
AIMOTIVE_CATEGORY_MAP: Dict[str, str] = {
    "BICYCLE": "bicycle",
    "BUS": "bus",
    "CAR": "car",
    "MOTORCYCLE": "motorcycle",
    "OTHER-OBJECT": "other_object",
    "OTHER-RIDEABLE": "other_rideable",
    "PEDESTRIAN": "pedestrian",
    "PICKUP": "pickup",
    "RIDER": "rider",
    "SHOPPING-CART": "shopping_cart",
    "TRAILER": "trailer",
    "TRAIN": "train",
    "TRUCK": "truck",
    "VAN": "van",
}

FRAME_PERIOD_NS = 66_666_667  # nominal 15 Hz camera frame period


def class_id_from_object_type(object_type: str) -> str:
    """aiMotive ``ObjectType`` -> NCore class id (unknown types fall back to their snake_cased name)."""
    mapped = AIMOTIVE_CATEGORY_MAP.get(object_type)
    if mapped is not None:
        return mapped
    return object_type.strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")


# --- Discovery --------------------------------------------------------------------


def read_json(path: UPath) -> Any:
    with path.open("r") as f:
        return json.load(f)


def find_clips(root_dir: UPath) -> Dict[str, UPath]:
    """Clip name -> clip directory for all ``<root>/<split>/<category>/<clip>`` folders."""
    clips: Dict[str, UPath] = {}
    for split_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        for category_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for clip_dir in sorted(p for p in category_dir.iterdir() if p.is_dir()):
                if (clip_dir / "sensor").is_dir() and (clip_dir / "dynamic").is_dir():
                    clips[clip_dir.name] = clip_dir
    return clips


def is_valid_clip(clip_dir: UPath) -> bool:
    """A clip is converted if it has ego poses and 3D box annotations."""
    box_dir = clip_dir / "dynamic" / "box" / "3d_body"
    return (clip_dir / "sensor" / "gnssins" / "egomotion.json").exists() and box_dir.is_dir() and any(box_dir.iterdir())


def frame_id_from_name(name: str) -> int:
    """``<LABEL>_0012345.jpg`` / ``frame_0012345.laz`` -> 12345."""
    return int(name.rsplit(".", 1)[0].rsplit("_", 1)[1])


def list_frame_files(folder: UPath) -> Dict[int, UPath]:
    """Frame id -> file for all files of a per-frame sensor folder."""
    if not folder.is_dir():
        return {}
    return {frame_id_from_name(p.name): p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")}


# --- Time -------------------------------------------------------------------------


class FrameClock:
    """Maps 15 Hz camera frame ids to host time (ns).

    ``sync_frame2host.json`` covers the whole recording session; for ids it lacks (a few clips miss the
    ids just around the clip), the time is extrapolated linearly from the nearest known id with the
    median frame period of the session.
    """

    def __init__(self, sync_frame2host: Dict[str, int]) -> None:
        self._sync = {int(k): int(v) for k, v in sync_frame2host.items()}
        ids = np.array(sorted(self._sync), dtype=np.int64)
        assert len(ids) >= 2, "sync_frame2host.json needs at least two frames"
        times = np.array([self._sync[i] for i in ids], dtype=np.int64)
        consecutive = np.diff(ids) == 1
        self.period_ns = int(np.median(np.diff(times)[consecutive])) if consecutive.any() else FRAME_PERIOD_NS
        self._ids = ids

    def __call__(self, frame_id: int) -> int:
        t = self._sync.get(frame_id)
        if t is not None:
            return t
        nearest = int(self._ids[np.argmin(np.abs(self._ids - frame_id))])
        return self._sync[nearest] + (frame_id - nearest) * self.period_ns


def ns_to_us(t_ns) -> np.ndarray:
    """Host ns -> us (uint64), truncating like the other NCore converters."""
    return (np.asarray(t_ns, dtype=np.int64) // 1000).astype(np.uint64)


# --- Poses / calibration ------------------------------------------------------------


def orthonormalize(T: np.ndarray) -> np.ndarray:
    """Project the rotation block(s) of 4x4 transform(s) onto SO(3) (the source rounds entries to 1e-5)."""
    T = np.array(T, dtype=np.float64, copy=True)
    U, _, Vt = np.linalg.svd(T[..., :3, :3])
    R = U @ Vt
    det = np.linalg.det(R)
    if np.any(det < 0):  # pragma: no cover - guards against reflections from degenerate input
        U[det < 0, :, -1] *= -1
        R = U @ Vt
    T[..., :3, :3] = R
    return T


def read_ego_poses(egomotion: Dict[str, List[float]]) -> Dict[int, np.ndarray]:
    """``egomotion.json`` (frame id -> row-major 4x4 ``RT_ECEF_body``) -> frame id -> body -> ECEF pose."""
    return {int(k): orthonormalize(np.asarray(v, dtype=np.float64).reshape(4, 4)) for k, v in egomotion.items()}


def lidar_rotation_from_ypr(yaw_pitch_roll_deg: List[float]) -> np.ndarray:
    """Lidar sensor -> body rotation from the calibration's ``yaw_pitch_roll_deg``.

    Used for clips whose calibration lacks ``RT_body_from_sensor`` for the lidar. The convention
    ``Rz(yaw) Ry(-pitch) Rx(-roll) Rz(-90 deg)`` (Pandar native frame: y forward, x right) reproduces the
    full RT exactly where both are given and yields sub-0.02 deg sharp elevation rings otherwise.
    """
    yaw, pitch, roll = np.radians(np.asarray(yaw_pitch_roll_deg, dtype=np.float64))
    return (
        Rotation.from_euler("z", yaw)
        * Rotation.from_euler("y", -pitch)
        * Rotation.from_euler("x", -roll)
        * Rotation.from_euler("z", -np.pi / 2)
    ).as_matrix()


def sensor_to_body(calibration: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    """Static sensor -> body transform of a calibration entry and its source (``rt`` or ``yaw_pitch_roll``)."""
    if "RT_body_from_sensor" in calibration:
        return orthonormalize(np.asarray(calibration["RT_body_from_sensor"], dtype=np.float64)), "rt"
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = lidar_rotation_from_ypr(calibration["yaw_pitch_roll_deg"])
    T[:3, 3] = calibration["pos_meter"]
    return T, "yaw_pitch_roll"


# --- Camera models --------------------------------------------------------------------


def mei_distorted_radius(theta: np.ndarray, xi: float, distortion: List[float]) -> np.ndarray:
    """Radial distortion of the Mei / unified camera model at ray angle(s) ``theta``.

    ``r_u = sin(theta) / (cos(theta) + xi)`` followed by the radial terms ``(1 + k1 r^2 + k2 r^4 + k3 r^6)``
    (aiMotive stores ``[k1, k2, p1, p2, k3]``; the tangential terms are zero for all fisheyes).
    """
    k1, k2 = float(distortion[0]), float(distortion[1])
    k3 = float(distortion[4]) if len(distortion) > 4 else 0.0
    r_u = np.sin(theta) / (np.cos(theta) + xi)
    r2 = r_u * r_u
    return r_u * (1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2)


@dataclass
class FisheyeFit:
    """Kannala-Brandt (OpenCV fisheye) approximation of a Mei camera."""

    focal_length: np.ndarray  # [2] float32
    principal_point: np.ndarray  # [2] float32
    radial_coeffs: np.ndarray  # [4] float32
    fit_max_angle: float  # [rad] upper end of the fitted angle range
    max_residual_px: float
    median_residual_px: float


def fit_kannala_brandt_to_mei(
    focal_length: List[float],
    principal_point: List[float],
    xi: float,
    distortion: List[float],
    resolution: Tuple[int, int],
    monotonic_margin_rad: float = np.radians(2.0),
    corner_margin_rad: float = np.radians(5.0),
) -> FisheyeFit:
    """Fit OpenCV fisheye ``[k1..k4]`` to a Mei camera.

    With ``f' = f / (1 + xi)`` (same principal point) both models share the ray direction in the image
    plane, so only the radial profile needs to match: ``theta (1 + k1 theta^2 + ... + k4 theta^8)`` is
    fitted to ``g(theta) = (1 + xi) r_mei(theta)`` by linear least squares. The fit range ends at the
    smaller of (a) where the Mei profile stops increasing (minus a margin; the published calibration is
    invalid beyond, which for the side fisheyes is inside the image) and (b) the image corner angle plus
    a margin.
    """
    fx, fy = float(focal_length[0]), float(focal_length[1])
    cx, cy = float(principal_point[0]), float(principal_point[1])
    theta = np.linspace(1e-4, np.radians(179.0), 40_000)
    r_d = mei_distorted_radius(theta, xi, distortion)

    decreasing = np.nonzero(np.diff(r_d) <= 0)[0]
    theta_monotonic = float(theta[decreasing[0]]) if len(decreasing) else float(theta[-1])
    limit = theta_monotonic - monotonic_margin_rad

    W, H = resolution
    corners = np.array([[0.0, 0.0], [W, 0.0], [0.0, H], [W, H]])
    r_corner = float(np.max(np.hypot((corners[:, 0] - cx) / fx, (corners[:, 1] - cy) / fy)))
    reach = np.nonzero(r_d[theta <= theta_monotonic] >= r_corner)[0]
    if len(reach):
        limit = min(limit, float(theta[reach[0]]) + corner_margin_rad)

    mask = theta <= limit
    th = theta[mask]
    g = (1.0 + xi) * r_d[mask]
    A = np.stack([th**3, th**5, th**7, th**9], axis=1)
    k, *_ = np.linalg.lstsq(A, g - th, rcond=None)
    fitted = th * (1.0 + k[0] * th**2 + k[1] * th**4 + k[2] * th**6 + k[3] * th**8)
    residual_px = np.abs(fitted - g) * max(fx, fy) / (1.0 + xi)

    return FisheyeFit(
        focal_length=np.array([fx / (1.0 + xi), fy / (1.0 + xi)], dtype=np.float32),
        principal_point=np.array([cx, cy], dtype=np.float32),
        radial_coeffs=k.astype(np.float32),
        fit_max_angle=limit,
        max_residual_px=float(residual_px.max()),
        median_residual_px=float(np.median(residual_px)),
    )


# --- Lidar --------------------------------------------------------------------------


@dataclass
class LidarStream:
    """De-duplicated lidar point stream of a clip (body frame, raw / not motion-compensated)."""

    xyz_body: np.ndarray  # [N, 3] float64 [m]
    timestamp_ns: np.ndarray  # [N] int64 host ns, non-decreasing
    intensity: np.ndarray  # [N] uint16 (0..254)
    raw_point_count: int  # points read before de-duplication


def merge_lidar_windows(windows: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> LidarStream:
    """Merge time-ordered, overlapping lidar windows into one de-duplicated point stream.

    aiMotive ships one ``.laz`` per 15 Hz camera frame, each a 100 ms window of the 10 Hz lidar, so
    consecutive windows overlap by ~33 ms with byte-identical points. Windows are processed in order and
    only points later than the last accepted time are kept; points that share the boundary timestamp are
    de-duplicated by their (integer, mm) coordinates.

    Args:
        windows: per window ``(xyz_mm [N,3] int64, timestamp_ns [N] int64, intensity [N] uint16)``, each
            sorted by time, windows ordered by frame id
    """
    xyz_parts: List[np.ndarray] = []
    t_parts: List[np.ndarray] = []
    i_parts: List[np.ndarray] = []
    last_t: Optional[int] = None
    boundary_keys: set = set()
    raw = 0
    for xyz_mm, t, intensity in windows:
        raw += len(t)
        if not len(t):
            continue
        order = np.argsort(t, kind="stable")
        xyz_mm, t, intensity = xyz_mm[order], t[order], intensity[order]
        if last_t is None:
            keep = np.ones(len(t), dtype=bool)
        else:
            keep = t > last_t
            at_boundary = np.nonzero(t == last_t)[0]
            for idx in at_boundary:
                if tuple(xyz_mm[idx].tolist()) not in boundary_keys:
                    keep[idx] = True
        if not keep.any():
            continue
        xyz_k, t_k, i_k = xyz_mm[keep], t[keep], intensity[keep]
        xyz_parts.append(xyz_k)
        t_parts.append(t_k)
        i_parts.append(i_k)
        t_max = int(t_k.max())
        keys = {tuple(r) for r in xyz_k[t_k == t_max].tolist()}
        boundary_keys = boundary_keys | keys if t_max == last_t else keys
        last_t = t_max

    if not t_parts:
        return LidarStream(np.empty((0, 3)), np.empty((0,), np.int64), np.empty((0,), np.uint16), raw)
    t_all = np.concatenate(t_parts)
    order = np.argsort(t_all, kind="stable")
    return LidarStream(
        xyz_body=(np.concatenate(xyz_parts)[order].astype(np.float64) * 1e-3),
        timestamp_ns=t_all[order],
        intensity=np.concatenate(i_parts)[order],
        raw_point_count=raw,
    )


def read_laz_window(path: UPath) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One aiMotive ``.laz`` window -> (xyz [mm, int64], gps_time [host ns, int64], intensity [uint16])."""
    import laspy

    with path.open("rb") as f:
        las = laspy.read(f)
    # LAS stores coordinates as scaled integers; aiMotive uses scale 1e-3 (mm) and zero offset
    scale = np.asarray(las.header.scales, dtype=np.float64)
    offset = np.asarray(las.header.offsets, dtype=np.float64)
    assert np.allclose(scale, 1e-3) and np.allclose(offset, 0.0), f"Unexpected LAS scale/offset {scale} {offset}"
    xyz_mm = np.stack([np.asarray(las.X), np.asarray(las.Y), np.asarray(las.Z)], axis=1).astype(np.int64)
    t_ns = np.rint(np.asarray(las.gps_time, dtype=np.float64)).astype(np.int64)
    return xyz_mm, t_ns, np.asarray(las.intensity, dtype=np.uint16)


def assign_revolutions(xyz_sensor: np.ndarray, timestamp_ns: np.ndarray, cut_azimuth_rad: float) -> np.ndarray:
    """Revolution index per point for a spinning lidar, cutting each revolution at ``cut_azimuth_rad``.

    Points sharing a timestamp (one firing packet) get the same index, so revolutions are cut cleanly
    in time. The packet azimuth (circular mean) is unwrapped over time; the spin direction follows from
    its trend. A new revolution starts each time the unwrapped azimuth passes ``cut_azimuth_rad``.

    Returns:
        [N] int64 revolution index starting at 0
    """
    if not len(timestamp_ns):
        return np.empty((0,), dtype=np.int64)
    azimuth = np.arctan2(xyz_sensor[:, 1], xyz_sensor[:, 0])
    t_unique, inverse = np.unique(timestamp_ns, return_inverse=True)
    phase = np.unwrap(np.arctan2(np.bincount(inverse, np.sin(azimuth)), np.bincount(inverse, np.cos(azimuth))))
    spin = np.sign(phase[-1] - phase[0]) if len(phase) > 1 else -1.0
    if spin < 0:  # clockwise: azimuth decreases over time
        revolution = np.floor((cut_azimuth_rad - phase) / (2.0 * np.pi))
    else:
        revolution = np.floor((phase - cut_azimuth_rad) / (2.0 * np.pi))
    revolution = revolution.astype(np.int64)
    return (revolution - revolution.min())[inverse]


# --- Radar ----------------------------------------------------------------------------


def radar_targets_to_arrays(targets: List[Dict[str, float]]) -> Dict[str, np.ndarray]:
    """Smartmicro targets (spherical, sensor frame FLU) -> unit directions, ranges and attributes."""
    n = len(targets)
    az = np.array([t["azimuth"] for t in targets], dtype=np.float64).reshape(n)
    el = np.array([t["elevation"] for t in targets], dtype=np.float64).reshape(n)
    direction = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1).reshape(n, 3)

    def field(name: str) -> np.ndarray:
        return np.array([t.get(name, np.nan) for t in targets], dtype=np.float32).reshape(n)

    return {
        "direction": direction.astype(np.float32),
        "distance_m": field("range"),
        "radial_velocity_m_s": field("speed"),
        "rcs": field("rcs"),
        "power_db": field("power"),
        "noise_db": field("noise"),
    }


# --- Cuboids --------------------------------------------------------------------------


def box_to_bbox3_array(obj: Dict[str, Any]) -> np.ndarray:
    """aiMotive 3D box -> NCore ``BBox3`` array ``[cx, cy, cz, length, width, height, rx, ry, rz]``.

    ``Origin`` is the geometric centre, ``Extent X/Y/Z`` are length / width / height along the box axes and
    the orientation is a full quaternion (W, X, Y, Z fields); roll and pitch are kept (XYZ Euler).
    """
    quat_xyzw = [
        obj["BoundingBox3D Orientation Quat X"],
        obj["BoundingBox3D Orientation Quat Y"],
        obj["BoundingBox3D Orientation Quat Z"],
        obj["BoundingBox3D Orientation Quat W"],
    ]
    rx, ry, rz = Rotation.from_quat(quat_xyzw).as_euler("xyz")
    return np.array(
        [
            obj["BoundingBox3D Origin X"],
            obj["BoundingBox3D Origin Y"],
            obj["BoundingBox3D Origin Z"],
            obj["BoundingBox3D Extent X"],
            obj["BoundingBox3D Extent Y"],
            obj["BoundingBox3D Extent Z"],
            rx,
            ry,
            rz,
        ],
        dtype=np.float32,
    )
