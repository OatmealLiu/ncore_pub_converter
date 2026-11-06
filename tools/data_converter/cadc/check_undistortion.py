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

"""Check whether CADC camera images are undistorted (read-only; numpy, scipy, PIL and ncore only).

``lidar-edges PATHS...``: converted CADC sequences (old or new). LiDAR depth-edge points (foreground returns next to
a depth jump, within one VLP-32C ring) are projected into each camera with the calibration's plumb_bob distortion
scaled by ``alpha`` (0 = undistorted image, 1 = distorted image) and, at ``alpha = 0``, with the focal length scaled
by ``s``. Per ``alpha`` / ``s``: the share of points within 3 px of an image edge in the image periphery (normalised
pinhole radius >= 0.7, where the two models differ by 34 px or more). ``--control`` repeats the scan on the same
frames re-distorted with the calibration (expected ``alpha`` near 1). Verdicts per camera, pooled per calibration
group (2018, 2019): UNDISTORTED / DISTORTED / INCONCLUSIVE; overall CONFIRMED when, in each group, >= 7 of 8 cameras
are UNDISTORTED, none DISTORTED, and the control finds ``alpha`` in [0.7, 1.3] for >= 7 of 8 cameras.

``raw-identity --root-dir R --sequence-id ID``: labelled image vs the converter's undistortion of the raw image with
the same timestamp (needs the raw release): grey MAD, channel means, corner-tile phase correlation.

    bazel run //tools/data_converter/cadc:check_undistortion -- lidar-edges <old>/2018_03_06_0001 ... \\
        --frames 50 --control --json-out /tmp/cadc_undistortion.json
    bazel run //tools/data_converter/cadc:check_undistortion -- raw-identity --root-dir <raw>/cadc/cadcd \\
        --sequence-id 2018_03_06_0001 --frames 10 --json-out /tmp/cadc_identity.json
"""

from __future__ import annotations

import io
import json
import logging

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import click
import numpy as np

from PIL import Image
from scipy import ndimage
from upath import UPath

from ncore.impl.data.types import PinholeCameraModelParameters
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import CameraSensorComponent, LidarSensorComponent, SequenceComponentGroupsReader
from tools.data_converter.cadc.utils import (
    CAMERA_MAP,
    LIDAR_ID,
    CadcUndistorter,
    match_timestamps,
    read_calibration,
    read_raw_stream,
    read_rgb,
    read_timestamps_us,
    split_sequence_id,
)


# VLP-32C beam elevations (deg), measured on CADC sweeps (tmp_reports/cadc_raw_format.md section 6)
VLP32C_ELEVATION_DEG: Tuple[float, ...] = (
    -24.9, -15.6, -11.3, -8.8, -7.2, -6.1, -5.3, -4.6, -3.9, -3.6, -3.3, -2.9, -2.6, -2.3, -1.9, -1.6,
    -1.3, -0.9, -0.6, -0.3, 0.1, 0.4, 0.7, 1.1, 1.4, 1.7, 2.4, 3.4, 4.7, 7.1, 10.4, 15.1,
)  # fmt: skip

EDGE_RANGE_M = (3.0, 40.0)
EDGE_PERCENTILE = 98.5  # of the non-maximum-suppressed gradient magnitudes (see image_edge_mask)
EDGE_MAX_GAP_DEG = 0.6
ALPHAS = np.round(np.arange(-0.5, 1.5 + 1e-9, 0.05), 3)
SCALES = np.round(np.arange(0.95, 1.05 + 1e-9, 0.005), 4)
RING_LIMITS = (0.35, 0.7)  # normalised pinhole radius: inner < 0.35 <= mid < 0.7 <= outer
MAX_RADIUS = 1.45
DIST_CAP_PX = 25.0
INLIER_PX = 3.0
MIN_OUTER_POINTS = 500
RATIO_MIN = 1.25
MIN_PATH_M = 20.0


# ---------------------------------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------------------------------


def lidar_edge_mask(direction: np.ndarray, distance_m: np.ndarray) -> np.ndarray:
    """Foreground depth-edge returns: within a ring, in firing order, one azimuth neighbour (< 0.6 deg away) is
    farther by more than max(0.5 m, 15 %) and the other continuous (< max(0.15 m, 3 %)); range 3-40 m"""
    d = np.asarray(direction, dtype=np.float64)
    r = np.asarray(distance_m, dtype=np.float64)
    elevation = np.degrees(np.arcsin(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1.0, 1.0)))
    ring = np.abs(elevation[:, None] - np.asarray(VLP32C_ELEVATION_DEG)[None, :]).argmin(axis=1)
    azimuth = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    out = np.zeros(len(r), dtype=bool)
    for k in np.unique(ring):
        idx = np.flatnonzero(ring == k)  # firing order
        if len(idx) < 3:
            continue
        rr, az = r[idx], azimuth[idx]
        gap = np.abs((np.diff(az) + 180.0) % 360.0 - 180.0)
        jump = np.diff(rr)  # next minus this
        # neighbours of point i (1 .. n-2): previous (i-1) and next (i+1)
        prev_ok, next_ok = gap[:-1] < EDGE_MAX_GAP_DEG, gap[1:] < EDGE_MAX_GAP_DEG
        mid = rr[1:-1]
        prev_delta, next_delta = -jump[:-1], jump[1:]  # neighbour minus this
        far = np.maximum(0.5, 0.15 * mid)
        cont = np.maximum(0.15, 0.03 * mid)
        edge = ((prev_delta > far) & (np.abs(next_delta) < cont)) | ((next_delta > far) & (np.abs(prev_delta) < cont))
        edge &= prev_ok & next_ok & (mid >= EDGE_RANGE_M[0]) & (mid <= EDGE_RANGE_M[1])
        out[idx[1:-1]] = edge
    return out


def image_edge_mask(
    grey: np.ndarray, region: Optional[np.ndarray] = None, percentile: Optional[float] = None
) -> np.ndarray:
    """Edges of a grey image: Gaussian sigma 1.5 px, Sobel, non-maximum suppression along 4 gradient directions,
    then the ridge pixels above the ``EDGE_PERCENTILE``-th percentile of the ridge magnitudes (inside ``region``).

    A threshold at a percentile of all pixel magnitudes keeps the snow texture: on the snowiest drive 60 % of the
    LiDAR edge points lie within 3 px of an edge for every distortion scale, and the scan cannot tell the models
    apart. Ranking the ridges keeps the strong edges only (about 1 % of the pixels), like Canny's upper threshold.
    """
    g = ndimage.gaussian_filter(np.asarray(grey, dtype=np.float32), 1.5)
    gx, gy = ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    angle = (np.round(np.degrees(np.arctan2(gy, gx)) / 45.0).astype(np.int64)) % 4  # 0: x, 1: diag, 2: y, 3: anti
    padded = np.pad(mag, 1)
    h, w = mag.shape
    ridge = np.zeros_like(mag, dtype=bool)
    for k, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        a = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        b = padded[1 - dy : 1 - dy + h, 1 - dx : 1 - dx + w]
        ridge |= (angle == k) & (mag >= a) & (mag >= b)
    ridge &= mag > 0
    if region is not None:
        ridge &= region
    if not ridge.any():
        return ridge
    return ridge & (mag >= np.percentile(mag[ridge], EDGE_PERCENTILE if percentile is None else percentile))


def image_edge_distance(grey: np.ndarray, region: Optional[np.ndarray] = None) -> np.ndarray:
    """Distance [px] of every pixel to the nearest edge (edges only inside ``region`` when given)"""
    edges = image_edge_mask(grey, region)
    if not edges.any():
        return np.full(edges.shape, np.inf, dtype=np.float32)
    return ndimage.distance_transform_edt(~edges).astype(np.float32)


def static_pixel_mask(greys: Sequence[np.ndarray], max_std: float = 4.0, dilate_px: int = 15) -> np.ndarray:
    """Pixels that barely change over the frames of a moving drive (ego body, mounts), dilated"""
    stack = np.stack([np.asarray(g, dtype=np.float32) for g in greys])
    static = stack.std(axis=0) < max_std
    return ndimage.binary_dilation(static, iterations=dilate_px)


def project_plumb_bob(
    xyz_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float, coeffs: Tuple[float, float, float, float, float]
) -> np.ndarray:
    """Pinhole + plumb_bob ``(k1, k2, p1, p2, k3)`` projection of camera-frame points (x right, y down, z forward)"""
    k1, k2, p1, p2, k3 = coeffs
    x = xyz_cam[:, 0] / xyz_cam[:, 2]
    y = xyz_cam[:, 1] / xyz_cam[:, 2]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], axis=1)


@dataclass
class CameraScan:
    """Edge-alignment scan of one camera (counts, so scans of several sequences can be pooled)"""

    camera_id: str
    points_outer: int
    alphas: np.ndarray
    inliers_outer: np.ndarray  # [A] outer points within INLIER_PX of an edge, per alpha
    distsum_outer: np.ndarray  # [A] sum of min(distance, DIST_CAP_PX) over outer points
    inliers_mid: np.ndarray
    points_mid: int
    scales: np.ndarray
    inliers_scale: np.ndarray  # [S] outer inliers per focal scale at alpha 0

    @property
    def inlier_outer(self) -> np.ndarray:
        return self.inliers_outer / max(self.points_outer, 1)

    @property
    def meandist_outer(self) -> np.ndarray:
        return self.distsum_outer / max(self.points_outer, 1)

    @property
    def alpha_hat(self) -> float:
        return float(self.alphas[int(np.argmax(self.inliers_outer))])

    @property
    def scale_hat(self) -> float:
        return float(self.scales[int(np.argmax(self.inliers_scale))])

    def __add__(self, other: CameraScan) -> CameraScan:
        return CameraScan(
            self.camera_id,
            self.points_outer + other.points_outer,
            self.alphas,
            self.inliers_outer + other.inliers_outer,
            self.distsum_outer + other.distsum_outer,
            self.inliers_mid + other.inliers_mid,
            self.points_mid + other.points_mid,
            self.scales,
            self.inliers_scale + other.inliers_scale,
        )

    def to_json(self) -> Dict[str, Any]:
        i0 = int(np.argmin(np.abs(self.alphas)))
        i1 = int(np.argmin(np.abs(self.alphas - 1.0)))
        return {
            "camera_id": self.camera_id,
            "points_outer": self.points_outer,
            "points_mid": self.points_mid,
            "alpha_hat": self.alpha_hat,
            "scale_hat": self.scale_hat,
            "inlier_outer_at_alpha_hat": round(float(self.inlier_outer.max()), 4),
            "inlier_outer_alpha0": round(float(self.inlier_outer[i0]), 4),
            "inlier_outer_alpha1": round(float(self.inlier_outer[i1]), 4),
            "meandist_outer_alpha0_px": round(float(self.meandist_outer[i0]), 3),
            "meandist_outer_alpha1_px": round(float(self.meandist_outer[i1]), 3),
            "inlier_outer_by_alpha": {f"{a:+.2f}": round(float(v), 4) for a, v in zip(self.alphas, self.inlier_outer)},
            "verdict": judge(self),
            "scale_warn": not (0.97 <= self.scale_hat <= 1.03),
        }


def empty_scan(camera_id: str) -> CameraScan:
    return CameraScan(
        camera_id, 0, ALPHAS, np.zeros(len(ALPHAS)), np.zeros(len(ALPHAS)), np.zeros(len(ALPHAS)), 0, SCALES,
        np.zeros(len(SCALES)),
    )  # fmt: skip


def judge(scan: CameraScan) -> str:
    """UNDISTORTED / DISTORTED / INCONCLUSIVE from the pooled outer-ring scan"""
    if scan.points_outer < MIN_OUTER_POINTS:
        return "INCONCLUSIVE"
    share = scan.inlier_outer
    best = float(share.max())
    at0 = float(share[int(np.argmin(np.abs(scan.alphas)))])
    at1 = float(share[int(np.argmin(np.abs(scan.alphas - 1.0)))])
    a = scan.alpha_hat
    if -0.3 <= a <= 0.3 and at1 > 0 and best / at1 >= RATIO_MIN:
        return "UNDISTORTED"
    if 0.7 <= a <= 1.3 and at0 > 0 and best / at0 >= RATIO_MIN:
        return "DISTORTED"
    return "INCONCLUSIVE"


def scan_points(
    scan: CameraScan,
    xyz_cam: np.ndarray,
    dist_map: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    coeffs: np.ndarray,
    exclude: Optional[np.ndarray] = None,
) -> None:
    """Add one frame's edge points to ``scan`` (points kept only if valid for every alpha and scale)"""
    fx, fy, cx, cy = intrinsics
    h, w = dist_map.shape
    p = xyz_cam[xyz_cam[:, 2] > 1.0]
    if not len(p):
        return
    rn = np.hypot(p[:, 0] / p[:, 2], p[:, 1] / p[:, 2])
    p, rn = p[rn < MAX_RADIUS], rn[rn < MAX_RADIUS]
    projections = [project_plumb_bob(p, fx, fy, cx, cy, tuple(float(a) * coeffs)) for a in ALPHAS]
    projections += [project_plumb_bob(p, s * fx, s * fy, cx, cy, (0.0, 0.0, 0.0, 0.0, 0.0)) for s in SCALES]
    valid = np.ones(len(p), dtype=bool)
    pixels = []
    for uv in projections:
        u, v = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = np.clip(u, 0, w - 1), np.clip(v, 0, h - 1)
        if exclude is not None:
            inside &= ~exclude[v, u]
        valid &= inside
        pixels.append((u, v))
    outer, mid = valid & (rn >= RING_LIMITS[1]), valid & (rn >= RING_LIMITS[0]) & (rn < RING_LIMITS[1])
    scan.points_outer += int(outer.sum())
    scan.points_mid += int(mid.sum())
    for k, (u, v) in enumerate(pixels):
        d = np.minimum(dist_map[v, u], DIST_CAP_PX)
        if k < len(ALPHAS):
            scan.inliers_outer[k] += int((d[outer] <= INLIER_PX).sum())
            scan.distsum_outer[k] += float(d[outer].sum())
            scan.inliers_mid[k] += int((d[mid] <= INLIER_PX).sum())
        else:
            scan.inliers_scale[k - len(ALPHAS)] += int((d[outer] <= INLIER_PX).sum())


# ---------------------------------------------------------------------------------------------------------------------
# lidar-edges
# ---------------------------------------------------------------------------------------------------------------------


def _decode_grey(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("L"), dtype=np.float32)


def _redistorter(intrinsics: Tuple[float, float, float, float], coeffs: np.ndarray, size: Tuple[int, int]):
    """Rectificator(ideal pinhole -> OpenCV pinhole): re-distorts an undistorted image with the calibration"""
    import torch

    from ncore.impl.sensors.camera import camera_model_from_parameters
    from ncore.impl.sensors.rectification import Rectificator
    from tools.data_converter.cadc.utils import CameraCalibration, ideal_params_from_calib, opencv_params_from_calib

    fx, fy, cx, cy = intrinsics
    cam = CameraCalibration(
        name="",
        width=size[0],
        height=size[1],
        K=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
        distortion=np.asarray(coeffs, dtype=np.float64),
        T_lidar_camera=np.eye(4),
    )
    cpu = torch.device("cpu")
    return Rectificator(
        camera_model_from_parameters(ideal_params_from_calib(cam), cpu, torch.float32),
        camera_model_from_parameters(opencv_params_from_calib(cam), cpu, torch.float32),
    )


def scan_sequence(
    meta_path: str, frames: int, control: bool, distortion: Optional[Mapping[str, Sequence[float]]] = None
) -> Dict[str, Any]:
    """Scans of every camera of one converted CADC sequence (and the re-distorted control)"""
    reader = SequenceComponentGroupsReader([UPath(meta_path)])
    loader = SequenceLoaderV4(reader)
    meta = dict(loader.generic_meta_data)
    lidar_reader = reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
    camera_readers = reader.open_component_readers(CameraSensorComponent.Reader)
    lidar = loader.get_lidar_sensor(LIDAR_ID)
    lidar_ends = lidar.frames_timestamps_us[:, 1].astype(np.int64)
    ref_ts = np.array(
        [
            int(dict(lidar_reader.get_frame_generic_meta_data(int(t))).get("reference_timestamp_us", t))
            for t in lidar_ends
        ]
    )
    rig = np.asarray(loader.pose_graph.evaluate_poses("rig", "world", lidar_ends.astype(np.uint64)))
    path_m = float(np.linalg.norm(np.diff(rig.reshape(-1, 4, 4)[:, :3, 3], axis=0), axis=1).sum())

    # LiDAR edge points in the world frame, per LiDAR frame index (cached)
    cache: Dict[int, np.ndarray] = {}

    def edge_points_world(j: int) -> np.ndarray:
        if j not in cache:
            direction = np.asarray(lidar.get_frame_ray_bundle_direction(j), dtype=np.float64)
            distance = np.asarray(lidar.get_frame_ray_bundle_return_distance_m(j, 0), dtype=np.float64)
            ts = np.asarray(lidar.get_frame_ray_bundle_timestamp_us(j)).astype(np.uint64)
            edge = lidar_edge_mask(direction, distance)
            xyz = direction[edge] * distance[edge, None]
            T = np.asarray(loader.pose_graph.evaluate_poses(LIDAR_ID, "world", ts[edge]), dtype=np.float64)
            T = T.reshape(-1, 4, 4)
            cache[j] = np.einsum("nij,nj->ni", T[:, :3, :3], xyz) + T[:, :3, 3]
        return cache[j]

    scans: Dict[str, Any] = {}
    for camera_id in loader.camera_ids:
        camera = loader.get_camera_sensor(camera_id)
        params = camera.model_parameters
        if not isinstance(params, PinholeCameraModelParameters):
            raise ValueError(f"{camera_id}: expected a pinhole camera model, got {type(params).__name__}")
        fx, fy = (float(x) for x in params.focal_length)
        cx, cy = (float(x) for x in params.principal_point)
        w, h = (int(x) for x in params.resolution)
        camera_meta = dict(camera_readers[camera_id].generic_meta_data)
        stored = camera_meta.get("cadc_plumb_bob_distortion")
        if stored is None:  # CADC-clear: the release drops the coefficients; same cameras as CADC (--calib-dir)
            if distortion is None:
                raise ValueError(f"{camera_id}: no cadc_plumb_bob_distortion in the camera meta; pass --calib-dir")
            stored = distortion[camera_id]
        coeffs = np.asarray(stored, dtype=float)
        coeffs = np.pad(coeffs, (0, max(0, 5 - len(coeffs))))[:5]
        cam_ends = camera.frames_timestamps_us[:, 1].astype(np.int64)
        picked = np.unique(np.linspace(0, len(cam_ends) - 1, min(frames, len(cam_ends))).round().astype(np.int64))
        greys = [_decode_grey(camera.get_frame_data(int(i)).get_encoded_image_data()) for i in picked]
        ego = static_pixel_mask(greys) if path_m >= MIN_PATH_M else None
        scan = empty_scan(camera_id)
        ctrl = empty_scan(camera_id) if control else None
        redistort = _redistorter((fx, fy, cx, cy), coeffs, (w, h)) if control else None
        region = None
        ego_ctrl = None
        if redistort is not None:
            valid = redistort.valid_mask.cpu().numpy()
            region = ndimage.binary_erosion(valid, iterations=5)
            if ego is not None:
                ego_ctrl = redistort.apply(ego.astype(np.uint8) * 255, mode="nearest").cpu().numpy() > 127
        for i, grey in zip(picked.tolist(), greys):
            t_cam = int(cam_ends[i])
            j = int(np.argmin(np.abs(ref_ts - t_cam)))
            xyz_world = edge_points_world(j)
            T_cam_world = np.asarray(
                loader.pose_graph.evaluate_poses("world", camera_id, np.array(t_cam, dtype=np.uint64)), dtype=np.float64
            ).reshape(4, 4)
            xyz_cam = xyz_world @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
            scan_points(scan, xyz_cam, image_edge_distance(grey), (fx, fy, cx, cy), coeffs, ego)
            if ctrl is not None and redistort is not None and region is not None:
                distorted = redistort.apply(grey).cpu().numpy()
                exclude = ~region if ego_ctrl is None else (~region | ego_ctrl)
                scan_points(ctrl, xyz_cam, image_edge_distance(distorted, region), (fx, fy, cx, cy), coeffs, exclude)
        scans[camera_id] = {"scan": scan, "control": ctrl}
    return {"sequence_id": loader.sequence_id, "date": str(meta.get("cadc_date", "")), "path_m": path_m, "scans": scans}


def _group(date: str) -> str:
    return date[:4] if date else "unknown"


def lidar_edges_report(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pooled verdicts per calibration group and the overall rule"""
    pooled: Dict[str, Dict[str, CameraScan]] = {}
    pooled_ctrl: Dict[str, Dict[str, CameraScan]] = {}
    for r in results:
        g = _group(r["date"])
        for camera_id, s in r["scans"].items():
            pooled.setdefault(g, {})
            pooled[g][camera_id] = pooled[g].get(camera_id, empty_scan(camera_id)) + s["scan"]
            if s["control"] is not None:
                pooled_ctrl.setdefault(g, {})
                pooled_ctrl[g][camera_id] = pooled_ctrl[g].get(camera_id, empty_scan(camera_id)) + s["control"]
    groups: Dict[str, Any] = {}
    confirmed = bool(pooled)
    for g, cams in sorted(pooled.items()):
        verdicts = {c: judge(s) for c, s in cams.items()}
        ctrl = pooled_ctrl.get(g, {})
        ctrl_ok = {c: 0.7 <= s.alpha_hat <= 1.3 for c, s in ctrl.items()}
        n = len(cams)
        ok = (
            sum(v == "UNDISTORTED" for v in verdicts.values()) >= n - 1
            and not any(v == "DISTORTED" for v in verdicts.values())
            and len(ctrl_ok) == n
            and sum(ctrl_ok.values()) >= n - 1
        )
        confirmed &= ok
        groups[g] = {
            "cameras": {c: s.to_json() for c, s in cams.items()},
            "control": {c: s.to_json() for c, s in ctrl.items()},
            "control_alpha_ok": ctrl_ok,
            "confirmed": ok,
        }
    return {
        "sequences": [{"sequence_id": r["sequence_id"], "date": r["date"], "path_m": r["path_m"]} for r in results],
        "groups": groups,
        "overall": "CONFIRMED" if confirmed else "NOT CONFIRMED",
    }


# ---------------------------------------------------------------------------------------------------------------------
# raw-identity
# ---------------------------------------------------------------------------------------------------------------------


def _area_down2(grey: np.ndarray) -> np.ndarray:
    h, w = grey.shape[0] // 2 * 2, grey.shape[1] // 2 * 2
    g = grey[:h, :w]
    return 0.25 * (g[0::2, 0::2] + g[1::2, 0::2] + g[0::2, 1::2] + g[1::2, 1::2])


def phase_shift(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Sub-pixel (dx, dy) by which ``b`` is shifted relative to ``a`` (phase correlation, parabolic peak)"""
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * window)
    fb = np.fft.fft2((b - b.mean()) * window)
    cross = np.conj(fa) * fb
    corr = np.real(np.fft.ifft2(cross / (np.abs(cross) + 1e-9)))
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)

    def sub(c_m: float, c_0: float, c_p: float) -> float:
        denom = c_m - 2 * c_0 + c_p
        return 0.0 if denom == 0 else 0.5 * (c_m - c_p) / denom

    h, w = corr.shape
    dy = py + sub(corr[(py - 1) % h, px], corr[py, px], corr[(py + 1) % h, px])
    dx = px + sub(corr[py, (px - 1) % w], corr[py, px], corr[py, (px + 1) % w])
    return float((dx + w / 2) % w - w / 2), float((dy + h / 2) % h - h / 2)


def raw_identity(root_dir: UPath, sequence_id: str, frames: int, raw_subdir: str = "raw") -> Dict[str, Dict[str, Any]]:
    """Labelled image vs the converter's undistortion of the raw image at the same timestamp: per camera, per-frame
    metrics (``judge_identity`` pools them over drives)"""
    date, drive = split_sequence_id(sequence_id)
    drive_dir = root_dir / date / drive
    calib = read_calibration(root_dir / date / "calib")
    out: Dict[str, Dict[str, Any]] = {}
    for camera_id, (index, _) in CAMERA_MAP.items():
        lab_ts = read_timestamps_us(drive_dir / "labeled" / f"image_{index}" / "timestamps.txt")
        stream = read_raw_stream(drive_dir / raw_subdir, f"image_{index}")
        matched = match_timestamps(lab_ts, stream.timestamps_us, 1)
        undistorter = CadcUndistorter(calib.cameras[index])
        picked = np.unique(np.linspace(0, len(lab_ts) - 1, min(frames, len(lab_ts))).round().astype(np.int64))
        mad_lu, mad_lr, channel, shifts = [], [], [], []
        for k in picked.tolist():
            L = read_rgb(drive_dir / "labeled" / f"image_{index}" / "data" / f"{k:010d}.png").astype(np.float32)
            R = read_rgb(stream.path(int(matched[k]))).astype(np.float32)
            U = undistorter.apply(R.astype(np.uint8)).astype(np.float32)
            gl, gr, gu = (_area_down2(x.mean(axis=2)) for x in (L, R, U))
            mad_lu.append(float(np.abs(gl - gu).mean()))
            mad_lr.append(float(np.abs(gl - gr).mean()))
            channel.append(float(np.abs(L.reshape(-1, 3).mean(axis=0) - U.reshape(-1, 3).mean(axis=0)).max()))
            fl, fu = L.mean(axis=2), U.mean(axis=2)
            h, w = fl.shape
            for y0, x0 in ((0, 0), (0, w - 256), (h - 256, 0), (h - 256, w - 256)):
                dx, dy = phase_shift(fl[y0 : y0 + 256, x0 : x0 + 256], fu[y0 : y0 + 256, x0 : x0 + 256])
                shifts.append(float(np.hypot(dx, dy)))
        out[camera_id] = {"mad_lu": mad_lu, "mad_lr": mad_lr, "channel": channel, "shifts": shifts}
    return out


def judge_identity(per_frame: Sequence[Dict[str, List[float]]]) -> Dict[str, Any]:
    """PASS over >= 30 frames: median MAD(L, U) <= 3 grey levels, median MAD(L, R) >= 3 x that, channel means within
    2 levels, corner shifts <= 0.6 px in >= 90 % of tiles"""
    mad_lu = [v for p in per_frame for v in p["mad_lu"]]
    mad_lr = [v for p in per_frame for v in p["mad_lr"]]
    channel = [v for p in per_frame for v in p["channel"]]
    shifts = np.array([v for p in per_frame for v in p["shifts"]])
    m_lu, m_lr = float(np.median(mad_lu)), float(np.median(mad_lr))
    share_small = float(np.mean(shifts <= 0.6))
    passed = m_lu <= 3.0 and m_lr >= 3.0 * m_lu and max(channel) <= 2.0 and share_small >= 0.9
    return {
        "frames": len(mad_lu),
        "median_mad_labelled_undistorted": round(m_lu, 3),
        "median_mad_labelled_raw": round(m_lr, 3),
        "max_channel_mean_diff": round(max(channel), 3),
        "corner_shift_share_le_0p6px": round(share_small, 3),
        "corner_shift_median_px": round(float(np.median(shifts)), 3),
        "verdict": "TOO_FEW_FRAMES" if len(mad_lu) < 30 else ("PASS" if passed else "FAIL"),
    }


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------


@click.group()
def main() -> None:
    """CADC undistortion checks."""
    logging.basicConfig(level=logging.WARNING)


@main.command("lidar-edges")
@click.argument("paths", nargs=-1, required=True)
@click.option("--frames", type=int, default=50, show_default=True, help="Camera frames per sequence")
@click.option("--control/--no-control", default=True, show_default=True, help="Also scan re-distorted images")
@click.option("--json-out", type=str, default=None)
@click.option(
    "--calib-dir",
    type=str,
    default=None,
    help="CADC calib/ folder supplying the plumb_bob coefficients of sequences without them in the camera meta "
    "(CADC-clear: the 2018 calibration)",
)
def lidar_edges(
    paths: Tuple[str, ...], frames: int, control: bool, json_out: Optional[str], calib_dir: Optional[str]
) -> None:
    """LiDAR-edge alignment scan of converted CADC / CADC-clear sequences (sequence meta JSONs or their folders)."""
    metas = []
    for p in paths:
        path = UPath(p)
        metas.append(str(path / f"{path.name}.json") if path.is_dir() else str(path))
    distortion: Optional[Dict[str, List[float]]] = None
    if calib_dir is not None:
        calib = read_calibration(UPath(calib_dir))
        distortion = {cid: [float(x) for x in calib.cameras[idx].distortion] for cid, (idx, _) in CAMERA_MAP.items()}
    results = [scan_sequence(m, frames, control, distortion) for m in metas]
    report = lidar_edges_report(results)
    for g, group in report["groups"].items():
        click.echo(f"== group {g}: {'CONFIRMED' if group['confirmed'] else 'not confirmed'}")
        for c, s in group["cameras"].items():
            ctrl = group["control"].get(c)
            click.echo(
                f"  {c:20s} {s['verdict']:12s} alpha {s['alpha_hat']:+.2f} s {s['scale_hat']:.3f} outer "
                f"{s['points_outer']:6d} inliers a0 {s['inlier_outer_alpha0']:.3f} a1 {s['inlier_outer_alpha1']:.3f}"
                + (f"  control alpha {ctrl['alpha_hat']:+.2f}" if ctrl else "")
            )
    click.echo(f"overall: {report['overall']}")
    if json_out:
        UPath(json_out).write_text(json.dumps(report, indent=2))


@main.command("raw-identity")
@click.option("--root-dir", type=str, required=True)
@click.option("sequence_ids", "--sequence-id", multiple=True, required=True)
@click.option("--frames", type=int, default=10, show_default=True, help="Labelled frames per drive")
@click.option("--raw-subdir", type=str, default="raw", show_default=True)
@click.option("--json-out", type=str, default=None)
def raw_identity_cmd(
    root_dir: str, sequence_ids: Tuple[str, ...], frames: int, raw_subdir: str, json_out: Optional[str]
) -> None:
    """Labelled images vs the converter's undistortion of the raw images (needs the raw release); judged per camera
    over all given drives."""
    per_drive = {s: raw_identity(UPath(root_dir), s, frames, raw_subdir) for s in sequence_ids}
    report: Dict[str, Any] = {"drives": list(sequence_ids), "cameras": {}}
    for c in CAMERA_MAP:
        r = judge_identity([cams[c] for cams in per_drive.values()])
        report["cameras"][c] = r
        click.echo(
            f"{c:20s} {r['verdict']:14s} frames {r['frames']} MAD L-U {r['median_mad_labelled_undistorted']:.2f} L-R "
            f"{r['median_mad_labelled_raw']:.2f} corner shift <= 0.6 px {r['corner_shift_share_le_0p6px']:.0%}"
        )
    report["overall"] = "PASS" if all(r["verdict"] == "PASS" for r in report["cameras"].values()) else "FAIL"
    click.echo(f"overall: {report['overall']}")
    if json_out:
        UPath(json_out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
