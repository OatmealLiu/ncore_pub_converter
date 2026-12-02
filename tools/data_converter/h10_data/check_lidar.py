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

"""Checks of the H10 top LiDAR in converted clips: the returns, and the LiDAR-to-camera reprojection.

- Returns: per sampled frame the rays, second returns, range and intensity; per beam the share of firings with a
  return (a dead or blocked beam stands out against its neighbours); per azimuth sector the share of returns of the
  beams below the horizon (which should all see the ground or an obstacle); returns below the road.
- Reprojection: LiDAR depth edges (the near side of a range jump along a beam) of static scene parts (away from every
  labelled box) are motion-compensated with the stored per-ray times, projected into the camera with its
  rolling-shutter model and poses, and compared with the image edges: the pixel shift that brings them closest is
  ~0 when extrinsics, intrinsics and timing agree.
- Ego returns (with ``--raw-root``): where the returns that the converter removed as ego-vehicle lie.
- Montage (with ``--out-dir``): four cameras with the projected LiDAR for a visual check.
"""

from __future__ import annotations

import json
import logging

from typing import Any, Dict, List, Optional, Sequence, Tuple

import click
import cv2
import numpy as np
import torch

from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.data.types import RowOffsetStructuredSpinningLidarModelParameters
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import SequenceComponentGroupsReader
from ncore.impl.sensors.camera import camera_model_from_parameters
from tools.data_converter.h10_data import hesai_p128
from tools.data_converter.h10_data import rig as h10_rig
from tools.data_converter.h10_data.converter import LIDAR_ID, LIDAR_RIG_NAME
from tools.data_converter.h10_data.mcap_lidar import SsrLidarRecording


LOGGER = logging.getLogger("h10_check_lidar")
EDGE_RANGE_M = (3.0, 60.0)
SHIFT_PX = 15
DIST_CAP_PX = 8.0
MONTAGE_CAMERAS = (
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_rear_right_70fov",
    "camera_left_fisheye_200fov",
)


def _sample(n: int, k: int) -> List[int]:
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, min(k, n))})


def _pose(loader: SequenceLoaderV4, source: str, target: str, t: int) -> np.ndarray:
    return np.asarray(
        loader.pose_graph.evaluate_poses(source, target, np.array(t, dtype=np.uint64)), dtype=np.float64
    ).reshape(4, 4)


# ---------------------------------------------------------------- returns


def returns_stats(loader: SequenceLoaderV4, frames: int) -> Dict[str, Any]:
    lidar = loader.get_lidar_sensor(LIDAR_ID)
    T_lidar_rig = _pose(loader, LIDAR_ID, "rig", int(lidar.frames_timestamps_us[0, 1]))
    model = lidar.model_parameters
    params = model if isinstance(model, RowOffsetStructuredSpinningLidarModelParameters) else None
    elevation = np.degrees(np.asarray(params.row_elevations_rad)) if params is not None else None
    per_frame: List[Dict[str, Any]] = []
    row_valid = np.zeros(128)
    row_firings = 0
    sector_valid = np.zeros(36)
    sector_firings = np.zeros(36)
    for fi in _sample(lidar.frames_count, frames):
        d0 = lidar.get_frame_ray_bundle_return_distance_m(fi, 0)
        d1 = lidar.get_frame_ray_bundle_return_distance_m(fi, 1)
        intensity = lidar.get_frame_ray_bundle_return_intensity(fi, 0)
        element = lidar.get_frame_ray_bundle_model_element(fi)
        direction = lidar.get_frame_ray_bundle_direction(fi)
        xyz_rig = (direction * d0[:, None]) @ T_lidar_rig[:3, :3].T + T_lidar_rig[:3, 3]
        horizontal = np.hypot(xyz_rig[:, 0], xyz_rig[:, 1])
        per_frame.append(
            {
                "frame": fi,
                "rays": int(len(d0)),
                "second_return_share": float(np.isfinite(d1).mean()),
                "range_m_p05_p50_p95": [float(x) for x in np.percentile(d0, [5, 50, 95])],
                "intensity_p50": float(np.median(intensity)),
                "below_road_share": float(
                    ((xyz_rig[:, 2] < -0.5) & (horizontal < 40)).sum() / max(1, (horizontal < 40).sum())
                ),
            }
        )
        if element is not None:
            rows, cols = element[:, 0].astype(np.int64), element[:, 1].astype(np.int64)
            firings = len(np.unique(cols))
            row_valid += np.bincount(rows, minlength=128)
            row_firings += firings
            if elevation is not None and params is not None:
                below = elevation[rows] < -2.0  # beams below the horizon see the ground or an obstacle
                sector = (cols * 36) // max(1, params.n_columns)
                sector_valid += np.bincount(sector[below], minlength=36)
                n_below = int((elevation < -2.0).sum())
                sector_firings += np.bincount(np.unique(cols) * 36 // max(1, params.n_columns), minlength=36) * n_below
    out: Dict[str, Any] = {"frames": per_frame}
    if row_firings:
        share = row_valid / row_firings
        neighbours = np.array([np.median(np.r_[share[max(0, r - 3) : r], share[r + 1 : r + 4]]) for r in range(128)])
        weak = [int(r) for r in np.flatnonzero((share < 0.3 * neighbours) & (neighbours > 0.2))]
        out["beam_return_share"] = {
            "min": float(share.min()),
            "median": float(np.median(share)),
            "weak_rows_vs_neighbours": weak,
            "weak_row_elevations_deg": [float(elevation[r]) for r in weak] if elevation is not None else None,
        }
        if elevation is not None and params is not None:
            # sector azimuth in the lidar frame (FLU, ccw from +x): column 0 looks along the model's first column
            sector_share = sector_valid / np.maximum(sector_firings, 1)
            col_az = np.degrees(np.asarray(params.column_azimuths_rad))
            sector_az = [
                float(col_az[min(len(col_az) - 1, s * len(col_az) // 36 + len(col_az) // 72)]) for s in range(36)
            ]
            out["below_horizon_sector_share"] = {
                "min": float(sector_share.min()),
                "median": float(np.median(sector_share)),
                "low_sectors_lidar_azimuth_deg": [
                    [round(sector_az[s]), round(float(sector_share[s]), 3)] for s in np.flatnonzero(sector_share < 0.8)
                ],
            }
    return out


# ---------------------------------------------------------------- reprojection


def _edge_points(element: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Near-side depth-edge rays: along a beam (row) in column order, one neighbour (<= 2 columns away) is farther
    by more than max(0.5 m, 15 %), the other continuous (< max(0.15 m, 3 %))"""
    out = np.zeros(len(distance), dtype=bool)
    rows, cols = element[:, 0].astype(np.int64), element[:, 1].astype(np.int64)
    for r in np.unique(rows):
        idx = np.flatnonzero(rows == r)
        idx = idx[np.argsort(cols[idx], kind="stable")]
        if len(idx) < 3:
            continue
        c, d = cols[idx], distance[idx]
        gap_ok = np.diff(c) <= 2
        prev_ok, next_ok = gap_ok[:-1], gap_ok[1:]
        mid = d[1:-1]
        prev_delta, next_delta = d[:-2] - mid, d[2:] - mid
        far, cont = np.maximum(0.5, 0.15 * mid), np.maximum(0.15, 0.03 * mid)
        edge = ((prev_delta > far) & (np.abs(next_delta) < cont)) | ((next_delta > far) & (np.abs(prev_delta) < cont))
        edge &= prev_ok & next_ok & (mid >= EDGE_RANGE_M[0]) & (mid <= EDGE_RANGE_M[1])
        out[idx[1:-1]] = edge
    # keep vertical silhouettes (poles, building corners, vehicle sides): the beams above and below also have an edge
    # within one column; this drops the scattered edges of foliage, which have no image counterpart
    n_rows, n_cols = int(rows.max()) + 1, int(cols.max()) + 1
    grid = np.zeros((n_rows + 2, n_cols + 2), dtype=bool)
    grid[rows[out] + 1, cols[out] + 1] = True
    near = grid[:, :-2] | grid[:, 1:-1] | grid[:, 2:]  # [rows + 2, cols]: an edge within one column
    above, below = near[:-2, :], near[2:, :]  # rows r - 1 and r + 1
    out &= above[rows, cols] & below[rows, cols]
    return out


def _image_edge_distance(image_rgb: np.ndarray) -> Tuple[np.ndarray, float]:
    """Distance [px] of every pixel to the nearest strong image edge (Canny on the L2 gradient, upper threshold at the
    98th percentile of the gradient magnitude, so only the strongest few % of the pixels are edges), and the edge
    density"""
    grey = cv2.GaussianBlur(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.5)
    magnitude = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    high = float(np.percentile(magnitude, 98))
    edges = cv2.Canny(grey, 0.4 * high, high, L2gradient=True)
    return cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5), float((edges > 0).mean())


def _dynamic_mask(xyz_world: np.ndarray, boxes: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    out = np.zeros(len(xyz_world), dtype=bool)
    for T_box_world, half in boxes:
        local = xyz_world @ T_box_world[:3, :3].T + T_box_world[:3, 3]
        out |= np.all(np.abs(local) <= half, axis=1)
    return out


def reprojection(loader: SequenceLoaderV4, times: int, debug_dir: Optional[UPath] = None) -> Dict[str, Any]:
    lidar = loader.get_lidar_sensor(LIDAR_ID)
    observations = list(loader.get_cuboid_track_observations())
    obs_t = np.array([o.timestamp_us for o in observations], dtype=np.int64)
    results: Dict[str, Any] = {}
    lidar_frames = _sample(lidar.frames_count, times + 2)[1:-1]  # skip the partial first / last revolutions
    cache: Dict[int, Tuple[np.ndarray, np.ndarray, int]] = {}
    for fi in lidar_frames:
        pc = lidar.get_frame_point_cloud(fi, motion_compensation=True, with_start_points=False)
        t_end = int(lidar.frames_timestamps_us[fi, 1])
        T_world_lidar = _pose(loader, LIDAR_ID, "world", t_end)
        xyz_world = np.asarray(pc.xyz_m_end, dtype=np.float64) @ T_world_lidar[:3, :3].T + T_world_lidar[:3, 3]
        element = lidar.get_frame_ray_bundle_model_element(fi)
        if element is None:
            raise ValueError(f"{LIDAR_ID} frame {fi} has no model elements")
        edge = _edge_points(element, lidar.get_frame_ray_bundle_return_distance_m(fi, 0))
        t0 = int(lidar.frames_timestamps_us[fi, 0])
        boxes = []
        for j in np.flatnonzero((obs_t >= t0 - 100_000) & (obs_t <= t_end + 100_000)):
            b = observations[j].bbox3
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler("xyz", b.rot).as_matrix()
            T[:3, 3] = b.centroid
            boxes.append((np.linalg.inv(T), np.asarray(b.dim) / 2 + 1.0))  # world-referenced boxes, inflated 1 m
        static = ~_dynamic_mask(xyz_world, boxes)
        cache[fi] = (xyz_world, edge & static, t_end)
    for camera_id in loader.camera_ids:
        camera = loader.get_camera_sensor(camera_id)
        model = camera_model_from_parameters(camera.model_parameters, device="cpu", dtype=torch.float32)
        ends = camera.frames_timestamps_us[:, 1].astype(np.int64)
        totals = np.zeros((2 * SHIFT_PX + 1, 2 * SHIFT_PX + 1))
        n_points = 0
        within2 = 0
        densities: List[float] = []
        for fi, (xyz_world, edge, t_end) in cache.items():
            ci = int(np.argmin(np.abs(ends - t_end)))
            t0, t1 = (int(x) for x in camera.frames_timestamps_us[ci])
            pts = xyz_world[edge]
            if len(pts) < 20:
                continue
            proj = model.world_points_to_image_points_shutter_pose(
                torch.as_tensor(pts, dtype=torch.float32),
                torch.as_tensor(_pose(loader, "world", camera_id, t0), dtype=torch.float32),  # world -> camera
                torch.as_tensor(_pose(loader, "world", camera_id, t1), dtype=torch.float32),
                return_valid_indices=True,
            )
            uv = proj.image_points.cpu().numpy()
            if len(uv) < 20:
                continue
            rgb = np.asarray(camera.get_frame_image(ci).convert("RGB"))
            dist, density = _image_edge_distance(rgb)
            densities.append(density)
            if (
                debug_dir is not None and not densities[1:]
            ):  # first frame of each camera: edges (green), LiDAR edges (red)
                debug = (0.5 * rgb[:, :, ::-1]).astype(np.uint8)
                debug[dist < 0.5] = (0, 255, 0)
                p = np.round(uv).astype(np.int64)
                ok = (p[:, 0] >= 0) & (p[:, 0] < debug.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < debug.shape[0])
                for ddx in (0, 1):
                    for ddy in (0, 1):
                        debug[
                            np.clip(p[ok, 1] + ddy, 0, debug.shape[0] - 1),
                            np.clip(p[ok, 0] + ddx, 0, debug.shape[1] - 1),
                        ] = (0, 0, 255)
                debug_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(debug_dir / f"{camera_id}_edges.png"), debug)
            h, w = dist.shape
            for iy, dy in enumerate(range(-SHIFT_PX, SHIFT_PX + 1)):
                for ix, dx in enumerate(range(-SHIFT_PX, SHIFT_PX + 1)):
                    x = np.round(uv[:, 0] + dx).astype(np.int64)
                    y = np.round(uv[:, 1] + dy).astype(np.int64)
                    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    d = np.full(len(uv), DIST_CAP_PX)
                    d[inside] = np.minimum(dist[y[inside], x[inside]], DIST_CAP_PX)
                    totals[iy, ix] += d.sum()
            x0 = np.clip(np.round(uv[:, 0]).astype(np.int64), 0, w - 1)
            y0 = np.clip(np.round(uv[:, 1]).astype(np.int64), 0, h - 1)
            within2 += int((dist[y0, x0] <= 2.0).sum())
            n_points += len(uv)
        if n_points < 50:
            results[camera_id] = {"edge_points": n_points, "status": "too few edge points"}
            continue
        iy, ix = np.unravel_index(np.argmin(totals), totals.shape)
        # contrast: cost at no shift over the mean cost on a ring 10 px away; near 1 means the scene has no edges the
        # LiDAR edges could lock onto (textureless walls, foliage), well below 1 that the alignment is measured
        ring = [(10, 0), (-10, 0), (0, 10), (0, -10), (7, 7), (7, -7), (-7, 7), (-7, -7)]
        ring_cost = np.mean([totals[SHIFT_PX + dy, SHIFT_PX + dx] for dx, dy in ring])
        results[camera_id] = {
            "edge_points": n_points,
            "contrast_0_vs_10px": float(totals[SHIFT_PX, SHIFT_PX] / ring_cost),
            "image_edge_density": float(np.mean(densities)),
            "best_shift_px": [int(ix) - SHIFT_PX, int(iy) - SHIFT_PX],
            "mean_dist_px_at_0": float(totals[SHIFT_PX, SHIFT_PX] / n_points),
            "mean_dist_px_at_best": float(totals[iy, ix] / n_points),
            "share_within_2px_at_0": float(within2 / n_points),
        }
    return results


def paint_alignment(
    loader: SequenceLoaderV4, times: int, shift_px: int = 12, debug_dir: Optional[UPath] = None
) -> Dict[str, Any]:
    """Lane-paint check: high-intensity LiDAR ground returns (3-25 m, the top 3 % of the ground intensities) are
    painted road markings. Projected into each camera, the local image brightness (grey minus a 8 px blur) sampled at
    them peaks at the shift that aligns LiDAR and image: ~0 px when extrinsics, intrinsics and timing agree."""
    lidar = loader.get_lidar_sensor(LIDAR_ID)
    samples = []
    for fi in _sample(lidar.frames_count, times + 2)[1:-1]:
        pc = lidar.get_frame_point_cloud(fi, motion_compensation=True, with_start_points=False)
        t_end = int(lidar.frames_timestamps_us[fi, 1])
        T_world_lidar = _pose(loader, LIDAR_ID, "world", t_end)
        xyz_world = np.asarray(pc.xyz_m_end, dtype=np.float64) @ T_world_lidar[:3, :3].T + T_world_lidar[:3, 3]
        T_rig_world = _pose(loader, "world", "rig", t_end)
        xyz_rig = xyz_world @ T_rig_world[:3, :3].T + T_rig_world[:3, 3]
        horizontal = np.hypot(xyz_rig[:, 0], xyz_rig[:, 1])
        intensity = lidar.get_frame_ray_bundle_return_intensity(fi, 0)
        ground = (np.abs(xyz_rig[:, 2]) < 0.3) & (horizontal > 3) & (horizontal < 25)
        if ground.sum() < 1000:
            continue
        paint = ground & (intensity >= np.percentile(intensity[ground], 97))
        samples.append((xyz_world[paint], t_end))
    out: Dict[str, Any] = {}
    span = range(-shift_px, shift_px + 1)
    for camera_id in loader.camera_ids:
        camera = loader.get_camera_sensor(camera_id)
        model = camera_model_from_parameters(camera.model_parameters, device="cpu", dtype=torch.float32)
        ends = camera.frames_timestamps_us[:, 1].astype(np.int64)
        score = np.zeros((len(span), len(span)))
        n = 0
        for pts, t_end in samples:
            ci = int(np.argmin(np.abs(ends - t_end)))
            t0, t1 = (int(x) for x in camera.frames_timestamps_us[ci])
            proj = model.world_points_to_image_points_shutter_pose(
                torch.as_tensor(pts, dtype=torch.float32),
                torch.as_tensor(_pose(loader, "world", camera_id, t0), dtype=torch.float32),
                torch.as_tensor(_pose(loader, "world", camera_id, t1), dtype=torch.float32),
            )
            uv = proj.image_points.cpu().numpy()
            if len(uv) < 30:
                continue
            grey = cv2.cvtColor(np.asarray(camera.get_frame_image(ci).convert("RGB")), cv2.COLOR_RGB2GRAY).astype(
                np.float32
            )
            local = grey - cv2.GaussianBlur(grey, (0, 0), 8.0)
            h, w = local.shape
            keep = (
                (uv[:, 0] >= shift_px + 1)
                & (uv[:, 0] < w - shift_px - 1)
                & (uv[:, 1] >= shift_px + 1)
                & (uv[:, 1] < h - shift_px - 1)
            )
            uv = uv[keep]
            if debug_dir is not None and n == 0:  # first sample of each camera: the paint points in red, full size
                image = np.ascontiguousarray(np.asarray(camera.get_frame_image(ci).convert("RGB"))[:, :, ::-1])
                p = np.round(uv).astype(np.int64)
                image[p[:, 1], p[:, 0]] = (0, 0, 255)
                debug_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(debug_dir / f"{camera_id}_paint.png"), image)
            for iy, dy in enumerate(span):
                for ix, dx in enumerate(span):
                    score[iy, ix] += local[
                        np.round(uv[:, 1] + dy).astype(np.int64), np.round(uv[:, 0] + dx).astype(np.int64)
                    ].sum()
            n += len(uv)
        if n < 100:
            out[camera_id] = {"paint_points": n, "status": "too few paint points"}
            continue
        score /= n
        iy, ix = np.unravel_index(np.argmax(score), score.shape)
        ring = np.mean([score[shift_px + dy, shift_px + dx] for dx, dy in ((8, 0), (-8, 0), (0, 8), (0, -8))])
        out[camera_id] = {
            "paint_points": n,
            "best_shift_px": [int(ix) - shift_px, int(iy) - shift_px],
            "brightness_at_0": float(score[shift_px, shift_px]),
            "brightness_at_best": float(score[iy, ix]),
            "brightness_8px_away": float(ring),
        }
    return out


# ---------------------------------------------------------------- montage


def montage(loader: SequenceLoaderV4, out: UPath, name: str) -> None:
    lidar = loader.get_lidar_sensor(LIDAR_ID)
    fi = lidar.frames_count // 2
    pc = lidar.get_frame_point_cloud(fi, motion_compensation=True, with_start_points=False)
    t_end = int(lidar.frames_timestamps_us[fi, 1])
    T_world_lidar = _pose(loader, LIDAR_ID, "world", t_end)
    xyz_world = np.asarray(pc.xyz_m_end, dtype=np.float64) @ T_world_lidar[:3, :3].T + T_world_lidar[:3, 3]
    tiles = []
    for camera_id in MONTAGE_CAMERAS:
        camera = loader.get_camera_sensor(camera_id)
        ci = int(np.argmin(np.abs(camera.frames_timestamps_us[:, 1].astype(np.int64) - t_end)))
        t0, t1 = (int(x) for x in camera.frames_timestamps_us[ci])
        model = camera_model_from_parameters(camera.model_parameters, device="cpu", dtype=torch.float32)
        proj = model.world_points_to_image_points_shutter_pose(
            torch.as_tensor(xyz_world, dtype=torch.float32),
            torch.as_tensor(_pose(loader, "world", camera_id, t0), dtype=torch.float32),  # world -> camera
            torch.as_tensor(_pose(loader, "world", camera_id, t1), dtype=torch.float32),
            return_valid_indices=True,
        )
        uv = proj.image_points.cpu().numpy()
        index = proj.valid_indices.cpu().numpy() if proj.valid_indices is not None else np.arange(len(uv))
        T_cam_world = _pose(loader, "world", camera_id, t1)
        depth = np.linalg.norm(xyz_world[index] @ T_cam_world[:3, :3].T + T_cam_world[:3, 3], axis=1)
        image = np.ascontiguousarray(np.asarray(camera.get_frame_image(ci).convert("RGB"))[:, :, ::-1])
        if len(depth) == 0:
            depth = np.zeros(1)  # nothing projects into this camera: keep the plain image
            uv = np.full((1, 2), -1.0)
        colors = cv2.applyColorMap(
            ((np.clip(depth, 0, 60) / 60) * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET
        )
        h, w = image.shape[:2]
        px = np.round(uv).astype(np.int64)
        ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        image[px[ok, 1], px[ok, 0]] = colors.reshape(-1, 3)[ok]
        tile = cv2.resize(image, (960, int(round(960 * h / w))), interpolation=cv2.INTER_AREA)
        tile = (
            cv2.copyMakeBorder(tile, 0, 768 - tile.shape[0], 0, 0, cv2.BORDER_CONSTANT)
            if tile.shape[0] < 768
            else tile[:768]
        )
        cv2.putText(tile, camera_id, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{name}_montage.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- ego returns (raw)


def ego_returns(raw_clip: UPath, start_us: int, stop_us: int, spins: int = 3) -> Dict[str, Any]:
    """Where the returns inside the padded ego body box lie, on a few raw revolutions"""
    rig, _ = h10_rig.release_rig(raw_clip)
    sensor = h10_rig.rig_sensors(rig)[LIDAR_RIG_NAME]
    T = h10_rig.sensor_to_rig(sensor)
    centre, dims = h10_rig.vehicle_box(rig)
    half = (dims + np.array([1.0, 0.2, 1.0])) / 2
    body_half = dims / 2
    recording = SsrLidarRecording(raw_clip / "recordings" / h10_rig.sensor_parameters(sensor)["file"])
    calibration = hesai_p128.P128Calibration.from_codec_header(recording.codec_header)
    counts: Dict[str, int] = {}
    distances: List[np.ndarray] = []
    for k in range(spins):
        t = start_us + (k + 1) * (stop_us - start_us) // (spins + 1)
        packets = [p for _, p in recording.packets(t, t + 100_000)]
        decoded = hesai_p128.decode_packets(packets)
        direction = hesai_p128.directions(decoded.azimuth_deg[:, 0], calibration)  # (P, L, 3)
        for b in range(decoded.blocks):
            d = decoded.distance_m[:, b].reshape(-1)
            v = d > 0
            xyz = (direction.reshape(-1, 3)[v] * d[v, None]) @ T[:3, :3].T + T[:3, 3]
            ego = np.all(np.abs(xyz - centre) <= half, axis=1)
            in_body = np.all(np.abs(xyz - centre) <= body_half + 0.05, axis=1)
            near = d[v] < 1.0
            for key, m in (
                ("all_returns", np.ones_like(ego)),
                ("ego_box", ego),
                ("ego_box_within_1m_of_sensor", ego & near),
                ("ego_box_on_body", ego & in_body & ~near),
                ("ego_box_ground_z_below_0.3", ego & ~in_body & (xyz[:, 2] < 0.3)),
                ("ego_box_padding_other", ego & ~in_body & ~near & (xyz[:, 2] >= 0.3)),
            ):
                counts[key] = counts.get(key, 0) + int(m.sum())
            distances.append(d[v][ego])
    dist = np.concatenate(distances) if distances else np.zeros(0)
    return {
        **counts,
        "ego_share": counts.get("ego_box", 0) / max(1, counts.get("all_returns", 0)),
        "ego_distance_m_p10_p50_p90": [float(x) for x in np.percentile(dist, [10, 50, 90])] if len(dist) else None,
    }


@click.command()
@click.option("--root", required=True, help="Converted NCore root (clipgt-<id>/)")
@click.option("--clip", "clips", multiple=True, required=True)
@click.option("--raw-root", default=None, help="Raw ClipGT root, for the ego-return breakdown")
@click.option("--out-dir", default=None, help="Write <clip>.json and montages here")
@click.option("--frames", default=10, show_default=True, help="Frames sampled for the return statistics")
@click.option("--times", default=5, show_default=True, help="LiDAR revolutions used for the reprojection check")
@click.option(
    "--debug-edges", is_flag=True, help="Write per-camera images of the image edges and projected LiDAR edges"
)
def main(root, clips, raw_root, out_dir, frames, times, debug_edges):
    logging.basicConfig(level=logging.WARNING)
    for clip in clips:
        clip_dir = UPath(root) / clip
        loader = SequenceLoaderV4(SequenceComponentGroupsReader(sorted(clip_dir.glob("*.itar"))))
        debug = UPath(out_dir) / f"{clip}_debug" if (out_dir and debug_edges) else None
        report: Dict[str, Any] = {
            "clip": clip,
            "returns": returns_stats(loader, frames),
            "reprojection": reprojection(loader, times, debug),
            "paint_alignment": paint_alignment(loader, times, debug_dir=debug),
        }
        if raw_root:
            interval = loader.sequence_timestamp_interval_us
            report["ego_returns"] = ego_returns(
                UPath(raw_root) / clip.removeprefix("clipgt-"), interval.start, interval.stop
            )
        if out_dir:
            montage(loader, UPath(out_dir), clip)
            (UPath(out_dir) / f"{clip}.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report))


if __name__ == "__main__":
    main()
