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

"""LiDAR-on-camera overlay of one camera frame, with and without the motion of the labelled objects.

A LiDAR point is stored where the surface was when the beam hit it; the camera sees a moving object where it is at
the camera row's exposure time. Ego motion is compensated (poses), object motion is not: a car moving at v between the
LiDAR hit and the camera row is drawn offset by v * dt. This tool draws (a) the plain overlay (rolling-shutter camera
poses) and (b) the overlay with the points inside each labelled box moved along the box track from their hit time to
the time of their camera row, and prints per track the speed, the time gap and the pixel shift."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import click
import cv2
import numpy as np
import torch

from scipy.spatial.transform import Rotation, Slerp
from upath import UPath

from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import SequenceComponentGroupsReader
from ncore.impl.sensors.camera import camera_model_from_parameters
from tools.data_converter.h10_data.converter import LIDAR_ID


def _pose(loader: SequenceLoaderV4, source: str, target: str, t: int) -> np.ndarray:
    return np.asarray(
        loader.pose_graph.evaluate_poses(source, target, np.array(t, dtype=np.uint64)), dtype=np.float64
    ).reshape(4, 4)


class Track:
    """Box poses (world) of one track, interpolated in time"""

    def __init__(self, times: np.ndarray, T: np.ndarray, dims: np.ndarray) -> None:
        self.times, self.T, self.dims = times, T, dims
        self._slerp = Slerp(times.astype(np.float64), Rotation.from_matrix(T[:, :3, :3])) if len(times) > 1 else None

    def pose(self, t: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(t, dtype=np.float64), self.times[0], self.times[-1])
        out = np.tile(np.eye(4), (len(t), 1, 1))
        if self._slerp is None:
            out[:] = self.T[0]
            return out
        out[:, :3, :3] = self._slerp(t).as_matrix()
        for i in range(3):
            out[:, i, 3] = np.interp(t, self.times, self.T[:, i, 3])
        return out


def _tracks(loader: SequenceLoaderV4) -> Dict[str, Track]:
    by_track: Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    for o in loader.get_cuboid_track_observations():
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", o.bbox3.rot).as_matrix()
        T[:3, 3] = o.bbox3.centroid
        by_track[o.track_id].append((o.timestamp_us, T, np.asarray(o.bbox3.dim)))
    tracks = {}
    for track_id, rows in by_track.items():
        rows.sort(key=lambda r: r[0])
        tracks[track_id] = Track(
            np.array([r[0] for r in rows], dtype=np.int64),
            np.stack([r[1] for r in rows]),
            np.median(np.stack([r[2] for r in rows]), axis=0),
        )
    return tracks


def _project(model, loader, camera_id, t0, t1, xyz_world):
    proj = model.world_points_to_image_points_shutter_pose(
        torch.as_tensor(xyz_world, dtype=torch.float32),
        torch.as_tensor(_pose(loader, "world", camera_id, t0), dtype=torch.float32),  # world -> camera
        torch.as_tensor(_pose(loader, "world", camera_id, t1), dtype=torch.float32),
        return_valid_indices=True,
    )
    uv = proj.image_points.cpu().numpy()
    index = proj.valid_indices.cpu().numpy() if proj.valid_indices is not None else np.arange(len(uv))
    return uv, index


def _draw(image: np.ndarray, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    out = image.copy()
    if len(uv) == 0:
        return out
    colors = cv2.applyColorMap(((np.clip(depth, 0, 60) / 60) * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)
    p = np.round(uv).astype(np.int64)
    ok = (p[:, 0] >= 0) & (p[:, 0] < out.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < out.shape[0])
    for dx in (0, 1):
        for dy in (0, 1):
            out[np.clip(p[ok, 1] + dy, 0, out.shape[0] - 1), np.clip(p[ok, 0] + dx, 0, out.shape[1] - 1)] = (
                colors.reshape(-1, 3)[ok]
            )
    return out


@click.command()
@click.option("--root", required=True)
@click.option("--clip", required=True)
@click.option("--camera", "camera_id", required=True)
@click.option("--frame", "frame_index", type=int, required=True)
@click.option("--out-dir", required=True)
def main(root, clip, camera_id, frame_index, out_dir):
    loader = SequenceLoaderV4(SequenceComponentGroupsReader(sorted((UPath(root) / clip).glob("*.itar"))))
    camera = loader.get_camera_sensor(camera_id)
    t0, t1 = (int(x) for x in camera.frames_timestamps_us[frame_index])
    model = camera_model_from_parameters(camera.model_parameters, device="cpu", dtype=torch.float32)
    image = np.ascontiguousarray(np.asarray(camera.get_frame_image(frame_index).convert("RGB"))[:, :, ::-1])
    h = image.shape[0]

    # LiDAR points (world, where the surface was at each hit) of the revolutions around the camera frame
    lidar = loader.get_lidar_sensor(LIDAR_ID)
    ends = lidar.frames_timestamps_us[:, 1].astype(np.int64)
    fi = int(np.argmin(np.abs(ends - t1)))
    pc = lidar.get_frame_point_cloud(fi, motion_compensation=True, with_start_points=False)
    t_end = int(ends[fi])
    T_world_lidar = _pose(loader, LIDAR_ID, "world", t_end)
    xyz = np.asarray(pc.xyz_m_end, dtype=np.float64) @ T_world_lidar[:3, :3].T + T_world_lidar[:3, 3]
    t_hit = lidar.get_frame_ray_bundle_timestamp_us(fi).astype(np.int64)

    # (a) as stored
    uv_a, idx_a = _project(model, loader, camera_id, t0, t1, xyz)
    T_cam_world = _pose(loader, "world", camera_id, t1)
    depth_a = np.linalg.norm(xyz[idx_a] @ T_cam_world[:3, :3].T + T_cam_world[:3, 3], axis=1)
    row_time = np.full(len(xyz), (t0 + t1) // 2, dtype=np.int64)
    row_time[idx_a] = (t0 + np.clip(uv_a[:, 1] / h, 0, 1) * (t1 - t0)).astype(np.int64)  # rolling shutter, top->bottom

    # (c) as the validator draws it: every image row with the camera pose at the frame end (rolling shutter ignored)
    xyz_cam_end = xyz @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    in_front = xyz_cam_end[:, 2] > 0.1
    rays = torch.as_tensor(
        xyz_cam_end[in_front] / np.linalg.norm(xyz_cam_end[in_front], axis=1, keepdims=True), dtype=torch.float32
    )
    projection_c = model.camera_rays_to_image_points(rays)
    valid_c = projection_c.valid_flag.cpu().numpy()
    uv_c = projection_c.image_points.cpu().numpy()[valid_c]
    idx_c = np.flatnonzero(in_front)[valid_c]
    depth_c = np.linalg.norm(xyz_cam_end[idx_c], axis=1)

    # (b) points inside a labelled box at their hit time moved along the track to their camera row time
    moved = xyz.copy()
    print(f"camera {camera_id} frame {frame_index}: [{t0}, {t1}] us; LiDAR revolution {fi} ends {t_end} us")
    print("track | speed m/s | points | median (row time - hit time) ms | median motion m | median pixel shift")
    for track_id, track in _tracks(loader).items():
        if track.times[-1] < t_hit.min() - 200_000 or track.times[0] > t_hit.max() + 200_000:
            continue
        T_hit = track.pose(t_hit)
        local = np.einsum("nij,nj->ni", np.linalg.inv(T_hit)[:, :3, :3], xyz - T_hit[:, :3, 3])
        inside = np.all(np.abs(local) <= track.dims / 2 + 0.2, axis=1)
        if inside.sum() < 30:
            continue
        T_row = track.pose(row_time[inside])
        new = np.einsum("nij,nj->ni", T_row[:, :3, :3], local[inside]) + T_row[:, :3, 3]
        motion = np.linalg.norm(new - xyz[inside], axis=1)
        moved[inside] = new
        v = np.linalg.norm(np.diff(track.T[:, :3, 3], axis=0), axis=1) / np.maximum(np.diff(track.times) / 1e6, 1e-6)
        dt = (row_time[inside] - t_hit[inside]) / 1e3
        uv_in, idx_in = _project(model, loader, camera_id, t0, t1, xyz[inside])
        uv_mv, idx_mv = _project(model, loader, camera_id, t0, t1, new)
        common = np.intersect1d(idx_in, idx_mv)
        shift = (
            np.median(
                np.linalg.norm(uv_mv[np.searchsorted(idx_mv, common)] - uv_in[np.searchsorted(idx_in, common)], axis=1)
            )
            if len(common)
            else float("nan")
        )
        members = np.flatnonzero(inside)
        both = np.intersect1d(idx_a[np.isin(idx_a, members)], idx_c)
        rs_shift = (
            np.median(np.linalg.norm(uv_c[np.searchsorted(idx_c, both)] - uv_a[np.searchsorted(idx_a, both)], axis=1))
            if len(both)
            else float("nan")
        )
        print(
            f"{track_id[:40]} | {np.median(v):5.1f} | {int(inside.sum()):6d} | {np.median(dt):+7.1f} | "
            f"{np.median(motion):5.2f} | {shift:6.1f} px ({len(common)} in view) | frame-end pose vs rolling shutter "
            f"{rs_shift:6.1f} px"
        )
    uv_b, idx_b = _project(model, loader, camera_id, t0, t1, moved)
    depth_b = np.linalg.norm(moved[idx_b] @ T_cam_world[:3, :3].T + T_cam_world[:3, 3], axis=1)
    out = UPath(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{clip}_{camera_id}_{frame_index:06d}"
    cv2.imwrite(str(out / f"{stem}_a_as_stored.jpg"), _draw(image, uv_a, depth_a))
    cv2.imwrite(str(out / f"{stem}_c_frame_end_pose_like_validator.jpg"), _draw(image, uv_c, depth_c))
    cv2.imwrite(str(out / f"{stem}_b_object_motion_compensated.jpg"), _draw(image, uv_b, depth_b))
    print(f"wrote {out / stem}_a_as_stored.jpg and _b_object_motion_compensated.jpg")


if __name__ == "__main__":
    main()
