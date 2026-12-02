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

"""LiDAR-on-camera overlays of every camera of a clip, projected with the rolling-shutter camera model.

For each camera, the middle frame (or, with ``--frames-from``, the frame of the validator overlay) is drawn with the LiDAR revolution nearest
to it: points colored by depth (0-60 m, jet), the labelled boxes at the frame's mid-exposure time in green.
- ``<camera>_<frame>.jpg``: the points as stored (where the surface was at each hit; ego motion compensated by the
  poses, every image row projected with the camera pose of its own exposure time).
- ``object_motion_compensated/<camera>_<frame>.jpg``: the points inside a labelled box moved along the box track from
  their hit time to the time of their image row (a moving object is otherwise drawn offset by its speed times the gap).
- ``stats.tsv``: per camera the points drawn and how far a frame-end-pose projection (rolling shutter ignored, as the
  validator draws) would move them: median over all points and over the points nearer than 10 m.
"""

from __future__ import annotations

from typing import List

import click
import cv2
import numpy as np
import torch

from upath import UPath

from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import SequenceComponentGroupsReader
from ncore.impl.sensors.camera import camera_model_from_parameters
from tools.data_converter.h10_data.converter import LIDAR_ID
from tools.data_converter.h10_data.overlay_dynamic import _draw, _pose, _project, _tracks


BOX_EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def _box_segments(model, loader, camera_id, t0, t1, corners_world: List[np.ndarray]) -> List[np.ndarray]:
    """Image segments of box edges (each edge sampled at 11 points, projected with the rolling-shutter model)"""
    steps = np.linspace(0.0, 1.0, 11)
    pts, edge_ids = [], []
    for k, corners in enumerate(corners_world):
        for e, (a, b) in enumerate(BOX_EDGES):
            pts.append(corners[a][None] + steps[:, None] * (corners[b] - corners[a])[None])
            edge_ids.append(np.full(len(steps), k * len(BOX_EDGES) + e))
    if not pts:
        return []
    xyz = np.concatenate(pts)
    ids = np.concatenate(edge_ids)
    uv, idx = _project(model, loader, camera_id, t0, t1, xyz)
    full = np.full((len(xyz), 2), np.nan)
    full[idx] = uv
    segments = []
    for i in range(len(xyz) - 1):
        if ids[i] == ids[i + 1] and np.all(np.isfinite(full[i])) and np.all(np.isfinite(full[i + 1])):
            segments.append(full[i : i + 2])
    return segments


@click.command()
@click.option("--root", required=True, help="Converted NCore root (clipgt-<id>/)")
@click.option("--clip", required=True)
@click.option("--out-dir", required=True, help="Overlays go to <out-dir>/<clip>/")
@click.option(
    "--frames-from",
    default=None,
    help="Folder of validator overlays (<folder>/<clip>/<camera>_<frame>.jpg): draw the same frame of each camera",
)
def main(root, clip, out_dir, frames_from):
    loader = SequenceLoaderV4(SequenceComponentGroupsReader(sorted((UPath(root) / clip).glob("*.itar"))))
    lidar = loader.get_lidar_sensor(LIDAR_ID)
    lidar_ends = lidar.frames_timestamps_us[:, 1].astype(np.int64)
    tracks = _tracks(loader)
    out = UPath(out_dir) / clip
    (out / "object_motion_compensated").mkdir(parents=True, exist_ok=True)
    rows = [
        "camera\tframe\tpoints_drawn\tframe_end_pose_shift_px_median_all\tframe_end_pose_shift_px_median_within_10m"
    ]
    cache = {}
    for camera_id in loader.camera_ids:
        camera = loader.get_camera_sensor(camera_id)
        frame = camera.frames_count // 2
        if frames_from is not None:
            same = sorted((UPath(frames_from) / clip).glob(f"{camera_id}_*.jpg"))
            if same:
                frame = int(same[0].stem.rsplit("_", 1)[1])
        t0, t1 = (int(x) for x in camera.frames_timestamps_us[frame])
        t_mid = (t0 + t1) // 2
        model = camera_model_from_parameters(camera.model_parameters, device="cpu", dtype=torch.float32)
        image = np.ascontiguousarray(np.asarray(camera.get_frame_image(frame).convert("RGB"))[:, :, ::-1])
        h = image.shape[0]
        fi = int(np.argmin(np.abs(lidar_ends - t1)))
        if fi not in cache:
            pc = lidar.get_frame_point_cloud(fi, motion_compensation=True, with_start_points=False)
            T_world_lidar = _pose(loader, LIDAR_ID, "world", int(lidar_ends[fi]))
            xyz = np.asarray(pc.xyz_m_end, dtype=np.float64) @ T_world_lidar[:3, :3].T + T_world_lidar[:3, 3]
            cache = {fi: (xyz, lidar.get_frame_ray_bundle_timestamp_us(fi).astype(np.int64))}
        xyz, t_hit = cache[fi]
        T_cam_world = _pose(loader, "world", camera_id, t1)

        # as stored, rolling-shutter projection
        uv, idx = _project(model, loader, camera_id, t0, t1, xyz)
        depth = np.linalg.norm(xyz[idx] @ T_cam_world[:3, :3].T + T_cam_world[:3, 3], axis=1)
        row_time = np.full(len(xyz), t_mid, dtype=np.int64)
        row_time[idx] = (t0 + np.clip(uv[:, 1] / h, 0, 1) * (t1 - t0)).astype(np.int64)

        # what the frame-end pose (rolling shutter ignored) would draw instead, for the stats
        cam = xyz[idx] @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
        front = cam[:, 2] > 0.1
        proj = model.camera_rays_to_image_points(
            torch.as_tensor(cam[front] / np.linalg.norm(cam[front], axis=1, keepdims=True), dtype=torch.float32)
        )
        ok = proj.valid_flag.cpu().numpy()
        shift = np.linalg.norm(proj.image_points.cpu().numpy()[ok] - uv[front][ok], axis=1)
        near = depth[front][ok] < 10.0

        # labelled boxes at the frame's mid-exposure time
        corners = []
        for track in tracks.values():
            if not (track.times[0] - 100_000 <= t_mid <= track.times[-1] + 100_000):
                continue
            T = track.pose(np.array([t_mid]))[0]
            signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
            corners.append((signs * track.dims / 2) @ T[:3, :3].T + T[:3, 3])
        segments = _box_segments(model, loader, camera_id, t0, t1, corners)

        def finish(img: np.ndarray) -> np.ndarray:
            thickness = max(2, int(round(img.shape[1] / 800)))
            for seg in segments:
                p0 = (int(round(seg[0, 0])), int(round(seg[0, 1])))
                p1 = (int(round(seg[1, 0])), int(round(seg[1, 1])))
                cv2.line(img, p0, p1, (0, 255, 0), thickness)
            return img

        name = f"{camera_id}_{frame:06d}.jpg"
        cv2.imwrite(str(out / name), finish(_draw(image, uv, depth)), [cv2.IMWRITE_JPEG_QUALITY, 92])

        # object motion compensated: points inside a box moved along its track to their row time
        moved = xyz.copy()
        for track in tracks.values():
            if track.times[-1] < t_hit.min() - 200_000 or track.times[0] > t_hit.max() + 200_000:
                continue
            T_hit = track.pose(t_hit)
            local = np.einsum("nij,nj->ni", np.linalg.inv(T_hit)[:, :3, :3], xyz - T_hit[:, :3, 3])
            inside = np.all(np.abs(local) <= track.dims / 2 + 0.2, axis=1)
            if inside.sum() < 10:
                continue
            T_row = track.pose(row_time[inside])
            moved[inside] = np.einsum("nij,nj->ni", T_row[:, :3, :3], local[inside]) + T_row[:, :3, 3]
        uv_m, idx_m = _project(model, loader, camera_id, t0, t1, moved)
        depth_m = np.linalg.norm(moved[idx_m] @ T_cam_world[:3, :3].T + T_cam_world[:3, 3], axis=1)
        cv2.imwrite(
            str(out / "object_motion_compensated" / name),
            finish(_draw(image, uv_m, depth_m)),
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        rows.append(
            f"{camera_id}\t{frame}\t{len(uv)}\t{np.median(shift) if len(shift) else float('nan'):.1f}\t"
            f"{np.median(shift[near]) if near.any() else float('nan'):.1f}"
        )
        print(rows[-1], flush=True)
    (out / "stats.tsv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
