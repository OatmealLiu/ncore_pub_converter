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

"""Helpers shared by the file-based NCore V4 dataset converters.

These factor out steps that every converter repeats: extending the ego trajectory to the
sequence interval, recovering raw per-point-time sensor rays from points that a dataset ships
already motion-compensated into a world/anchor frame, turning points into ray bundles, reading
sequence selection lists and writing the sequence meta JSON.
"""

from __future__ import annotations

import json
import logging

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from upath import UPath

from ncore.impl.common.transformations import PoseInterpolator, se3_inverse
from ncore.impl.data.v4.components import SequenceComponentGroupsReader


def extend_pose_timeline(
    T_rig_world: np.ndarray,
    timestamps_us: np.ndarray,
    seq_start_us: int,
    seq_end_us: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extend a rig -> world trajectory to cover ``[seq_start_us, seq_end_us]``.

    Boundary poses are extrapolated with a constant-velocity assumption from the first / last
    two poses (the nuScenes / Argoverse 2 converter convention), so sensor data near the sequence
    boundaries still has real ego motion to (de)compensate against.

    Args:
        T_rig_world: [N, 4, 4] rig -> world poses (N >= 2), sorted by time
        timestamps_us: [N] strictly increasing pose timestamps
        seq_start_us: inclusive sequence start
        seq_end_us: inclusive sequence end (``HalfClosedInterval.end``)

    Returns:
        (poses, timestamps) covering exactly ``seq_start_us`` .. ``seq_end_us`` at the boundaries.
    """
    assert len(T_rig_world) == len(timestamps_us) >= 2, "Need at least two poses to extrapolate"
    dtype = T_rig_world.dtype
    timestamps_us = np.asarray(timestamps_us, dtype=np.uint64)

    if seq_start_us < int(timestamps_us[0]):
        T_0, T_1 = T_rig_world[0], T_rig_world[1]
        t_0, t_1 = int(timestamps_us[0]), int(timestamps_us[1])
        T_boundary = _extrapolate_constant_velocity(T_0, T_1, t_0, t_1, seq_start_us).astype(dtype)
        T_rig_world = np.concatenate([T_boundary[np.newaxis], T_rig_world], axis=0)
        timestamps_us = np.concatenate([np.array([seq_start_us], dtype=np.uint64), timestamps_us])

    if seq_end_us > int(timestamps_us[-1]):
        T_n1, T_n = T_rig_world[-2], T_rig_world[-1]
        t_n1, t_n = int(timestamps_us[-2]), int(timestamps_us[-1])
        T_boundary = _extrapolate_constant_velocity(T_n, T_n1, t_n, t_n1, seq_end_us).astype(dtype)
        T_rig_world = np.concatenate([T_rig_world, T_boundary[np.newaxis]], axis=0)
        timestamps_us = np.concatenate([timestamps_us, np.array([seq_end_us], dtype=np.uint64)])

    return T_rig_world, timestamps_us


def _extrapolate_constant_velocity(T_a: np.ndarray, T_b: np.ndarray, t_a: int, t_b: int, t_target: int) -> np.ndarray:
    """Extrapolate from pose ``T_a`` (at ``t_a``) away from ``T_b`` (at ``t_b``) to ``t_target``.

    The relative motion ``T_b -> T_a`` is scaled by ``(t_target - t_a) / (t_a - t_b)`` (rotation via its
    axis-angle, translation linearly), i.e. constant body-frame velocity.
    """
    from scipy.spatial.transform import Rotation

    T_a = T_a.astype(np.float64)
    T_b = T_b.astype(np.float64)
    T_delta = se3_inverse(T_b) @ T_a  # motion from b to a, expressed in b's body frame
    scale = (t_target - t_a) / (t_a - t_b)
    T_step = np.eye(4)
    T_step[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(T_delta[:3, :3]).as_rotvec() * scale).as_matrix()
    T_step[:3, 3] = T_delta[:3, 3] * scale
    return T_a @ T_step


def deskew_anchor_points(
    xyz_anchor: np.ndarray,
    timestamps_us: np.ndarray,
    T_rig_anchor: np.ndarray,
    T_rig_anchor_timestamps_us: np.ndarray,
    T_sensor_rig: np.ndarray,
) -> np.ndarray:
    """Map points expressed in an anchor frame (e.g. ``world``) into the sensor frame at each point's time.

    Several datasets ship lidar points already motion-compensated into a common world / anchor
    frame using per-point poses. NCore stores raw rays in the time-dependent sensor frame, so each
    point is mapped with the inverse sensor pose interpolated at its own timestamp:
    ``p_sensor(t_i) = (T_rig_anchor(t_i) @ T_sensor_rig)^-1 @ p_anchor``.

    Use the same rig -> anchor trajectory that is stored in the sequence (after re-referencing and
    boundary extension), so that NCore readers re-compensating the rays recover the original points.

    Args:
        xyz_anchor: [N, 3] points in the anchor frame
        timestamps_us: [N] per-point timestamps (must be within the trajectory time range)
        T_rig_anchor: [M, 4, 4] rig -> anchor trajectory
        T_rig_anchor_timestamps_us: [M] trajectory timestamps
        T_sensor_rig: [4, 4] static sensor -> rig extrinsic

    Returns:
        [N, 3] float64 points in the per-point-time sensor frame
    """
    assert len(xyz_anchor) == len(timestamps_us)
    if not len(xyz_anchor):
        return np.empty((0, 3), dtype=np.float64)

    interpolator = PoseInterpolator(np.asarray(T_rig_anchor, dtype=np.float64), np.asarray(T_rig_anchor_timestamps_us))
    timestamps_unique, inverse = np.unique(np.asarray(timestamps_us), return_inverse=True)
    assert interpolator.in_range(timestamps_unique), "Point timestamps outside of the trajectory time range"

    T_rig_anchor_unique = interpolator.interpolate_to_timestamps(timestamps_unique, dtype=np.float64)
    T_sensor_anchor_unique = T_rig_anchor_unique @ np.asarray(T_sensor_rig, dtype=np.float64)
    T_anchor_sensor_unique = se3_inverse(T_sensor_anchor_unique, unbatch=False)

    T = T_anchor_sensor_unique[inverse]
    return np.einsum("nij,nj->ni", T[:, :3, :3], np.asarray(xyz_anchor, dtype=np.float64)) + T[:, :3, 3]


def points_to_rays(xyz_sensor: np.ndarray, min_range_m: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert sensor-frame points to unit ray directions and ranges.

    Points closer than ``min_range_m`` (and exactly-zero points, which have no direction) are
    dropped, as the V4 lidar writer requires unit-norm directions.

    Returns:
        (direction [K, 3] float32, distance_m [K] float32, keep [N] bool mask into the input)
    """
    distance = np.linalg.norm(xyz_sensor, axis=1)
    keep = distance > max(min_range_m, 0.0)
    direction = (xyz_sensor[keep] / distance[keep, np.newaxis]).astype(np.float32)
    # renormalize in float32 so the writer's unit-norm check holds tightly
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return direction, distance[keep].astype(np.float32), keep


def read_sequence_list(path: str) -> List[str]:
    """Read a sequence selection list: one ID per line, blank lines and ``#`` comments ignored."""
    ids: List[str] = []
    with UPath(path).open("r") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                ids.append(line)
    return ids


def select_sequence_ids(
    available_ids: Sequence[str],
    sequence_ids: Optional[Sequence[str]],
    sequence_list: Optional[str],
    logger: Optional[logging.Logger] = None,
) -> List[str]:
    """Resolve the sequences to convert from explicit IDs, a list file, or all available ones.

    Explicit ``sequence_ids`` take precedence over ``sequence_list``; with neither, all
    ``available_ids`` are returned. Requested IDs that are not available raise a ``ValueError``.
    """
    requested: Optional[List[str]] = None
    if sequence_ids:
        requested = list(sequence_ids)
    elif sequence_list:
        requested = read_sequence_list(sequence_list)

    if requested is None:
        return list(available_ids)

    available = set(available_ids)
    missing = [s for s in requested if s not in available]
    if missing:
        raise ValueError(f"{len(missing)} requested sequence(s) not available in the dataset, e.g. {missing[:5]}")
    if logger is not None:
        logger.info(f"Selected {len(requested)} of {len(available)} available sequences")
    return requested


def write_sequence_meta(store_paths: List[UPath], output_dir: UPath, logger: logging.Logger) -> UPath:
    """Write the ``<sequence_id>.json`` sequence meta next to the finalized component stores."""
    reader = SequenceComponentGroupsReader(store_paths)
    sequence_meta_path = output_dir / f"{reader.sequence_id}.json"
    with sequence_meta_path.open("w") as f:
        json.dump(reader.get_sequence_meta().to_dict(), f, indent=2)
    logger.info(f"Wrote sequence meta data {str(sequence_meta_path)}")
    return sequence_meta_path


def static_pose_mean(T: np.ndarray) -> np.ndarray:
    """Robust mean of a set of (nominally identical) rigid transforms: median translation, mean rotation."""
    from scipy.spatial.transform import Rotation

    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = Rotation.from_matrix(T[:, :3, :3]).mean().as_matrix()
    out[:3, 3] = np.median(T[:, :3, 3], axis=0)
    return out


def unique_increasing(timestamps_us: np.ndarray) -> np.ndarray:
    """Indices of the first occurrence of each timestamp, keeping only strictly increasing ones."""
    keep: List[int] = []
    last: Optional[int] = None
    for i, t in enumerate(np.asarray(timestamps_us).tolist()):
        if last is None or t > last:
            keep.append(i)
            last = t
    return np.asarray(keep, dtype=np.int64)


def class_map_lookup(class_map: Dict[str, str], raw_label: str) -> Optional[str]:
    """Map a raw dataset label to an NCore class id, returning ``None`` for unmapped labels."""
    return class_map.get(raw_label)
