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
sequence interval (or cutting it to a sub-range), finding the labelled runs of a recording,
recovering raw per-point-time sensor rays from points that a dataset ships already
motion-compensated into a world/anchor frame, turning points into ray bundles, reading sequence
selection lists and writing the sequence meta JSON. The public-dataset converters also share the
re-origin of the stored rig frame (``RigOrigin``), frame accounting and provenance metadata.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, PoseInterpolator, se3_inverse, transform_bbox
from ncore.impl.data import nodes
from ncore.impl.data.types import BBox3, CuboidTrackObservation
from ncore.impl.data.v4.components import PosesComponent, SequenceComponentGroupsReader
from ncore.impl.data_converter.base import FileBasedDataConverterConfig


def extend_pose_timeline(
    T_rig_world: np.ndarray,
    timestamps_us: np.ndarray,
    seq_start_us: int,
    seq_end_us: int,
    min_baseline_us: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extend a rig -> world trajectory to cover ``[seq_start_us, seq_end_us]``.

    Boundary poses are extrapolated with a constant-velocity assumption (relative motion scaled by time) from the
    first / last pose and a second pose at least ``min_baseline_us`` away (0: the adjacent pose, the nuScenes
    convention), so sensor data near the sequence boundaries still has real ego motion to (de)compensate against.
    A baseline of ~100 ms keeps the jitter of densely sampled poses (Argoverse 2: 2-10 ms apart) out of the velocity.

    Args:
        T_rig_world: [N, 4, 4] rig -> world poses (N >= 2), sorted by time
        timestamps_us: [N] strictly increasing pose timestamps
        seq_start_us: inclusive sequence start
        seq_end_us: inclusive sequence end (``HalfClosedInterval.end``)
        min_baseline_us: minimum time between the boundary pose and the second pose of the velocity estimate

    Returns:
        (poses, timestamps) covering exactly ``seq_start_us`` .. ``seq_end_us`` at the boundaries.
    """
    assert len(T_rig_world) == len(timestamps_us) >= 2, "Need at least two poses to extrapolate"
    dtype = T_rig_world.dtype
    timestamps_us = np.asarray(timestamps_us, dtype=np.uint64)
    t = timestamps_us.astype(np.int64)
    head: Optional[np.ndarray] = None
    tail: Optional[np.ndarray] = None

    if seq_start_us < int(t[0]):
        j = min(max(int(np.searchsorted(t, t[0] + min_baseline_us)), 1), len(t) - 1)
        head = _extrapolate_constant_velocity(T_rig_world[0], T_rig_world[j], int(t[0]), int(t[j]), seq_start_us)

    if seq_end_us > int(t[-1]):
        j = min(max(int(np.searchsorted(t, t[-1] - min_baseline_us, side="right")) - 1, 0), len(t) - 2)
        tail = _extrapolate_constant_velocity(T_rig_world[-1], T_rig_world[j], int(t[-1]), int(t[j]), seq_end_us)

    if head is not None:
        T_rig_world = np.concatenate([head.astype(dtype)[np.newaxis], T_rig_world], axis=0)
        timestamps_us = np.concatenate([np.array([seq_start_us], dtype=np.uint64), timestamps_us])
    if tail is not None:
        T_rig_world = np.concatenate([T_rig_world, tail.astype(dtype)[np.newaxis]], axis=0)
        timestamps_us = np.concatenate([timestamps_us, np.array([seq_end_us], dtype=np.uint64)])

    return T_rig_world, timestamps_us


def restrict_pose_timeline(
    T_rig_world: np.ndarray,
    timestamps_us: np.ndarray,
    seq_start_us: int,
    seq_end_us: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cut a rig -> world trajectory to exactly ``[seq_start_us, seq_end_us]``.

    For sequences trimmed to a sub-range of the recording (e.g. its labelled part): poses outside the
    range are dropped and boundary poses are added at both ends, interpolated (linear translation,
    slerp rotation) where the trajectory brackets the boundary and extrapolated as in
    ``extend_pose_timeline`` otherwise.

    Args:
        T_rig_world: [N, 4, 4] rig -> world poses (N >= 2), sorted by time
        timestamps_us: [N] strictly increasing pose timestamps
        seq_start_us: inclusive sequence start
        seq_end_us: inclusive sequence end (``HalfClosedInterval.end``)

    Returns:
        (poses, timestamps) starting / ending exactly at ``seq_start_us`` / ``seq_end_us``, in the input dtype.
    """
    assert seq_start_us < seq_end_us, "Empty pose range"
    dtype = T_rig_world.dtype
    T_ext, ts_ext = extend_pose_timeline(
        np.asarray(T_rig_world, dtype=np.float64), timestamps_us, seq_start_us, seq_end_us
    )
    ts_ext = ts_ext.astype(np.int64)
    T_bounds = PoseInterpolator(T_ext, ts_ext).interpolate_to_timestamps(
        np.array([seq_start_us, seq_end_us], dtype=np.int64), dtype=np.float64
    )
    inner = (ts_ext > seq_start_us) & (ts_ext < seq_end_us)
    T_out = np.concatenate([T_bounds[:1], T_ext[inner], T_bounds[1:]]).astype(dtype)
    ts_out = np.concatenate([[seq_start_us], ts_ext[inner], [seq_end_us]]).astype(np.uint64)
    return T_out, ts_out


@dataclass(frozen=True)
class LabelRun:
    """Annotation instants of a sequence without a gap above the allowed one between consecutive instants."""

    first_us: int
    last_us: int
    instants: int
    period_us: int  # the sequence's annotation period: median spacing of all its instants (0 if fewer than two)

    @property
    def duration_us(self) -> int:
        """Time the run covers at the annotation rate (``instants`` periods for evenly spaced instants)."""
        return self.last_us - self.first_us + self.period_us

    def reaches(self, min_seconds: float) -> bool:
        """Whether the run lasts ``min_seconds`` (up to half an annotation period of timestamp jitter: a run of exactly
        ``min_seconds / period`` instants qualifies, one instant fewer does not)."""
        return self.duration_us + self.period_us // 2 >= round(min_seconds * 1e6)


def label_runs(
    timestamps_us: Sequence[int], max_gap_us: Optional[int] = None, max_gap_periods: float = 1.5
) -> List[LabelRun]:
    """Split the annotation instants of a sequence into runs, in time order.

    Consecutive instants more than ``max_gap_us`` apart (default ``max_gap_periods`` annotation periods, i.e.
    at least one missing annotation) start a new run.
    """
    ts = np.unique(np.asarray(timestamps_us, dtype=np.int64))
    if not len(ts):
        return []
    period = int(np.median(np.diff(ts))) if len(ts) > 1 else 0
    gap = max_gap_us if max_gap_us is not None else max_gap_periods * period
    cuts = np.flatnonzero(np.diff(ts) > gap) + 1
    return [LabelRun(int(p[0]), int(p[-1]), len(p), period) for p in np.split(ts, cuts)]


def longest_label_run(timestamps_us: Sequence[int], max_gap_periods: float = 1.5) -> Optional[LabelRun]:
    """The longest run of ``label_runs`` (the earliest of equally long ones), ``None`` without annotations."""
    runs = label_runs(timestamps_us, max_gap_periods=max_gap_periods)
    return max(runs, key=lambda r: (r.duration_us, -r.first_us)) if runs else None


def label_window_meta(
    run: LabelRun,
    source_start_us: int,
    source_end_us: int,
    max_label_gap_us: int,
    min_labelled_s: float,
    policy: str,
    **extra: Any,
) -> Dict[str, Any]:
    """Sequence meta data recording that a sequence was trimmed to a labelled run (checked by the validator).

    Args:
        run: the labelled run the sequence keeps
        source_start_us / source_end_us: time range of the full source recording
        max_label_gap_us: largest allowed gap between consecutive annotation instants inside the sequence
        min_labelled_s: minimum run duration the converter required
        policy: how the run was chosen (e.g. ``longest_run``, ``split_at_holes``)
        extra: further policy parameters
    """
    return {
        "policy": policy,
        "source_interval_us": [int(source_start_us), int(source_end_us)],
        "first_label_us": run.first_us,
        "last_label_us": run.last_us,
        "label_instants": run.instants,
        "label_period_us": run.period_us,
        "labelled_s": round(run.duration_us / 1e6, 3),
        "max_label_gap_us": int(max_label_gap_us),
        "min_labelled_s": float(min_labelled_s),
        **extra,
    }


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


# ---------------------------------------------------------------------------------------------------------------------
# Public-dataset converters: rig origin, frame accounting, provenance
# ---------------------------------------------------------------------------------------------------------------------

# 2.0.0: rig origin on the road, provenance, frame accounting
CONVERTER_VERSION = "2.0.0"

# Kinds of LiDAR per-point time (``per_point_time`` component meta: "<kind>[: <details>]")
PER_POINT_TIME_KINDS = ("measured", "derived", "snapshot", "assumed", "unknown")

# Frame drop reason -> category. "outside_window": deliberate trim (label window, frame range, segment), not counted;
# "duplicate": a copy of a kept frame, content compared (not loss); "lost": anything else, incl. uncompared drops.
# A converter adds a reason only here, with its category (the validator reads the totals).
FRAME_DROP_REASONS: Dict[str, str] = {
    "outside_window": "outside_window",
    "duplicate_image": "duplicate",  # image bytes (or decoded pixels) equal to a kept frame
    "duplicate_window": "duplicate",  # LiDAR rows equal to a kept frame
    "repeated_timestamp": "lost",  # same timestamp as a kept frame, content not compared
    "non_increasing_timestamp": "lost",
    "non_monotonic_window": "lost",
    "outside_interval": "lost",
    "uncertain_time": "lost",  # time could not be recovered
    "missing_file": "lost",
}

RIG_FRAME_NOTE = "re-origined, see sequence rig_origin"


def _apply(T: np.ndarray, left: Optional[np.ndarray], right: Optional[np.ndarray]) -> np.ndarray:
    """``left @ T @ right`` (either side optional) in float64 for one pose or a stack, cast back to ``T``'s dtype,
    with the bottom row exactly ``[0, 0, 0, 1]``."""
    out = np.asarray(T, dtype=np.float64)
    if left is not None:
        out = left @ out
    if right is not None:
        out = out @ right
    out = np.array(out, dtype=np.float64)
    out[..., 3, :] = (0.0, 0.0, 0.0, 1.0)
    return out.astype(np.asarray(T).dtype)


@dataclass(frozen=True, eq=False)
class RigOrigin:
    """Pose of the stored NCore rig frame in the converter's source rig frame.

    ``T_rig_source`` maps points of the new (stored) rig frame into the source rig frame; its translation is the new
    origin in source coordinates. The methods re-express the source-frame poses and cuboids a converter computes
    into the stored frame (see ``RigOriginPosesWriter``): sensor extrinsics ``A^-1 T``, the trajectory ``A^-1 T A``,
    ``world -> world_global`` ``T A``, rig- / world-referenced cuboids ``A^-1 T`` (``A = T_rig_source``). Sensor poses
    in ``world_global`` do not change.
    """

    T_rig_source: np.ndarray  # [4, 4] float64, new rig -> source rig
    source_frame: str  # e.g. "argoverse2:egovehicle"
    definition: str  # e.g. "road plane below the egovehicle origin (rear-axle centre); x, y kept"
    method: str = "identity"  # identity | dataset_constant | tf_frame_on_road | explicit
    measured_road_z_m: Optional[float] = None  # road z in the SOURCE frame that motivated the offset
    extra: Mapping[str, Any] = field(default_factory=dict)
    config_file_sha256: Optional[str] = None

    @staticmethod
    def identity(source_frame: str, definition: str = "source rig frame kept") -> "RigOrigin":
        return RigOrigin(np.eye(4), source_frame, definition, "identity")

    @staticmethod
    def from_offset(
        offset_m: Sequence[float],
        *,
        source_frame: str,
        definition: str,
        method: str,
        rotation_xyz_deg: Sequence[float] = (0.0, 0.0, 0.0),
        measured_road_z_m: Optional[float] = None,
        extra: Optional[Mapping[str, Any]] = None,
        config_file_sha256: Optional[str] = None,
    ) -> "RigOrigin":
        T = np.eye(4)
        if any(float(a) != 0.0 for a in rotation_xyz_deg):
            T[:3, :3] = Rotation.from_euler("xyz", [float(a) for a in rotation_xyz_deg], degrees=True).as_matrix()
        T[:3, 3] = [float(o) for o in offset_m]
        return RigOrigin(T, source_frame, definition, method, measured_road_z_m, dict(extra or {}), config_file_sha256)

    @property
    def T_source_rig(self) -> np.ndarray:
        return se3_inverse(np.asarray(self.T_rig_source, dtype=np.float64))

    @property
    def is_identity(self) -> bool:
        return bool(np.array_equal(self.T_rig_source, np.eye(4)))

    @property
    def offset_m(self) -> Tuple[float, float, float]:
        t = np.asarray(self.T_rig_source, dtype=np.float64)[:3, 3]
        return float(t[0]), float(t[1]), float(t[2])

    def sensor_to_rig(self, T_sensor_source: np.ndarray) -> np.ndarray:
        """Sensor extrinsic ``T_sensor_rig = A^-1 T_sensor_source``."""
        if self.is_identity:
            return np.array(T_sensor_source, copy=True)
        return _apply(T_sensor_source, self.T_source_rig, None)

    def rig_to_world(self, T_source_srcworld: np.ndarray) -> np.ndarray:
        """Trajectory ``T_rig_world(t) = A^-1 T_source_srcworld(t) A`` for one pose or ``[N, 4, 4]``; a source pose
        that is exactly the identity (the anchor) stays exactly the identity."""
        if self.is_identity:
            return np.array(T_source_srcworld, copy=True)
        out = _apply(T_source_srcworld, self.T_source_rig, np.asarray(self.T_rig_source, dtype=np.float64))
        anchors = np.all(np.asarray(T_source_srcworld) == np.eye(4), axis=(-2, -1))
        out[anchors] = np.eye(4, dtype=out.dtype)
        return out

    def world_to_world_global(self, T_srcworld_world_global: np.ndarray) -> np.ndarray:
        """World anchoring ``T_world_world_global = T_srcworld_world_global A``."""
        if self.is_identity:
            return np.array(T_srcworld_world_global, copy=True)
        return _apply(T_srcworld_world_global, None, np.asarray(self.T_rig_source, dtype=np.float64))

    def points_in_rig(self, xyz_source: np.ndarray) -> np.ndarray:
        """Source-rig (or source-world) points in the new frame: ``A^-1 p``."""
        xyz = np.asarray(xyz_source)
        if self.is_identity:
            return np.array(xyz, copy=True)
        T = self.T_source_rig
        return (xyz.astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(xyz.dtype)

    def vectors_in_rig(self, v_source: np.ndarray) -> np.ndarray:
        """Source-rig vectors (velocities, directions) in the new frame: ``R_A^T v``."""
        v = np.asarray(v_source)
        if self.is_identity:
            return np.array(v, copy=True)
        return (v.astype(np.float64) @ self.T_source_rig[:3, :3].T).astype(v.dtype)

    def cuboid_observations(self, observations: Sequence[CuboidTrackObservation]) -> List[CuboidTrackObservation]:
        """Re-express ``rig`` / ``world`` referenced boxes (``A^-1 T_box``); ``world_global`` and sensor referenced
        boxes are returned unchanged (their frames do not move). All other fields are kept."""
        if self.is_identity:
            return list(observations)
        T_source_rig = self.T_source_rig
        pure_translation = bool(np.array_equal(T_source_rig[:3, :3], np.eye(3)))
        out: List[CuboidTrackObservation] = []
        for o in observations:
            if o.reference_frame_id not in ("rig", "world"):
                out.append(o)
                continue
            if pure_translation:
                c = np.asarray(o.bbox3.centroid, dtype=np.float64) + T_source_rig[:3, 3]
                bbox = BBox3(centroid=(float(c[0]), float(c[1]), float(c[2])), dim=o.bbox3.dim, rot=o.bbox3.rot)
            else:
                array = transform_bbox(np.asarray(o.bbox3.to_array(), dtype=np.float64), T_source_rig)
                bbox = BBox3(
                    centroid=(float(array[0]), float(array[1]), float(array[2])),
                    dim=o.bbox3.dim,
                    rot=(float(array[6]), float(array[7]), float(array[8])),
                )
            out.append(dataclasses.replace(o, bbox3=bbox))
        return out

    def to_meta(self) -> Dict[str, Any]:
        return {
            "schema": 1,
            "source_frame": self.source_frame,
            "definition": self.definition,
            "method": self.method,
            "offset_m": list(self.offset_m),
            "T_rig_source": np.asarray(self.T_rig_source, dtype=np.float64).tolist(),
            "measured_road_z_m": self.measured_road_z_m,
            "config_file_sha256": self.config_file_sha256,
            "extra": json_safe(dict(self.extra)),
        }

    @staticmethod
    def from_meta(meta: Mapping[str, Any]) -> "RigOrigin":
        return RigOrigin(
            np.asarray(meta["T_rig_source"], dtype=np.float64),
            str(meta["source_frame"]),
            str(meta["definition"]),
            str(meta.get("method", "identity")),
            meta.get("measured_road_z_m"),
            dict(meta.get("extra") or {}),
            meta.get("config_file_sha256"),
        )


class RigOriginPosesWriter(PosesComponent.Writer):
    """Poses writer that stores the converter's source-frame poses re-expressed with a ``RigOrigin``.

    Converters keep calling ``store_static_pose`` / ``store_dynamic_pose`` with their source-frame poses:
    ``(sensor, "rig")`` extrinsics, ``("world", "world_global")`` and the ``("rig", "world")`` trajectory are
    re-expressed; other poses touching ``rig`` / ``world`` are refused; sensor-to-sensor poses pass unchanged. The
    origin is recorded as ``rig_origin`` in the component's generic meta data.
    """

    def __init__(
        self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval, rig_origin: RigOrigin
    ) -> None:
        super().__init__(component_group, sequence_timestamp_interval_us)
        self._rig_origin = rig_origin
        self._stored: set = set()

    def store_static_pose(self, source_frame_id: str, target_frame_id: str, pose):  # type: ignore[override]
        key = (source_frame_id, target_frame_id)
        if target_frame_id == "rig" and source_frame_id not in ("rig", "world", "world_global"):
            pose = self._rig_origin.sensor_to_rig(pose)
        elif key == ("world", "world_global"):
            pose = self._rig_origin.world_to_world_global(pose)
        elif "rig" in key or "world" in key:
            raise ValueError(f"RigOriginPosesWriter cannot re-express the static pose {key}")
        self._stored.add(key)
        return super().store_static_pose(source_frame_id, target_frame_id, pose)

    def store_dynamic_pose(  # type: ignore[override]
        self,
        source_frame_id: str,
        target_frame_id: str,
        poses,
        timestamps_us,
        require_sequence_time_coverage: bool = True,
    ):
        key = (source_frame_id, target_frame_id)
        if key == ("rig", "world"):
            poses = self._rig_origin.rig_to_world(poses)
        elif "rig" in key or "world" in key:
            raise ValueError(f"RigOriginPosesWriter cannot re-express the dynamic pose {key}")
        self._stored.add(key)
        return super().store_dynamic_pose(
            source_frame_id, target_frame_id, poses, timestamps_us, require_sequence_time_coverage
        )

    def finalize(self) -> None:
        if not self._rig_origin.is_identity:
            missing = {("rig", "world"), ("world", "world_global")} - self._stored
            if missing:
                raise ValueError(f"A re-origined sequence needs both {sorted(missing)} poses")
        self.set_generic_data({}, meta_data={"rig_origin": self._rig_origin.to_meta()})
        super().finalize()


@dataclass(kw_only=True, slots=True)
class PublicConverterConfig(FileBasedDataConverterConfig):
    """Options shared by the public-dataset converters that store a re-origined rig frame."""

    rig_origin: Literal["dataset", "source"] = "dataset"  # dataset: rig_origin.json; source: the source rig frame
    rig_origin_offset_m: Optional[Tuple[float, float, float]] = None  # explicit offset, overrides the file
    vehicle_bbox: Literal["none", "dataset"] = "none"

    def __post_init__(self) -> None:
        parent = getattr(super(PublicConverterConfig, self), "__post_init__", None)
        if parent is not None:
            parent()
        if self.rig_origin == "source" and self.rig_origin_offset_m is not None:
            raise ValueError("--rig-origin source and --rig-origin-offset-m contradict each other")
        if self.vehicle_bbox == "dataset":
            # reserved: no dataset has a verified vehicle entry in its rig_origin.json yet ("vehicle": null)
            raise ValueError("--vehicle-bbox dataset is not supported yet (no verified vehicle box in rig_origin.json)")


def read_rig_origin_config(path: UPath) -> Tuple[Dict[str, Any], str]:
    """A dataset's ``rig_origin.json`` and the sha256 of its bytes."""
    raw = UPath(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _measured_road_z(config: Mapping[str, Any]) -> Optional[float]:
    value = config.get("measured_road_z_m", (config.get("measurement") or {}).get("road_z_median_m"))
    return float(value) if isinstance(value, (int, float)) else None


def load_rig_origin(path: UPath, *, mode: str, offset_override_m: Optional[Sequence[float]] = None) -> RigOrigin:
    """The rig origin of a dataset from its ``rig_origin.json``.

    ``mode`` ``dataset`` uses the file's constant offset, ``source`` keeps the source rig frame (identity); an
    explicit ``offset_override_m`` wins over both (method ``explicit``). Files whose ``offset_m`` is not a constant
    (TruckDrive's per-scene ``tf_frame_on_road``) are resolved by their converter.
    """
    config, sha256 = read_rig_origin_config(path)
    source_frame = str(config["source_frame"])
    if offset_override_m is not None:
        return RigOrigin.from_offset(
            offset_override_m,
            source_frame=source_frame,
            definition=f"explicit offset (--rig-origin-offset-m); dataset definition: {config['definition']}",
            method="explicit",
            config_file_sha256=sha256,
        )
    if mode == "source":
        origin = RigOrigin.identity(source_frame, "source rig frame kept (--rig-origin source)")
        return dataclasses.replace(origin, config_file_sha256=sha256)
    if mode != "dataset":
        raise ValueError(f"Unknown rig origin mode {mode!r} (dataset | source)")
    offset = config["offset_m"]
    if not isinstance(offset, (list, tuple)):
        raise ValueError(f"{path}: offset_m is not a constant offset ({offset!r}); the converter resolves it")
    return RigOrigin.from_offset(
        offset,
        source_frame=source_frame,
        definition=str(config["definition"]),
        method=str(config.get("method", "dataset_constant")),
        rotation_xyz_deg=config.get("rotation_xyz_deg", (0.0, 0.0, 0.0)),
        measured_road_z_m=_measured_road_z(config),
        config_file_sha256=sha256,
    )


@dataclass
class FrameAccounting:
    """Counts of a sensor's source frames: kept, or dropped with a reason of ``FRAME_DROP_REASONS``."""

    source_frames: int
    kept: int = 0
    dropped: Dict[str, int] = field(default_factory=dict)
    window: str = "full"  # full | label_window | frame_range | segment

    def keep(self, n: int = 1) -> None:
        if n < 0:
            raise ValueError(f"negative kept count {n}")
        self.kept += n

    def drop(self, reason: str, n: int = 1) -> None:
        if reason not in FRAME_DROP_REASONS:
            raise ValueError(f"Unknown frame drop reason {reason!r}")
        if n < 0:
            raise ValueError(f"negative {reason!r} count {n}")
        if n:
            self.dropped[reason] = self.dropped.get(reason, 0) + n

    def _total(self, category: str) -> int:
        return sum(n for reason, n in self.dropped.items() if FRAME_DROP_REASONS[reason] == category)

    @property
    def in_window(self) -> int:
        return self.source_frames - self._total("outside_window")

    @property
    def duplicates(self) -> int:
        return self._total("duplicate")

    @property
    def lost(self) -> int:
        return self._total("lost")

    def to_meta(self) -> Dict[str, Any]:
        if self.source_frames < 0 or self.in_window < 0:
            raise ValueError(f"negative frame counts: source {self.source_frames}, in_window {self.in_window}")
        if self.kept + self.duplicates + self.lost != self.in_window:  # an exception, not an assert (python -O)
            raise ValueError(
                f"frame accounting does not add up: kept {self.kept} + duplicates {self.duplicates} + lost {self.lost} "
                f"!= in_window {self.in_window} (source {self.source_frames}, dropped {self.dropped})"
            )
        return {
            "source_frames": self.source_frames,
            "in_window": self.in_window,
            "kept": self.kept,
            "duplicates": self.duplicates,
            "lost": self.lost,
            "dropped": dict(sorted(self.dropped.items())),
            "window": self.window,
        }


def json_safe(value: Any) -> Any:
    """A JSON-serialisable copy: tuples / sets -> lists, numpy -> python, paths -> str, enums -> name."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(json_safe(v) for v in value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, (os.PathLike, UPath)):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


PROVENANCE_ENV = "NCORE_CONVERTER_PROVENANCE_JSON"
PROVENANCE_STAMP = Path(__file__).resolve().parent / "BUILD_PROVENANCE.json"
# untracked file names recorded in the provenance (the count is complete)
UNTRACKED_NAMES_MAX = 50


def _git_state_from_repo(repo_root: Path) -> Optional[Dict[str, Any]]:
    def git(*args: str) -> Optional[bytes]:
        try:
            result = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, timeout=10, check=True)
            return result.stdout
        except (OSError, subprocess.SubprocessError):
            return None

    head = git("rev-parse", "HEAD")
    if not head:
        return None
    # untracked (not ignored) files count as dirty: a new file left out of a commit must not read as "clean"
    status = git("status", "--porcelain", "--untracked-files=all")
    diff = git("diff", "HEAD")
    lines = [ln for ln in (status or b"").decode().splitlines() if ln.strip()]
    untracked = [ln[3:] for ln in lines if ln.startswith("??")]
    dirty = bool(lines)
    return {
        "git_commit": head.decode().strip(),
        "git_dirty": dirty,
        "git_untracked_files": len(untracked),
        "git_untracked_names": untracked[:UNTRACKED_NAMES_MAX],
        "git_diff_sha256": hashlib.sha256(diff).hexdigest() if dirty and diff is not None else None,
        "git_source": "git",
    }


def _git_state_from_stamp(path: Path, source: str) -> Optional[Dict[str, Any]]:
    try:
        stamp = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    names = stamp.get("git_untracked_names")
    return {
        "git_commit": str(stamp.get("git_commit", "unknown")),
        "git_dirty": bool(stamp.get("git_dirty", False)),
        "git_untracked_files": int(stamp.get("git_untracked_files", 0) or 0),
        "git_untracked_names": [str(n) for n in names][:UNTRACKED_NAMES_MAX] if isinstance(names, list) else [],
        "git_diff_sha256": stamp.get("git_diff_sha256"),
        "git_source": source,
    }


def source_git_state(
    env_path: Optional[str] = None, stamp_path: Optional[Path] = None, repo_root: Optional[Path] = None
) -> Dict[str, Any]:
    """Git state of the converter code: env stamp file, then ``BUILD_PROVENANCE.json`` next to this module (written by
    the ORD sync script, which ships no ``.git``), then ``git`` in the resolved source tree, else ``unknown``."""
    env_path = env_path if env_path is not None else os.environ.get(PROVENANCE_ENV)
    if env_path:
        state = _git_state_from_stamp(Path(env_path), "env")
        if state is not None:
            return state
    state = _git_state_from_stamp(stamp_path or PROVENANCE_STAMP, "stamp")
    if state is not None:
        return state
    state = _git_state_from_repo(repo_root or Path(__file__).resolve().parents[2])
    if state is not None:
        return state
    return {"git_commit": "unknown", "git_dirty": False, "git_diff_sha256": None, "git_source": "unknown"}


def _ncore_package_version() -> Optional[str]:
    try:
        from importlib import metadata

        return metadata.version("nvidia-ncore")
    except Exception:  # noqa: BLE001 -- not installed (Bazel runs from the source tree)
        return None


def converter_provenance(config: Any, *, converter_name: str, version: str = CONVERTER_VERSION) -> Dict[str, Any]:
    """Sequence meta ``converter`` block: name, version, git state, NCore / Python versions, argv, every option."""
    options = dataclasses.asdict(config) if dataclasses.is_dataclass(config) else dict(vars(config))
    return json_safe(
        {
            "name": converter_name,
            "version": version,
            **source_git_state(),
            "ncore_format": "v4",
            "ncore_package_version": _ncore_package_version(),
            "python": platform.python_version(),
            "argv": list(sys.argv),
            "options": options,
            "converted_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )


def vehicle_bbox_meta(
    centroid_rig_m: Sequence[float], dim_m: Sequence[float], rot_xyz_rad: Sequence[float] = (0.0, 0.0, 0.0)
) -> Dict[str, Any]:
    """NCore ``vehicle-bbox`` sequence meta (volume centre in the stored rig frame)."""

    def triple(v: Sequence[float]) -> Tuple[float, float, float]:
        return float(v[0]), float(v[1]), float(v[2])

    return json_safe(BBox3(centroid=triple(centroid_rig_m), dim=triple(dim_m), rot=triple(rot_xyz_rad)).to_dict())


def sequence_meta_extras(
    *,
    provenance: Mapping[str, Any],
    rig_origin: RigOrigin,
    static_classes: Sequence[str] = (),
    vehicle_bbox: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Sequence ``generic_meta_data`` keys of the public-dataset converters: ``converter``, ``rig_origin``,
    ``static_classes`` and optionally ``vehicle-bbox``."""
    extras: Dict[str, Any] = {
        "converter": json_safe(dict(provenance)),
        "rig_origin": rig_origin.to_meta(),
        "static_classes": sorted(set(static_classes)),
    }
    if vehicle_bbox is not None:
        extras["vehicle-bbox"] = json_safe(dict(vehicle_bbox))
    return extras
