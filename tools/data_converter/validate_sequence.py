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

"""Dataset-agnostic post-conversion validation of NCore V4 sequences.

Opens a converted sequence through :class:`SequenceLoaderV4` (the consumer-facing API) and checks:

- format invariants: sequence interval, the rig -> world trajectory (coverage, monotonic time, rigid
  transforms, plausible motion), sensor extrinsics, frame time windows inside the sequence interval,
  decodable images matching the camera resolution, unit-norm lidar / radar rays, per-ray timestamps
  inside their frame, distances / intensities in range, structured-model elements within bounds,
  well-formed cuboids whose reference frames exist in the pose graph;
- geometric consistency: near cuboids contain lidar points, and lidar points project into the cameras;
- conventions and provenance: the road lies at the rig origin (NCore rig on the nominal ground), camera frames are
  accounted for (``frame_accounting``), per-ray LiDAR times vary within a sweep unless declared a snapshot, static
  objects stay in place, vehicle box floors sit on the road, and the converter / rig origin metadata are present.

Every check yields PASS / WARN / FAIL; the process exits non-zero if any check FAILs. Optional overlay
images (lidar projected into one frame of every camera) support a quick visual review.
"""

from __future__ import annotations

import json
import logging

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import click
import numpy as np

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, is_within_3d_bboxes, transform_bbox
from ncore.impl.data.types import CuboidTrackObservation, RowOffsetStructuredSpinningLidarModelParameters
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    LidarSensorComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.converter_utils import FRAME_DROP_REASONS, PER_POINT_TIME_KINDS


PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
# A FAIL the converter declares as known for the sequence (sequence meta ``known_validator_fails``: check name ->
# reason, e.g. a road fit that catches snowbanks): reported apart from real failures and not counted as one
KNOWN_FAIL = "KNOWN_FAIL"

# Trajectory plausibility: faster than this between consecutive poses indicates a pose glitch
MAX_PLAUSIBLE_SPEED_M_S = 80.0
MAX_PLAUSIBLE_YAW_RATE_DEG_S = 180.0
# Shortest time span over which trajectory speeds / yaw rates are measured
TRAJECTORY_BASELINE_US = 50_000
# Cuboid / lidar consistency: boxes within this range of the lidar, containing at least this many points
CUBOID_NEAR_RANGE_M = 40.0
CUBOID_MIN_POINTS = 3
CUBOID_TIME_TOLERANCE_US = 150_000
# Margin added to each box side: tolerates thin objects (e.g. 0.1 m traffic-sign slabs) and small timing offsets,
# while gross frame / timestamp errors still leave the boxes empty
CUBOID_MARGIN_M = 0.5
# Datasets annotate occluded / out-of-lidar-range objects, so not every near box contains points: PASS from this
# share, FAIL (with enough boxes to judge) below the lower one
CUBOID_PASS_SHARE = 0.4
CUBOID_FAIL_SHARE = 0.15
CUBOID_MIN_BOXES_TO_FAIL = 5
# Heading vs. motion of moving tracks: box x axis (length / heading) against the world-frame displacement
HEADING_MIN_SPEED_M_S = 2.0
HEADING_MIN_SAMPLES = 10
HEADING_PASS_DEG = 15.0
HEADING_FAIL_DEG = 35.0
# Class-name keywords used for size plausibility (length along the heading exceeds the width for vehicles)
VEHICLE_KEYWORDS = ("car", "truck", "bus", "vehicle", "van", "pickup", "trailer", "caravan")
PERSON_KEYWORDS = ("pedestrian", "person")
# Road plane in the rig frame (rig origin on the road): ground returns 4-15 m around the rig, lowest return per
# 0.5 m cell, densest 0.05 m height bin, RANSAC plane over the cells within 0.5 m of it
ROAD_RING_M = (4.0, 15.0)
ROAD_CELL_M = 0.5
ROAD_MODE_BIN_M = 0.05
ROAD_MODE_WINDOW_M = 0.5
ROAD_RANSAC_ITERATIONS = 200
ROAD_INLIER_M = 0.08
ROAD_MIN_CELLS = 30
ROAD_SECTOR_MIN_INLIERS = 5
ROAD_MIN_SECTORS = 3
ROAD_MAX_TILT_DEG = 8.0
ROAD_SENSOR_CLEARANCE_M = 0.3  # ground returns lie at least this far below the lowest LiDAR
ROAD_FUSE_WINDOW_US = 50_000  # LiDAR frames fused with the reference frame
ROAD_MOVING_SPEED_M_S = 1.0
ROAD_Z_WARN_M = 0.15
ROAD_Z_FAIL_M = 0.25
ROAD_TILT_WARN_DEG = 2.5
ROAD_FRAMES = 12
ROAD_MIN_PLANE_FRAMES = 3
ROAD_FAIL_MIN_FRAMES = 5
# Camera frame accounting: FAIL below this share of the distinct in-window frames kept, WARN above this share of copies
CAMERA_FRAMES_FAIL_SHARE = 0.95
CAMERA_FRAMES_SPARSE_SHARE = 0.05
CAMERA_FRAMES_HEURISTIC_WARN = 0.10
# Per-ray LiDAR times: "constant" when all frames sampled with enough rays have a zero spread in this share of frames
LIDAR_TIMING_MIN_RAYS = 100
LIDAR_TIMING_CONSTANT_SHARE = 0.8
# Static objects (signs, cones, ...) must stay in place in the world
STATIC_CLASS_KEYWORDS = (
    "sign",
    "cone",
    "pole",
    "bollard",
    "barrier",
    "barrel",
    "pylon",
    "lamp",
    "traffic_light",
    "hydrant",
    "delineator",
    "trash_bin",
    "obstruction",
)
STATIC_MIN_OBSERVATIONS = 3
STATIC_DRIFT_FAIL_MEDIAN_M = 1.0
STATIC_DRIFT_FAIL_MIN_TRACKS = 5
STATIC_DRIFT_WARN_M = 0.5
STATIC_DRIFT_WARN_MIN_TRACKS = 2
STATIC_DRIFT_WARN_SHARE = 0.10
STATIC_DRIFT_WARN_MAX_M = 1.5
# Also reported (not judged): the drift of observations within this range of the rig (far boxes carry label noise)
STATIC_NEAR_RANGE_M = 60.0
# Vehicle box floors against the road plane under them (a cuboid left in an old rig frame sits off the road)
# Per-track motion, whatever the storage order: consecutive boxes of a track closer in time than this that moved, or
# implying a faster speed, warn (a re-stamped box near its predecessor's time; round 1's PandaSet case was ~234 m/s)
TRACK_MIN_STEP_US = 20_000
TRACK_MIN_MOTION_M = 0.10
TRACK_MAX_SPEED_M_S = 60.0
# Road-fit stability: per-frame road heights scattering more than this (p10..p90) make the median untrustworthy
ROAD_FIT_SPREAD_WARN_M = 0.30
FLOOR_NEAR_RANGE_M = 20.0
FLOOR_MIN_BOXES = 10
# Local ground of a box: the 10th percentile height of the LiDAR returns 0.3-1.5 m outside its footprint, at up to
# FLOOR_FRAMES sampled LiDAR frames (the rig's road plane does not hold under cars parked above or below the road)
FLOOR_RING_M = (0.3, 1.5)
FLOOR_GROUND_MIN_POINTS = 20
FLOOR_GROUND_PERCENTILE = 10
FLOOR_FRAMES = 12
FLOOR_PASS_M = 0.15
FLOOR_WARN_M = 0.30
# Box corner sign pattern and the 12 edges between corners differing in one coordinate
_CORNER_SIGNS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
_BOX_EDGES = [
    (i, j) for i in range(8) for j in range(i + 1, 8) if np.count_nonzero(_CORNER_SIGNS[i] != _CORNER_SIGNS[j]) == 1
]


@dataclass
class CheckResult:
    """Outcome of a single validation check"""

    name: str
    status: str
    message: str
    metrics: Dict = field(default_factory=dict)


def _json_list(value: object) -> List[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


def _apply_known_fails(checks: Sequence[CheckResult], known: object) -> None:
    """FAIL results of the checks a sequence declares as known (``known_validator_fails``: check name -> reason)
    become KNOWN_FAIL with the reason appended; any other result is left as it is"""
    if not isinstance(known, Mapping):
        return
    reasons: Dict[str, Any] = {str(name): reason for name, reason in known.items()}
    for c in checks:
        if c.status == FAIL and c.name in reasons:
            c.status = KNOWN_FAIL
            c.message = f"{c.message} [known: {reasons[c.name]}]"


def _mask_problems(masks: Dict[str, Any], resolution: Tuple[int, ...]) -> List[str]:
    """Each camera mask decodes to the camera resolution, in mode ``L`` (values 0 / 255) or ``1``"""
    problems = []
    for name, image in sorted(masks.items()):
        if tuple(image.size) != tuple(resolution):
            problems.append(f"mask {name} is {image.size}, intrinsics say {resolution}")
        elif image.mode not in ("L", "1"):
            problems.append(f"mask {name} has mode {image.mode}")
        elif image.mode == "L" and not set(np.unique(np.asarray(image)).tolist()) <= {0, 255}:
            problems.append(f"mask {name} has values other than 0 / 255")
    return problems


@dataclass
class ValidationReport:
    """All check results of one sequence"""

    sequence_meta: str
    sequence_id: str = ""
    checks: List[CheckResult] = field(default_factory=list)

    @property
    def status(self) -> str:
        statuses = {c.status for c in self.checks}
        if FAIL in statuses:
            return FAIL
        return KNOWN_FAIL if KNOWN_FAIL in statuses else WARN if WARN in statuses else PASS

    def add(self, name: str, status: str, message: str, **metrics) -> None:
        self.checks.append(CheckResult(name, status, message, dict(metrics)))

    def to_dict(self) -> Dict:
        return {
            "sequence_meta": self.sequence_meta,
            "sequence_id": self.sequence_id,
            "status": self.status,
            "checks": [asdict(c) for c in self.checks],
        }

    def format(self) -> str:
        lines = [f"== {self.sequence_id or self.sequence_meta}: {self.status}"]
        for c in self.checks:
            lines.append(f"  [{c.status}] {c.name}: {c.message}")
        return "\n".join(lines)


def _sample_indices(count: int, max_samples: int) -> List[int]:
    if count <= 0:
        return []
    if count <= max_samples:
        return list(range(count))
    return sorted({int(round(x)) for x in np.linspace(0, count - 1, max_samples)})


def _rotation_error(T: np.ndarray) -> float:
    """Max deviation of the rotation blocks from orthonormal, det=+1 matrices"""
    R = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4)[:, :3, :3]
    ortho = np.abs(np.einsum("nji,njk->nik", R, R) - np.eye(3)).max()
    det = np.abs(np.linalg.det(R) - 1.0).max()
    return float(max(ortho, det))


@dataclass(frozen=True)
class RoadPlane:
    """Road plane fitted to one (fused) LiDAR frame in the rig frame"""

    z_at_origin_m: float
    pitch_deg: Optional[float]  # None for a level fit (too little coverage for a plane)
    roll_deg: Optional[float]
    inlier_cells: int
    sectors: int
    rms_m: float


def _sectors(xy: np.ndarray) -> int:
    """Number of 45 deg azimuth sectors holding at least ROAD_SECTOR_MIN_INLIERS cells"""
    if not len(xy):
        return 0
    sector = np.floor((np.arctan2(xy[:, 1], xy[:, 0]) + np.pi) / (np.pi / 4)).astype(np.int64) % 8
    return int((np.bincount(sector, minlength=8) >= ROAD_SECTOR_MIN_INLIERS).sum())


def estimate_road_plane(
    points_rig: np.ndarray, sensor_min_z_m: float, rng: Optional[np.random.Generator] = None
) -> Optional[RoadPlane]:
    """Road plane of rig-frame LiDAR points: lowest return per 0.5 m cell in the 4-15 m ring (below the LiDARs),
    cells within 0.5 m of the densest height, RANSAC + least squares. Falls back to a level fit (median height near
    the mode, no tilt) with fewer than 3 covered sectors or a plane tilted more than 8 deg; None without ground."""
    p = np.asarray(points_rig, dtype=np.float64).reshape(-1, 3)
    r = np.hypot(p[:, 0], p[:, 1])
    p = p[(r >= ROAD_RING_M[0]) & (r <= ROAD_RING_M[1]) & (p[:, 2] <= sensor_min_z_m - ROAD_SENSOR_CLEARANCE_M)]
    if len(p) < ROAD_MIN_CELLS:
        return None
    cell = np.floor(p[:, :2] / ROAD_CELL_M).astype(np.int64)
    order = np.lexsort((p[:, 2], cell[:, 1], cell[:, 0]))
    cell, p = cell[order], p[order]
    first = np.concatenate([[True], np.any(np.diff(cell, axis=0) != 0, axis=1)])
    cells = p[first]  # lowest return per cell
    if len(cells) < ROAD_MIN_CELLS:
        return None
    bins = np.floor(cells[:, 2] / ROAD_MODE_BIN_M).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    z_mode = (values[np.argmax(counts)] + 0.5) * ROAD_MODE_BIN_M
    cand = cells[np.abs(cells[:, 2] - z_mode) <= ROAD_MODE_WINDOW_M]

    def level_fit() -> RoadPlane:
        near = cells[np.abs(cells[:, 2] - z_mode) <= ROAD_INLIER_M]
        z = float(np.median(near[:, 2]))
        return RoadPlane(z, None, None, len(near), _sectors(near[:, :2]), float(np.std(near[:, 2] - z)))

    rng = rng if rng is not None else np.random.default_rng(0)
    best: Optional[np.ndarray] = None
    if len(cand) >= 3:
        for _ in range(ROAD_RANSAC_ITERATIONS):
            a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
            n = np.cross(b - a, c - a)
            norm = np.linalg.norm(n)
            if norm < 1e-9:
                continue
            inliers = np.abs((cand - a) @ (n / norm)) <= ROAD_INLIER_M
            if best is None or inliers.sum() > best.sum():
                best = inliers
    if best is None or best.sum() < 3:
        return level_fit()
    inliers = best
    coef = np.zeros(3)
    for _ in range(2):  # least squares z = a x + b y + c on the inliers, twice
        A = np.c_[cand[inliers, 0], cand[inliers, 1], np.ones(int(inliers.sum()))]
        coef = np.linalg.lstsq(A, cand[inliers, 2], rcond=None)[0]
        residual = np.abs(cand[:, 0] * coef[0] + cand[:, 1] * coef[1] + coef[2] - cand[:, 2])
        if (residual <= ROAD_INLIER_M).sum() < 3:
            break
        inliers = residual <= ROAD_INLIER_M
    tilt_deg = float(np.degrees(np.arccos(1.0 / np.sqrt(1.0 + coef[0] ** 2 + coef[1] ** 2))))
    sectors = _sectors(cand[inliers, :2])
    if sectors < ROAD_MIN_SECTORS or tilt_deg > ROAD_MAX_TILT_DEG:
        return level_fit()
    residual = cand[inliers, 0] * coef[0] + cand[inliers, 1] * coef[1] + coef[2] - cand[inliers, 2]
    return RoadPlane(
        float(coef[2]),
        float(np.degrees(np.arctan(coef[0]))),
        float(np.degrees(np.arctan(coef[1]))),
        int(inliers.sum()),
        sectors,
        float(np.sqrt(np.mean(residual**2))),
    )


@dataclass
class RoadHeight:
    """Road height at the rig origin over the sampled frames of a sequence"""

    road_z_m: Optional[float] = None
    road_z_p10_m: Optional[float] = None
    road_z_p90_m: Optional[float] = None
    frames: int = 0
    frames_with_plane: int = 0
    sectors_median: float = 0.0
    pitch_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    moving_frames: int = 0
    lidars: List[str] = field(default_factory=list)
    planes: List[RoadPlane] = field(default_factory=list)  # per fitted frame

    def road_z_at(self, x_m: float, y_m: float) -> Optional[float]:
        """Median over the fitted frames of the road height under the rig-frame point (x, y)"""
        z = [
            p.z_at_origin_m
            + (
                np.tan(np.radians(p.pitch_deg)) * x_m + np.tan(np.radians(p.roll_deg)) * y_m
                if p.pitch_deg is not None and p.roll_deg is not None
                else 0.0
            )
            for p in self.planes
        ]
        return float(np.median(z)) if z else None


def _rig_speeds(loader: SequenceLoaderV4, times_us: np.ndarray, half_window_us: int = 250_000) -> np.ndarray:
    """Rig speed [m/s] at the given times over +-half_window (clamped to the trajectory)"""
    edge = loader.pose_graph.get_edge("rig", "world")
    if edge is None or edge.timestamps_us is None:
        return np.zeros(len(times_us))
    lo, hi = int(edge.timestamps_us[0]), int(edge.timestamps_us[-1])
    t0 = np.clip(times_us.astype(np.int64) - half_window_us, lo, hi)
    t1 = np.clip(times_us.astype(np.int64) + half_window_us, lo, hi)
    p0 = np.asarray(loader.pose_graph.evaluate_poses("rig", "world", t0.astype(np.uint64))).reshape(-1, 4, 4)[:, :3, 3]
    p1 = np.asarray(loader.pose_graph.evaluate_poses("rig", "world", t1.astype(np.uint64))).reshape(-1, 4, 4)[:, :3, 3]
    return np.linalg.norm(p1 - p0, axis=1) / np.maximum((t1 - t0) / 1e6, 1e-6)


def measure_road_height(
    loader: SequenceLoaderV4, frames: int = ROAD_FRAMES, lidar_prefix: Optional[str] = None
) -> RoadHeight:
    """Road height at the rig origin: per sampled frame, every LiDAR's frame within 50 ms of the reference LiDAR's
    (capture-time points, moved to the rig with their extrinsic) is fused and a road plane fitted; median over frames.
    Frames are sampled evenly from the moving ones (rig > 1 m/s) when at least 5 exist, else from all.
    ``lidar_prefix`` restricts the fit to the LiDARs whose id starts with it."""
    lidars = [
        lid
        for lid in loader.lidar_ids
        if (lidar_prefix is None or lid.startswith(lidar_prefix)) and loader.get_lidar_sensor(lid).frames_count
    ]
    result = RoadHeight(lidars=lidars)
    if not lidars:
        return result
    sensors = {lid: loader.get_lidar_sensor(lid) for lid in lidars}
    ref = max(lidars, key=lambda lid: sensors[lid].frames_count)
    ends = {lid: sensors[lid].frames_timestamps_us[:, 1].astype(np.int64) for lid in lidars}
    T_sensor_rig = {
        lid: np.asarray(
            loader.pose_graph.evaluate_poses(lid, "rig", np.array(int(ends[lid][0]), dtype=np.uint64)), dtype=np.float64
        ).reshape(4, 4)
        for lid in lidars
    }
    moving = np.flatnonzero(_rig_speeds(loader, ends[ref]) > ROAD_MOVING_SPEED_M_S)
    result.moving_frames = len(moving)
    candidates = moving if len(moving) >= 5 else np.arange(len(ends[ref]))
    picked = candidates[_sample_indices(len(candidates), frames)]
    planes: List[RoadPlane] = []
    for i in picked:
        t_ref = int(ends[ref][i])
        xyz, sensor_z = [], []
        for lid in lidars:
            j = int(np.argmin(np.abs(ends[lid] - t_ref)))
            if abs(int(ends[lid][j]) - t_ref) > ROAD_FUSE_WINDOW_US:
                continue
            pc = sensors[lid].get_frame_point_cloud(j, motion_compensation=False, with_start_points=False)
            T = T_sensor_rig[lid]
            xyz.append(np.asarray(pc.xyz_m_end, dtype=np.float64) @ T[:3, :3].T + T[:3, 3])
            sensor_z.append(float(T[2, 3]))
        plane = estimate_road_plane(np.concatenate(xyz), min(sensor_z), np.random.default_rng(0)) if xyz else None
        if plane is not None:
            planes.append(plane)
    result.frames = len(picked)
    result.frames_with_plane = len(planes)
    result.planes = planes
    if planes:
        z = np.array([p.z_at_origin_m for p in planes])
        result.road_z_m = float(np.median(z))
        result.road_z_p10_m, result.road_z_p90_m = (float(v) for v in np.percentile(z, [10, 90]))
        result.sectors_median = float(np.median([p.sectors for p in planes]))
        full = [p for p in planes if p.pitch_deg is not None]
        if full:
            result.pitch_deg = float(np.median([p.pitch_deg for p in full]))
            result.roll_deg = float(np.median([p.roll_deg for p in full]))
    return result


def _judge_road_height(rh: RoadHeight, warn_m: float, fail_m: float) -> Tuple[str, str]:
    """Status and message of the rig_road_height check"""
    if not rh.lidars or rh.frames_with_plane < ROAD_MIN_PLANE_FRAMES or rh.road_z_m is None:
        return WARN, f"insufficient ground returns ({rh.frames_with_plane} of {rh.frames} frames with a road plane)"
    z = rh.road_z_m
    msg = (
        f"road at z {z:+.3f} m (p10 {rh.road_z_p10_m:+.3f}, p90 {rh.road_z_p90_m:+.3f}) in the rig frame, "
        f"{rh.frames_with_plane}/{rh.frames} frames, median {rh.sectors_median:.0f} sectors, LiDARs {len(rh.lidars)}"
    )
    if abs(z) <= warn_m:
        status = PASS
    elif abs(z) <= fail_m:
        status = WARN
        msg += f"; |z| above {warn_m} m"
    elif rh.frames_with_plane >= ROAD_FAIL_MIN_FRAMES and rh.sectors_median >= ROAD_MIN_SECTORS:
        status = FAIL
        msg += f"; |z| above {fail_m} m: the rig origin is not on the road"
    else:
        status = WARN
        msg += f"; |z| above {fail_m} m but low coverage"
    if rh.road_z_p10_m is not None and rh.road_z_p90_m is not None:
        spread = rh.road_z_p90_m - rh.road_z_p10_m
        if spread > ROAD_FIT_SPREAD_WARN_M:  # e.g. snowbanks caught by the fit in some frames
            status = WARN if status == PASS else status
            msg += f"; unstable road fit (p10..p90 spread {spread:.2f} m > {ROAD_FIT_SPREAD_WARN_M} m)"
    tilt = max(abs(rh.pitch_deg or 0.0), abs(rh.roll_deg or 0.0))
    if rh.pitch_deg is not None:
        msg += f"; road pitch {rh.pitch_deg:+.2f} deg, roll {rh.roll_deg:+.2f} deg"
    if tilt > ROAD_TILT_WARN_DEG:
        status = WARN if status == PASS else status
        msg += "; rig z not normal to the road"
    if rh.moving_frames < 5:
        msg += "; stationary"
    return status, msg


def _classify_dropped(dropped: Mapping[str, Any]) -> Tuple[int, int]:
    """(duplicates, lost) of a frame_accounting ``dropped`` block (unknown reasons count as lost)"""
    duplicates = sum(int(n) for r, n in dropped.items() if FRAME_DROP_REASONS.get(r) == "duplicate")
    lost = sum(int(n) for r, n in dropped.items() if FRAME_DROP_REASONS.get(r, "lost") == "lost")
    return duplicates, lost


def _judge_camera_frames(
    accounting: Optional[Mapping[str, Any]], kept_store: int, frame_ends_us: np.ndarray, require_metadata: bool
) -> Tuple[str, str, Dict[str, Any]]:
    """Status, message and metrics of a camera_frames check from the component's frame_accounting meta"""
    if accounting:
        kept = int(accounting["kept"])
        in_window = int(accounting["in_window"])
        dropped = dict(accounting.get("dropped") or {})
        if "duplicates" in accounting and "lost" in accounting:
            duplicates, lost = int(accounting["duplicates"]), int(accounting["lost"])
        else:
            duplicates, lost = _classify_dropped(dropped)
        metrics: Dict[str, Any] = dict(
            source_frames=int(accounting.get("source_frames", in_window)),
            in_window=in_window,
            kept=kept,
            duplicates=duplicates,
            lost=lost,
        )
        if kept != kept_store:
            return FAIL, f"frame_accounting says {kept} kept frames, the store has {kept_store}", metrics
        distinct = in_window - duplicates
        if distinct <= 0:
            return FAIL, "no frames in the window", metrics
        share = kept / distinct
        metrics["share"] = share
        msg = f"{kept} of {in_window} in-window frames kept ({duplicates} copies, {lost} lost)"
        lost_reasons = {r: n for r, n in dropped.items() if n and FRAME_DROP_REASONS.get(r, "lost") == "lost"}
        status = PASS
        if share < CAMERA_FRAMES_FAIL_SHARE:
            status = FAIL
            msg += f"; lost {lost} of {distinct} distinct frames {lost_reasons}"
        elif share < 1.0:
            status = WARN
            msg += f"; lost {lost} distinct frames {lost_reasons}"
        if duplicates > CAMERA_FRAMES_SPARSE_SHARE * in_window:
            status = FAIL if status == FAIL else WARN
            msg += f"; sparse source: {duplicates} of {in_window} frames are copies"
        return status, msg, metrics
    # no metadata: frame spacing heuristic (it cannot tell copies from losses)
    ends = np.asarray(frame_ends_us, dtype=np.int64)
    implied_missing = 0
    if len(ends) > 2:
        dt = np.diff(ends)
        m = float(np.median(dt))
        if m > 0:
            implied_missing = int(np.maximum(np.round(dt / m) - 1, 0).sum())
    miss = implied_missing / max(len(ends) + implied_missing, 1)
    metrics = dict(kept=len(ends), implied_missing=implied_missing)
    if require_metadata:
        return FAIL, "no frame_accounting metadata", metrics
    if miss > CAMERA_FRAMES_HEURISTIC_WARN:
        return WARN, f"no frame_accounting; about {implied_missing} frames missing (spacing)", metrics
    return PASS, f"no frame_accounting; regular spacing ({implied_missing} implied missing)", metrics


def _judge_lidar_timing(
    spreads_us: Sequence[int], windows_us: Sequence[int], per_point_time: Optional[str], require_metadata: bool
) -> Tuple[str, str, Dict[str, Any]]:
    """Status, message and metrics of a lidar_timing check"""
    kind = (per_point_time or "unknown").split(":")[0].strip()
    metrics: Dict[str, Any] = dict(
        spread_ms_median=float(np.median(spreads_us)) / 1e3 if len(spreads_us) else None,
        window_ms_median=float(np.median(windows_us)) / 1e3 if len(windows_us) else None,
        constant_frames=int(sum(1 for s in spreads_us if s == 0)),
        per_point_time=per_point_time,
    )
    if per_point_time is None and require_metadata:
        return FAIL, "no per_point_time metadata", metrics
    if per_point_time is not None and kind not in PER_POINT_TIME_KINDS:
        return FAIL, f"per_point_time {per_point_time!r} does not start with one of {PER_POINT_TIME_KINDS}", metrics
    if not len(spreads_us):
        return WARN, "no frame with enough rays to judge", metrics
    constant = metrics["constant_frames"] >= LIDAR_TIMING_CONSTANT_SHARE * len(spreads_us)
    msg = f"per-ray time spread median {metrics['spread_ms_median']:.1f} ms of a {metrics['window_ms_median']:.1f} ms window"
    msg += f" ({per_point_time or 'per_point_time not declared'})"
    if constant and kind == "snapshot":
        return PASS, msg + "; declared snapshot", metrics
    if constant:
        return WARN, msg + "; per-ray timestamps constant: motion compensation is a no-op", metrics
    return PASS, msg, metrics


def _static_classes(observations: Sequence[CuboidTrackObservation], declared: Optional[Sequence[str]]) -> set:
    if declared:
        return set(declared)
    classes = {o.class_id for o in observations}
    return {
        c
        for c in classes
        if any(k in c.lower() for k in STATIC_CLASS_KEYWORDS) and not any(k in c.lower() for k in VEHICLE_KEYWORDS)
    }


def _judge_static_drift(
    observations: Sequence[CuboidTrackObservation],
    T_world_box: np.ndarray,
    static_classes: Optional[Sequence[str]],
    ego_speed_median_m_s: float,
) -> Tuple[str, str, Dict[str, Any]]:
    """Status, message and metrics of the static_object_drift check: per static track (>= 3 distinct timestamps) the
    largest world XY distance of an observation from the track's median position"""
    classes = _static_classes(observations, static_classes)
    tracks: Dict[str, List[int]] = defaultdict(list)
    for i, o in enumerate(observations):
        if o.class_id in classes:
            tracks[o.track_id].append(i)
    drift: Dict[str, float] = {}
    per_class: Dict[str, List[float]] = defaultdict(list)
    for track, idx in tracks.items():
        if len({observations[i].timestamp_us for i in idx}) < STATIC_MIN_OBSERVATIONS:
            continue
        xy = T_world_box[idx, :2, 3]
        d = float(np.max(np.linalg.norm(xy - np.median(xy, axis=0), axis=1)))
        drift[track] = d
        per_class[observations[idx[0]].class_id].append(d)
    if not drift:
        return PASS, "no static tracks", dict(tracks=0)
    d = np.array(list(drift.values()))
    median = float(np.median(d))
    over_0p5, over_1p5 = int((d > STATIC_DRIFT_WARN_M).sum()), int((d > STATIC_DRIFT_WARN_MAX_M).sum())
    jitter_ms = 1e3 * median / ego_speed_median_m_s if ego_speed_median_m_s > 0.5 else None
    metrics = dict(
        tracks=len(d),
        median_m=median,
        p90_m=float(np.percentile(d, 90)),
        max_m=float(d.max()),
        over_0p5=over_0p5,
        over_1p5=over_1p5,
        implied_jitter_ms=jitter_ms,
    )
    detail = ", ".join(
        f"{c} {len(v)} tracks median {np.median(v):.2f} / p90 {np.percentile(v, 90):.2f} / max {max(v):.2f} m"
        for c, v in sorted(per_class.items())
    )
    msg = f"static tracks: {detail}" + (f"; implied timing jitter {jitter_ms:.0f} ms" if jitter_ms is not None else "")
    if len(d) >= STATIC_DRIFT_FAIL_MIN_TRACKS and median > STATIC_DRIFT_FAIL_MEDIAN_M:
        return FAIL, msg + f"; median drift above {STATIC_DRIFT_FAIL_MEDIAN_M} m", metrics
    if (over_0p5 >= STATIC_DRIFT_WARN_MIN_TRACKS and over_0p5 > STATIC_DRIFT_WARN_SHARE * len(d)) or over_1p5 > 0:
        return (
            WARN,
            msg + f"; {over_0p5} tracks drift > {STATIC_DRIFT_WARN_M} m, {over_1p5} > {STATIC_DRIFT_WARN_MAX_M} m",
            metrics,
        )
    return PASS, msg, metrics


def _judge_track_time(observations: Sequence[CuboidTrackObservation]) -> Tuple[str, str]:
    """Status and message of the cuboid_track_time check: in the order the converter stored them, every track's
    timestamps strictly increase (a box stamped at or before its predecessor, e.g. from a repeated sweep, makes the
    track jump backwards in time)"""
    last: Dict[str, int] = {}
    bad: Dict[str, Tuple[int, int]] = {}
    for o in observations:
        t = int(o.timestamp_us)
        if o.track_id in last and t <= last[o.track_id] and o.track_id not in bad:
            bad[o.track_id] = (last[o.track_id], t)
        last[o.track_id] = t
    msg = f"{len(last)} tracks; {len(bad)} with a timestamp at or before its predecessor"
    if bad:
        track, (a, b) = next(iter(bad.items()))
        msg += f" (e.g. track '{track}': {a} then {b})"
    return (FAIL if bad else PASS), msg


def _judge_track_motion(
    track_ids: Sequence[str], timestamps_us: Sequence[int], positions_m: np.ndarray
) -> Tuple[str, str, Dict[str, Any]]:
    """Status, message and metrics of the cuboid_track_motion check, independent of the storage order: per track in
    time order, consecutive boxes less than ``TRACK_MIN_STEP_US`` apart that moved more than ``TRACK_MIN_MOTION_M``,
    or implying more than ``TRACK_MAX_SPEED_M_S``, warn"""
    by_track: Dict[str, List[int]] = defaultdict(list)
    for i, track in enumerate(track_ids):
        by_track[str(track)].append(i)
    t_all = np.asarray(timestamps_us, dtype=np.int64)
    p_all = np.asarray(positions_m, dtype=np.float64).reshape(-1, 3)
    steps = close = fast = 0
    worst: Optional[Tuple[float, str, int, float]] = None  # (speed, track, dt_us, distance_m)
    for track, idx in by_track.items():
        order = np.asarray(idx)[np.argsort(t_all[idx], kind="stable")]
        dt = np.diff(t_all[order])
        dist = np.linalg.norm(np.diff(p_all[order], axis=0), axis=1)
        steps += len(dt)
        moved_close = (dt < TRACK_MIN_STEP_US) & (dist > TRACK_MIN_MOTION_M)
        speed = np.where(dt > 0, dist / np.maximum(dt, 1) * 1e6, np.where(dist > TRACK_MIN_MOTION_M, np.inf, 0.0))
        too_fast = speed > TRACK_MAX_SPEED_M_S
        close += int(moved_close.sum())
        fast += int(too_fast.sum())
        for k in np.flatnonzero(moved_close | too_fast):
            if worst is None or speed[k] > worst[0]:
                worst = (float(speed[k]), track, int(dt[k]), float(dist[k]))
    msg = (
        f"{len(by_track)} tracks, {steps} steps; {close} closer than {TRACK_MIN_STEP_US / 1e3:.0f} ms with motion, "
        f"{fast} faster than {TRACK_MAX_SPEED_M_S:.0f} m/s"
    )
    if worst is not None:
        msg += f" (e.g. track '{worst[1]}': {worst[3]:.3f} m in {worst[2] / 1e3:.1f} ms)"
    metrics = {"steps": steps, "close_steps_with_motion": close, "fast_steps": fast}
    return (WARN if close or fast else PASS), msg, metrics


def _near_rig(T_world_box: np.ndarray, rig_xy: np.ndarray, range_m: float) -> np.ndarray:
    """Indices of the boxes whose world XY lies within ``range_m`` of the rig XY at their own time"""
    return np.flatnonzero(np.linalg.norm(T_world_box[:, :2, 3] - rig_xy, axis=1) <= range_m)


def _judge_floor_vs_road(
    floor_offsets_m: Sequence[float], road_known: bool, local_ground: bool = False, road_spread_m: float = 0.0
) -> Tuple[str, str, Dict[str, Any]]:
    """Status, message and metrics of the cuboid_floor_vs_road check from the vehicle box floors minus the ground
    around each box (``local_ground``: LiDAR returns around the footprint) or the rig's road plane under it; an unstable
    road plane (``road_spread_m``: per-frame p10..p90) cannot judge the floors"""
    metrics: Dict[str, Any] = dict(
        boxes=len(floor_offsets_m), reference="local_ground" if local_ground else "road_plane"
    )
    if not road_known or len(floor_offsets_m) < FLOOR_MIN_BOXES:
        return (
            PASS,
            f"not judged ({len(floor_offsets_m)} near vehicle boxes, road {'known' if road_known else 'unknown'})",
            metrics,
        )
    if not local_ground and road_spread_m > ROAD_FIT_SPREAD_WARN_M:
        return (
            WARN,
            f"not judged: too few near vehicle boxes with ground returns, and the rig road plane is unstable (p10..p90 "
            f"spread {road_spread_m:.2f} m)",
            metrics,
        )
    offset = float(np.median(floor_offsets_m))
    metrics["floor_minus_ground_m" if local_ground else "floor_minus_road_m"] = offset
    where = "the ground around them (LiDAR returns)" if local_ground else "the road under them (rig road plane)"
    msg = f"median floor of {len(floor_offsets_m)} near vehicle boxes {offset:+.3f} m from {where}"
    if abs(offset) <= FLOOR_PASS_M:
        return PASS, msg, metrics
    if abs(offset) <= FLOOR_WARN_M:
        return WARN, msg, metrics
    return FAIL, msg + ": the boxes do not sit on the ground (a rig frame mismatch?)", metrics


def _judge_metadata(meta: Mapping[str, Any], require_metadata: bool) -> Tuple[str, str]:
    """Status and message of the metadata check (converter provenance and rig origin)"""
    problems_fail: List[str] = []
    problems_warn: List[str] = []
    parts: List[str] = []
    converter = meta.get("converter")
    if not isinstance(converter, Mapping):
        (problems_fail if require_metadata else problems_warn).append("no converter provenance")
    else:
        missing = [k for k in ("name", "version", "git_commit", "options") if k not in converter]
        if missing:
            problems_fail.append(f"converter provenance lacks {missing}")
        commit = str(converter.get("git_commit", "unknown"))
        parts.append(f"{converter.get('name')} {converter.get('version')} {commit[:10]}")
        if commit == "unknown":
            problems_warn.append("git commit unknown")
        if converter.get("git_dirty"):
            problems_warn.append("converted from a dirty tree")
    rig_origin = meta.get("rig_origin")
    if not isinstance(rig_origin, Mapping):
        (problems_fail if require_metadata else problems_warn).append("no rig_origin")
    else:
        try:
            T = np.asarray(rig_origin["T_rig_source"], dtype=np.float64).reshape(4, 4)
            offset = np.asarray(rig_origin["offset_m"], dtype=np.float64)
            if np.abs(offset - T[:3, 3]).max() > 1e-9:
                problems_fail.append("rig_origin offset_m differs from T_rig_source")
            if _rotation_error(T) > 1e-6 or np.abs(T[3] - [0, 0, 0, 1]).max() > 0:
                problems_fail.append("rig_origin T_rig_source is not rigid")
            if not rig_origin.get("source_frame") or not rig_origin.get("definition"):
                problems_fail.append("rig_origin lacks source_frame / definition")
            parts.append(f"rig origin offset {np.round(offset, 3).tolist()} ({rig_origin.get('method')})")
        except (KeyError, TypeError, ValueError) as e:
            problems_fail.append(f"malformed rig_origin ({e})")
    msg = "; ".join(parts) if parts else "no provenance"
    if problems_fail:
        return FAIL, msg + "; " + "; ".join(problems_fail + problems_warn)
    if problems_warn:
        return WARN, msg + "; " + "; ".join(problems_warn)
    return PASS, msg


class SequenceValidator:
    """Validates one converted NCore V4 sequence (given by its sequence meta JSON)."""

    def __init__(
        self,
        sequence_meta: str,
        frames_per_sensor: int = 5,
        require_cuboids: bool = True,
        overlay_dir: Optional[str] = None,
        require_metadata: bool = False,
        road_z_warn_m: float = ROAD_Z_WARN_M,
        road_z_fail_m: float = ROAD_Z_FAIL_M,
        road_frames: int = ROAD_FRAMES,
    ) -> None:
        self.sequence_meta = sequence_meta
        self.frames_per_sensor = frames_per_sensor
        self.require_cuboids = require_cuboids
        self.overlay_dir = overlay_dir
        self.require_metadata = require_metadata
        self.road_z_warn_m = road_z_warn_m
        self.road_z_fail_m = road_z_fail_m
        self.road_frames = road_frames
        self.road_height: Optional[RoadHeight] = None
        self.report = ValidationReport(sequence_meta=sequence_meta)
        self.logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------
    def run(self) -> ValidationReport:
        loader = self._run_check("open", self._open)
        if loader is None:
            return self.report
        self.loader = loader
        self.report.sequence_id = loader.sequence_id
        self.interval = loader.sequence_timestamp_interval_us

        self._run_check("sequence_interval", self._check_interval)
        self._run_check("rig_trajectory", self._check_trajectory)
        self._run_check("world_global", self._check_world_global)
        self._run_check("sensor_extrinsics", self._check_extrinsics)
        for camera_id in loader.camera_ids:
            self._run_check(f"camera:{camera_id}", lambda c=camera_id: self._check_camera(c))
        for lidar_id in loader.lidar_ids:
            self._run_check(f"lidar:{lidar_id}", lambda s=lidar_id: self._check_ray_sensor(s, is_lidar=True))
        for radar_id in loader.radar_ids:
            self._run_check(f"radar:{radar_id}", lambda s=radar_id: self._check_ray_sensor(s, is_lidar=False))
        self.road_height = self._run_check("rig_road_height", self._check_rig_road_height)
        for camera_id in loader.camera_ids:
            self._run_check(f"camera_frames:{camera_id}", lambda c=camera_id: self._check_camera_frames(c))
        for lidar_id in loader.lidar_ids:
            self._run_check(f"lidar_timing:{lidar_id}", lambda s=lidar_id: self._check_lidar_timing(s))
        self._run_check("metadata", self._check_metadata)
        self.observations: List[CuboidTrackObservation] = []
        self.T_world_box: Optional[np.ndarray] = None
        observations = self._run_check("cuboids", self._check_cuboids)
        if observations:
            self.observations = observations
            self.T_world_box = self._run_check("cuboid_world_poses", lambda: self._cuboids_in_world(observations))
            if self.T_world_box is not None:
                T_world_box_static = self.T_world_box
                self._run_check(
                    "static_object_drift", lambda: self._check_static_drift(observations, T_world_box_static)
                )
            self._run_check("label_coverage", lambda: self._check_label_coverage(observations))
            self._run_check("cuboid_track_ids", lambda: self._check_track_ids(observations))
            self._run_check(
                "cuboid_track_time", lambda: self.report.add("cuboid_track_time", *_judge_track_time(observations))
            )
            if self.T_world_box is not None:
                T_world_box_motion = self.T_world_box
                self._run_check(
                    "cuboid_track_motion", lambda: self._check_track_motion(observations, T_world_box_motion)
                )
            self._run_check("cuboid_dimensions", lambda: self._check_cuboid_dimensions(observations))
            if self.T_world_box is not None:
                T_world_box = self.T_world_box
                self._run_check(
                    "cuboid_heading_vs_motion", lambda: self._check_cuboid_heading(observations, T_world_box)
                )
            self._run_check("cuboids_contain_lidar", lambda: self._check_cuboid_lidar_consistency(observations))
            if self.T_world_box is not None:
                T_world_box_floor = self.T_world_box
                self._run_check(
                    "cuboid_floor_vs_road", lambda: self._check_floor_vs_road(observations, T_world_box_floor)
                )
        self._run_check("lidar_camera_projection", self._check_projection)
        _apply_known_fails(self.report.checks, self.loader.generic_meta_data.get("known_validator_fails"))
        if self.overlay_dir is not None:
            try:
                self._render_bev(UPath(self.overlay_dir) / self.report.sequence_id)
            except Exception:  # noqa: BLE001 -- visualisation is best-effort
                self.logger.warning("BEV rendering failed for %s", self.report.sequence_id, exc_info=True)
        return self.report

    def _run_check(self, name: str, fn: Callable):
        """Run a check, converting unexpected exceptions into FAIL results"""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- report any failure as a check result
            self.logger.debug("check %s raised", name, exc_info=True)
            self.report.add(name, FAIL, f"raised {type(e).__name__}: {e}")
            return None

    # ------------------------------------------------------------------
    def _open(self) -> SequenceLoaderV4:
        reader = SequenceComponentGroupsReader([UPath(self.sequence_meta)])
        self.reader = reader
        has_cuboids = "default" in reader.open_component_readers(CuboidsComponent.Reader)
        loader = SequenceLoaderV4(reader, cuboids_component_group_name="default" if has_cuboids else None)
        self.report.add(
            "open",
            PASS,
            f"{len(reader.component_store_paths)} component stores, cameras={len(loader.camera_ids)} "
            f"lidars={len(loader.lidar_ids)} radars={len(loader.radar_ids)} cuboids={'yes' if has_cuboids else 'no'}",
        )
        return loader

    def _check_interval(self) -> None:
        start, end = self.interval.start, self.interval.end
        duration_s = (end - start) / 1e6
        status = PASS if end > start else FAIL
        self.report.add("sequence_interval", status, f"[{start}, {end}] us, {duration_s:.2f} s", duration_s=duration_s)

    def _check_trajectory(self) -> None:
        pose_graph = self.loader.pose_graph
        edge = pose_graph.get_edge("rig", "world")
        if edge is None or edge.timestamps_us is None:
            self.report.add("rig_trajectory", FAIL, "no dynamic rig -> world pose")
            return
        T = np.asarray(edge.T_source_target, dtype=np.float64)
        ts = np.asarray(edge.timestamps_us, dtype=np.int64)
        problems: List[str] = []
        status = PASS
        if len(ts) < 2 or not np.all(np.diff(ts) > 0):
            problems.append("timestamps not strictly increasing")
            status = FAIL
        if not np.all(np.isfinite(T)):
            problems.append("non-finite poses")
            status = FAIL
        rot_err = _rotation_error(T)
        if rot_err > 1e-3:
            problems.append(f"non-rigid rotations (max error {rot_err:.2e})")
            status = FAIL
        if ts[0] != self.interval.start or ts[-1] != self.interval.end:
            problems.append(
                f"does not span the sequence interval exactly (first {ts[0] - self.interval.start:+d} us, "
                f"last {ts[-1] - self.interval.end:+d} us)"
            )
            status = WARN if status == PASS else status

        dt = np.diff(ts) / 1e6
        step = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)
        # speeds between each pose and the first one at least TRAJECTORY_BASELINE_US later: poses fractions of a
        # ms apart (e.g. of different sensors) differ by cm of localization jitter that would read as huge speeds
        later = np.searchsorted(ts, ts + TRAJECTORY_BASELINE_US)
        a = np.nonzero(later < len(ts))[0]
        b = later[a]
        baseline_s = (ts[b] - ts[a]) / 1e6
        speed = np.linalg.norm(T[b, :3, 3] - T[a, :3, 3], axis=1) / baseline_s
        yaw = np.unwrap(np.arctan2(T[:, 1, 0], T[:, 0, 0]))
        yaw_rate = np.degrees(np.abs(yaw[b] - yaw[a])) / baseline_s
        speed, yaw_rate = np.append(speed, 0.0), np.append(yaw_rate, 0.0)  # sequences shorter than the baseline
        if speed.max() > MAX_PLAUSIBLE_SPEED_M_S or yaw_rate.max() > MAX_PLAUSIBLE_YAW_RATE_DEG_S:
            problems.append(
                f"implausible motion (max speed {speed.max():.1f} m/s, max yaw rate {yaw_rate.max():.0f} deg/s)"
            )
            status = FAIL
        z_axis_up = float(np.median(T[:, 2, 2]))
        if z_axis_up < 0.9:
            problems.append(f"rig z axis not up (median z.z = {z_axis_up:.2f})")
            status = WARN if status == PASS else status

        msg = (
            f"{len(ts)} poses, path {step.sum():.1f} m, max speed {speed.max():.1f} m/s, "
            f"median pose spacing {np.median(dt) * 1e3:.1f} ms"
        )
        self.report.add(
            "rig_trajectory",
            status,
            msg + ("; " + "; ".join(problems) if problems else ""),
            n_poses=len(ts),
            path_m=float(step.sum()),
            max_speed_m_s=float(speed.max()),
        )

    def _check_world_global(self) -> None:
        edge = self.loader.pose_graph.get_edge("world", "world_global")
        if edge is None:
            self.report.add("world_global", WARN, "no static world -> world_global pose")
        else:
            self.report.add("world_global", PASS, "static world -> world_global present")

    def _check_extrinsics(self) -> None:
        missing, bad = [], []
        for sensor_id, get in (
            *((c, self.loader.get_camera_sensor) for c in self.loader.camera_ids),
            *((s, self.loader.get_lidar_sensor) for s in self.loader.lidar_ids),
            *((s, self.loader.get_radar_sensor) for s in self.loader.radar_ids),
        ):
            T = get(sensor_id).T_sensor_rig
            if T is None:
                missing.append(sensor_id)
            elif not np.all(np.isfinite(T)) or _rotation_error(T) > 1e-3:
                bad.append(sensor_id)
        status = FAIL if missing or bad else PASS
        msg = "all sensors have a static sensor -> rig pose"
        if missing or bad:
            msg = f"missing: {missing}, non-rigid: {bad}"
        self.report.add("sensor_extrinsics", status, msg)

    def _frame_windows_problems(self, frames_ts: np.ndarray) -> List[str]:
        problems: List[str] = []
        if len(frames_ts) == 0:
            return problems
        start, end = frames_ts[:, 0].astype(np.int64), frames_ts[:, 1].astype(np.int64)
        if np.any(start > end):
            problems.append("frame start after end")
        if len(frames_ts) > 1 and (np.any(np.diff(start) <= 0) or np.any(np.diff(end) <= 0)):
            problems.append("frame windows not strictly increasing")
        if start.min() < self.interval.start or end.max() > self.interval.end:
            problems.append("frame windows outside the sequence interval")
        return problems

    def _check_camera(self, camera_id: str) -> None:
        camera = self.loader.get_camera_sensor(camera_id)
        params = camera.model_parameters
        frames_ts = camera.frames_timestamps_us
        problems = self._frame_windows_problems(frames_ts)
        resolution = tuple(int(x) for x in params.resolution)
        for i in _sample_indices(camera.frames_count, self.frames_per_sensor):
            image = camera.get_frame_image(i)
            if tuple(image.size) != resolution:
                problems.append(f"frame {i} decodes to {image.size}, intrinsics say {resolution}")
                break
        problems += _mask_problems(camera.get_mask_images(), resolution)
        status = WARN if camera.frames_count == 0 else (FAIL if problems else PASS)
        rate = (
            (camera.frames_count - 1) / max((frames_ts[-1, 1] - frames_ts[0, 1]) / 1e6, 1e-6)
            if camera.frames_count > 1
            else 0.0
        )
        self.report.add(
            f"camera:{camera_id}",
            status,
            f"{type(params).__name__} {resolution[0]}x{resolution[1]} {params.shutter_type.name}, "
            f"{camera.frames_count} frames ~{rate:.1f} Hz" + ("; " + "; ".join(problems) if problems else ""),
            frames=camera.frames_count,
        )

    def _check_ray_sensor(self, sensor_id: str, is_lidar: bool) -> None:
        sensor = self.loader.get_lidar_sensor(sensor_id) if is_lidar else self.loader.get_radar_sensor(sensor_id)
        frames_ts = sensor.frames_timestamps_us
        problems = self._frame_windows_problems(frames_ts)
        model = sensor.model_parameters if is_lidar else None  # type: ignore[union-attr]
        counts = []
        for i in _sample_indices(sensor.frames_count, self.frames_per_sensor):
            direction = sensor.get_frame_ray_bundle_direction(i)
            counts.append(len(direction))
            if not len(direction):
                continue
            norms = np.linalg.norm(direction.astype(np.float64), axis=1)
            if np.abs(norms - 1.0).max() > 1e-3:
                problems.append(f"frame {i}: non-unit directions (max |n-1| {np.abs(norms - 1).max():.1e})")
            ts = sensor.get_frame_ray_bundle_timestamp_us(i).astype(np.int64)
            if ts.min() < int(frames_ts[i, 0]) or ts.max() > int(frames_ts[i, 1]):
                problems.append(f"frame {i}: ray timestamps outside the frame window")
            valid = sensor.get_frame_ray_bundle_return_valid_mask(i, 0)
            distance = sensor.get_frame_ray_bundle_return_distance_m(i, 0)
            if np.any(~np.isfinite(distance[valid])) or np.any(distance[valid] < 0):
                problems.append(f"frame {i}: invalid distances")
            if is_lidar:
                intensity = sensor.get_frame_ray_bundle_return_intensity(i, 0)  # type: ignore[union-attr]
                inten = intensity[valid]
                if len(inten) and (np.nanmin(inten) < 0.0 or np.nanmax(inten) > 1.0):
                    problems.append(f"frame {i}: intensity outside [0, 1]")
                elements = sensor.get_frame_ray_bundle_model_element(i)  # type: ignore[union-attr]
                if elements is not None and isinstance(model, RowOffsetStructuredSpinningLidarModelParameters):
                    if elements[:, 0].max() >= model.n_rows or elements[:, 1].max() >= model.n_columns:
                        problems.append(f"frame {i}: model elements out of bounds")
        status = WARN if sensor.frames_count == 0 else (FAIL if problems else PASS)
        duration = (frames_ts[-1, 1] - frames_ts[0, 1]) / 1e6 if sensor.frames_count > 1 else 0.0
        rate = (sensor.frames_count - 1) / max(duration, 1e-6) if sensor.frames_count > 1 else 0.0
        kind = "lidar" if is_lidar else "radar"
        model_name = type(model).__name__ if model is not None else "no structured model"
        self.report.add(
            f"{kind}:{sensor_id}",
            status,
            f"{sensor.frames_count} frames ~{rate:.1f} Hz, median {int(np.median(counts)) if counts else 0} rays/frame, "
            f"{model_name if is_lidar else ''}".rstrip(", ")
            + ("; " + "; ".join(sorted(set(problems))) if problems else ""),
            frames=sensor.frames_count,
        )

    def _check_cuboids(self) -> Optional[List[CuboidTrackObservation]]:
        observations = list(self.loader.get_cuboid_track_observations())
        if not observations:
            self.report.add("cuboids", FAIL if self.require_cuboids else WARN, "no cuboid observations")
            return None
        nodes = self.loader.pose_graph.nodes
        problems: Counter = Counter()
        for o in observations:
            box = o.bbox3.to_array()
            if o.reference_frame_id not in nodes:
                problems[f"unknown reference frame '{o.reference_frame_id}'"] += 1
            if o.timestamp_us not in self.interval or o.reference_frame_timestamp_us not in self.interval:
                problems["timestamp outside the sequence interval"] += 1
            if not np.all(np.isfinite(box)) or np.any(box[3:6] <= 0):
                problems["non-finite box or non-positive dimensions"] += 1
            if not o.track_id or not o.class_id:
                problems["empty track / class id"] += 1
        classes = Counter(o.class_id for o in observations)
        tracks = len({o.track_id for o in observations})
        frames = len({o.timestamp_us for o in observations})
        ref_frames = sorted({o.reference_frame_id for o in observations})
        top = ", ".join(f"{k}:{v}" for k, v in classes.most_common(6))
        msg = (
            f"{len(observations)} observations, {tracks} tracks, {frames} timestamps, reference frames {ref_frames}, "
            f"{len(classes)} classes ({top})"
        )
        status = FAIL if problems else PASS
        if problems:
            msg += "; " + "; ".join(f"{k} x{v}" for k, v in problems.items())
        self.report.add("cuboids", status, msg, observations=len(observations), tracks=tracks, classes=dict(classes))
        return observations

    def _check_label_coverage(self, observations: List[CuboidTrackObservation]) -> None:
        lidar_frame_ends = {
            lidar_id: self.loader.get_lidar_sensor(lidar_id).frames_timestamps_us[:, 1].astype(np.int64)
            for lidar_id in self.loader.lidar_ids
        }
        self._judge_label_coverage(
            observations, self.interval, self.loader.generic_meta_data.get("label_window"), lidar_frame_ends
        )

    def _judge_label_coverage(
        self,
        observations: List[CuboidTrackObservation],
        interval: HalfClosedInterval,
        window: Optional[Dict],
        lidar_frame_ends: Dict[str, np.ndarray],
    ) -> None:
        """Annotation instants span the whole sequence when it was trimmed to its labelled run (``label_window``).

        Box timestamps less than half an annotation period apart (per-box beam times of one sweep) form one
        instant; instants labelled without any object come from ``empty_label_instants_us``. A trimmed sequence FAILs with more than one annotation period unlabelled at its start or end, a gap
        between instants above ``max_label_gap_us``, or (with ``max_data_gap_us``) a lidar frame gap at least that
        long. Untrimmed sequences only report their coverage.
        """
        ts = np.unique(np.array([o.timestamp_us for o in observations], dtype=np.int64))
        # annotation instants without any object (a labelled empty frame) are listed by the converter
        empty = np.asarray((window or {}).get("empty_label_instants_us", []), dtype=np.int64)
        ts = np.union1d(ts, empty)
        if window:
            period = int(window["label_period_us"])
        else:
            period = int(np.median(np.diff(ts))) if len(ts) > 1 else 0
        instants = ts[np.concatenate([[True], np.diff(ts) > period // 2])] if period > 0 else ts
        lead, trail = int(instants[0]) - interval.start, interval.end - int(instants[-1])
        max_gap = int(np.diff(instants).max()) if len(instants) > 1 else 0
        msg = (
            f"{len(instants)} annotation instants every {period / 1e3:.0f} ms"
            + (f" ({len(empty)} labelled without objects)" if len(empty) else "")
            + "; unlabelled at the start "
            f"{lead / 1e6:.2f} s, at the end {trail / 1e6:.2f} s; largest gap {max_gap / 1e6:.2f} s"
        )
        metrics = dict(instants=len(instants), lead_s=lead / 1e6, trail_s=trail / 1e6, max_gap_s=max_gap / 1e6)
        if not window:
            self.report.add("label_coverage", PASS, msg + " (not trimmed to its labels)", **metrics)
            return
        problems = []
        if lead > period:
            problems.append("unlabelled start longer than an annotation period")
        if trail > period:
            problems.append("unlabelled end longer than an annotation period")
        if max_gap > int(window["max_label_gap_us"]):
            problems.append(f"gap above the allowed {int(window['max_label_gap_us']) / 1e6:.2f} s")
        if "max_data_gap_us" in window:
            for lidar_id, ends in lidar_frame_ends.items():
                data_gap = int(np.diff(ends).max()) if len(ends) > 1 else 0
                if data_gap >= int(window["max_data_gap_us"]):
                    problems.append(f"{lidar_id} frames {data_gap / 1e6:.2f} s apart (recording hole)")
        status = FAIL if problems else PASS
        if problems:
            msg += "; " + "; ".join(problems)
        self.report.add("label_coverage", status, f"{msg} (trimmed: {window.get('policy')})", **metrics)

    def _check_rig_road_height(self) -> RoadHeight:
        rh = measure_road_height(self.loader, self.road_frames)
        status, msg = _judge_road_height(rh, self.road_z_warn_m, self.road_z_fail_m)
        metrics = {k: v for k, v in asdict(rh).items() if k not in ("lidars", "planes")}
        self.report.add("rig_road_height", status, msg, lidars=len(rh.lidars), **metrics)
        return rh

    def _component_meta(self, reader_type: Any, instance: str) -> Dict[str, Any]:
        readers = self.reader.open_component_readers(reader_type)
        return dict(readers[instance].generic_meta_data) if instance in readers else {}

    def _check_camera_frames(self, camera_id: str) -> None:
        camera = self.loader.get_camera_sensor(camera_id)
        accounting = self._component_meta(CameraSensorComponent.Reader, camera_id).get("frame_accounting")
        status, msg, metrics = _judge_camera_frames(
            accounting, camera.frames_count, camera.frames_timestamps_us[:, 1], self.require_metadata
        )
        self.report.add(f"camera_frames:{camera_id}", status, msg, **metrics)

    def _check_lidar_timing(self, lidar_id: str) -> None:
        sensor = self.loader.get_lidar_sensor(lidar_id)
        frames_ts = sensor.frames_timestamps_us.astype(np.int64)
        spreads, windows = [], []
        for i in _sample_indices(sensor.frames_count, self.frames_per_sensor):
            ts = sensor.get_frame_ray_bundle_timestamp_us(i).astype(np.int64)
            if len(ts) < LIDAR_TIMING_MIN_RAYS:
                continue
            spreads.append(int(ts.max() - ts.min()))
            windows.append(int(frames_ts[i, 1] - frames_ts[i, 0]))
        per_point_time = self._component_meta(LidarSensorComponent.Reader, lidar_id).get("per_point_time")
        status, msg, metrics = _judge_lidar_timing(
            spreads, windows, None if per_point_time is None else str(per_point_time), self.require_metadata
        )
        self.report.add(f"lidar_timing:{lidar_id}", status, msg, **metrics)

    def _check_metadata(self) -> None:
        status, msg = _judge_metadata(self.loader.generic_meta_data, self.require_metadata)
        self.report.add("metadata", status, msg)

    def _check_static_drift(self, observations: List[CuboidTrackObservation], T_world_box: np.ndarray) -> None:
        times = np.unique([o.timestamp_us for o in observations]).astype(np.uint64)
        speeds = _rig_speeds(self.loader, times[_sample_indices(len(times), 50)])
        declared = self.loader.generic_meta_data.get("static_classes")
        static_classes = [str(c) for c in declared] if isinstance(declared, list) and declared else None
        speed = float(np.median(speeds)) if len(speeds) else 0.0
        status, msg, metrics = _judge_static_drift(observations, T_world_box, static_classes, speed)
        # the same numbers for the observations near the rig, reported only (the status stays the one above)
        obs_ts = np.array([o.timestamp_us for o in observations], dtype=np.uint64)
        uniq, inverse = np.unique(obs_ts, return_inverse=True)
        rig_xy = np.asarray(self.loader.pose_graph.evaluate_poses("rig", "world", uniq), dtype=np.float64).reshape(
            -1, 4, 4
        )[inverse, :2, 3]
        near = _near_rig(T_world_box, rig_xy, STATIC_NEAR_RANGE_M)
        if 0 < len(near) < len(observations) and metrics.get("tracks"):
            _, _, near_metrics = _judge_static_drift(
                [observations[i] for i in near], T_world_box[near], static_classes, speed
            )
            if near_metrics.get("tracks"):
                prefix = f"within_{STATIC_NEAR_RANGE_M:.0f}m_"
                metrics.update({prefix + k: near_metrics[k] for k in ("tracks", "median_m", "p90_m", "max_m")})
                msg += (
                    f"; within {STATIC_NEAR_RANGE_M:.0f} m: {near_metrics['tracks']} tracks, median "
                    f"{near_metrics['median_m']:.2f} / p90 {near_metrics['p90_m']:.2f} m"
                )
        self.report.add("static_object_drift", status, msg, **metrics)

    def _check_floor_vs_road(self, observations: List[CuboidTrackObservation], T_world_box: np.ndarray) -> None:
        """Floors of the vehicle boxes within 20 m of the rig at their label time against the road height"""
        idx = [
            i
            for i, o in enumerate(observations)
            if any(k in o.class_id.lower() for k in VEHICLE_KEYWORDS) and not o.class_id.startswith("ego_")
        ]
        floors: List[float] = []
        if idx:
            ts = np.array([observations[i].timestamp_us for i in idx], dtype=np.uint64)
            uniq, inverse = np.unique(ts, return_inverse=True)
            T_rig_from_world = np.asarray(
                self.loader.pose_graph.evaluate_poses("world", "rig", uniq), dtype=np.float64
            ).reshape(-1, 4, 4)
            T_rig_box = T_rig_from_world[inverse] @ T_world_box[idx]
            h = np.array([observations[i].bbox3.dim[2] for i in idx])
            near = np.hypot(T_rig_box[:, 0, 3], T_rig_box[:, 1, 3]) <= FLOOR_NEAR_RANGE_M
            rh = self.road_height
            if rh is not None and rh.road_z_m is not None:
                # road height under each box (the fitted plane where known: roads can be tilted by a few degrees)
                slope_x = np.tan(np.radians(rh.pitch_deg or 0.0))
                slope_y = np.tan(np.radians(rh.roll_deg or 0.0))
                road = rh.road_z_m + slope_x * T_rig_box[near, 0, 3] + slope_y * T_rig_box[near, 1, 3]
                floors = (T_rig_box[near, 2, 3] - h[near] / 2 - road).tolist()
        road_known = self.road_height is not None and self.road_height.road_z_m is not None
        local = self._floors_vs_local_ground(observations, T_world_box, idx) if idx else []
        if len(local) >= FLOOR_MIN_BOXES:
            status, msg, metrics = _judge_floor_vs_road(local, True, local_ground=True)
            if len(floors) >= FLOOR_MIN_BOXES and road_known:
                plane = float(np.median(floors))
                metrics.update(floor_minus_road_m=plane)
                msg += f" (against the rig road plane {plane:+.3f} m over {len(floors)} boxes)"
        else:
            rh = self.road_height
            spread = (
                rh.road_z_p90_m - rh.road_z_p10_m
                if rh is not None and rh.road_z_p10_m is not None and rh.road_z_p90_m is not None
                else 0.0
            )
            status, msg, metrics = _judge_floor_vs_road(floors, road_known, road_spread_m=spread)
        self.report.add("cuboid_floor_vs_road", status, msg, **metrics)

    def _floors_vs_local_ground(
        self, observations: List[CuboidTrackObservation], T_world_box: np.ndarray, idx: Sequence[int]
    ) -> List[float]:
        """Floor minus local ground of the vehicle boxes ``idx`` within 20 m of the rig at up to ``FLOOR_FRAMES``
        sampled LiDAR frames (the box nearest in time per track within ``CUBOID_TIME_TOLERANCE_US``): the ground is the
        ``FLOOR_GROUND_PERCENTILE`` height of the fused returns ``FLOOR_RING_M`` outside the box footprint"""
        loader = self.loader
        lidars = [lid for lid in loader.lidar_ids if loader.get_lidar_sensor(lid).frames_count]
        if not lidars:
            return []
        sensors = {lid: loader.get_lidar_sensor(lid) for lid in lidars}
        ref = max(lidars, key=lambda lid: sensors[lid].frames_count)
        ends = {lid: sensors[lid].frames_timestamps_us[:, 1].astype(np.int64) for lid in lidars}
        T_sensor_rig = {
            lid: np.asarray(
                loader.pose_graph.evaluate_poses(lid, "rig", np.array(int(ends[lid][0]), dtype=np.uint64)),
                dtype=np.float64,
            ).reshape(4, 4)
            for lid in lidars
        }
        times = np.array([int(observations[i].timestamp_us) for i in idx], dtype=np.int64)
        tracks = np.array([observations[i].track_id for i in idx])
        dims = np.array([observations[i].bbox3.dim for i in idx], dtype=np.float64)
        out: List[float] = []
        for i in _sample_indices(len(ends[ref]), FLOOR_FRAMES):
            t_ref = int(ends[ref][i])
            close = np.flatnonzero(np.abs(times - t_ref) <= CUBOID_TIME_TOLERANCE_US)
            if not len(close):
                continue
            nearest: Dict[str, int] = {}
            for k in close:  # the box nearest in time per track
                if tracks[k] not in nearest or abs(times[k] - t_ref) < abs(times[nearest[tracks[k]]] - t_ref):
                    nearest[tracks[k]] = int(k)
            xyz = []
            for lid in lidars:
                j = int(np.argmin(np.abs(ends[lid] - t_ref)))
                if abs(int(ends[lid][j]) - t_ref) > ROAD_FUSE_WINDOW_US:
                    continue
                pc = sensors[lid].get_frame_point_cloud(j, motion_compensation=False, with_start_points=False)
                T = T_sensor_rig[lid]
                xyz.append(np.asarray(pc.xyz_m_end, dtype=np.float64) @ T[:3, :3].T + T[:3, 3])
            if not xyz:
                continue
            pts = np.concatenate(xyz)
            T_rig_world = np.asarray(
                loader.pose_graph.evaluate_poses("world", "rig", np.array(t_ref, dtype=np.uint64)), dtype=np.float64
            ).reshape(4, 4)
            for k in nearest.values():
                T_rig_box = T_rig_world @ T_world_box[idx[k]]
                c = T_rig_box[:3, 3]
                if np.hypot(c[0], c[1]) > FLOOR_NEAR_RANGE_M:
                    continue
                yaw = np.arctan2(T_rig_box[1, 0], T_rig_box[0, 0])
                d = pts[:, :2] - c[:2]
                u = np.cos(yaw) * d[:, 0] + np.sin(yaw) * d[:, 1]
                v = -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]
                half_l, half_w = dims[k, 0] / 2, dims[k, 1] / 2
                outer = (np.abs(u) <= half_l + FLOOR_RING_M[1]) & (np.abs(v) <= half_w + FLOOR_RING_M[1])
                inner = (np.abs(u) <= half_l + FLOOR_RING_M[0]) & (np.abs(v) <= half_w + FLOOR_RING_M[0])
                ring = outer & ~inner
                if int(ring.sum()) < FLOOR_GROUND_MIN_POINTS:
                    continue
                ground = float(np.percentile(pts[ring, 2], FLOOR_GROUND_PERCENTILE))
                out.append(float(c[2] - dims[k, 2] / 2 - ground))
        return out

    def _check_track_motion(self, observations: List[CuboidTrackObservation], T_world_box: np.ndarray) -> None:
        status, msg, metrics = _judge_track_motion(
            [o.track_id for o in observations], [int(o.timestamp_us) for o in observations], T_world_box[:, :3, 3]
        )
        self.report.add("cuboid_track_motion", status, msg, **metrics)

    def _cuboids_in_world(self, observations: List[CuboidTrackObservation]) -> np.ndarray:
        """World-frame box poses [N, 4, 4] of all observations (pose evaluation batched per reference frame)"""
        from scipy.spatial.transform import Rotation

        boxes = np.stack([o.bbox3.to_array() for o in observations]).astype(np.float64)
        T_ref_box = np.tile(np.eye(4), (len(observations), 1, 1))
        T_ref_box[:, :3, :3] = Rotation.from_euler("xyz", boxes[:, 6:9]).as_matrix()
        T_ref_box[:, :3, 3] = boxes[:, :3]
        refs = np.array([o.reference_frame_id for o in observations])
        ref_ts = np.array([o.reference_frame_timestamp_us for o in observations], dtype=np.uint64)
        T_world_box = np.empty_like(T_ref_box)
        for ref in np.unique(refs):
            mask = refs == ref
            T = self.loader.pose_graph.evaluate_poses(str(ref), "world", ref_ts[mask])
            T_world_box[mask] = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4) @ T_ref_box[mask]
        return T_world_box

    def _check_cuboid_dimensions(self, observations: List[CuboidTrackObservation]) -> None:
        """Median box sizes per class; vehicles must be longer (along their heading) than wide

        Each track contributes its median size once, so a single long-observed odd object (e.g. a parked excavator
        with its boom across) cannot decide a class.
        """
        dims_by_track: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
        for o in observations:
            dims_by_track[(o.class_id, o.track_id)].append(np.asarray(o.bbox3.dim))
        dims_by_class: Dict[str, List[np.ndarray]] = defaultdict(list)
        for (cls, _), dims in dims_by_track.items():
            dims_by_class[cls].append(np.median(np.stack(dims), axis=0))
        problems, summary = [], []
        for cls, dims in sorted(dims_by_class.items(), key=lambda kv: -len(kv[1])):
            med = np.median(np.stack(dims), axis=0)
            if len(summary) < 6:
                summary.append(f"{cls} {med[0]:.1f}x{med[1]:.1f}x{med[2]:.1f}")
            if len(dims) < 5:
                continue
            name = cls.lower()
            if any(k in name for k in VEHICLE_KEYWORDS) and med[0] < med[1]:
                problems.append(f"{cls}: median length {med[0]:.2f} < width {med[1]:.2f} (length/width swapped?)")
            if any(k in name for k in PERSON_KEYWORDS) and med[2] < max(med[0], med[1]):
                problems.append(f"{cls}: median height {med[2]:.2f} below its footprint (axes permuted?)")
        status = FAIL if problems else PASS
        msg = "median length x width x height over tracks: " + ", ".join(summary)
        if problems:
            msg += "; " + "; ".join(problems)
        self.report.add("cuboid_dimensions", status, msg)

    def _check_track_ids(self, observations: List[CuboidTrackObservation]) -> None:
        """A track id identifies one object: at most one box per timestamp, a single class"""
        per_time = Counter((o.track_id, o.timestamp_us) for o in observations)
        classes: Dict[str, set] = defaultdict(set)
        for o in observations:
            classes[o.track_id].add(o.class_id)
        shared = sum(1 for v in per_time.values() if v > 1)
        multi_class = [t for t, c in classes.items() if len(c) > 1]
        status = FAIL if shared else WARN if multi_class else PASS
        msg = (
            f"{len(classes)} tracks; {shared} (track, timestamp) pairs with several boxes; "
            f"{len(multi_class)} tracks with several classes"
        )
        if shared:
            example = next(k for k, v in per_time.items() if v > 1)
            msg += f" (e.g. track '{example[0]}' at {example[1]})"
        self.report.add("cuboid_track_ids", status, msg)

    def _check_cuboid_heading(self, observations: List[CuboidTrackObservation], T_world_box: np.ndarray) -> None:
        """Box headings of moving tracks must follow their direction of motion"""
        ts = np.array([o.timestamp_us for o in observations], dtype=np.int64)
        tracks: Dict[str, List[int]] = defaultdict(list)
        for i, o in enumerate(observations):
            tracks[o.track_id].append(i)
        if max(len(v) for v in tracks.values()) < 2:
            self.report.add("cuboid_heading_vs_motion", PASS, "not applicable: no track spans several observations")
            return
        errors: List[float] = []
        for idx in tracks.values():
            idx = sorted(idx, key=lambda i: ts[i])
            # judge only tracks that actually move overall: static objects (e.g. signs) jitter between annotations
            span_s = (ts[idx[-1]] - ts[idx[0]]) / 1e6
            net = float(np.linalg.norm(T_world_box[idx[-1], :2, 3] - T_world_box[idx[0], :2, 3]))
            if span_s <= 0 or net / span_s < HEADING_MIN_SPEED_M_S:
                continue
            for a, b in zip(idx[:-1], idx[1:]):
                dt = (ts[b] - ts[a]) / 1e6
                if not 0.05 <= dt <= 2.0:
                    continue
                d = T_world_box[b, :2, 3] - T_world_box[a, :2, 3]
                dist = float(np.linalg.norm(d))
                heading = T_world_box[a, :2, 0]
                if dist / dt < HEADING_MIN_SPEED_M_S or dist < 0.3 or np.linalg.norm(heading) < 1e-3:
                    continue
                cos = float(np.dot(heading, d) / (np.linalg.norm(heading) * dist))
                errors.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
        if len(errors) < HEADING_MIN_SAMPLES:
            self.report.add(
                "cuboid_heading_vs_motion", WARN, f"only {len(errors)} moving-track samples, cannot verify headings"
            )
            return
        err = np.array(errors)
        median = float(np.median(err))
        status = PASS if median < HEADING_PASS_DEG else WARN if median < HEADING_FAIL_DEG else FAIL
        self.report.add(
            "cuboid_heading_vs_motion",
            status,
            f"median {median:.1f} deg between box heading and motion over {len(err)} moving-track samples "
            f"({np.mean(err > 90):.0%} reversed, {np.mean(err < 10):.0%} within 10 deg)",
            median_deg=median,
        )

    def _review_time(self) -> int:
        """Time used for visual review: the annotated timestamp nearest the sequence middle (else the middle)"""
        middle = (self.interval.start + self.interval.end) // 2
        if not self.observations:
            return middle
        ts = np.unique(np.array([o.timestamp_us for o in self.observations], dtype=np.int64))
        return int(ts[np.argmin(np.abs(ts - middle))])

    def _boxes_near_time(self, t: int, tolerance_us: int = CUBOID_TIME_TOLERANCE_US) -> List[int]:
        """Indices of the observation closest to ``t`` per track (within the tolerance)"""
        best: Dict[str, int] = {}
        for j, o in enumerate(self.observations):
            if abs(o.timestamp_us - t) > tolerance_us:
                continue
            if o.track_id not in best or abs(o.timestamp_us - t) < abs(
                self.observations[best[o.track_id]].timestamp_us - t
            ):
                best[o.track_id] = j
        return list(best.values())

    def _box_corners_world(self, j: int) -> np.ndarray:
        assert self.T_world_box is not None
        T = self.T_world_box[j]
        return (_CORNER_SIGNS * np.asarray(self.observations[j].bbox3.dim)) @ T[:3, :3].T + T[:3, 3]

    def _render_bev(self, out: UPath) -> None:
        """Bird's-eye views: accumulated lidar of the whole sequence + ego path, and one frame with its cuboids"""
        import cv2

        if not self.loader.lidar_ids:
            return
        out.mkdir(parents=True, exist_ok=True)
        main = max(self.loader.lidar_ids, key=lambda lid: self.loader.get_lidar_sensor(lid).frames_count)
        sensor = self.loader.get_lidar_sensor(main)
        edge = self.loader.pose_graph.get_edge("rig", "world")
        rig_xy = np.asarray(edge.T_source_target, dtype=np.float64)[:, :2, 3] if edge is not None else np.zeros((1, 2))
        rng = np.random.default_rng(0)

        # (1) accumulated map: static structure stays sharp only if ego poses, extrinsics and timing are consistent
        frames = _sample_indices(sensor.frames_count, 16)
        clouds = []
        for k, i in enumerate(frames):
            t_k = int(sensor.frames_timestamps_us[i, 1])
            parts = []
            for lid in self.loader.lidar_ids:
                s_l = self.loader.get_lidar_sensor(lid)
                if s_l.frames_count:
                    j = int(np.argmin(np.abs(s_l.frames_timestamps_us[:, 1].astype(np.int64) - t_k)))
                    parts.append(self._lidar_world_points(lid, j)[0])
            pts = np.concatenate(parts) if parts else np.zeros((0, 3))
            pts = pts[rng.choice(len(pts), min(len(pts), 60_000), replace=False)] if len(pts) else pts
            clouds.append((k, pts))
        all_xy = np.concatenate([c[:, :2] for _, c in clouds] + [rig_xy])
        lo, hi = np.percentile(all_xy, 1, axis=0) - 5, np.percentile(all_xy, 99, axis=0) + 5
        scale = 1400.0 / max(float(np.max(hi - lo)), 1.0)
        size = np.ceil((hi - lo) * scale).astype(int) + 1
        img = np.zeros((size[1], size[0], 3), np.uint8)
        to_px = lambda xy: np.stack([(xy[:, 0] - lo[0]) * scale, (hi[1] - xy[:, 1]) * scale], 1).astype(np.int64)  # noqa: E731
        for k, pts in clouds:
            color = cv2.applyColorMap(
                np.array([[int(255 * k / max(len(clouds) - 1, 1))]], np.uint8), cv2.COLORMAP_TURBO
            )[0, 0]
            px = to_px(pts[:, :2])
            ok = (px[:, 0] >= 0) & (px[:, 0] < size[0]) & (px[:, 1] >= 0) & (px[:, 1] < size[1])
            img[px[ok, 1], px[ok, 0]] = color
        cv2.polylines(img, [to_px(rig_xy).reshape(-1, 1, 2).astype(np.int32)], False, (255, 255, 255), 2)
        cv2.imwrite(str(out / "bev_accumulated.png"), img)

        # (2) one frame (all lidars) with the cuboids active at that time, around the ego
        t = self._review_time()
        rig = np.asarray(
            self.loader.pose_graph.evaluate_poses("rig", "world", np.array(t, dtype=np.uint64)), dtype=np.float64
        ).reshape(4, 4)
        points = []
        for lid in self.loader.lidar_ids:
            s = self.loader.get_lidar_sensor(lid)
            if s.frames_count:
                i = int(np.argmin(np.abs(s.frames_timestamps_us[:, 1].astype(np.int64) - t)))
                points.append(self._lidar_world_points(lid, i)[0])
        R_half, px_per_m = 50.0, 10.0
        n = int(2 * R_half * px_per_m)
        img = np.zeros((n, n, 3), np.uint8)

        # rig-aligned view: rig x up in the image, rig y left
        def to_px_local(xyz: np.ndarray) -> np.ndarray:
            local = (xyz - rig[:3, 3]) @ rig[:3, :3]
            return np.stack([(R_half - local[:, 1]) * px_per_m, (R_half - local[:, 0]) * px_per_m], 1).astype(np.int64)

        if points:
            pts = np.concatenate(points)
            height = ((pts - rig[:3, 3]) @ rig[:3, :3])[:, 2]
            colors = cv2.applyColorMap(
                np.clip((height + 3) / 6 * 255, 0, 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET
            ).reshape(-1, 3)
            px = to_px_local(pts)
            ok = (px[:, 0] >= 0) & (px[:, 0] < n) & (px[:, 1] >= 0) & (px[:, 1] < n)
            img[px[ok, 1], px[ok, 0]] = colors[ok]
        if self.T_world_box is not None:
            for j in self._boxes_near_time(t):
                corners = self._box_corners_world(j)
                footprint = to_px_local(corners[[0, 2, 6, 4]]).reshape(-1, 1, 2).astype(np.int32)
                cv2.polylines(img, [footprint], True, (0, 255, 0), 2)
                center = self.T_world_box[j][:3, 3]
                tip = center + self.T_world_box[j][:3, 0] * self.observations[j].bbox3.dim[0] * 0.75
                a, b = to_px_local(np.stack([center, tip]))
                cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 255, 255), 2)
        cv2.circle(img, (n // 2, n // 2), 6, (0, 0, 255), -1)
        cv2.imwrite(str(out / "bev_frame.png"), img)

    def _lidar_world_points(self, lidar_id: str, frame_index: int):
        """Lidar points of a frame in the world frame (motion-compensated to the frame end) + sensor position"""
        sensor = self.loader.get_lidar_sensor(lidar_id)
        pc = sensor.get_frame_point_cloud(frame_index, motion_compensation=True, with_start_points=False)
        t_end = int(sensor.frames_timestamps_us[frame_index, 1])
        T_world_sensor = self.loader.pose_graph.evaluate_poses(lidar_id, "world", np.array(t_end, dtype=np.uint64))
        T_world_sensor = np.asarray(T_world_sensor, dtype=np.float64).reshape(4, 4)
        xyz = np.asarray(pc.xyz_m_end, dtype=np.float64)
        return xyz @ T_world_sensor[:3, :3].T + T_world_sensor[:3, 3], T_world_sensor[:3, 3], t_end

    def _check_cuboid_lidar_consistency(self, observations: List[CuboidTrackObservation]) -> None:
        if not self.loader.lidar_ids:
            self.report.add("cuboids_contain_lidar", WARN, "no lidar to compare against")
            return
        # the recording vehicle's own boxes (e.g. a truck cab the lidars cannot see) are not judged
        ego_classes = set(_json_list(self.loader.generic_meta_data.get("ego_track_classes")))
        observations = [o for o in observations if not (o.class_id in ego_classes or o.class_id.startswith("ego_"))]
        if not observations:
            self.report.add("cuboids_contain_lidar", WARN, "only ego-vehicle cuboids")
            return
        obs_ts = np.array([o.timestamp_us for o in observations], dtype=np.int64)
        lidars = {lidar_id: self.loader.get_lidar_sensor(lidar_id) for lidar_id in self.loader.lidar_ids}
        lidar_ends = {
            lidar_id: sensor.frames_timestamps_us[:, 1].astype(np.int64)
            for lidar_id, sensor in lidars.items()
            if sensor.frames_count
        }
        if not lidar_ends:
            self.report.add("cuboids_contain_lidar", WARN, "no lidar frames")
            return

        # Sample times among the annotated timestamps; at each, combine the points of all lidars (multi-lidar
        # rigs often split the field of view) and test the cuboids near the rig.
        annotated = np.unique(obs_ts)
        sample_times = annotated[_sample_indices(len(annotated), max(self.frames_per_sensor, 1) * 2)]
        near_boxes = occupied = frames_used = 0
        for t in sample_times.tolist():
            points = []
            for lidar_id, ends in lidar_ends.items():
                i = int(np.argmin(np.abs(ends - t)))
                t0, t1 = (int(x) for x in lidars[lidar_id].frames_timestamps_us[i])
                if t0 - CUBOID_TIME_TOLERANCE_US <= t <= t1 + CUBOID_TIME_TOLERANCE_US:
                    points.append(self._lidar_world_points(lidar_id, i)[0])
            if not points:
                continue
            points_world = np.concatenate(points)
            rig_xyz = np.asarray(
                self.loader.pose_graph.evaluate_poses("rig", "world", np.array(t, dtype=np.uint64)), dtype=np.float64
            ).reshape(4, 4)[:3, 3]

            # one observation per track: the one closest to the sample time
            best: Dict[str, int] = {}
            for j in np.where(np.abs(obs_ts - t) <= CUBOID_TIME_TOLERANCE_US)[0]:
                tid = observations[j].track_id
                if tid not in best or abs(obs_ts[j] - t) < abs(obs_ts[best[tid]] - t):
                    best[tid] = int(j)
            boxes = []
            for j in best.values():
                o = observations[j].transform(
                    "world", observations[j].reference_frame_timestamp_us, self.loader.pose_graph
                )
                box = o.bbox3.to_array().astype(np.float64)
                if np.linalg.norm(box[:2] - rig_xyz[:2]) < CUBOID_NEAR_RANGE_M:
                    box[3:6] += 2 * CUBOID_MARGIN_M
                    boxes.append(transform_bbox(box, np.eye(4)))
            if not boxes:
                continue
            inside = is_within_3d_bboxes(points_world, np.stack(boxes))
            near_boxes += len(boxes)
            occupied += int((inside.sum(axis=0) >= CUBOID_MIN_POINTS).sum())
            frames_used += 1
        if near_boxes == 0:
            self.report.add("cuboids_contain_lidar", WARN, "no cuboids near sampled lidar frames")
            return
        share = occupied / near_boxes
        status = PASS if share >= CUBOID_PASS_SHARE else WARN
        if share < CUBOID_FAIL_SHARE and near_boxes >= CUBOID_MIN_BOXES_TO_FAIL:
            status = FAIL
        self.report.add(
            "cuboids_contain_lidar",
            status,
            f"{occupied}/{near_boxes} cuboids within {CUBOID_NEAR_RANGE_M:.0f} m contain >= {CUBOID_MIN_POINTS} lidar "
            f"points with a {CUBOID_MARGIN_M} m margin ({share:.0%}, {frames_used} sample times)",
            share=share,
        )

    def _check_projection(self) -> None:
        if not self.loader.lidar_ids or not self.loader.camera_ids:
            self.report.add("lidar_camera_projection", PASS, "skipped (no lidar or no camera)")
            return
        import torch

        from ncore.impl.sensors.camera import camera_model_from_parameters

        results: Dict[str, float] = {}
        for camera_id in self.loader.camera_ids:
            camera = self.loader.get_camera_sensor(camera_id)
            if camera.frames_count == 0:
                continue
            frame = int(np.argmin(np.abs(camera.frames_timestamps_us[:, 1].astype(np.int64) - self._review_time())))
            t_cam = int(camera.frames_timestamps_us[frame, 1])
            points = []
            for lidar_id in self.loader.lidar_ids:
                lidar = self.loader.get_lidar_sensor(lidar_id)
                if lidar.frames_count == 0:
                    continue
                li = int(np.argmin(np.abs(lidar.frames_timestamps_us[:, 1].astype(np.int64) - t_cam)))
                points.append(self._lidar_world_points(lidar_id, li)[0])
            if not points:
                continue
            xyz_world = np.concatenate(points)
            T_cam_world = np.asarray(
                self.loader.pose_graph.evaluate_poses("world", camera_id, np.array(t_cam, dtype=np.uint64)),
                dtype=np.float64,
            ).reshape(4, 4)
            xyz_cam = xyz_world @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
            model = camera_model_from_parameters(camera.model_parameters, device="cpu", dtype=torch.float32)
            rays = torch.as_tensor(xyz_cam / np.linalg.norm(xyz_cam, axis=1, keepdims=True), dtype=torch.float32)
            projection = model.camera_rays_to_image_points(rays)
            valid = projection.valid_flag.cpu().numpy()
            results[camera_id] = float(valid.mean())
            if self.overlay_dir is not None:
                self._write_overlay(
                    UPath(self.overlay_dir) / self.report.sequence_id,
                    camera,
                    frame,
                    projection.image_points.cpu().numpy()[valid],
                    np.linalg.norm(xyz_cam[valid], axis=1),
                    self._project_box_edges(model, T_cam_world, t_cam),
                )
        if not results:
            self.report.add("lidar_camera_projection", WARN, "no camera / lidar frames to project")
            return
        no_points = [c for c, v in results.items() if v == 0.0]
        status = WARN if no_points else PASS
        summary = ", ".join(f"{c}:{v:.1%}" for c, v in results.items())
        msg = f"share of lidar points projecting into each camera: {summary}"
        if no_points:
            msg += f"; no lidar points in {no_points}"
        self.report.add("lidar_camera_projection", status, msg, shares=results)

    def _project_box_edges(self, model, T_cam_world: np.ndarray, t_cam: int) -> List[np.ndarray]:
        """Image-space segments [2, 2] of the edges of the cuboids active at the camera time (densely sampled
        along each edge, so distorted / fisheye projections are drawn correctly)"""
        import torch

        if self.T_world_box is None:
            return []
        segments: List[np.ndarray] = []
        steps = np.linspace(0.0, 1.0, 11)
        for j in self._boxes_near_time(t_cam):
            corners_cam = self._box_corners_world(j) @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
            for a, b in _BOX_EDGES:
                pts = corners_cam[a][None] + steps[:, None] * (corners_cam[b] - corners_cam[a])[None]
                if np.any(pts[:, 2] <= 0.1):
                    continue
                rays = torch.as_tensor(pts / np.linalg.norm(pts, axis=1, keepdims=True), dtype=torch.float32)
                proj = model.camera_rays_to_image_points(rays)
                uv = proj.image_points.cpu().numpy()
                valid = proj.valid_flag.cpu().numpy()
                for k in range(len(steps) - 1):
                    if valid[k] and valid[k + 1]:
                        segments.append(uv[k : k + 2])
        return segments

    def _write_overlay(
        self, out: UPath, camera, frame: int, uv: np.ndarray, depth: np.ndarray, box_segments: List[np.ndarray]
    ) -> None:
        import cv2

        image = np.ascontiguousarray(np.asarray(camera.get_frame_image(frame).convert("RGB"))[:, :, ::-1])
        h, w = image.shape[:2]
        colors = cv2.applyColorMap(
            ((np.clip(depth, 0, 60) / 60) * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET
        )
        colors = colors.reshape(-1, 3)
        px = np.round(uv).astype(np.int64)
        for dx in (0, 1):
            for dy in (0, 1):
                x, y = np.clip(px[:, 0] + dx, 0, w - 1), np.clip(px[:, 1] + dy, 0, h - 1)
                image[y, x] = colors
        thickness = max(2, int(round(w / 800)))
        for seg in box_segments:
            p0, p1 = (int(round(seg[0, 0])), int(round(seg[0, 1]))), (int(round(seg[1, 0])), int(round(seg[1, 1])))
            cv2.line(image, p0, p1, (0, 255, 0), thickness)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{camera.sensor_id}_{frame:06d}.jpg"
        ok, buf = cv2.imencode(".jpg", image)
        if ok:
            with path.open("wb") as f:
                f.write(buf.tobytes())


def find_sequence_metas(paths: Sequence[str]) -> List[str]:
    """Expand sequence meta JSON paths and output directories (``<dir>/<seq>/<seq>.json``)."""
    metas: List[str] = []
    for p in paths:
        path = UPath(p)
        if path.is_dir():
            direct = path / f"{path.name}.json"
            if direct.exists():
                metas.append(str(direct))
                continue
            metas.extend(str(d / f"{d.name}.json") for d in sorted(path.iterdir()) if (d / f"{d.name}.json").exists())
        else:
            metas.append(str(path))
    return metas


def validate_sequences(
    paths: Sequence[str],
    frames_per_sensor: int = 5,
    require_cuboids: bool = True,
    overlay_dir: Optional[str] = None,
    require_metadata: bool = False,
    road_z_warn_m: float = ROAD_Z_WARN_M,
    road_z_fail_m: float = ROAD_Z_FAIL_M,
    road_frames: int = ROAD_FRAMES,
) -> List[ValidationReport]:
    """Validate all sequences found under ``paths`` (meta JSONs or output directories)."""
    return [
        SequenceValidator(
            meta,
            frames_per_sensor,
            require_cuboids,
            overlay_dir,
            require_metadata=require_metadata,
            road_z_warn_m=road_z_warn_m,
            road_z_fail_m=road_z_fail_m,
            road_frames=road_frames,
        ).run()
        for meta in find_sequence_metas(paths)
    ]


@click.command()
@click.argument("paths", nargs=-1, required=True)
@click.option("--frames-per-sensor", type=int, default=5, show_default=True, help="Frames sampled per sensor")
@click.option(
    "--require-cuboids/--no-require-cuboids", default=True, show_default=True, help="FAIL sequences without cuboids"
)
@click.option("--overlay-dir", type=str, default=None, help="Write lidar-to-camera overlay JPEGs to this folder")
@click.option("--json-out", type=str, default=None, help="Write the reports as JSON to this file")
@click.option(
    "--require-metadata/--no-require-metadata",
    default=False,
    show_default=True,
    help="FAIL sequences without converter provenance, rig_origin, frame_accounting or per_point_time metadata",
)
@click.option("--road-z-warn-m", type=float, default=ROAD_Z_WARN_M, show_default=True, help="Road height WARN above")
@click.option("--road-z-fail-m", type=float, default=ROAD_Z_FAIL_M, show_default=True, help="Road height FAIL above")
@click.option("--road-frames", type=int, default=ROAD_FRAMES, show_default=True, help="Frames fitted for the road")
@click.option("--verbose", is_flag=True, default=False)
def main(
    paths,
    frames_per_sensor,
    require_cuboids,
    overlay_dir,
    json_out,
    require_metadata,
    road_z_warn_m,
    road_z_fail_m,
    road_frames,
    verbose,
) -> None:
    """Validate converted NCore V4 sequences.

    PATHS are sequence meta JSON files and/or output directories containing ``<seq>/<seq>.json``. Exits 1 if any
    sequence FAILs; a KNOWN_FAIL (a FAIL the sequence meta declares in ``known_validator_fails``) is counted apart.
    """
    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING)
    reports = validate_sequences(
        paths,
        frames_per_sensor,
        require_cuboids,
        overlay_dir,
        require_metadata=require_metadata,
        road_z_warn_m=road_z_warn_m,
        road_z_fail_m=road_z_fail_m,
        road_frames=road_frames,
    )
    for r in reports:
        click.echo(r.format())
    summary = Counter(r.status for r in reports)
    click.echo(f"\n{len(reports)} sequences: " + ", ".join(f"{k} {v}" for k, v in sorted(summary.items())))
    if json_out:
        with UPath(json_out).open("w") as f:
            json.dump(
                [r.to_dict() for r in reports],
                f,
                indent=2,
                default=lambda x: x.item() if hasattr(x, "item") else str(x),
            )
    if not reports or summary.get(FAIL):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
