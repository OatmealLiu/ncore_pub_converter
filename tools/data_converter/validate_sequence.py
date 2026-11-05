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
- geometric consistency: near cuboids contain lidar points, and lidar points project into the cameras.

Every check yields PASS / WARN / FAIL; the process exits non-zero if any check FAILs. Optional overlay
images (lidar projected into one frame of every camera) support a quick visual review.
"""

from __future__ import annotations

import json
import logging

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import click
import numpy as np

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, is_within_3d_bboxes, transform_bbox
from ncore.impl.data.types import CuboidTrackObservation, RowOffsetStructuredSpinningLidarModelParameters
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import CuboidsComponent, SequenceComponentGroupsReader


PASS, WARN, FAIL = "PASS", "WARN", "FAIL"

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


@dataclass
class ValidationReport:
    """All check results of one sequence"""

    sequence_meta: str
    sequence_id: str = ""
    checks: List[CheckResult] = field(default_factory=list)

    @property
    def status(self) -> str:
        statuses = {c.status for c in self.checks}
        return FAIL if FAIL in statuses else WARN if WARN in statuses else PASS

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


class SequenceValidator:
    """Validates one converted NCore V4 sequence (given by its sequence meta JSON)."""

    def __init__(
        self,
        sequence_meta: str,
        frames_per_sensor: int = 5,
        require_cuboids: bool = True,
        overlay_dir: Optional[str] = None,
    ) -> None:
        self.sequence_meta = sequence_meta
        self.frames_per_sensor = frames_per_sensor
        self.require_cuboids = require_cuboids
        self.overlay_dir = overlay_dir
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
        self.observations: List[CuboidTrackObservation] = []
        self.T_world_box: Optional[np.ndarray] = None
        observations = self._run_check("cuboids", self._check_cuboids)
        if observations:
            self.observations = observations
            self.T_world_box = self._run_check("cuboid_world_poses", lambda: self._cuboids_in_world(observations))
            self._run_check("label_coverage", lambda: self._check_label_coverage(observations))
            self._run_check("cuboid_track_ids", lambda: self._check_track_ids(observations))
            self._run_check("cuboid_dimensions", lambda: self._check_cuboid_dimensions(observations))
            if self.T_world_box is not None:
                T_world_box = self.T_world_box
                self._run_check(
                    "cuboid_heading_vs_motion", lambda: self._check_cuboid_heading(observations, T_world_box)
                )
            self._run_check("cuboids_contain_lidar", lambda: self._check_cuboid_lidar_consistency(observations))
        self._run_check("lidar_camera_projection", self._check_projection)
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
        camera.get_mask_images()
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
) -> List[ValidationReport]:
    """Validate all sequences found under ``paths`` (meta JSONs or output directories)."""
    return [
        SequenceValidator(meta, frames_per_sensor, require_cuboids, overlay_dir).run()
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
@click.option("--verbose", is_flag=True, default=False)
def main(paths, frames_per_sensor, require_cuboids, overlay_dir, json_out, verbose) -> None:
    """Validate converted NCore V4 sequences.

    PATHS are sequence meta JSON files and/or output directories containing ``<seq>/<seq>.json``.
    """
    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING)
    reports = validate_sequences(paths, frames_per_sensor, require_cuboids, overlay_dir)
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
