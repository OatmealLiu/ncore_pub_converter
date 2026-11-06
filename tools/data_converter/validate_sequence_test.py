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

"""Data-free tests of the post-conversion validator on small synthetic sequences."""

import io
import json
import tempfile
import unittest

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from PIL import Image
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.types import (
    BBox3,
    CuboidTrackObservation,
    IdealPinholeCameraModelParameters,
    LabelSource,
    ShutterType,
)
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments
from tools.data_converter.converter_utils import RigOrigin
from tools.data_converter.validate_sequence import (
    FAIL,
    KNOWN_FAIL,
    PASS,
    ROAD_Z_FAIL_M,
    ROAD_Z_WARN_M,
    WARN,
    CheckResult,
    RoadHeight,
    SequenceValidator,
    ValidationReport,
    _apply_known_fails,
    _judge_camera_frames,
    _judge_floor_vs_road,
    _judge_lidar_timing,
    _judge_metadata,
    _judge_road_height,
    _judge_static_drift,
    _judge_track_motion,
    _judge_track_time,
    _near_rig,
    estimate_road_plane,
)


def _rig_pose(x: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[0, 3] = x
    return T


_DEFAULT_META = object()
_COMPLETE = object()


def _default_sequence_meta() -> Dict[str, Any]:
    return {
        "converter": {"name": "test-v4", "version": "2.0.0", "git_commit": "a" * 40, "git_dirty": False, "options": {}},
        "rig_origin": RigOrigin.identity("test:rig", "rig on the road").to_meta(),
        "static_classes": [],
    }


def _ground_points(road_z_m: float, ahead_only: bool = False) -> np.ndarray:
    """Rig-frame ground grid (0.4 m) over the 4-15 m ring, optionally only ahead of the rig"""
    g = np.arange(-15.0, 15.01, 0.4)
    xx, yy = np.meshgrid(g, g)
    xy = np.stack([xx.ravel(), yy.ravel()], axis=1)
    r = np.hypot(xy[:, 0], xy[:, 1])
    keep = (r >= 4.0) & (r <= 15.0)
    if ahead_only:
        keep &= (xy[:, 0] > 4.0) & (np.abs(xy[:, 1]) < 3.0)
    xy = xy[keep]
    return np.c_[xy, np.full(len(xy), road_z_m)]


def _write_sequence(
    root: str,
    cuboid_reference_frame: str = "rig",
    cuboid_offset_m: float = 0.0,
    extra_rig_poses: Sequence[Tuple[int, float]] = (),
    lidar_height_m: float = 1.8,
    road_z_m: Optional[float] = 0.0,
    ray_time_mode: str = "spread",
    per_point_time: Optional[str] = "measured: synthetic",
    camera_times_us: Sequence[int] = (100_000, 500_000, 900_000),
    frame_accounting: Any = _COMPLETE,
    sequence_meta_extra: Any = _DEFAULT_META,
    rig_speed_m_s: float = 10.0,
    rig_cuboid_offset_z_m: float = 0.0,
    mask_images: Optional[Dict[str, Image.Image]] = None,
    ego_boxes: bool = False,
    cars: int = 1,
) -> str:
    """Rig driving along x at ``rig_speed_m_s`` for 1 s; a forward camera; a lidar ``lidar_height_m`` above the rig
    origin seeing the road (rig z ``road_z_m``, None: no ground), a 2 m car box 10 m ahead and a wall.

    ``extra_rig_poses`` adds (timestamp_us, x) rig poses to the trajectory. ``ego_boxes`` adds ``ego_cab`` and
    ``ego_trailer`` boxes in free space above the rig (no lidar points). ``cars`` > 1 adds cars 4 m apart sideways
    (two give the 12 near boxes the floor-vs-road check needs).
    """
    interval = HalfClosedInterval.from_start_end(0, 1_000_000)
    groups = ComponentGroupAssignments.create(
        camera_ids=["camera"],
        lidar_ids=["lidar"],
        radar_ids=[],
        point_clouds_ids=[],
        camera_labels_ids=[],
        profile="default",
    )
    meta = _default_sequence_meta() if sequence_meta_extra is _DEFAULT_META else dict(sequence_meta_extra or {})
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(root) / "seq",
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=interval,
        generic_meta_data=meta,
        store_type="directory",
    )
    poses = writer.register_component_writer(PosesComponent.Writer, "default", groups.poses_component_group)
    rig_poses = sorted([(0, 0.0), (500_000, 0.5 * rig_speed_m_s), (1_000_000, rig_speed_m_s), *extra_rig_poses])
    pose_ts = np.array([t for t, _ in rig_poses], dtype=np.uint64)
    poses.store_dynamic_pose("rig", "world", np.stack([_rig_pose(x) for _, x in rig_poses]), pose_ts)
    poses.store_static_pose("world", "world_global", np.eye(4))

    # camera 1.5 m up looking along rig +x (optical z), image x = -rig y, image y = -rig z
    T_camera_rig = np.eye(4, dtype=np.float32)
    T_camera_rig[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
    T_camera_rig[2, 3] = 1.5
    poses.store_static_pose("camera", "rig", T_camera_rig)
    T_lidar_rig = np.eye(4, dtype=np.float32)
    T_lidar_rig[2, 3] = lidar_height_m
    poses.store_static_pose("lidar", "rig", T_lidar_rig)

    intrinsics = writer.register_component_writer(
        IntrinsicsComponent.Writer, "default", groups.intrinsics_component_group
    )
    intrinsics.store_camera_intrinsics(
        camera_id="camera",
        camera_model_parameters=IdealPinholeCameraModelParameters(
            resolution=np.array([64, 48], dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            external_distortion_parameters=None,
            principal_point=np.array([32.0, 24.0], dtype=np.float32),
            focal_length=np.array([40.0, 40.0], dtype=np.float32),
        ),
    )
    writer.register_component_writer(MasksComponent.Writer, "default", groups.masks_component_group).store_camera_masks(
        camera_id="camera", mask_images=mask_images or {}
    )

    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 90, 90)).save(buffer, format="JPEG")
    n_cam = len(camera_times_us)
    if frame_accounting is _COMPLETE:
        frame_accounting = {
            "source_frames": n_cam,
            "in_window": n_cam,
            "kept": n_cam,
            "duplicates": 0,
            "lost": 0,
            "dropped": {},
            "window": "full",
        }
    camera = writer.register_component_writer(
        CameraSensorComponent.Writer,
        "camera",
        groups.camera_component_groups.get("camera"),
        generic_meta_data={"frame_accounting": frame_accounting} if frame_accounting is not None else {},
    )
    for t in camera_times_us:
        camera.store_frame(
            image_binary_data=buffer.getvalue(),
            image_format="jpeg",
            frame_timestamps_us=np.array([t, t], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )

    # rig-frame scene: the car box 10 m ahead (floor on the road at z 0), a wall 20 m ahead, the road
    rng = np.random.default_rng(0)
    car_y = [4.0 * ((c + 1) // 2) * (1 if c % 2 else -1) for c in range(cars)]  # 0, 4, -4, ...
    box_points = np.concatenate([np.array([10.0, y, 1.0]) + rng.uniform(-0.8, 0.8, size=(200, 3)) for y in car_y])
    wall_points = np.stack([np.full(400, 20.0), rng.uniform(-10, 10, 400), rng.uniform(0.1, 3.0, 400)], axis=1)
    parts = [box_points, wall_points] + ([_ground_points(road_z_m)] if road_z_m is not None else [])
    points = np.concatenate(parts) - np.array([0.0, 0.0, lidar_height_m])  # into the lidar frame
    distance = np.linalg.norm(points, axis=1)
    direction = (points / distance[:, None]).astype(np.float32)
    lidar = writer.register_component_writer(
        LidarSensorComponent.Writer,
        "lidar",
        groups.lidar_component_groups.get("lidar"),
        generic_meta_data={"per_point_time": per_point_time} if per_point_time is not None else {},
    )
    cuboids: List[CuboidTrackObservation] = []
    for t_end in (150_000, 300_000, 450_000, 600_000, 750_000, 900_000):
        if ray_time_mode == "spread":  # 1 ms spread: per-ray times vary without moving the points noticeably
            ray_ts = (t_end - (np.arange(len(points)) % 2) * 1_000).astype(np.uint64)
        else:
            ray_ts = np.full(len(points), t_end, dtype=np.uint64)
        lidar.store_frame(
            direction=direction,
            timestamp_us=ray_ts,
            model_element=None,
            distance_m=distance.astype(np.float32).reshape(1, -1),
            intensity=np.full((1, len(points)), 0.5, dtype=np.float32),
            frame_timestamps_us=np.array([t_end - 100_000, t_end], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )
        for c, y in enumerate(car_y):
            cuboids.append(
                CuboidTrackObservation(
                    track_id=f"car_{c}",
                    class_id="car",
                    timestamp_us=t_end,
                    reference_frame_id=cuboid_reference_frame,
                    reference_frame_timestamp_us=t_end,
                    bbox3=BBox3.from_array(
                        np.array(
                            [10.0 + cuboid_offset_m, y, 1.0 + rig_cuboid_offset_z_m, 2, 2, 2, 0, 0, 0], dtype=np.float32
                        )
                    ),
                    source=LabelSource.EXTERNAL,
                )
            )
        for ego, x in (("ego_cab", 0.0), ("ego_trailer", -8.0)) if ego_boxes else ():
            cuboids.append(
                CuboidTrackObservation(
                    track_id=ego,
                    class_id=ego,
                    timestamp_us=t_end,
                    reference_frame_id="rig",
                    reference_frame_timestamp_us=t_end,
                    bbox3=BBox3.from_array(np.array([x, 0, 6.0, 2, 2, 2, 0, 0, 0], dtype=np.float32)),
                    source=LabelSource.EXTERNAL,
                )
            )
    writer.register_component_writer(
        CuboidsComponent.Writer, "default", groups.cuboid_track_observations_component_group
    ).store_observations(cuboids)

    paths = writer.finalize()
    meta_path = UPath(root) / "seq" / "seq.json"
    with meta_path.open("w") as f:
        json.dump(SequenceComponentGroupsReader(paths).get_sequence_meta().to_dict(), f)
    return str(meta_path)


def _box(track_id: str, t_us: int, x: float, yaw: float = 0.0, dim=(4.5, 2.0, 1.5)) -> CuboidTrackObservation:
    return CuboidTrackObservation(
        track_id=track_id,
        class_id="car",
        timestamp_us=t_us,
        reference_frame_id="world",
        reference_frame_timestamp_us=t_us,
        bbox3=BBox3.from_array(np.array([x, 0, 0, *dim, 0, 0, yaw], dtype=np.float32)),
        source=LabelSource.EXTERNAL,
    )


def _world_poses(observations: List[CuboidTrackObservation]) -> np.ndarray:
    T = np.tile(np.eye(4), (len(observations), 1, 1))
    for i, o in enumerate(observations):
        yaw = float(o.bbox3.rot[2])
        T[i, :2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        T[i, :3, 3] = o.bbox3.centroid
    return T


class TestCuboidChecks(unittest.TestCase):
    """The label checks run on the observations alone, so they are exercised without writing a sequence"""

    def _status(self, check: str, observations: List[CuboidTrackObservation]) -> str:
        validator = SequenceValidator("unused")
        if check == "cuboid_heading_vs_motion":
            validator._check_cuboid_heading(observations, _world_poses(observations))
        elif check == "cuboid_track_ids":
            validator._check_track_ids(observations)
        else:
            validator._check_cuboid_dimensions(observations)
        self.assertEqual(validator.report.checks[-1].name, check)
        return validator.report.checks[-1].status

    def test_track_ids(self):
        self.assertEqual(self._status("cuboid_track_ids", [_box("a", 0, 0.0), _box("b", 0, 9.0)]), PASS)
        # two objects sharing an id (e.g. ids numbered per class) give one track two boxes at one time
        self.assertEqual(self._status("cuboid_track_ids", [_box("a", 0, 0.0), _box("a", 0, 9.0)]), FAIL)

    def test_vehicle_dimensions(self):
        self.assertEqual(self._status("cuboid_dimensions", [_box(str(i), 0, 0.0) for i in range(5)]), PASS)
        swapped = [_box(str(i), 0, 0.0, dim=(2.0, 4.5, 1.5)) for i in range(5)]
        self.assertEqual(self._status("cuboid_dimensions", swapped), FAIL)
        # one wide object annotated in many frames counts once, like any other track
        wide = [_box("wide", t, 0.0, dim=(2.6, 3.9, 2.9)) for t in range(0, 3_000_000, 100_000)]
        self.assertEqual(self._status("cuboid_dimensions", wide + [_box(str(i), 0, 0.0) for i in range(5)]), PASS)

    def test_heading_vs_motion(self):
        # one car driving along +x at 10 m/s, sampled at 10 Hz
        def track(yaw: float) -> List[CuboidTrackObservation]:
            return [_box("a", i * 100_000, i * 1.0, yaw=yaw) for i in range(12)]

        self.assertEqual(self._status("cuboid_heading_vs_motion", track(0.0)), PASS)
        self.assertEqual(self._status("cuboid_heading_vs_motion", track(np.pi / 2)), FAIL)
        # too few samples to judge
        self.assertEqual(self._status("cuboid_heading_vs_motion", track(0.0)[:4]), WARN)
        # a parked car whose annotation jitters is not judged
        parked = [_box("a", i * 100_000, 0.3 * (i % 2), yaw=np.pi / 2) for i in range(12)]
        self.assertEqual(self._status("cuboid_heading_vs_motion", parked), WARN)


class TestTrackTime(unittest.TestCase):
    def test_statuses(self):
        ok = [_box("a", 100, 0.0), _box("b", 100, 5.0), _box("a", 200, 1.0), _box("b", 200, 6.0)]
        self.assertEqual(_judge_track_time(ok)[0], PASS)
        # a box stamped before its predecessor (a stale capture time), and a repeated timestamp
        self.assertEqual(_judge_track_time(ok + [_box("a", 199, 2.0)])[0], FAIL)
        self.assertEqual(_judge_track_time(ok + [_box("b", 200, 7.0)])[0], FAIL)


class TestTrackMotion(unittest.TestCase):
    def test_statuses(self):
        # two tracks every 100 ms, the second moving 1 m per step: plausible
        ids = ["a"] * 4 + ["b"] * 4
        times = [0, 100_000, 200_000, 300_000] * 2
        pos = np.array([[0, 0, 0]] * 4 + [[x, 0, 0] for x in range(4)], dtype=float)
        self.assertEqual(_judge_track_motion(ids, times, pos)[0], PASS)
        # storage order does not matter
        self.assertEqual(_judge_track_motion(ids[::-1], times[::-1], pos[::-1])[0], PASS)
        # a re-stamped box 11 ms after its predecessor, 0.5 m away (PandaSet seam case), and a 234 m/s jump
        status, msg, metrics = _judge_track_motion(ids + ["b"], times + [311_000], np.vstack([pos, [[3.5, 0, 0]]]))
        self.assertEqual(status, WARN, msg)
        self.assertEqual(metrics["close_steps_with_motion"], 1)
        status, _, metrics = _judge_track_motion(["c", "c"], [0, 100_000], np.array([[0.0, 0, 0], [23.4, 0, 0]]))
        self.assertEqual((status, metrics["fast_steps"]), (WARN, 1))
        # equal stamps without motion are left to cuboid_track_time / cuboid_track_ids
        self.assertEqual(_judge_track_motion(["d", "d"], [5, 5], np.zeros((2, 3)))[0], PASS)


class TestRoadFitStability(unittest.TestCase):
    def test_spread(self):
        stable = RoadHeight(-0.02, -0.05, 0.01, 12, 12, 8.0, 0.1, 0.1, 12, ["lidar"])
        self.assertEqual(_judge_road_height(stable, ROAD_Z_WARN_M, ROAD_Z_FAIL_M)[0], PASS)
        unstable = RoadHeight(-0.02, -0.30, 0.40, 12, 12, 8.0, 0.1, 0.1, 12, ["lidar"])
        status, msg = _judge_road_height(unstable, ROAD_Z_WARN_M, ROAD_Z_FAIL_M)
        self.assertEqual(status, WARN)
        self.assertIn("unstable road fit", msg)
        failing = RoadHeight(0.317, -0.34, 1.38, 12, 12, 8.0, 0.1, 0.1, 12, ["lidar"])  # CADC 2019_02_27_0045
        status, msg = _judge_road_height(failing, ROAD_Z_WARN_M, ROAD_Z_FAIL_M)
        self.assertEqual(status, FAIL)
        self.assertIn("unstable road fit", msg)


class TestKnownFails(unittest.TestCase):
    def test_declared_fail_is_reported_apart(self):
        report = ValidationReport("unused")
        report.checks = [CheckResult("rig_road_height", FAIL, "road z +0.317 m"), CheckResult("metadata", WARN, "x")]
        _apply_known_fails(report.checks, {"rig_road_height": "snowbank road fit"})
        self.assertEqual(report.checks[0].status, KNOWN_FAIL)
        self.assertIn("snowbank road fit", report.checks[0].message)
        self.assertEqual(report.status, KNOWN_FAIL)  # above WARN, below FAIL

    def test_other_fails_and_results_stay(self):
        report = ValidationReport("unused")
        report.checks = [CheckResult("rig_road_height", PASS, "ok"), CheckResult("cuboids", FAIL, "none")]
        _apply_known_fails(report.checks, {"rig_road_height": "snowbank road fit"})
        self.assertEqual([c.status for c in report.checks], [PASS, FAIL])
        self.assertEqual(report.status, FAIL)
        _apply_known_fails(report.checks, None)  # sequences without the meta key
        self.assertEqual(report.status, FAIL)


class TestLabelCoverage(unittest.TestCase):
    """Sequences trimmed to their labelled run must be annotated from start to end"""

    WINDOW = {"policy": "longest_run", "label_period_us": 200_000, "max_label_gap_us": 300_000}

    def _status(self, times_us, start_us=10_000, end_us=990_000, window=WINDOW, lidar_frame_ends=None) -> str:
        validator = SequenceValidator("unused")
        validator._judge_label_coverage(
            [_box("a", t, 0.0) for t in times_us],
            HalfClosedInterval.from_start_end(start_us, end_us),
            window,
            lidar_frame_ends or {},
        )
        self.assertEqual(validator.report.checks[-1].name, "label_coverage")
        return validator.report.checks[-1].status

    def test_trimmed_sequence(self):
        five_hz = list(range(100_000, 1_000_000, 200_000))  # 0.1 .. 0.9 s
        self.assertEqual(self._status(five_hz), PASS)
        # a missing annotation inside, or an unlabelled start / end longer than a period
        self.assertEqual(self._status(five_hz[:2] + five_hz[3:]), FAIL)
        self.assertEqual(self._status(five_hz, start_us=-500_000), FAIL)
        self.assertEqual(self._status(five_hz, end_us=1_500_000), FAIL)
        # per-box beam times of one sweep (within half a period) are one annotation instant
        self.assertEqual(self._status(five_hz + [t + 40_000 for t in five_hz]), PASS)
        # frames labelled without any object, listed by the converter, close the gap
        gap = five_hz[:2] + five_hz[3:]
        self.assertEqual(self._status(gap, window={**self.WINDOW, "empty_label_instants_us": [five_hz[2]]}), PASS)
        # untrimmed sequences only report their coverage
        self.assertEqual(self._status(five_hz, start_us=-5_000_000, window=None), PASS)

    def test_recording_hole(self):
        window = {**self.WINDOW, "max_data_gap_us": 5_000_000}
        five_hz = list(range(100_000, 1_000_000, 200_000))
        ends = np.array([100_000, 300_000, 900_000])
        self.assertEqual(self._status(five_hz, window=window, lidar_frame_ends={"lidar": ends}), PASS)
        ends = np.array([100_000, 300_000, 5_400_000])
        self.assertEqual(self._status(five_hz, window=window, lidar_frame_ends={"lidar": ends}), FAIL)


def _report(**kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        return SequenceValidator(_write_sequence(tmp, **kwargs), frames_per_sensor=3).run()


class TestSequenceValidator(unittest.TestCase):
    def _statuses(self, **kwargs) -> Dict[str, str]:
        return {c.name: c.status for c in _report(**kwargs).checks}

    def test_consistent_sequence_passes(self):
        """The default synthetic sequence (ground at the rig origin, spread ray times, metadata; two cars, so the
        floor-vs-road check is judged) passes every check"""
        report = _report(cars=2)
        names = {c.name for c in report.checks}
        for name in (
            "rig_road_height",
            "camera_frames:camera",
            "lidar_timing:lidar",
            "metadata",
            "static_object_drift",
            "cuboid_floor_vs_road",
            "cuboid_track_time",
            "cuboid_track_motion",
        ):
            self.assertIn(name, names)
        floor = next(c for c in report.checks if c.name == "cuboid_floor_vs_road")
        self.assertNotIn("not judged", floor.message)
        for c in report.checks:
            if (
                c.name == "cuboid_heading_vs_motion"
            ):  # needs >= 10 moving-track samples, the fixture has one 6-box track
                continue
            self.assertEqual(c.status, PASS, f"{c.name}: {c.status} {c.message}")

    def test_trajectory_speed_ignores_pose_jitter(self):
        # a second pose 0.1 ms after the 0.5 s one, 5 cm off (sensor-to-sensor localization jitter, 500 m/s if
        # taken over 0.1 ms) passes; a 40 m jump at 0.6 s does not
        self.assertEqual(self._statuses(extra_rig_poses=[(500_100, 5.05)])["rig_trajectory"], PASS)
        self.assertEqual(self._statuses(extra_rig_poses=[(600_000, 46.0)])["rig_trajectory"], FAIL)

    def test_unknown_cuboid_reference_frame_fails(self):
        statuses = self._statuses(cuboid_reference_frame="not_a_frame")
        self.assertEqual(statuses["cuboids"], FAIL)

    def test_floor_vs_road_end_to_end(self):
        """Boxes sunk 0.5 m below the ground FAIL the judged floor check; on the ground they PASS. The ground is
        measured around each box from the LiDAR returns"""
        report = _report(cars=2)
        floor = next(c for c in report.checks if c.name == "cuboid_floor_vs_road")
        self.assertEqual(floor.status, PASS, floor.message)
        self.assertEqual(floor.metrics["reference"], "local_ground")
        self.assertLess(abs(floor.metrics["floor_minus_ground_m"]), 0.05)
        self.assertEqual(self._statuses(cars=2, rig_cuboid_offset_z_m=-0.5)["cuboid_floor_vs_road"], FAIL)

    def test_floor_vs_unstable_road_plane_not_judged(self):
        """The rig road plane fallback cannot judge floors when the road fit is unstable (CADC snowbank drives)"""
        floors = [-0.40] * 14
        self.assertEqual(_judge_floor_vs_road(floors, True)[0], FAIL)
        status, msg, _ = _judge_floor_vs_road(floors, True, road_spread_m=1.73)
        self.assertEqual(status, WARN)
        self.assertIn("not judged", msg)
        self.assertEqual(_judge_floor_vs_road(floors, True, local_ground=True, road_spread_m=1.73)[0], FAIL)

    def test_floor_vs_road_without_ground_returns(self):
        """Without ground returns around the boxes the check falls back to the rig road plane"""
        floor = next(c for c in _report(cars=2, road_z_m=None).checks if c.name == "cuboid_floor_vs_road")
        self.assertEqual(floor.metrics["reference"], "road_plane", floor.message)

    def test_misplaced_cuboids_fail_lidar_consistency(self):
        # boxes 5 m beside the object (no road returns either): they contain no lidar points
        statuses = self._statuses(cuboid_offset_m=-5.0, road_z_m=None)
        self.assertEqual(statuses["cuboids_contain_lidar"], FAIL)

    def test_ego_boxes_not_judged_for_lidar_points(self):
        # the empty ego_cab / ego_trailer boxes would leave 1 of 3 boxes occupied; they are left out
        report = _report(ego_boxes=True)
        check = next(c for c in report.checks if c.name == "cuboids_contain_lidar")
        self.assertEqual(check.status, PASS)
        occupied, near = check.message.split(" ")[0].split("/")
        self.assertEqual(occupied, near)

    def test_camera_masks(self):
        border = np.zeros((48, 64), dtype=np.uint8)
        border[:4] = 255
        good = Image.fromarray(border, mode="L")
        self.assertEqual(self._statuses(mask_images={"invalid": good})["camera:camera"], PASS)
        wrong_size = Image.fromarray(np.zeros((40, 64), dtype=np.uint8), mode="L")
        self.assertEqual(self._statuses(mask_images={"invalid": wrong_size})["camera:camera"], FAIL)
        grey = Image.fromarray(np.full((48, 64), 128, dtype=np.uint8), mode="L")
        self.assertEqual(self._statuses(mask_images={"invalid": grey})["camera:camera"], FAIL)
        rgb = Image.new("RGB", (64, 48))
        self.assertEqual(self._statuses(mask_images={"invalid": rgb})["camera:camera"], FAIL)

    def test_missing_sequence_fails_open(self):
        report = SequenceValidator("/nonexistent/seq.json").run()
        self.assertEqual(report.status, FAIL)
        self.assertEqual(report.checks[0].name, "open")


class TestRoadPlane(unittest.TestCase):
    def test_level_road_with_clutter(self):
        rng = np.random.default_rng(1)
        cars = np.concatenate(
            [
                np.array([x, y, -0.35 + 0.8]) + rng.uniform(-1, 1, (300, 3)) * [2.0, 0.9, 0.6]
                for x, y in ((6, 3), (-8, -4))
            ]
        )
        walls = np.stack([np.full(500, 12.0), rng.uniform(-10, 10, 500), rng.uniform(-0.2, 3.0, 500)], axis=1)
        plane = estimate_road_plane(np.concatenate([_ground_points(-0.35), cars, walls]), sensor_min_z_m=1.5)
        assert plane is not None and plane.pitch_deg is not None and plane.roll_deg is not None
        self.assertAlmostEqual(plane.z_at_origin_m, -0.35, delta=0.01)
        self.assertLess(max(abs(plane.pitch_deg), abs(plane.roll_deg)), 0.2)
        self.assertEqual(plane.sectors, 8)

    def test_tilted_road(self):
        ground = _ground_points(0.0)
        ground[:, 2] = -0.35 + np.tan(np.radians(2.0)) * ground[:, 0]
        plane = estimate_road_plane(ground, sensor_min_z_m=1.5)
        assert plane is not None and plane.pitch_deg is not None
        self.assertAlmostEqual(plane.z_at_origin_m, -0.35, delta=0.02)
        self.assertAlmostEqual(plane.pitch_deg, 2.0, delta=0.2)

    def test_one_sided_coverage_uses_level_fit(self):
        plane = estimate_road_plane(_ground_points(-0.35, ahead_only=True), sensor_min_z_m=1.5)
        assert plane is not None
        self.assertIsNone(plane.pitch_deg)
        self.assertAlmostEqual(plane.z_at_origin_m, -0.35, delta=0.03)

    def test_no_ground_returns_none(self):
        rng = np.random.default_rng(2)
        walls = np.stack([np.full(500, 8.0), rng.uniform(-10, 10, 500), rng.uniform(1.3, 3.0, 500)], axis=1)
        self.assertIsNone(estimate_road_plane(walls, sensor_min_z_m=1.5))


class TestRoadHeightCheck(unittest.TestCase):
    def _check(self, **kwargs):
        return next(c for c in _report(**kwargs).checks if c.name == "rig_road_height")

    def test_road_at_origin_passes(self):
        c = self._check()
        self.assertEqual(c.status, PASS, c.message)
        self.assertAlmostEqual(c.metrics["road_z_m"], 0.0, delta=0.02)

    def test_road_below_rig_fails(self):
        self.assertEqual(self._check(road_z_m=-0.35).status, FAIL)

    def test_road_slightly_below_warns(self):
        self.assertEqual(self._check(road_z_m=-0.20).status, WARN)

    def test_no_ground_warns(self):
        self.assertEqual(self._check(road_z_m=None).status, WARN)

    def test_stationary_still_judged(self):
        c = self._check(road_z_m=-0.35, rig_speed_m_s=0.0)
        self.assertEqual(c.status, FAIL)
        self.assertIn("stationary", c.message)

    def test_judge_thresholds(self):
        rh = RoadHeight(-0.30, -0.31, -0.29, 12, 4, 8.0, 0.1, 0.1, 12, ["lidar"])
        self.assertEqual(_judge_road_height(rh, 0.15, 0.25)[0], WARN)  # low coverage: < 5 frames with a plane
        rh.frames_with_plane = 12
        self.assertEqual(_judge_road_height(rh, 0.15, 0.25)[0], FAIL)
        rh.road_z_m, rh.pitch_deg = 0.02, 3.0
        self.assertEqual(_judge_road_height(rh, 0.15, 0.25)[0], WARN)  # tilted


def _accounting(**kw) -> Dict[str, Any]:
    block = {"source_frames": 80, "in_window": 80, "kept": 80, "duplicates": 0, "lost": 0, "dropped": {}}
    block.update(kw)
    return block


class TestCameraFrames(unittest.TestCase):
    REGULAR = np.arange(0, 8_000_000, 100_000)

    def _status(self, accounting, kept_store: int, ends=None, require_metadata: bool = False) -> str:
        ends = self.REGULAR[:kept_store] if ends is None else ends
        return _judge_camera_frames(accounting, kept_store, ends, require_metadata)[0]

    def test_statuses(self):
        self.assertEqual(self._status(_accounting(), 80), PASS)
        lost = _accounting(kept=21, lost=59, dropped={"repeated_timestamp": 59})
        self.assertEqual(self._status(lost, 21), FAIL)
        copies = _accounting(kept=21, duplicates=59, dropped={"duplicate_image": 59})
        status, message, _ = _judge_camera_frames(copies, 21, self.REGULAR[:21], False)
        self.assertEqual(status, WARN)
        self.assertIn("sparse source", message)
        self.assertEqual(self._status(_accounting(kept=78, lost=2, dropped={"missing_file": 2}), 78), WARN)
        self.assertEqual(self._status(_accounting(kept=77, duplicates=3, dropped={"duplicate_image": 3}), 77), PASS)
        # an old-style block without totals is classified from its dropped reasons
        old_style = {"source_frames": 80, "in_window": 80, "kept": 21, "dropped": {"repeated_timestamp": 59}}
        self.assertEqual(self._status(old_style, 21), FAIL)
        self.assertEqual(self._status(_accounting(), 79), FAIL)  # metadata disagree with the store

    def test_without_metadata(self):
        self.assertEqual(self._status(None, 80), PASS)
        gaps = np.concatenate([np.arange(0, 2_000_000, 100_000), np.arange(4_000_000, 6_000_000, 100_000)])
        self.assertEqual(self._status(None, len(gaps), gaps), WARN)
        self.assertEqual(self._status(None, 80, require_metadata=True), FAIL)

    def test_sequence(self):
        lost = _accounting(source_frames=3, in_window=3, kept=1, lost=2, dropped={"repeated_timestamp": 2})
        statuses = {c.name: c.status for c in _report(camera_times_us=(100_000,), frame_accounting=lost).checks}
        self.assertEqual(statuses["camera_frames:camera"], FAIL)
        statuses = {c.name: c.status for c in _report(frame_accounting=None).checks}
        self.assertEqual(statuses["camera_frames:camera"], PASS)


class TestLidarTiming(unittest.TestCase):
    def test_statuses(self):
        windows = [100_000] * 5
        self.assertEqual(_judge_lidar_timing([100_000] * 5, windows, "measured: x", False)[0], PASS)
        self.assertEqual(_judge_lidar_timing([0] * 5, windows, "measured: x", False)[0], WARN)
        self.assertEqual(_judge_lidar_timing([0] * 5, windows, "snapshot: compensated", False)[0], PASS)
        self.assertEqual(_judge_lidar_timing([100_000] * 5, windows, None, True)[0], FAIL)
        self.assertEqual(_judge_lidar_timing([100_000] * 5, windows, "guessed", False)[0], FAIL)

    def test_sequence(self):
        statuses = {c.name: c.status for c in _report(ray_time_mode="constant").checks}
        self.assertEqual(statuses["lidar_timing:lidar"], WARN)
        statuses = {c.name: c.status for c in _report(ray_time_mode="constant", per_point_time="snapshot: x").checks}
        self.assertEqual(statuses["lidar_timing:lidar"], PASS)


def _static_tracks(drifts: Sequence[float], class_id: str = "traffic_sign", n_obs: int = 5):
    observations, T = [], []
    for k, d in enumerate(drifts):
        for i in range(n_obs):
            observations.append(
                CuboidTrackObservation(
                    track_id=f"{class_id}_{k}",
                    class_id=class_id,
                    timestamp_us=i * 100_000,
                    reference_frame_id="world",
                    reference_frame_timestamp_us=i * 100_000,
                    bbox3=BBox3.from_array(np.array([k * 10.0, 0, 0, 0.2, 1, 2, 0, 0, 0], dtype=np.float32)),
                    source=LabelSource.EXTERNAL,
                )
            )
            pose = np.eye(4)
            pose[:3, 3] = [k * 10.0 + (d if i == n_obs - 1 else 0.0), 0.0, 0.0]
            T.append(pose)
    return observations, np.stack(T)


class TestStaticDrift(unittest.TestCase):
    def _status(self, drifts, class_id="traffic_sign", n_obs=5, declared=None) -> str:
        observations, T = _static_tracks(drifts, class_id, n_obs)
        return _judge_static_drift(observations, T, declared, 20.0)[0]

    def test_statuses(self):
        self.assertEqual(self._status([0.05] * 25), PASS)
        self.assertEqual(self._status([0.7] * 12 + [0.05] * 13), WARN)
        self.assertEqual(self._status([1.2] * 6), FAIL)
        self.assertEqual(self._status([2.0] * 6, class_id="car"), PASS)  # not a static class
        self.assertEqual(self._status([2.0] * 6, n_obs=2), PASS)  # too few observations per track
        self.assertEqual(self._status([2.0] * 6, class_id="foo"), PASS)
        self.assertEqual(self._status([2.0] * 6, class_id="foo", declared=["foo"]), FAIL)  # declared list wins

    def test_near_rig(self):
        T = np.tile(np.eye(4), (3, 1, 1))
        T[:, 0, 3] = [10.0, 59.0, 61.0]
        np.testing.assert_array_equal(_near_rig(T, np.zeros((3, 2)), 60.0), [0, 1])
        np.testing.assert_array_equal(_near_rig(T, np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]]), 60.0), [0, 1, 2])


class TestMetadataCheck(unittest.TestCase):
    def test_statuses(self):
        meta = _default_sequence_meta()
        self.assertEqual(_judge_metadata(meta, True)[0], PASS)
        self.assertEqual(_judge_metadata({}, False)[0], WARN)
        self.assertEqual(_judge_metadata({}, True)[0], FAIL)
        bad = json.loads(json.dumps(meta))
        bad["rig_origin"]["offset_m"] = [0.0, 0.0, -0.3]
        self.assertEqual(_judge_metadata(bad, False)[0], FAIL)
        dirty = json.loads(json.dumps(meta))
        dirty["converter"]["git_dirty"] = True
        self.assertEqual(_judge_metadata(dirty, False)[0], WARN)

    def test_sequence(self):
        statuses = {c.name: c.status for c in _report(sequence_meta_extra={}).checks}
        self.assertEqual(statuses["metadata"], WARN)


class TestCuboidFloorVsRoad(unittest.TestCase):
    def test_statuses(self):
        self.assertEqual(_judge_floor_vs_road([0.02] * 12, True)[0], PASS)
        self.assertEqual(_judge_floor_vs_road([-0.35] * 12, True)[0], FAIL)  # rig cuboids left 0.35 m low
        self.assertEqual(_judge_floor_vs_road([-0.2] * 12, True)[0], WARN)
        self.assertEqual(_judge_floor_vs_road([-0.35] * 5, True)[0], PASS)  # too few boxes to judge
        self.assertEqual(_judge_floor_vs_road([-0.35] * 12, False)[0], PASS)  # no road estimate


if __name__ == "__main__":
    unittest.main()
