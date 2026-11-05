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

from typing import Dict, List, Sequence, Tuple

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
from tools.data_converter.validate_sequence import FAIL, PASS, WARN, SequenceValidator


def _rig_pose(x: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[0, 3] = x
    return T


def _write_sequence(
    root: str,
    cuboid_reference_frame: str = "rig",
    cuboid_offset_m: float = 0.0,
    extra_rig_poses: Sequence[Tuple[int, float]] = (),
) -> str:
    """Rig driving along x at 10 m/s for 1 s; a forward camera; a lidar seeing a 2 m box 10 m ahead and a wall.

    ``extra_rig_poses`` adds (timestamp_us, x) rig poses to the trajectory.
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
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(root) / "seq",
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=interval,
        generic_meta_data={},
        store_type="directory",
    )
    poses = writer.register_component_writer(PosesComponent.Writer, "default", groups.poses_component_group)
    rig_poses = sorted([(0, 0.0), (500_000, 5.0), (1_000_000, 10.0), *extra_rig_poses])
    pose_ts = np.array([t for t, _ in rig_poses], dtype=np.uint64)
    poses.store_dynamic_pose("rig", "world", np.stack([_rig_pose(x) for _, x in rig_poses]), pose_ts)
    poses.store_static_pose("world", "world_global", np.eye(4))

    # camera looking along rig +x (optical z), image x = -rig y, image y = -rig z
    T_camera_rig = np.eye(4, dtype=np.float32)
    T_camera_rig[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
    poses.store_static_pose("camera", "rig", T_camera_rig)
    poses.store_static_pose("lidar", "rig", np.eye(4, dtype=np.float32))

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
        camera_id="camera", mask_images={}
    )

    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 90, 90)).save(buffer, format="JPEG")
    camera = writer.register_component_writer(
        CameraSensorComponent.Writer, "camera", groups.camera_component_groups.get("camera")
    )
    for t in (100_000, 500_000, 900_000):
        camera.store_frame(
            image_binary_data=buffer.getvalue(),
            image_format="jpeg",
            frame_timestamps_us=np.array([t, t], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )

    rng = np.random.default_rng(0)
    box_points = np.array([10.0, 0.0, 0.0]) + rng.uniform(-0.8, 0.8, size=(200, 3))
    wall_points = np.stack([np.full(400, 20.0), rng.uniform(-10, 10, 400), rng.uniform(-2, 2, 400)], axis=1)
    points = np.concatenate([box_points, wall_points])
    distance = np.linalg.norm(points, axis=1)
    direction = (points / distance[:, None]).astype(np.float32)
    lidar = writer.register_component_writer(
        LidarSensorComponent.Writer, "lidar", groups.lidar_component_groups.get("lidar")
    )
    cuboids: List[CuboidTrackObservation] = []
    for t_end in (150_000, 300_000, 450_000, 600_000, 750_000, 900_000):
        lidar.store_frame(
            direction=direction,
            timestamp_us=np.full(len(points), t_end, dtype=np.uint64),
            model_element=None,
            distance_m=distance.astype(np.float32).reshape(1, -1),
            intensity=np.full((1, len(points)), 0.5, dtype=np.float32),
            frame_timestamps_us=np.array([t_end - 100_000, t_end], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )
        cuboids.append(
            CuboidTrackObservation(
                track_id="car_0",
                class_id="car",
                timestamp_us=t_end,
                reference_frame_id=cuboid_reference_frame,
                reference_frame_timestamp_us=t_end,
                bbox3=BBox3.from_array(np.array([10.0 + cuboid_offset_m, 0, 0, 2, 2, 2, 0, 0, 0], dtype=np.float32)),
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


class TestSequenceValidator(unittest.TestCase):
    def _statuses(self, **kwargs) -> Dict[str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            report = SequenceValidator(_write_sequence(tmp, **kwargs), frames_per_sensor=3).run()
            return {c.name: c.status for c in report.checks}

    def test_consistent_sequence_passes(self):
        statuses = self._statuses()
        for name in (
            "open",
            "sequence_interval",
            "rig_trajectory",
            "world_global",
            "sensor_extrinsics",
            "camera:camera",
            "lidar:lidar",
            "cuboids",
            "cuboid_track_ids",
            "cuboid_dimensions",
            "cuboids_contain_lidar",
            "lidar_camera_projection",
        ):
            self.assertEqual(statuses.get(name), PASS, f"{name}: {statuses.get(name)}")

    def test_trajectory_speed_ignores_pose_jitter(self):
        # a second pose 0.1 ms after the 0.5 s one, 5 cm off (sensor-to-sensor localization jitter, 500 m/s if
        # taken over 0.1 ms) passes; a 40 m jump at 0.6 s does not
        self.assertEqual(self._statuses(extra_rig_poses=[(500_100, 5.05)])["rig_trajectory"], PASS)
        self.assertEqual(self._statuses(extra_rig_poses=[(600_000, 46.0)])["rig_trajectory"], FAIL)

    def test_unknown_cuboid_reference_frame_fails(self):
        statuses = self._statuses(cuboid_reference_frame="not_a_frame")
        self.assertEqual(statuses["cuboids"], FAIL)

    def test_misplaced_cuboids_fail_lidar_consistency(self):
        # boxes 5 m beside the object: they contain no lidar points
        statuses = self._statuses(cuboid_offset_m=-5.0)
        self.assertEqual(statuses["cuboids_contain_lidar"], FAIL)

    def test_missing_sequence_fails_open(self):
        report = SequenceValidator("/nonexistent/seq.json").run()
        self.assertEqual(report.status, FAIL)
        self.assertEqual(report.checks[0].name, "open")


if __name__ == "__main__":
    unittest.main()
