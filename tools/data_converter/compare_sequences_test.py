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

"""Data-free tests of compare_sequences (COM-R23) on synthetic sequences written like a converter writes them
(RigOriginPosesWriter, rig cuboids): identical, re-origined, one cuboid dropped, nothing matched, changed IDs, frames
and rays."""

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
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments
from tools.data_converter.compare_sequences import compare, match_boxes, match_ends
from tools.data_converter.converter_utils import RigOrigin, RigOriginPosesWriter


LIDAR_ENDS = (150_000, 300_000, 450_000, 600_000, 750_000, 900_000)


def _rig_pose(x: float) -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = x
    return T


def _write(
    root: str,
    name: str,
    *,
    sequence_id: str = "seq",
    offset_z: float = 0.0,
    camera_times: Sequence[int] = (100_000, 500_000, 900_000),
    cuboid_shift_us: int = 0,
    drop_cuboids: int = 0,
    ray_rotation_deg: float = 0.0,
    focal: float = 40.0,
) -> str:
    """Rig driving along x at 10 m/s for 1 s (source frame), stored with a rig origin moved by ``offset_z``"""
    interval = HalfClosedInterval.from_start_end(0, 1_000_000)
    groups = ComponentGroupAssignments.create(
        camera_ids=["camera"], lidar_ids=["lidar"], radar_ids=[], point_clouds_ids=[], camera_labels_ids=[],
        profile="default",
    )  # fmt: skip
    rig_origin = RigOrigin.from_offset((0.0, 0.0, offset_z), source_frame="test", definition="test", method="explicit")
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(root) / name,
        store_base_name=sequence_id,
        sequence_id=sequence_id,
        sequence_timestamp_interval_us=interval,
        generic_meta_data={"rig_origin": rig_origin.to_meta()},
        store_type="directory",
    )
    poses = writer.register_component_writer(
        RigOriginPosesWriter, "default", groups.poses_component_group, {}, rig_origin=rig_origin
    )
    poses.store_dynamic_pose(
        "rig", "world", np.stack([_rig_pose(x) for x in (0.0, 5.0, 10.0)]), np.array([0, 500_000, 1_000_000], np.uint64)
    )
    poses.store_static_pose("world", "world_global", _rig_pose(100.0))
    T_camera_rig = np.eye(4)
    T_camera_rig[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    T_camera_rig[2, 3] = 1.5
    poses.store_static_pose("camera", "rig", T_camera_rig)
    T_lidar_rig = np.eye(4)
    T_lidar_rig[2, 3] = 1.8
    poses.store_static_pose("lidar", "rig", T_lidar_rig)
    writer.register_component_writer(
        IntrinsicsComponent.Writer, "default", groups.intrinsics_component_group
    ).store_camera_intrinsics(
        camera_id="camera",
        camera_model_parameters=IdealPinholeCameraModelParameters(
            resolution=np.array([64, 48], dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            external_distortion_parameters=None,
            principal_point=np.array([32.0, 24.0], dtype=np.float32),
            focal_length=np.array([focal, focal], dtype=np.float32),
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
    for t in camera_times:
        camera.store_frame(
            image_binary_data=buffer.getvalue(),
            image_format="jpeg",
            frame_timestamps_us=np.array([t, t], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )
    rng = np.random.default_rng(0)
    points = rng.uniform(-10, 10, size=(100, 3)) + [15.0, 0.0, 0.0]
    a = np.radians(ray_rotation_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    points = points @ R.T
    distance = np.linalg.norm(points, axis=1)
    direction = (points / distance[:, None]).astype(np.float32)
    lidar = writer.register_component_writer(
        LidarSensorComponent.Writer, "lidar", groups.lidar_component_groups.get("lidar")
    )
    cuboids: List[CuboidTrackObservation] = []
    for t_end in LIDAR_ENDS:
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
        for k in range(2):
            t = t_end + cuboid_shift_us
            # the box is static in the world: its rig-frame x falls as the rig drives on (source frame, re-expressed)
            x_rig = 20.0 + 5.0 * k - 10.0 * t / 1e6
            cuboids.append(
                CuboidTrackObservation(
                    track_id=f"car_{k}",
                    class_id="car",
                    timestamp_us=t,
                    reference_frame_id="rig",
                    reference_frame_timestamp_us=t,
                    bbox3=BBox3.from_array(np.array([x_rig, 0, 1.0, 4, 2, 1.5, 0, 0, 0], dtype=np.float32)),
                    source=LabelSource.EXTERNAL,
                )
            )
    cuboids = cuboids[: len(cuboids) - drop_cuboids]
    writer.register_component_writer(
        CuboidsComponent.Writer, "default", groups.cuboid_track_observations_component_group
    ).store_observations(rig_origin.cuboid_observations(cuboids))
    paths = writer.finalize()
    meta_path = UPath(root) / name / f"{sequence_id}.json"
    meta_path.write_text(json.dumps(SequenceComponentGroupsReader(paths).get_sequence_meta().to_dict()))
    return str(meta_path)


class TestCompare(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="compare_test_")
        self.root = self._tmp.name
        self.old = _write(self.root, "old")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _report(self, new: str, **kwargs) -> Tuple[bool, List[str], Dict]:
        report = compare(self.old, new, **kwargs)
        return report["ok"], report["problems"], report

    def test_identical(self):
        ok, problems, report = self._report(_write(self.root, "same"))
        self.assertTrue(ok, problems)
        self.assertEqual(report["cuboids"]["matched"], 12)
        self.assertEqual(report["sensors"]["lidar"]["matched"], 6)
        self.assertEqual(report["sensors"]["lidar"]["data"]["direction_deg_max"], 0.0)

    def test_re_origined_rig(self):
        """The same sequence stored with the rig 0.3 m lower: world_global unchanged, implied offset = rig_origin"""
        ok, problems, report = self._report(_write(self.root, "moved", offset_z=-0.3))
        self.assertTrue(ok, problems)
        np.testing.assert_allclose(report["sensors"]["camera"]["implied_offset_m"], [0, 0, -0.3], atol=1e-6)
        self.assertLess(report["cuboids"]["world_global_dt_m"], 1e-5)

    def test_one_cuboid_dropped(self):
        ok, problems, report = self._report(_write(self.root, "dropped", drop_cuboids=1))
        self.assertFalse(ok)
        self.assertEqual(report["cuboids"]["unmatched_old"], 1)
        self.assertTrue(any("OLD observations have no NEW match" in p for p in problems), problems)

    def test_nothing_matched(self):
        new = _write(self.root, "restamped", cuboid_shift_us=-40_000)
        ok, problems, report = self._report(new)
        self.assertFalse(ok)
        self.assertEqual(report["cuboids"]["matched"], 0)
        self.assertIn("cuboids: nothing matched", problems)
        # declared capture stamps: matched by the nearest time per track; the static boxes keep their world_global pose
        ok, problems, report = self._report(new, intended=["capture_stamps"])
        self.assertTrue(ok, problems)
        self.assertEqual(report["cuboids"]["matched"], 12)
        self.assertEqual(report["cuboids"]["time_shift_us_max"], 40_000)
        self.assertLess(report["cuboids"]["world_global_dt_m"], 1e-5)

    def test_sequence_id_frames_rays_and_intrinsics(self):
        ok, problems, _ = self._report(_write(self.root, "renamed", sequence_id="seq2"))
        self.assertIn("sequence id changed: seq -> seq2", problems)
        ok, problems, _ = self._report(_write(self.root, "renamed2", sequence_id="seq2"), allow_id_change=True)
        self.assertTrue(ok, problems)
        ok, problems, report = self._report(_write(self.root, "fewer", camera_times=(100_000, 900_000)))
        self.assertTrue(any("camera: 1 OLD frames have no NEW match" in p for p in problems), problems)
        ok, problems, report = self._report(_write(self.root, "rays", ray_rotation_deg=0.5))
        self.assertAlmostEqual(report["sensors"]["lidar"]["data"]["direction_deg_max"], 0.5, places=3)
        self.assertTrue(any(p.startswith("lidar: rays differ") for p in problems), problems)
        ok, problems, _ = self._report(_write(self.root, "focal", focal=41.0))
        self.assertIn("camera: intrinsics changed", problems)

    def test_unknown_intended_change(self):
        with self.assertRaises(ValueError):
            compare(self.old, self.old, intended=["no_such_change"])


class TestMatching(unittest.TestCase):
    def test_match_ends(self):
        old = np.array([100, 200, 300, 400])
        self.assertEqual(match_ends(old, np.array([200, 300]), 0), [(1, 0), (2, 1)])
        self.assertEqual(match_ends(old, np.array([202, 299]), 0), [])
        self.assertEqual(match_ends(old, np.array([202, 299]), 5), [(1, 0), (2, 1)])

    def test_match_boxes_nearest_time_per_track(self):
        from tools.data_converter.compare_sequences import Box

        def box(track: str, t: int, cls: str = "car") -> Box:
            return Box(track, t, cls, np.ones(3), np.eye(4))

        old = [box("a", 100), box("a", 200), box("b", 100)]
        new = [box("a", 110), box("a", 205), box("c", 100)]
        pairs, unmatched_old, unmatched_new = match_boxes(old, new, 20)
        self.assertEqual(sorted(pairs), [(0, 0), (1, 1)])
        self.assertEqual((unmatched_old, unmatched_new), ([2], [2]))
        self.assertEqual(match_boxes(old, new, 0)[0], [])

    def test_match_boxes_prefers_the_pose_over_the_nearest_time(self):
        """A box captured 95 ms before its frame is nearer in time to the previous frame's stamp; its pose decides"""
        from tools.data_converter.compare_sequences import Box

        def box(t: int, x: float) -> Box:
            T = np.eye(4)
            T[0, 3] = x
            return Box("a", t, "car", np.ones(3), T)

        old = [box(100_000, 1.0), box(200_000, 2.0)]  # frame stamps, the object moving 1 m per frame
        new = [box(105_000, 2.0), box(5_000, 1.0)]  # capture stamps of the same two boxes
        pairs, unmatched_old, unmatched_new = match_boxes(old, new, 110_000)
        self.assertEqual(sorted(pairs), [(0, 1), (1, 0)])
        self.assertEqual((unmatched_old, unmatched_new), ([], []))


if __name__ == "__main__":
    unittest.main()
