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

"""Data-free unit tests for the shared converter helpers."""

import json
import tempfile
import unittest

import numpy as np

from scipy.spatial.transform import Rotation

from ncore.impl.common.transformations import MotionCompensator
from tools.data_converter.converter_utils import (
    LabelRun,
    deskew_anchor_points,
    extend_pose_timeline,
    label_runs,
    label_window_meta,
    longest_label_run,
    points_to_rays,
    read_sequence_list,
    restrict_pose_timeline,
    select_sequence_ids,
    static_pose_mean,
    unique_increasing,
)


def _pose(yaw: float, x: float, y: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = [x, y, 0.0]
    return T


class TestExtendPoseTimeline(unittest.TestCase):
    def test_constant_velocity_extrapolation(self):
        # rig moving at 10 m/s along x, poses every 100 ms
        ts = np.array([1_000_000, 1_100_000, 1_200_000], dtype=np.uint64)
        T = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.0, 1.0, 0.0), _pose(0.0, 2.0, 0.0)]).astype(np.float32)

        T_ext, ts_ext = extend_pose_timeline(T, ts, 950_000, 1_250_000)

        self.assertEqual(int(ts_ext[0]), 950_000)
        self.assertEqual(int(ts_ext[-1]), 1_250_000)
        self.assertEqual(T_ext.dtype, np.float32)
        np.testing.assert_allclose(T_ext[0][:3, 3], [-0.5, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(T_ext[-1][:3, 3], [2.5, 0.0, 0.0], atol=1e-5)

    def test_rotation_is_scaled_with_time(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.1, 0.0, 0.0)])
        T_ext, _ = extend_pose_timeline(T, ts, 0, 150_000)
        yaw = Rotation.from_matrix(T_ext[-1][:3, :3]).as_euler("xyz")[2]
        self.assertAlmostEqual(yaw, 0.15, places=6)

    def test_no_extension_needed(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([np.eye(4), np.eye(4)])
        T_ext, ts_ext = extend_pose_timeline(T, ts, 0, 100_000)
        self.assertEqual(len(T_ext), 2)
        np.testing.assert_array_equal(ts_ext, ts)


class TestRestrictPoseTimeline(unittest.TestCase):
    def test_interpolates_boundaries_and_drops_outside_poses(self):
        # rig moving at 10 m/s along x while turning, poses every 100 ms
        ts = np.arange(0, 600_000, 100_000, dtype=np.uint64)
        T = np.stack([_pose(0.1 * i, float(i), 0.0) for i in range(len(ts))]).astype(np.float32)

        T_cut, ts_cut = restrict_pose_timeline(T, ts, 150_000, 349_999)

        np.testing.assert_array_equal(ts_cut, [150_000, 200_000, 300_000, 349_999])
        self.assertEqual(T_cut.dtype, np.float32)
        np.testing.assert_allclose(T_cut[0][:3, 3], [1.5, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(T_cut[-1][:3, 3], [3.49999, 0.0, 0.0], atol=1e-4)
        self.assertAlmostEqual(Rotation.from_matrix(T_cut[0][:3, :3]).as_euler("xyz")[2], 0.15, places=5)
        np.testing.assert_allclose(T_cut[1:3], T[2:4], atol=1e-6)

    def test_extrapolates_beyond_the_trajectory(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.0, 1.0, 0.0)])
        T_cut, ts_cut = restrict_pose_timeline(T, ts, 50_000, 150_000)
        np.testing.assert_array_equal(ts_cut, [50_000, 100_000, 150_000])
        np.testing.assert_allclose(T_cut[:, 0, 3], [0.5, 1.0, 1.5], atol=1e-9)


class TestLabelRuns(unittest.TestCase):
    def test_runs_split_at_missing_annotations(self):
        # 5 Hz annotations with one missing instant after 1.0 s and a long gap after 2.0 s
        ts = [0, 200_000, 400_000, 600_000, 800_000, 1_000_000, 1_400_000, 1_600_000, 1_800_000, 2_000_000, 5_000_000]
        runs = label_runs(ts)
        self.assertEqual(
            runs,
            [
                LabelRun(0, 1_000_000, 6, 200_000),
                LabelRun(1_400_000, 2_000_000, 4, 200_000),
                LabelRun(5_000_000, 5_000_000, 1, 200_000),
            ],
        )
        self.assertEqual(runs[0].duration_us, 1_200_000)
        # 6 instants at 5 Hz reach 1.2 s (also with jitter: 1.198 s), not 1.4 s (7 instants)
        self.assertTrue(runs[0].reaches(1.2))
        self.assertTrue(LabelRun(0, 998_000, 6, 200_000).reaches(1.2))
        self.assertFalse(runs[0].reaches(1.4))
        self.assertEqual(longest_label_run(ts), runs[0])
        # an explicit gap allowance keeps the missing instant inside the run
        self.assertEqual(label_runs(ts, max_gap_us=500_000)[0], LabelRun(0, 2_000_000, 10, 200_000))

    def test_degenerate_inputs(self):
        self.assertEqual(label_runs([]), [])
        self.assertIsNone(longest_label_run([]))
        single = longest_label_run([7, 7])
        self.assertEqual(single, LabelRun(7, 7, 1, 0))
        assert single is not None
        self.assertEqual(single.duration_us, 0)
        # equally long runs: the earliest wins
        self.assertEqual(longest_label_run([0, 100, 1_000, 1_100]), LabelRun(0, 100, 2, 100))

    def test_label_window_meta(self):
        meta = label_window_meta(LabelRun(1_000, 9_000, 5, 2_000), 0, 20_000, 3_000, 5.0, "longest_run", note="x")
        self.assertEqual(meta["labelled_s"], 0.01)
        self.assertEqual(meta["source_interval_us"], [0, 20_000])
        self.assertEqual(meta["max_label_gap_us"], 3_000)
        self.assertEqual(meta["note"], "x")
        json.dumps(meta)


class TestDeskewAnchorPoints(unittest.TestCase):
    def test_matches_motion_compensator_roundtrip(self):
        """De-skewed points re-compensated with NCore's MotionCompensator give back the anchor points."""
        ts = np.array([0, 100_000, 200_000], dtype=np.uint64)
        T_rig_world = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.05, 1.5, 0.1), _pose(0.1, 3.0, 0.3)]).astype(np.float32)
        T_sensor_rig = np.eye(4, dtype=np.float32)
        T_sensor_rig[:3, 3] = [0.8, 0.0, 1.9]
        T_sensor_rig[:3, :3] = Rotation.from_euler("z", np.pi).as_matrix()

        rng = np.random.default_rng(0)
        n = 500
        pt_ts = rng.integers(0, 200_000, size=n).astype(np.uint64)
        xyz_world = rng.uniform(-30, 30, size=(n, 3))

        xyz_sensor = deskew_anchor_points(xyz_world, pt_ts, T_rig_world, ts, T_sensor_rig)

        # compensate the per-point sensor-frame points to the sensor frame at t=200 ms, then to world
        mc = MotionCompensator.from_sensor_rig("lidar", T_sensor_rig, T_rig_world, ts)
        res = mc.motion_compensate_points("lidar", xyz_sensor.astype(np.float32), pt_ts, 0, 200_000)
        T_sensor_world_end = T_rig_world[-1].astype(np.float64) @ T_sensor_rig.astype(np.float64)
        xyz_back = (T_sensor_world_end[:3, :3] @ res.xyz_e_reftime.T).T + T_sensor_world_end[:3, 3]
        np.testing.assert_allclose(xyz_back, xyz_world, atol=5e-4)

    def test_rejects_out_of_range_timestamps(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([np.eye(4), np.eye(4)])
        with self.assertRaises(AssertionError):
            deskew_anchor_points(np.zeros((1, 3)), np.array([200_000], dtype=np.uint64), T, ts, np.eye(4))


class TestMisc(unittest.TestCase):
    def test_points_to_rays_filters_short_and_normalizes(self):
        xyz = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [3.0, 4.0, 0.0]])
        direction, distance, keep = points_to_rays(xyz, min_range_m=0.5)
        np.testing.assert_array_equal(keep, [False, False, True])
        np.testing.assert_allclose(distance, [5.0])
        np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-6)

    def test_sequence_list_and_selection(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("# header\n001\n\n002  # trailing comment\n")
        self.assertEqual(read_sequence_list(f.name), ["001", "002"])
        self.assertEqual(select_sequence_ids(["001", "002", "003"], None, f.name), ["001", "002"])
        self.assertEqual(select_sequence_ids(["001", "002"], ["002"], f.name), ["002"])
        self.assertEqual(select_sequence_ids(["001", "002"], None, None), ["001", "002"])
        with self.assertRaises(ValueError):
            select_sequence_ids(["001"], ["404"], None)

    def test_static_pose_mean_and_unique_increasing(self):
        T = np.stack([_pose(0.01, 1.0, 0.0), _pose(-0.01, 1.2, 0.0), _pose(0.0, 1.1, 0.0)])
        mean = static_pose_mean(T)
        np.testing.assert_allclose(mean[:3, 3], [1.1, 0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(Rotation.from_matrix(mean[:3, :3]).as_euler("xyz")[2], 0.0, places=6)
        np.testing.assert_array_equal(unique_increasing(np.array([5, 5, 6, 4, 7, 7])), [0, 2, 4])


if __name__ == "__main__":
    unittest.main()
