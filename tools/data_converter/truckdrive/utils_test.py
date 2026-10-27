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

"""Data-free unit tests for the TruckDrive converter utilities."""

import unittest

import numpy as np

from scipy.spatial.transform import Rotation

from tools.data_converter.truckdrive.utils import (
    AEVA_SENSOR_FRAMES,
    COARSE_CLASS_NAMES,
    LABEL_MAPPING,
    RADAR_SENSOR_FRAMES,
    TIME_OFFSET_US,
    TFTree,
    aeva_intensity,
    box_time_lag_us,
    box_to_bbox3_array,
    map_class,
    ncore_sensor_id,
    ns_to_us,
    parse_member_stem,
    parse_trajectory,
    pose_residuals,
    read_points,
    snake_case,
    trim_trajectory,
)


def _tf_entry(parent: str, child: str, t, q_xyzw):
    return {
        "header": {"frame_id": parent},
        "child_frame_id": child,
        "transform": {
            "translation": dict(zip("xyz", t)),
            "rotation": dict(zip("xyzw", q_xyzw)),
        },
    }


class TestTruckDriveUtils(unittest.TestCase):
    def test_parse_trajectory_header_variants(self):
        body = "0000 0.0 0 0 0 0 0 0 1\n0001 0.1 3.0 0.0 0.0 0 0 0 1\n"
        for header in (
            "# SYNC_KEY, TIMESTAMP, X, Y, Z, R_X, R_Y, R_Z, R_W\nrefined_gt_trajectory t_sec x y z qx qy qz qw\n",
            "SYNC_KEY, TIMESTAMP, X, Y, Z, R_X, R_Y, R_Z, R_W\n",
            "",
        ):
            keys, t_ns, T = parse_trajectory(header + body)
            np.testing.assert_array_equal(keys, [0, 1])
            np.testing.assert_array_equal(t_ns, [0, 100_000_000])
            np.testing.assert_allclose(T[1][:3, 3], [3.0, 0.0, 0.0])

    def test_trajectory_trimming(self):
        # 10 Hz truck at 30 m/s, gently curving; 2 cm jitter
        t = np.arange(170) * 0.1
        rng = np.random.default_rng(0)
        xyz = np.stack([30 * t, 0.2 * t**2, np.zeros_like(t)], axis=1) + rng.normal(0, 0.02, (170, 3))
        self.assertLess(pose_residuals(t, xyz).max(), 0.2)
        self.assertEqual(trim_trajectory(t, xyz, 0.5)[:2], (0, 170))
        # the first three poses 3 m off (as in many scenes) are trimmed, and the rest is clean
        start_off = xyz.copy()
        start_off[:3, 0] -= 3.0
        lo, hi, max_residual = trim_trajectory(t, start_off, 0.5)
        self.assertEqual((lo, hi), (3, 170))
        self.assertLess(max_residual, 0.2)
        # a 2 m glitch inside stays (and refuses the scene)
        inside = xyz.copy()
        inside[80:83, 1] += 2.0
        lo, hi, max_residual = trim_trajectory(t, inside, 0.5)
        self.assertEqual((lo, hi), (0, 170))
        self.assertGreater(max_residual, 0.5)

    def test_box_time_lag(self):
        # steady file lags (~28 ms, or ~-1.5 ms where cameras fire with the Aeva): the fixed 27.9 ms
        self.assertEqual(box_time_lag_us([27_800, 27_900, 28_000] * 20), 27_900)
        self.assertEqual(box_time_lag_us([-1_500, -1_400, -1_600] * 20 + [3_000]), 27_900)
        # batch 1: lags cycling through ~-6 / 11 / 27 ms -> their median
        self.assertEqual(box_time_lag_us([-6_000, 10_800, 27_500] * 20), 10_800)
        self.assertEqual(box_time_lag_us([]), 27_900)

    def test_trajectory_quaternion_is_xyzw(self):
        q = Rotation.from_euler("z", 0.3).as_quat()  # scipy: x y z w
        _, _, T = parse_trajectory(f"0 0.0 0 0 0 {q[0]} {q[1]} {q[2]} {q[3]}\n1 0.1 0 0 0 0 0 0 1\n")
        self.assertAlmostEqual(Rotation.from_matrix(T[0][:3, :3]).as_euler("xyz")[2], 0.3, places=9)

    def test_tf_tree_maps_child_to_parent(self):
        tf = TFTree(
            {
                "a": _tf_entry("cab", "velodyne", (0.0, 0.0, -1.9), Rotation.from_euler("x", np.pi).as_quat()),
                "b": _tf_entry("cab", "sensor", (2.0, 0.5, -2.0), (0, 0, 0, 1)),
            }
        )
        # the velodyne origin is at cab (0, 0, -1.9)
        np.testing.assert_allclose(tf.transform("velodyne", "cab")[:3, 3], [0, 0, -1.9], atol=1e-12)
        # sensor origin in the (y, z flipped) velodyne frame: 0.1 m above the velodyne origin
        p = tf.transform("sensor", "velodyne") @ np.array([0, 0, 0, 1.0])
        np.testing.assert_allclose(p[:3], [2.0, -0.5, 0.1], atol=1e-12)
        np.testing.assert_allclose(
            tf.transform("sensor", "velodyne") @ tf.transform("velodyne", "sensor"), np.eye(4), atol=1e-12
        )

    def test_names_and_time(self):
        self.assertEqual(parse_member_stem("aeva/joint_lidars/points/0042_4202330496.bin"), (42, 4202330496))
        self.assertEqual(ncore_sensor_id("camera_leopard_forward_center_medium"), "camera_forward_center_medium")
        self.assertEqual(ncore_sensor_id("radar_conti542_sideward_left"), "radar_sideward_left")
        self.assertEqual(ncore_sensor_id("lidar_aeva_forward_center_wide"), "lidar_aeva_forward_center_wide")
        self.assertEqual(int(ns_to_us(1_234_567)), 1_234 + TIME_OFFSET_US)
        self.assertEqual(len(set(AEVA_SENSOR_FRAMES.values())), 7)
        self.assertEqual(len(set(RADAR_SENSOR_FRAMES.values())), 8)

    def test_classes(self):
        self.assertEqual(snake_case("SemiTruck-Cab"), "semi_truck_cab")
        self.assertIsNone(map_class("Vehicle-EgoVehicle-Cab", "coarse", keep_ego=False))
        self.assertEqual(map_class("Vehicle-EgoVehicle-Trailer", "coarse", keep_ego=True), "ego_trailer")
        self.assertIsNone(map_class("DelineatorGroupDontCare", "coarse", keep_ego=False))
        self.assertIsNone(map_class("NotAClass", "coarse", keep_ego=False))
        for fine, coarse in LABEL_MAPPING.items():
            if coarse >= 0:
                self.assertEqual(map_class(fine, "coarse", False), COARSE_CLASS_NAMES[coarse])
                self.assertRegex(map_class(fine, "fine", False) or "", r"^[a-z0-9_]+$")

    def test_box_validity(self):
        box = {"x": 10.0, "y": -2.0, "z": 1.0, "l": 4.5, "w": 1.9, "h": 1.6, "yaw": 0.3}
        arr = box_to_bbox3_array(box)
        assert arr is not None
        np.testing.assert_allclose(arr, [10.0, -2.0, 1.0, 4.5, 1.9, 1.6, 0.0, 0.0, 0.3], rtol=1e-6)
        self.assertIsNone(box_to_bbox3_array({**box, "x": -1000}))
        self.assertIsNone(box_to_bbox3_array({**box, "l": "nan"}))
        self.assertIsNone(box_to_bbox3_array({**box, "x": 5000.0}))
        self.assertIsNone(box_to_bbox3_array({k: v for k, v in box.items() if k != "h"}))

    def test_points_and_intensity(self):
        data = np.arange(22, dtype=np.float64).tobytes()
        self.assertEqual(read_points(data, 11, np.float64).shape, (2, 11))
        with self.assertRaises(ValueError):
            read_points(data, 7, np.float64)
        i = aeva_intensity(np.array([0.0, 14.0, 1e4, 1e6]))
        self.assertTrue(np.all((i >= 0) & (i <= 1)))
        self.assertAlmostEqual(float(i[2]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
