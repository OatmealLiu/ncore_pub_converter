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

"""Data-free unit tests for the PandaSet converter utilities."""

import unittest

import numpy as np
import pandas as pd

from tools.data_converter.pandaset.utils import (
    CAMERA_FROM_MAIN_LIDAR,
    CAMERA_MAP,
    PANDASET_CATEGORY_MAP,
    T_POSE_RIG,
    estimate_T_pose_sensor,
    pandaset_box_to_bbox3_array,
    se3_from_xyz_qwxyz,
    seconds_to_us,
    select_cuboids,
)


class TestPandasetUtils(unittest.TestCase):
    def test_rig_axes(self):
        # rig x (forward) is PandaSet pose +y, rig y (left) is pose -x, z stays up
        np.testing.assert_allclose(T_POSE_RIG[:3, 0], [0, 1, 0])
        np.testing.assert_allclose(T_POSE_RIG[:3, 1], [-1, 0, 0])
        np.testing.assert_allclose(T_POSE_RIG[:3, 2], [0, 0, 1])
        self.assertAlmostEqual(np.linalg.det(T_POSE_RIG[:3, :3]), 1.0)

    def test_box_conversion_heading_and_dims(self):
        # A car 4.5 m long (dims.y) and 1.8 m wide (dims.x) with yaw 0 faces world +y
        row = {
            "position.x": 1.0,
            "position.y": 2.0,
            "position.z": 0.5,
            "dimensions.x": 1.8,
            "dimensions.y": 4.5,
            "dimensions.z": 1.5,
            "yaw": 0.0,
        }
        bbox = pandaset_box_to_bbox3_array(row)
        np.testing.assert_allclose(bbox[3:6], [4.5, 1.8, 1.5], rtol=1e-6)
        heading = np.array([np.cos(bbox[8]), np.sin(bbox[8])])
        np.testing.assert_allclose(heading, [0.0, 1.0], atol=1e-6)

    def test_box_rotation_wrapped(self):
        row = {
            "position.x": 0.0,
            "position.y": 0.0,
            "position.z": 0.0,
            "dimensions.x": 1.0,
            "dimensions.y": 2.0,
            "dimensions.z": 1.0,
            "yaw": 3.0,
        }
        self.assertTrue(-np.pi <= pandaset_box_to_bbox3_array(row)[8] <= np.pi)

    def test_calibration_rotations_are_proper(self):
        for name, e in CAMERA_FROM_MAIN_LIDAR.items():
            T = se3_from_xyz_qwxyz(*e)
            self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0, places=6, msg=name)
        self.assertEqual(set(CAMERA_FROM_MAIN_LIDAR), set(CAMERA_MAP.values()))

    def test_front_camera_looks_forward_from_main_lidar(self):
        # The main lidar frame is (x left, y back, z up); the front camera optical axis (+z) must point
        # along lidar -y (forward), its image y axis (+y, down) along lidar -z.
        T_cam_from_lidar = se3_from_xyz_qwxyz(*CAMERA_FROM_MAIN_LIDAR["front_camera"])
        R_lidar_from_cam = T_cam_from_lidar[:3, :3].T
        np.testing.assert_allclose(R_lidar_from_cam[:, 2], [0, -1, 0], atol=0.05)
        np.testing.assert_allclose(R_lidar_from_cam[:, 1], [0, 0, -1], atol=0.05)

    def test_seconds_to_us_rounds(self):
        np.testing.assert_array_equal(seconds_to_us([1557539924.4998106]), [1557539924499811])

    def test_select_cuboids_drops_gt_duplicates_only(self):
        df = pd.DataFrame(
            {
                "uuid": ["a", "b", "c", "d"],
                "cuboids.sensor_id": [0, 1, 1, -1],
                "cuboids.sibling_id": ["b", "a", "zzz", "-"],
            }
        )
        self.assertEqual(list(select_cuboids(df, True).uuid), ["a", "c", "d"])
        self.assertEqual(list(select_cuboids(df, False).uuid), ["a", "b", "c", "d"])

    def test_estimate_static_transform(self):
        ts = np.array([0, 100_000, 200_000], dtype=np.uint64)
        T_world_pose = np.stack([np.eye(4)] * 3)
        for i in range(3):
            T_world_pose[i][:3, 3] = [0.0, float(i), 0.0]
        T_pose_sensor = np.eye(4)
        T_pose_sensor[:3, 3] = [0.1, 0.8, 1.9]
        sensor_ts = np.array([50_000, 150_000, 250_000], dtype=np.uint64)  # last one is outside the range
        T_world_sensor = np.stack([np.eye(4)] * 3)
        for i, t in enumerate(sensor_ts):
            T_world_sensor[i] = np.eye(4)
            T_world_sensor[i][:3, 3] = [0.1, 0.8 + t / 100_000, 1.9]
        est = estimate_T_pose_sensor(T_world_pose, ts, T_world_sensor, sensor_ts)
        assert est is not None
        np.testing.assert_allclose(est, T_pose_sensor, atol=1e-9)

    def test_category_map_is_snake_case(self):
        for v in PANDASET_CATEGORY_MAP.values():
            self.assertRegex(v, r"^[a-z0-9_]+$")


if __name__ == "__main__":
    unittest.main()
