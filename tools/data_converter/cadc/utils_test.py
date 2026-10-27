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

"""Data-free unit tests for the CADC converter utilities."""

import unittest

import numpy as np

from tools.data_converter.cadc.utils import (
    CADC_CATEGORY_MAP,
    CAMERA_MAP,
    cadc_box_to_bbox3_array,
    load_cadc_yaml,
    novatel_attitude_matrix,
    novatel_to_T_enu_imu,
    parse_timestamp_us,
    split_sequence_id,
    sweep_point_times_us,
)


class TestCadcUtils(unittest.TestCase):
    def test_yaml_quirks(self):
        text = "%YAML 1.0\n---\n{\n  T_A_B: [[1.0,0.0,0.0,1.5],\n    [0.0,1.0,0.0,0.0],\n    [0.0,0.0,1.0,2.0],\n    [0.0,0.0,0.0,1.0,]],\n}\n"
        d = load_cadc_yaml(text)
        T = np.asarray(d["T_A_B"])
        self.assertEqual(T.shape, (4, 4))
        self.assertEqual(T[0, 3], 1.5)

    def test_timestamp_parsing(self):
        self.assertEqual(parse_timestamp_us("1970-01-01 00:00:01.000000500"), 1_000_001)
        self.assertEqual(parse_timestamp_us("1970-01-01 00:00:00.699970000"), 699_970)
        a = parse_timestamp_us("2018-03-07 10:49:02.699970000")
        b = parse_timestamp_us("2018-03-07 10:49:02.999896000")
        self.assertEqual(b - a, 299_926)

    def test_sequence_id(self):
        self.assertEqual(split_sequence_id("2019_02_27_0033"), ("2019_02_27", "0033"))
        with self.assertRaises(ValueError):
            split_sequence_id("2019_02_27/0033")

    def test_novatel_attitude_axes(self):
        # azimuth 0 -> body y (forward) points north, x (right) east; azimuth 90 -> forward points east
        R0 = novatel_attitude_matrix(0.0, 0.0, 0.0)
        np.testing.assert_allclose(R0[:, 1], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(R0[:, 0], [1, 0, 0], atol=1e-12)
        R90 = novatel_attitude_matrix(0.0, 0.0, 90.0)
        np.testing.assert_allclose(R90[:, 1], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(R90[:, 0], [0, -1, 0], atol=1e-12)
        # positive pitch raises the nose (forward axis gets +up)
        self.assertGreater(novatel_attitude_matrix(0.0, 5.0, 0.0)[2, 1], 0.0)

    def test_novatel_enu_positions(self):
        rows = np.zeros((3, 15))
        rows[:, 0] = [43.5, 43.5 + 1e-3, 43.5]  # lat
        rows[:, 1] = [-80.5, -80.5, -80.5 + 1e-3]  # lon
        rows[:, 2] = [300.0, 300.0, 310.0]  # MSL altitude
        rows[:, 3] = -36.0  # undulation
        T, origin = novatel_to_T_enu_imu(rows)
        np.testing.assert_allclose(T[0, :3, 3], 0.0, atol=1e-6)
        self.assertAlmostEqual(origin[2], 264.0)
        self.assertAlmostEqual(T[1, 1, 3], 111.1, delta=0.5)  # ~111 m north per 0.001 deg latitude
        self.assertAlmostEqual(T[1, 0, 3], 0.0, delta=0.01)
        self.assertAlmostEqual(T[2, 0, 3], 80.7, delta=0.5)  # ~80.7 m east per 0.001 deg longitude at 43.5 N
        self.assertAlmostEqual(T[2, 2, 3], 10.0, delta=0.05)

    def test_sweep_point_times_forward_at_reference(self):
        # synthetic clockwise sweep starting behind-left (az 176 deg), 0.2 deg firing columns of 32 lasers
        az = np.radians(176.0 - np.repeat(np.arange(0.0, 359.0, 0.2), 32))
        xyz = np.stack([10 * np.cos(az), 10 * np.sin(az), np.zeros_like(az)], axis=1)
        t = sweep_point_times_us(xyz, 1_000_000).astype(np.int64)
        self.assertTrue(np.all(np.diff(t) >= 0))
        forward = np.argmin(np.abs(np.degrees(np.angle(np.exp(1j * az)))))
        self.assertLess(abs(int(t[forward]) - 1_000_000), 100)
        self.assertAlmostEqual((t[-1] - t[0]) / 1000.0, 99.7, delta=0.15)
        # a sweep starting behind-right (az -158 deg) is forward-facing ~56 % into the sweep
        az2 = np.radians(-158.0 - np.repeat(np.arange(0.0, 359.0, 0.2), 32))
        xyz2 = np.stack([10 * np.cos(az2), 10 * np.sin(az2), np.zeros_like(az2)], axis=1)
        t2 = sweep_point_times_us(xyz2, 0).astype(np.int64)
        self.assertAlmostEqual(-t2[0] / 1000.0, 56.1, delta=0.2)

    def test_box_conversion(self):
        cuboid = {
            "position": {"x": 1.0, "y": -3.0, "z": -1.5},
            "dimensions": {"x": 1.85, "y": 4.8, "z": 1.6},
            "yaw": 0.3,
        }
        T = np.eye(4)
        T[:3, 3] = [1.0, 0.0, 1.9]
        bbox = cadc_box_to_bbox3_array(cuboid, T)
        np.testing.assert_allclose(bbox[:3], [2.0, -3.0, 0.4], atol=1e-6)
        np.testing.assert_allclose(bbox[3:6], [4.8, 1.85, 1.6], atol=1e-6)  # length first
        self.assertAlmostEqual(float(bbox[8]), 0.3, places=6)

    def test_maps(self):
        self.assertEqual(len(CAMERA_MAP), 8)
        self.assertEqual(sorted(i for i, _ in CAMERA_MAP.values()), [f"{i:02d}" for i in range(8)])
        for v in CADC_CATEGORY_MAP.values():
            self.assertRegex(v, r"^[a-z0-9_]+$")


if __name__ == "__main__":
    unittest.main()
