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

"""Data-free unit tests for the aiMotive converter utilities."""

import unittest

import numpy as np

from scipy.spatial.transform import Rotation

from tools.data_converter.aimotive.utils import (
    AIMOTIVE_CATEGORY_MAP,
    FrameClock,
    assign_revolutions,
    box_to_bbox3_array,
    class_id_from_object_type,
    fit_kannala_brandt_to_mei,
    lidar_rotation_from_ypr,
    mei_distorted_radius,
    merge_lidar_windows,
    ns_to_us,
    orthonormalize,
    radar_targets_to_arrays,
    sensor_to_body,
)


class TestAimotiveUtils(unittest.TestCase):
    def test_class_ids(self):
        self.assertEqual(class_id_from_object_type("OTHER-OBJECT"), "other_object")
        self.assertEqual(class_id_from_object_type("CAR"), "car")
        self.assertEqual(class_id_from_object_type("BABY CARRIAGE"), "baby_carriage")  # unmapped fallback
        self.assertEqual(len(AIMOTIVE_CATEGORY_MAP), 14)
        for v in AIMOTIVE_CATEGORY_MAP.values():
            self.assertRegex(v, r"^[a-z0-9_]+$")

    def test_frame_clock_extrapolates_missing_ids(self):
        clock = FrameClock({"10": 1_000_000_000, "11": 1_066_666_667, "12": 1_133_333_333})
        self.assertEqual(clock(11), 1_066_666_667)
        self.assertAlmostEqual(clock(14), 1_133_333_333 + 2 * clock.period_ns, delta=1)
        self.assertAlmostEqual(clock(8), 1_000_000_000 - 2 * clock.period_ns, delta=1)
        np.testing.assert_array_equal(ns_to_us([1_066_666_667]), [1_066_666])

    def test_orthonormalize(self):
        T = np.eye(4)
        T[:3, :3] = np.round(Rotation.from_euler("xyz", [0.1, -0.2, 2.5]).as_matrix(), 5)
        R = orthonormalize(T)[:3, :3]
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=12)

    def test_lidar_rotation_from_ypr(self):
        # Pandar native frame (y forward) mounted rotated by 180 deg in yaw: sensor x -> body +y (left),
        # sensor y -> body -x (backward)
        R = lidar_rotation_from_ypr([180.0, 0.0, 0.0])
        np.testing.assert_allclose(R[:, 0], [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(R[:, 1], [-1, 0, 0], atol=1e-9)

    def test_sensor_to_body_prefers_rt(self):
        T_rt = np.eye(4)
        T_rt[:3, 3] = [1.0, 2.0, 3.0]
        T, source = sensor_to_body(
            {"RT_body_from_sensor": T_rt.tolist(), "yaw_pitch_roll_deg": [0, 0, 0], "pos_meter": [0, 0, 0]}
        )
        self.assertEqual(source, "rt")
        np.testing.assert_allclose(T, T_rt)
        T, source = sensor_to_body({"yaw_pitch_roll_deg": [90.0, 0.0, 0.0], "pos_meter": [1.0, 0.0, 1.7]})
        self.assertEqual(source, "yaw_pitch_roll")
        np.testing.assert_allclose(T[:3, 3], [1.0, 0.0, 1.7])

    def test_mei_to_kannala_brandt_fit(self):
        # side fisheye calibration of the aiMotive sample (Yoda)
        f, c, xi, dist = [575.2252, 501.2711], [641.945, 344.737], 1.0222, [0.03364, -0.08421, 0.0, 0.0, 0.0]
        fit = fit_kannala_brandt_to_mei(f, c, xi, dist, (1280, 704))
        self.assertLess(fit.max_residual_px, 1.0)
        self.assertLess(fit.median_residual_px, 0.2)
        self.assertLess(fit.fit_max_angle, np.radians(106.0))
        # same pixel radius at 60 deg (u direction)
        theta = np.radians(60.0)
        k = fit.radial_coeffs.astype(np.float64)
        r_kb = fit.focal_length[0] * theta * (1 + k[0] * theta**2 + k[1] * theta**4 + k[2] * theta**6 + k[3] * theta**8)
        r_mei = f[0] * mei_distorted_radius(np.array([theta]), xi, dist)[0]
        self.assertAlmostEqual(float(r_kb), float(r_mei), delta=0.2)

    def test_merge_lidar_windows_removes_overlap(self):
        t = np.arange(0, 100, dtype=np.int64)
        xyz = np.stack([t, t, t], axis=1)
        intensity = np.zeros(100, dtype=np.uint16)
        # three windows of 50 samples overlapping by 25; the boundary timestamp 49 carries two points
        w0 = (np.concatenate([xyz[:50], [[999, 0, 0]]]), np.concatenate([t[:50], [49]]), np.zeros(51, np.uint16))
        w1 = (np.concatenate([xyz[25:75], [[999, 0, 0]]]), np.concatenate([t[25:75], [49]]), np.zeros(51, np.uint16))
        w2 = (xyz[50:], t[50:], intensity[50:])
        stream = merge_lidar_windows([w0, w1, w2])
        self.assertEqual(stream.raw_point_count, 152)
        self.assertEqual(len(stream.timestamp_ns), 101)
        self.assertTrue(np.all(np.diff(stream.timestamp_ns) >= 0))
        np.testing.assert_allclose(stream.xyz_body[-1], [0.099, 0.099, 0.099])

    def test_assign_revolutions_clockwise(self):
        # 2.5 clockwise revolutions at 10 Hz, 4 points per firing time
        t = np.repeat(np.arange(0, 250_000_000, 100_000, dtype=np.int64), 4)
        az = -2 * np.pi * 10 * t / 1e9 + 0.3
        xyz = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=1) * 10.0
        rev = assign_revolutions(xyz, t, cut_azimuth_rad=np.pi)
        self.assertEqual(rev.max() + 1, 3)
        # revolutions change exactly where the azimuth passes the cut angle
        change = np.flatnonzero(np.diff(rev)) + 1
        np.testing.assert_allclose(np.cos(az[change]), -1.0, atol=0.01)
        # points of one firing time are never split
        for i in change:
            self.assertNotEqual(t[i], t[i - 1])

    def test_radar_targets(self):
        arrays = radar_targets_to_arrays(
            [
                {
                    "azimuth": np.pi / 2,
                    "elevation": 0.0,
                    "range": 10.0,
                    "speed": -3.0,
                    "rcs": 1.0,
                    "power": 120.0,
                    "noise": 100.0,
                }
            ]
        )
        np.testing.assert_allclose(arrays["direction"][0], [0, 1, 0], atol=1e-6)
        self.assertEqual(arrays["distance_m"][0], 10.0)
        self.assertEqual(arrays["radial_velocity_m_s"][0], -3.0)
        self.assertEqual(radar_targets_to_arrays([])["direction"].shape, (0, 3))

    def test_box_conversion(self):
        q = Rotation.from_euler("xyz", [0.05, -0.02, 1.2]).as_quat()  # x, y, z, w
        obj = {
            "BoundingBox3D Origin X": 1.0,
            "BoundingBox3D Origin Y": -2.0,
            "BoundingBox3D Origin Z": 0.7,
            "BoundingBox3D Extent X": 4.5,
            "BoundingBox3D Extent Y": 1.9,
            "BoundingBox3D Extent Z": 1.5,
            "BoundingBox3D Orientation Quat X": q[0],
            "BoundingBox3D Orientation Quat Y": q[1],
            "BoundingBox3D Orientation Quat Z": q[2],
            "BoundingBox3D Orientation Quat W": q[3],
        }
        bbox = box_to_bbox3_array(obj)
        np.testing.assert_allclose(bbox[:6], [1.0, -2.0, 0.7, 4.5, 1.9, 1.5], rtol=1e-6)
        np.testing.assert_allclose(bbox[6:], [0.05, -0.02, 1.2], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
