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

"""Data-free unit tests for the Lyft converter utilities."""

import json
import tempfile
import unittest

import numpy as np

from upath import UPath

from tools.data_converter.lyft.utils import (
    CAMERA_TIME_CORRECTION_US,
    LYFT_CATEGORY_MAP,
    camera_time_correction_us,
    load_tables,
    lyft_box_to_bbox3_array,
    read_lidar_points,
    resolve_sensor_file,
    round_us,
    se3_from_translation_wxyz,
    sweep_fraction,
    thin_pose_samples,
)


class TestLyftUtils(unittest.TestCase):
    def test_thin_pose_samples(self):
        # a lidar pose (priority 0) at 1000 us with camera poses 70 us before and 1500 us after it, a repeated
        # camera timestamp, and camera poses far enough apart to stay
        ts = [930, 1000, 2500, 18000, 18000, 34600]
        priorities = [1, 0, 1, 1, 1, 1]
        self.assertEqual(thin_pose_samples(ts, priorities, 2000), [1, 3, 5])
        # without a competing higher-priority sample, the earliest of a close pair is kept
        self.assertEqual(thin_pose_samples([0, 1500, 4000], [1, 1, 1], 2000), [0, 2])

    def test_box_size_order_and_heading(self):
        # yaw of 90 deg about z (w, x, y, z) and size [w, l, h]
        q = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
        bbox = lyft_box_to_bbox3_array([1.0, 2.0, 3.0], [1.9, 4.7, 1.6], q)
        np.testing.assert_allclose(bbox[:3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(bbox[3:6], [4.7, 1.9, 1.6], rtol=1e-6)
        np.testing.assert_allclose(bbox[6:], [0.0, 0.0, np.pi / 2], atol=1e-6)

    def test_se3_wxyz(self):
        T = se3_from_translation_wxyz([1, 2, 3], [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
        np.testing.assert_allclose(T[:3, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], [1, 2, 3])

    def test_sweep_fraction_beam_major_cw(self):
        # two beams, each a full clockwise revolution starting at azimuth 30 deg
        n = 360
        az = np.radians(30.0) - np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([np.cos(az), np.sin(az), np.zeros(n)], axis=1) * 10.0
        xyz = np.concatenate([ring, ring + [0, 0, -1.0]])
        frac, direction = sweep_fraction(xyz)
        self.assertEqual(direction, -1.0)
        np.testing.assert_allclose(frac[:n], np.arange(n) / n, atol=1e-6)
        np.testing.assert_allclose(frac[n:], np.arange(n) / n, atol=1e-6)

    def test_sweep_fraction_ccw(self):
        az = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        xyz = np.stack([np.cos(az), np.sin(az), np.zeros(100)], axis=1)
        frac, direction = sweep_fraction(xyz)
        self.assertEqual(direction, 1.0)
        self.assertTrue(np.all(np.diff(frac) > 0))

    def test_round_us(self):
        self.assertEqual(round_us(1549920983701948.25), 1549920983701948)
        self.assertEqual(round_us(1549920983701948.75), 1549920983701949)

    def test_camera_time_correction(self):
        # measured per vehicle (survey of 82 train scenes): a101 / a102 -40 ms, the 10 other train vehicles 0 ms
        self.assertEqual(camera_time_correction_us("a101"), -40_000)
        self.assertEqual(camera_time_correction_us("a102"), -40_000)
        train_vehicles = {
            "a004",
            "a005",
            "a006",
            "a007",
            "a008",
            "a009",
            "a011",
            "a012",
            "a015",
            "a017",
            "a101",
            "a102",
        }
        self.assertEqual(set(CAMERA_TIME_CORRECTION_US), train_vehicles)
        for vehicle in train_vehicles - {"a101", "a102"}:
            self.assertEqual(camera_time_correction_us(vehicle), 0)
        self.assertEqual(camera_time_correction_us("a010"), 0)  # unmeasured (test-only) host
        self.assertEqual(camera_time_correction_us(None), 0)

    def test_category_map_is_snake_case(self):
        self.assertEqual(len(LYFT_CATEGORY_MAP), 9)
        for v in LYFT_CATEGORY_MAP.values():
            self.assertRegex(v, r"^[a-z0-9_]+$")

    def test_read_truncated_lidar_and_resolve_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = UPath(tmp)
            (root / "train_lidar").mkdir()
            np.arange(12, dtype=np.float32).tofile(str(root / "train_lidar" / "x.bin"))  # 2 points + 2 extra values
            path = resolve_sensor_file(root, "train", "lidar/x.bin")
            self.assertEqual(path, root / "train_lidar" / "x.bin")
            self.assertEqual(read_lidar_points(path).shape, (2, 5))
            # devkit layout fallback
            self.assertEqual(resolve_sensor_file(root, "train", "images/y.jpeg"), root / "images" / "y.jpeg")

    def test_load_tables_indexes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = UPath(tmp)
            tables = {
                "scene": [{"token": "sc", "name": "scene-a", "first_sample_token": "s0", "log_token": "lg"}],
                "sample": [
                    {"token": "s0", "next": "s1", "prev": "", "timestamp": 1.0, "scene_token": "sc"},
                    {"token": "s1", "next": "", "prev": "s0", "timestamp": 2.0, "scene_token": "sc"},
                ],
                "sample_data": [
                    {"token": "d0", "sample_token": "s0", "calibrated_sensor_token": "c0"},
                    {"token": "d1", "sample_token": "s1", "calibrated_sensor_token": "c0"},
                ],
                "calibrated_sensor": [{"token": "c0", "sensor_token": "se"}],
                "sensor": [{"token": "se", "channel": "LIDAR_TOP"}],
                "sample_annotation": [{"token": "a0", "sample_token": "s1"}],
            }
            for name, rows in tables.items():
                (d / f"{name}.json").write_text(json.dumps(rows))
            t = load_tables(str(d))
            scene = t.scene_by_name("scene-a")
            self.assertEqual([s["token"] for s in t.scene_samples(scene)], ["s0", "s1"])
            self.assertEqual(t.channel(t.sample_data["d0"]), "LIDAR_TOP")
            self.assertEqual(len(t.annotations_by_sample["s1"]), 1)
            self.assertEqual(len(t.sample_data_by_sample["s0"]), 1)


if __name__ == "__main__":
    unittest.main()
