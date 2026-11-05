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

"""Data-free unit tests for the CADC undistortion check."""

import unittest

import numpy as np

from scipy import ndimage

from tools.data_converter.cadc.check_undistortion import (
    VLP32C_ELEVATION_DEG,
    empty_scan,
    image_edge_distance,
    judge,
    lidar_edge_mask,
    project_plumb_bob,
    scan_points,
)


# camera_F (CAM00) of 2019_02_27
FX, FY, CX, CY = 653.956, 655.540, 653.221, 508.733
D = np.array([-0.211078, 0.101158, -0.000330, 0.000330, -0.023205])


def _ring(elevation_deg: float, azimuth_deg: np.ndarray, distance_m: np.ndarray):
    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    direction = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.full_like(az, np.sin(el))], axis=1)
    return direction, distance_m


class TestLidarEdges(unittest.TestCase):
    def test_lidar_edge_mask(self):
        az = np.arange(10.0, -10.0, -0.2)  # clockwise firing order
        r = np.full(len(az), 20.0)  # background wall
        pole = np.flatnonzero(np.abs(az) < 0.5)  # a pole at 8 m
        r[pole] = 8.0
        r[az < -5.0] = 10.0  # a wall corner: nearer wall from -5 deg on
        snow = 20
        r[snow] = 3.5  # an isolated return
        direction, distance = _ring(VLP32C_ELEVATION_DEG[20], az, r)
        edges = lidar_edge_mask(direction, distance)
        self.assertTrue(edges[pole[0]] and edges[pole[-1]])
        self.assertFalse(edges[pole[1:-1]].any())
        corner = int(np.flatnonzero(az < -5.0)[0])
        self.assertTrue(edges[corner])
        self.assertFalse(edges[snow])
        self.assertEqual(int(edges.sum()), 3)
        # smooth ground on the lowest ring: no edges
        ground_az = np.arange(60.0, -60.0, -0.2)
        el = np.radians(VLP32C_ELEVATION_DEG[0])
        ground_r = 1.93 / np.sin(-el) * (1 + 0.01 * np.sin(np.radians(ground_az)))
        direction, distance = _ring(VLP32C_ELEVATION_DEG[0], ground_az, ground_r)
        self.assertFalse(lidar_edge_mask(direction, distance).any())

    def test_image_edge_distance(self):
        image = np.zeros((64, 80), dtype=np.float32)
        image[:, 40:] = 100.0
        dist = image_edge_distance(image)
        row = dist[32]
        self.assertLessEqual(float(row[39:41].min()), 0.0)
        np.testing.assert_allclose(row[20:30], row[21:31] + 1.0, atol=1e-6)  # grows by 1 px per px left of the step
        np.testing.assert_allclose(row[51:61], row[50:60] + 1.0, atol=1e-6)
        self.assertTrue(np.isinf(image_edge_distance(np.full((32, 32), 7.0, dtype=np.float32))).all())


class TestAlphaScan(unittest.TestCase):
    def _scene(self, alpha_true: float, scale_true: float = 1.0):
        rng = np.random.default_rng(1)
        poles = []
        for _ in range(150):  # vertical poles spread over the image, many in the periphery
            z = rng.uniform(6.0, 15.0)
            x = rng.uniform(-1.05, 1.05) * z
            poles.append((x, z, rng.uniform(-0.8, 0.3) * z, rng.uniform(0.3, 0.75) * z))
        dense, sparse = [], []
        for x, z, y0, y1 in poles:
            y = np.linspace(y0, y1, 800)
            dense.append(np.stack([np.full_like(y, x), y, np.full_like(y, z)], axis=1))
            y = np.linspace(y0, y1, 25)
            sparse.append(np.stack([np.full_like(y, x), y, np.full_like(y, z)], axis=1))
        uv = project_plumb_bob(np.concatenate(dense), scale_true * FX, scale_true * FY, CX, CY, tuple(alpha_true * D))
        mask = np.zeros((1024, 1280), dtype=bool)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < 1280) & (uv[:, 1] >= 0) & (uv[:, 1] < 1024)
        mask[uv[inside, 1].astype(int), uv[inside, 0].astype(int)] = True
        dist = ndimage.distance_transform_edt(~mask).astype(np.float32)
        scan = empty_scan("camera_front")
        scan_points(scan, np.concatenate(sparse), dist, (FX, FY, CX, CY), D)
        return scan

    def test_alpha_scan_recovers_truth(self):
        undistorted = self._scene(0.0)
        self.assertGreaterEqual(undistorted.points_outer, 500)
        self.assertLessEqual(abs(undistorted.alpha_hat), 0.1)
        self.assertLessEqual(abs(undistorted.scale_hat - 1.0), 0.01)
        self.assertEqual(judge(undistorted), "UNDISTORTED")
        distorted = self._scene(1.0)
        self.assertLessEqual(abs(distorted.alpha_hat - 1.0), 0.1)
        self.assertEqual(judge(distorted), "DISTORTED")
        scaled = self._scene(0.0, 1.02)
        self.assertLessEqual(abs(scaled.scale_hat - 1.02), 0.01)
        pooled = undistorted + undistorted
        self.assertEqual(pooled.points_outer, 2 * undistorted.points_outer)
        self.assertEqual(judge(pooled), "UNDISTORTED")


if __name__ == "__main__":
    unittest.main()
