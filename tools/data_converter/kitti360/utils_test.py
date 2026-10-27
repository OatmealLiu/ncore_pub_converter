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

"""Data-free unit tests for the KITTI-360 converter utilities."""

import itertools
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from scipy.spatial.transform import Rotation

from tools.data_converter.kitti360.utils import (
    DETECTION_LABELS,
    T_POSE_RIG,
    MeiCalibration,
    box_to_bbox3_array,
    class_id_from_name,
    crop_trajectory,
    decompose_box_transform,
    fit_opencv_fisheye_to_mei,
    parse_box,
    plausible_pose_mask,
)


def _box_xml(transform: np.ndarray, semantic_id: int = 13, instance_id: int = 7, timestamp: int = -1) -> ET.Element:
    data = " ".join(f"{v:.9e}" for v in transform.flatten())
    return ET.fromstring(
        f"""<object1>
          <index>1</index><label>car</label><semanticId>{semantic_id}</semanticId>
          <instanceId>{instance_id}</instanceId><timestamp>{timestamp}</timestamp><dynamic>0</dynamic>
          <transform type_id="opencv-matrix"><rows>4</rows><cols>4</cols><dt>f</dt><data>{data}</data></transform>
          <start_frame>10</start_frame><end_frame>20</end_frame>
        </object1>"""
    )


def _cube_vertices(M: np.ndarray) -> np.ndarray:
    template = np.array(list(itertools.product([-0.5, 0.5], repeat=3)))
    return template @ M[:3, :3].T + M[:3, 3]


class TestKitti360Utils(unittest.TestCase):
    def test_rig_axes(self):
        # pose frame (x fwd, y right, z down) -> rig (x fwd, y left, z up)
        np.testing.assert_allclose(T_POSE_RIG[:3, 1], [0, -1, 0])
        np.testing.assert_allclose(T_POSE_RIG[:3, 2], [0, 0, -1])
        self.assertAlmostEqual(np.linalg.det(T_POSE_RIG[:3, :3]), 1.0)

    def test_box_decomposition_reproduces_vertices(self):
        R = Rotation.from_euler("xyz", [0.02, -0.01, 1.2]).as_matrix()
        M = np.eye(4)
        M[:3, :3] = R @ np.diag([4.4, 1.9, 1.6])
        M[:3, 3] = [3000.0, 370.0, 128.0]
        box = parse_box(_box_xml(M), {})
        assert box is not None
        self.assertEqual(box.name, "car")
        self.assertEqual(box.global_id, 26 * 1000 + 7)
        self.assertEqual((box.start_frame, box.end_frame, box.frame), (10, 20, -1))
        np.testing.assert_allclose(box.dim, [4.4, 1.9, 1.6], atol=1e-6)
        np.testing.assert_allclose(box.centroid, [3000.0, 370.0, 128.0])
        # rebuilding the cube from (rotation, dim, centroid) gives the same vertex set
        M2 = np.eye(4)
        M2[:3, :3] = box.rotation @ np.diag(box.dim)
        M2[:3, 3] = box.centroid
        np.testing.assert_allclose(np.sort(_cube_vertices(M), axis=0), np.sort(_cube_vertices(M2), axis=0), atol=1e-6)

    def test_mirrored_transform_keeps_vertices_heading_and_up(self):
        R = Rotation.from_euler("z", 0.7).as_matrix()
        M = np.eye(4)
        M[:3, :3] = R @ np.diag([2.0, -1.0, 3.0])  # det < 0
        rotation, dim = decompose_box_transform(M)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)
        np.testing.assert_allclose(dim, [2.0, 1.0, 3.0], atol=1e-9)
        np.testing.assert_allclose(rotation[:, 0], R[:, 0], atol=1e-9)  # heading kept
        np.testing.assert_allclose(rotation[:, 2], R[:, 2], atol=1e-9)  # up kept
        M2 = np.eye(4)
        M2[:3, :3] = rotation @ np.diag(dim)
        np.testing.assert_allclose(np.sort(_cube_vertices(M), axis=0), np.sort(_cube_vertices(M2), axis=0), atol=1e-9)

    def test_bbox3_array(self):
        M = np.eye(4)
        M[:3, :3] = Rotation.from_euler("z", 0.5).as_matrix() @ np.diag([4.0, 2.0, 1.5])
        box = parse_box(_box_xml(M, timestamp=12), {})
        assert box is not None
        arr = box_to_bbox3_array(box)
        np.testing.assert_allclose(arr[3:6], [4.0, 2.0, 1.5], rtol=1e-6)
        self.assertAlmostEqual(float(arr[8]), 0.5, places=5)
        self.assertEqual(box.frame, 12)

    def test_non_detection_class_skipped(self):
        self.assertIsNone(parse_box(_box_xml(np.eye(4), semantic_id=11), {}))  # building

    def test_class_ids(self):
        self.assertEqual(len(DETECTION_LABELS), 19)
        self.assertEqual(class_id_from_name("traffic sign"), "traffic_sign")
        for name, _ in DETECTION_LABELS.values():
            self.assertRegex(class_id_from_name(name), r"^[a-z_]+$")

    def test_plausible_pose_mask(self):
        good = np.diag([1.0, -1.0, -1.0, 1.0])  # z down
        bad = np.eye(4)
        bad[:3, :3] = Rotation.from_euler("x", 75, degrees=True).as_matrix() @ good[:3, :3]
        np.testing.assert_array_equal(plausible_pose_mask(np.stack([good, bad])), [True, False])

    def test_crop_trajectory_interpolates_boundaries(self):
        ts = np.array([0, 100_000, 200_000, 300_000], dtype=np.uint64)
        T = np.tile(np.eye(4), (4, 1, 1))
        T[:, 0, 3] = [0.0, 1.0, 2.0, 3.0]
        T_c, ts_c = crop_trajectory(T, ts, 50_000, 250_000)
        np.testing.assert_array_equal(ts_c, [50_000, 100_000, 200_000, 250_000])
        np.testing.assert_allclose(T_c[:, 0, 3], [0.5, 1.0, 2.0, 2.5])
        # boundary outside the trajectory is left for extrapolation
        T_c, ts_c = crop_trajectory(T, ts, 50_000, 400_000)
        np.testing.assert_array_equal(ts_c, [50_000, 100_000, 200_000, 300_000])

    def test_fisheye_fit_matches_mei(self):
        # calibration/image_02.yaml of KITTI-360
        mei = MeiCalibration(
            width=1400,
            height=1400,
            xi=2.2134047507854890,
            k1=1.6798235660113681e-02,
            k2=1.6548773243373522,
            p1=4.2223943394772046e-04,
            p2=4.2462134260997584e-04,
            gamma1=1.3363220825849971e03,
            gamma2=1.3357883350012958e03,
            u0=7.1694323510126321e02,
            v0=7.0576498308221585e02,
        )
        fit = fit_opencv_fisheye_to_mei(mei)
        self.assertGreater(np.degrees(fit.max_angle), 110.0)  # covers the image corners
        self.assertLess(fit.max_residual_px, 0.5)
        # independent check of the projected radius at 80 deg
        theta = np.radians(80.0)
        k = fit.radial_coeffs.astype(np.float64)
        r_kb = fit.focal_length[0] * theta * (1 + k[0] * theta**2 + k[1] * theta**4 + k[2] * theta**6 + k[3] * theta**8)
        r_mei = mei.gamma1 * mei.radial_image_distance(np.array(theta))
        self.assertLess(abs(float(r_kb) - float(r_mei)), 0.5)


if __name__ == "__main__":
    unittest.main()
