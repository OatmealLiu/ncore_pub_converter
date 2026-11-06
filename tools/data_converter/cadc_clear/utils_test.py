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

"""Data-free unit tests for the CADC-clear (CADC+ release) converter utilities."""

import io
import json
import tempfile
import unittest

import numpy as np

from PIL import Image
from scipy.spatial.transform import Rotation
from upath import UPath

from tools.data_converter.cadc.utils import CADC_CATEGORY_MAP, CAMERA_MAP
from tools.data_converter.cadc_clear.utils import (
    CAMERA_IDS,
    CATEGORY_MAP,
    GRID_CONVERGENCE_DEG,
    GRID_SCALE,
    box_world_to_rig_array,
    ego_pose_row,
    extrinsics_to_T,
    find_release,
    frame_period_us,
    grid_to_true_north,
    image_size,
    label_statistics,
    pose_to_T,
    sequence_id_of,
    source_version,
)


def _quat(R: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return {"qx": x, "qy": y, "qz": z, "qw": w}


class TestCadcClearUtils(unittest.TestCase):
    def test_ids_and_classes(self):
        self.assertEqual(sorted(CAMERA_IDS.values()), sorted(CAMERA_MAP))
        self.assertEqual(CAMERA_IDS["camera_F"], "camera_front")
        self.assertEqual(set(CATEGORY_MAP.values()), set(CADC_CATEGORY_MAP.values()))
        self.assertEqual(sequence_id_of("2018_03_05/0025"), "2018_03_05_0025")
        with self.assertRaises(ValueError):
            sequence_id_of("2018_03_05_0025")

    def test_find_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = UPath(tmp)
            for split in ("val", "train"):
                (root / split / "abc").mkdir(parents=True)
                (root / split / "abc" / "release.json").write_text("{}")
            with self.assertRaises(ValueError):
                find_release(root)  # two splits
            self.assertEqual(find_release(root, "val"), root / "val" / "abc")
            self.assertEqual(find_release(root / "val" / "abc"), root / "val" / "abc")

    def test_poses(self):
        R = Rotation.from_euler("xyz", [0.02, -0.01, 1.2]).as_matrix()
        pose = {"position": {"x": 1.0, "y": 2.0, "z": 3.0}, "heading": _quat(R)}
        T = pose_to_T(pose)
        np.testing.assert_allclose(T[:3, :3], R, atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], [1, 2, 3])
        self.assertEqual(len(ego_pose_row(pose)), 7)
        E = extrinsics_to_T({"translation": {"x": 0.5, "y": 0.0, "z": -0.6}, "rotation": _quat(R)})
        np.testing.assert_allclose(E[:3, :3], R, atol=1e-12)

    def test_grid_to_true_north(self):
        """Positions released as s * Rz(gamma) * true-north offsets about the first fix come back to true north;
        heights stay (round-3 review R3-2a)"""
        s = np.linspace(0.0, 1.0, 50)[:, None]
        north = [100.0, -40.0, 3.0] + s * [160.0, 120.0, 2.0] + np.sin(6 * s) * [0.0, 15.0, 0.0]  # a 200 m track
        g = np.radians(GRID_CONVERGENCE_DEG)
        R = np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]])
        grid = north.copy()
        grid[:, :2] = north[0, :2] + GRID_SCALE * (north[:, :2] - north[0, :2]) @ R.T
        self.assertGreater(float(np.linalg.norm(grid - north, axis=1).max()), 0.8)  # 5.4 mm per metre of track
        np.testing.assert_allclose(grid_to_true_north(grid, grid[0]), north, atol=1e-9)
        np.testing.assert_array_equal(grid_to_true_north(grid, grid[0])[:, 2], grid[:, 2])

    def test_box_world_to_rig(self):
        """A rig-frame box moved into the world with the ego pose comes back exactly, tilt included"""
        T_rig_lidar = np.eye(4)
        T_rig_lidar[:3, 3] = (1.0, 0.0, 1.9)
        T_world_lidar = np.eye(4)
        T_world_lidar[:3, :3] = Rotation.from_euler("xyz", [0.03, -0.02, 0.7]).as_matrix()
        T_world_lidar[:3, 3] = (100.0, -50.0, 2.0)
        R_rig_box = Rotation.from_euler("xyz", [0.0, 0.05, -0.4]).as_matrix()
        c_rig = np.array([12.0, -3.0, 0.8, 1.0])
        T_world_rig = T_world_lidar @ np.linalg.inv(T_rig_lidar)
        c_world = T_world_rig @ c_rig
        annotation = {
            "position": {"x": c_world[0], "y": c_world[1], "z": c_world[2]},
            "dimensions": {"x": 4.5, "y": 1.8, "z": 1.5},
            "rotation": _quat(T_world_rig[:3, :3] @ R_rig_box),
            "yaw": 0.0,  # ignored when the quaternion is present
        }
        box = box_world_to_rig_array(annotation, T_world_lidar, T_rig_lidar)
        np.testing.assert_allclose(box[:3], c_rig[:3], atol=1e-4)
        np.testing.assert_allclose(box[3:6], [4.5, 1.8, 1.5])
        np.testing.assert_allclose(Rotation.from_euler("xyz", box[6:9]).as_matrix(), R_rig_box, atol=1e-5)
        # snowy releases carry only a world yaw: an upright box in the world
        del annotation["rotation"]
        annotation["yaw"] = 0.3
        R = Rotation.from_euler("xyz", box_world_to_rig_array(annotation, T_world_lidar, T_rig_lidar)[6:9])
        np.testing.assert_allclose(
            T_world_rig[:3, :3] @ R.as_matrix(), Rotation.from_euler("z", 0.3).as_matrix(), atol=1e-5
        )

    def test_labels(self):
        frames = [
            {
                "annotations": [
                    {"track_id": 1, "category_id": 1, "is_keyframe": True, "attributes": {"processed": "corrected"}},
                    {
                        "track_id": 2,
                        "category_id": 99,
                        "is_keyframe": False,
                        "attributes": {"processed": "unprocessed"},
                    },
                ]
            },
            {"annotations": []},
        ]
        stats = label_statistics(frames, {1: "car", 99: "ufo"})
        self.assertEqual(stats["boxes"], 2)
        self.assertEqual(stats["keyframe_share"], 0.5)
        self.assertEqual(stats["processed"], {"corrected": 1, "unprocessed": 1})
        self.assertEqual(stats["unprocessed_track_ids"], [2])
        self.assertEqual(stats["unmapped"], {"ufo": 1})
        release = {"segments_dataset": "wiselab/public-cadc-clear-val", "release": "v1.0"}
        self.assertEqual(
            source_version(release, frames[0]["annotations"][1]),
            "wiselab/public-cadc-clear-val@v1.0:unprocessed:interpolated",
        )

    def test_image_size_and_period(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 48)).save(buffer, format="PNG")
        self.assertEqual(image_size(buffer.getvalue()), (64, 48))
        with self.assertRaises(ValueError):
            image_size(b"not a png at all, longer than 24 bytes")
        self.assertEqual(frame_period_us(np.array([0, 100_200, 200_100, 300_300])), 100_200)  # median step
        self.assertEqual(json.dumps(frame_period_us(np.array([0, 300_000]))), "300000")


if __name__ == "__main__":
    unittest.main()
