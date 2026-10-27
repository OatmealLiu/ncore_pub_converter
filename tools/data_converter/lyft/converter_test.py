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

"""Integration tests for the Lyft (perception, Kaggle release) data converter (V4 format).

Requires the LYFT_DIR environment variable pointing to a Lyft Kaggle root (``train_data/``,
``train_images/``, ``train_lidar/``). Set LYFT_SCENE to choose the scene (default: the first train
scene whose lidar files are present) and LYFT_SPLIT for the split (default ``train``).
"""

import os
import tempfile
import unittest

from typing import Literal, cast

import numpy as np

from parameterized import parameterized_class
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import MotionCompensator, PoseInterpolator, is_within_3d_bboxes, transform_bbox
from ncore.impl.data import nodes
from ncore.impl.data.types import IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.lyft.converter import MIN_RANGE_M, LyftConverter4, LyftConverter4Config
from tools.data_converter.lyft.utils import (
    CAMERA_MAP,
    LIDAR_MAP,
    POSE_MIN_SPACING_US,
    camera_time_correction_us,
    load_tables,
    read_lidar_points,
    resolve_sensor_file,
    round_us,
    se3_from_translation_wxyz,
)


@parameterized_class(
    ("store_type", "zarr_format"),
    [("itar", 2), ("directory", nodes.SUPPORTED_ZARR_FORMATS[-1])],
)
class TestLyftConverter(unittest.TestCase):
    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    @classmethod
    def setUpClass(cls):
        cls.lyft_dir = os.environ.get("LYFT_DIR")
        if cls.lyft_dir is None:
            raise unittest.SkipTest("LYFT_DIR not set -- skipping Lyft integration tests")
        cls.split = os.environ.get("LYFT_SPLIT", "train")
        cls.root = UPath(cls.lyft_dir)
        cls.tables = load_tables(str(cls.root / f"{cls.split}_data"))

        scene_name = os.environ.get("LYFT_SCENE")
        if scene_name is None:
            for scene in sorted(cls.tables.scenes.values(), key=lambda s: s["name"]):
                first = cls.tables.sample_data_by_sample[scene["first_sample_token"]][0]
                if resolve_sensor_file(cls.root, cls.split, first["filename"]).exists():
                    scene_name = scene["name"]
                    break
        assert scene_name is not None, "No scene with sensor files found"
        cls.scene_name = scene_name
        cls.scene = cls.tables.scene_by_name(scene_name)
        cls.vehicle = cls.tables.logs[cls.scene["log_token"]]["vehicle"]
        cls.samples = cls.tables.scene_samples(cls.scene)
        cls.rows = [sd for s in cls.samples for sd in cls.tables.sample_data_by_sample[s["token"]]]

        cls._tempdir = tempfile.TemporaryDirectory(prefix="lyft_test_")
        config = LyftConverter4Config(
            root_dir=cls.lyft_dir,
            output_dir=cls._tempdir.name,
            no_cameras=False,
            camera_ids=None,
            no_lidars=False,
            lidar_ids=None,
            no_radars=False,
            radar_ids=None,
            verbose=False,
            debug=False,
            debug_port=5678,
            split=cls.split,
            sequence_ids=(scene_name,),
            store_type=cls.store_type,
            zarr_format=cls.zarr_format,
        )
        LyftConverter4.convert(config)

        meta = UPath(cls._tempdir.name) / scene_name / f"{scene_name}.json"
        cls.reader = SequenceComponentGroupsReader([meta])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.T_world_world_global = cls.static[("world", "world_global")].astype(np.float64)

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def _rig_to_global(self, timestamps_us) -> np.ndarray:
        interp = PoseInterpolator(self.T_rig_world.astype(np.float64), self.pose_ts)
        return self.T_world_world_global @ interp.interpolate_to_timestamps(np.asarray(timestamps_us), dtype=np.float64)

    def _channel_rows(self, channel: str):
        return sorted([sd for sd in self.rows if self.tables.channel(sd) == channel], key=lambda sd: sd["timestamp"])

    # --- Poses ----------------------------------------------------------------

    def test_trajectory_reproduces_every_sample_data_ego_pose(self):
        """The stored trajectory interpolates the per-sample_data ego poses (lidars + cameras); poses thinned out
        for being within POSE_MIN_SPACING_US of a kept one differ from it by localization jitter only."""
        ts = np.array([round_us(sd["timestamp"]) for sd in self.rows], dtype=np.uint64)
        T_src = np.stack(
            [
                se3_from_translation_wxyz(
                    self.tables.ego_poses[sd["ego_pose_token"]]["translation"],
                    self.tables.ego_poses[sd["ego_pose_token"]]["rotation"],
                )
                for sd in self.rows
            ]
        )
        T = self._rig_to_global(ts)
        dt = np.linalg.norm(T[:, :3, 3] - T_src[:, :3, 3], axis=1)
        self.assertLess(float(np.percentile(dt, 99)), 0.01)
        # thinned-out (mostly camera) poses can sit off the kept lidar pose: > 5 cm for 9 rows over all 180 train
        # scenes, worst 31 cm
        self.assertLessEqual(int((dt > 0.05).sum()), 0.005 * len(dt))
        deviations = np.linalg.norm(self.T_rig_world - np.eye(4, dtype=np.float32), axis=(1, 2))
        self.assertLess(deviations.min(), 1e-3)
        # the stored poses are thinned (the first / last may be constant-velocity extensions to the interval)
        self.assertGreaterEqual(int(np.diff(self.pose_ts[1:-1].astype(np.int64)).min()), POSE_MIN_SPACING_US)

    # --- Cameras --------------------------------------------------------------

    def test_cameras(self):
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        present = {c for c, ch in CAMERA_MAP.items() if self._channel_rows(ch)}
        self.assertEqual(set(cameras), present)
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        correction = camera_time_correction_us(self.vehicle)
        for cam_id, reader in cameras.items():
            self.assertGreater(reader.frames_count, 100)
            params = intrinsics.get_camera_model_parameters(cam_id)
            self.assertIsInstance(params, IdealPinholeCameraModelParameters)
            self.assertEqual(cast(IdealPinholeCameraModelParameters, params).shutter_type, ShutterType.GLOBAL)
            self.assertEqual(reader.generic_meta_data["lyft_camera_time_correction_us"], correction)
            ts = int(reader.frames_timestamps_us[0, 1])
            frame_meta = reader.get_frame_generic_meta_data(ts)
            original = frame_meta["lyft_timestamp_us"]
            assert isinstance(original, int)
            self.assertEqual(frame_meta["lyft_camera_time_correction_us"], correction)
            self.assertEqual(ts, original + correction)

    def test_camera_extrinsics_reproduce_lyft_camera_poses(self):
        """rig pose at the source camera timestamp @ extrinsic == Lyft ego_pose @ calibrated_sensor."""
        for cam_id, channel in CAMERA_MAP.items():
            rows = self._channel_rows(channel)
            if not rows:
                continue
            sd = rows[len(rows) // 2]
            ego = self.tables.ego_poses[sd["ego_pose_token"]]
            cal = self.tables.calibrated_sensors[sd["calibrated_sensor_token"]]
            T_src = se3_from_translation_wxyz(ego["translation"], ego["rotation"]) @ se3_from_translation_wxyz(
                cal["translation"], cal["rotation"]
            )
            T = self._rig_to_global([round_us(sd["timestamp"])])[0] @ self.static[(cam_id, "rig")].astype(np.float64)
            self.assertLess(float(np.linalg.norm(T[:3, 3] - T_src[:3, 3])), 0.01, cam_id)
            dR = Rotation.from_matrix(T[:3, :3].T @ T_src[:3, :3]).magnitude()
            self.assertLess(float(np.degrees(dR)), 0.05, cam_id)

    # --- Lidar ----------------------------------------------------------------

    def test_lidar_rays_recompensate_to_source_points(self):
        """Re-compensating the stored rays to the sweep timestamp reproduces the source (compensated) points."""
        lidars = self.reader.open_component_readers(LidarSensorComponent.Reader)
        present = {lid for lid, ch in LIDAR_MAP.items() if self._channel_rows(ch)}
        self.assertEqual(set(lidars), present)
        for lidar_id, reader in lidars.items():
            self.assertIs(reader.generic_meta_data["intensity_valid"], False)
            rows = self._channel_rows(LIDAR_MAP[lidar_id])
            sd = rows[len(rows) // 2]
            ts = round_us(sd["timestamp"])
            start, end = (int(v) for v in reader.get_frame_timestamps_us(ts))
            self.assertEqual(end, ts)
            direction = reader.get_frame_ray_bundle_data(ts, "direction")
            np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-4)
            distance = reader.get_frame_ray_bundle_return_data(ts, "distance_m", 0)
            point_ts = reader.get_frame_ray_bundle_data(ts, "timestamp_us")
            self.assertTrue(start <= point_ts.min() and point_ts.max() <= end)

            mc = MotionCompensator.from_sensor_rig(
                lidar_id, self.static[(lidar_id, "rig")], self.T_rig_world, self.pose_ts
            )
            res = mc.motion_compensate_points(lidar_id, direction * distance[:, None], point_ts, start, end, ts)
            src = read_lidar_points(resolve_sensor_file(self.root, self.split, sd["filename"]))[:, :3]
            src = src[np.linalg.norm(src, axis=1) > MIN_RANGE_M]
            self.assertEqual(len(src), len(direction))
            err = np.linalg.norm(res.xyz_e_reftime - src, axis=1)
            self.assertLess(
                float(np.percentile(err, 99)), 0.01, f"{lidar_id}: p99 error {np.percentile(err, 99):.4f} m"
            )

    # --- Cuboids --------------------------------------------------------------

    def test_cuboids_contain_lidar_points(self):
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        self.assertGreater(len(observations), 0)
        self.assertTrue(all(o.reference_frame_id == "world_global" for o in observations))

        sd = self._channel_rows("LIDAR_TOP")[len(self.samples) // 2]
        ts = round_us(sd["timestamp"])
        T_ego = self._rig_to_global([ts])[0]
        cars = [
            o
            for o in observations
            if o.timestamp_us == ts
            and o.class_id == "car"
            and np.linalg.norm(np.array(o.bbox3.centroid[:2]) - T_ego[:2, 3]) < 30
        ]
        if not cars:
            self.skipTest("no cars near the ego vehicle")
        cal = self.tables.calibrated_sensors[sd["calibrated_sensor_token"]]
        T = T_ego @ se3_from_translation_wxyz(cal["translation"], cal["rotation"])
        src = read_lidar_points(resolve_sensor_file(self.root, self.split, sd["filename"]))[:, :3].astype(np.float64)
        xyz = src @ T[:3, :3].T + T[:3, 3]
        boxes = np.stack([transform_bbox(o.bbox3.to_array().astype(np.float64), np.eye(4)) for o in cars])
        occupied = int((is_within_3d_bboxes(xyz, boxes).sum(axis=0) > 5).sum())
        self.assertGreater(occupied / len(cars), 0.7, f"only {occupied}/{len(cars)} near cars contain >5 points")


if __name__ == "__main__":
    unittest.main()
