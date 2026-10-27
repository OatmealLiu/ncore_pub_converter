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

"""Integration tests for the KITTI-360 data converter (V4 format).

Requires the KITTI360_DIR environment variable pointing to the KITTI-360 root (the folder containing
``calibration``, ``data_2d_raw``, ``data_3d_raw``, ``data_poses`` and ``data_3d_bboxes``). Optional:
KITTI360_SEQUENCE (default: the first convertible sequence) and KITTI360_MAX_FRAMES (default 300).
"""

import os
import tempfile
import unittest

from typing import Literal, cast

import numpy as np

from parameterized import parameterized_class
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import PoseInterpolator, is_within_3d_bboxes, transform_bbox
from ncore.impl.data import nodes
from ncore.impl.data.types import IdealPinholeCameraModelParameters, OpenCVFisheyeCameraModelParameters, ShutterType
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.kitti360.converter import Kitti360Converter4, Kitti360Converter4Config
from tools.data_converter.kitti360.utils import (
    CAMERA_MAP,
    FISHEYE_CAMERA_MAP,
    LIDAR_ID,
    list_sequences,
    read_timestamps_us,
    rigid_from_values,
)


@parameterized_class(
    ("store_type", "zarr_format", "fisheye"),
    [("itar", 2, False), ("directory", nodes.SUPPORTED_ZARR_FORMATS[-1], True)],
)
class TestKitti360Converter(unittest.TestCase):
    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat
    fisheye: bool

    @classmethod
    def setUpClass(cls):
        cls.kitti360_dir = os.environ.get("KITTI360_DIR")
        if cls.kitti360_dir is None:
            raise unittest.SkipTest("KITTI360_DIR not set -- skipping KITTI-360 integration tests")
        sequences = list_sequences(UPath(cls.kitti360_dir))
        assert sequences, f"No convertible KITTI-360 sequences under {cls.kitti360_dir}"
        cls.sequence_id = os.environ.get("KITTI360_SEQUENCE", sequences[0])
        cls.max_frames = int(os.environ.get("KITTI360_MAX_FRAMES", "300"))
        cls.root = UPath(cls.kitti360_dir)

        cls._tempdir = tempfile.TemporaryDirectory(prefix="kitti360_test_")
        config = Kitti360Converter4Config(
            root_dir=cls.kitti360_dir,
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
            sequence_ids=(cls.sequence_id,),
            store_type=cls.store_type,
            zarr_format=cls.zarr_format,
            max_frames=cls.max_frames,
            fisheye=cls.fisheye,
        )
        Kitti360Converter4.convert(config)

        meta = UPath(cls._tempdir.name) / cls.sequence_id / f"{cls.sequence_id}.json"
        cls.reader = SequenceComponentGroupsReader([meta])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.T_world_world_global = cls.static[("world", "world_global")].astype(np.float64)
        cls.frame_ts_us = read_timestamps_us(
            cls.root / "data_3d_raw" / cls.sequence_id / "velodyne_points" / "timestamps.txt"
        )

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def _rig_to_kitti360_world(self, timestamps_us: np.ndarray) -> np.ndarray:
        interp = PoseInterpolator(self.T_rig_world.astype(np.float64), self.pose_ts)
        return self.T_world_world_global @ interp.interpolate_to_timestamps(timestamps_us, dtype=np.float64)

    def _lidar_world_points(self, frame_key: int) -> np.ndarray:
        """Stored Velodyne rays of one frame mapped to the KITTI-360 world with per-point poses."""
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        direction = reader.get_frame_ray_bundle_data(frame_key, "direction").astype(np.float64)
        distance = reader.get_frame_ray_bundle_return_data(frame_key, "distance_m", 0).astype(np.float64)
        ts = reader.get_frame_ray_bundle_data(frame_key, "timestamp_us")
        T = self._rig_to_kitti360_world(ts) @ self.static[(LIDAR_ID, "rig")].astype(np.float64)
        return np.einsum("nij,nj->ni", T[:, :3, :3], direction * distance[:, None]) + T[:, :3, 3]

    # --- Poses ----------------------------------------------------------------

    def test_poses(self):
        self.assertEqual(self.T_rig_world.shape[1:], (4, 4))
        deviations = np.linalg.norm(self.T_rig_world - np.eye(4, dtype=np.float32), axis=(1, 2))
        self.assertLess(deviations.min(), 1e-3)
        self.assertIn("oxts_data", self.poses.get_generic_data_names())

    def test_rig_is_forward_left_up(self):
        positions = self.T_rig_world[:, :3, 3].astype(np.float64)
        step = np.diff(positions, axis=0)
        moving = np.linalg.norm(step, axis=1) > 0.2
        if moving.sum() < 5:
            self.skipTest("segment (nearly) stationary")
        x_axes = self.T_rig_world[:-1][moving][:, :3, 0]
        cos = np.einsum("ni,ni->n", x_axes, step[moving]) / np.linalg.norm(step[moving], axis=1)
        self.assertGreater(float(np.median(cos)), 0.95)  # rig x follows the local direction of travel
        self.assertGreater(float(np.median(self.T_rig_world[:, 2, 2])), 0.98)  # rig z is up

    # --- Cameras --------------------------------------------------------------

    def test_cameras(self):
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        expected = set(CAMERA_MAP) | (set(FISHEYE_CAMERA_MAP) if self.fisheye else set())
        self.assertEqual(set(cameras), expected)
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for cam_id, reader in cameras.items():
            self.assertGreater(reader.frames_count, 0)
            params = intrinsics.get_camera_model_parameters(cam_id)
            if cam_id in CAMERA_MAP:
                self.assertIsInstance(params, IdealPinholeCameraModelParameters)
            else:
                self.assertIsInstance(params, OpenCVFisheyeCameraModelParameters)
                self.assertGreater(cast(OpenCVFisheyeCameraModelParameters, params).max_angle, np.radians(100.0))
                residual = reader.generic_meta_data["opencv_fisheye_fit_max_residual_px"]
                assert isinstance(residual, float)
                self.assertLess(residual, 0.5)
            self.assertEqual(params.shutter_type, ShutterType.GLOBAL)

    def test_stereo_baseline(self):
        left = self.static[("camera_stereo_left", "rig")]
        right = self.static[("camera_stereo_right", "rig")]
        baseline = right[:3, 3] - left[:3, 3]
        self.assertAlmostEqual(float(np.linalg.norm(baseline)), 0.59, delta=0.03)
        self.assertLess(float(baseline[1]), -0.5)  # right camera is to the right (rig -y)
        np.testing.assert_allclose(left[:3, :3], right[:3, :3], atol=1e-3)  # rectified: parallel axes

    def test_camera_pose_matches_kitti360_cam0_to_world(self):
        """rig trajectory @ rectified camera extrinsic reproduces KITTI-360's cam0_to_world.txt."""
        rows = np.loadtxt(str(self.root / "data_poses" / self.sequence_id / "cam0_to_world.txt"), ndmin=2)
        frames = rows[:, 0].astype(int)
        T_ref = np.stack([rigid_from_values(r[1:13].tolist()) for r in rows])
        ts = self.frame_ts_us[frames].astype(np.uint64)
        inside = (ts > self.pose_ts[0]) & (ts < self.pose_ts[-1])
        self.assertGreater(int(inside.sum()), 10)
        T = self._rig_to_kitti360_world(ts[inside]) @ self.static[("camera_stereo_left", "rig")].astype(np.float64)
        dt = np.linalg.norm(T[:, :3, 3] - T_ref[inside][:, :3, 3], axis=1)
        dR = np.degrees(
            np.linalg.norm(
                Rotation.from_matrix(np.einsum("nji,njk->nik", T[:, :3, :3], T_ref[inside][:, :3, :3])).as_rotvec(),
                axis=1,
            )
        )
        print(
            f"cam0_to_world consistency: max {np.max(dt) * 1000:.2f} mm / {np.max(dR):.4f} deg over {int(inside.sum())} frames"
        )
        self.assertLess(float(np.max(dt)), 0.01, f"max position error {np.max(dt):.4f} m")
        self.assertLess(float(np.max(dR)), 0.05, f"max rotation error {np.max(dR):.3f} deg")

    # --- Lidar ----------------------------------------------------------------

    def test_lidar_frames(self):
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        self.assertGreater(reader.frames_count, 10)
        ts = int(reader.frames_timestamps_us[0, 1])
        start, end = (int(v) for v in reader.get_frame_timestamps_us(ts))
        self.assertEqual(end - start, 100_000)
        norms = np.linalg.norm(reader.get_frame_ray_bundle_data(ts, "direction"), axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)
        point_ts = reader.get_frame_ray_bundle_data(ts, "timestamp_us").astype(np.int64)
        self.assertTrue(start <= point_ts.min() and point_ts.max() <= end)
        intensity = reader.get_frame_ray_bundle_return_data(ts, "intensity", 0)
        self.assertTrue(np.all((intensity >= 0) & (intensity <= 1)))

    # --- Cuboids --------------------------------------------------------------

    def test_cuboids_contain_lidar_points(self):
        """Near dynamic and static boxes (KITTI-360 world) contain the reconstructed lidar points."""
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        self.assertGreater(len(observations), 0)
        self.assertTrue(all(o.reference_frame_id == "world_global" for o in observations))

        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        keys = [int(k) for k in reader.frames_timestamps_us[:, 1]]
        ts_by_obs = {}
        for o in observations:
            ts_by_obs.setdefault(o.timestamp_us, []).append(o)

        centroids_by_track = {}
        for o in observations:
            centroids_by_track.setdefault(o.track_id, set()).add(o.bbox3.centroid)
        dynamic_tracks = {t for t, c in centroids_by_track.items() if len(c) > 1}

        checked = {"dynamic": [0, 0], "static": [0, 0]}  # [occupied, total]
        for key in keys[:: max(1, len(keys) // 40)]:
            frame_ts = key - 50_000  # lidar frame key is the end of the sweep; boxes use the frame timestamp
            obs = [
                o for o in ts_by_obs.get(frame_ts, []) if o.class_id in ("car", "truck", "person", "bicycle", "rider")
            ]
            if not obs:
                continue
            ego = self._rig_to_kitti360_world(np.array([frame_ts], dtype=np.uint64))[0][:3, 3]
            obs = [o for o in obs if np.linalg.norm(np.asarray(o.bbox3.centroid[:2]) - ego[:2]) < 25.0]
            if not obs:
                continue
            xyz = self._lidar_world_points(key)
            boxes = np.stack([transform_bbox(o.bbox3.to_array().astype(np.float64), np.eye(4)) for o in obs])
            occupied = is_within_3d_bboxes(xyz, boxes).sum(axis=0) > 10
            for o, occ in zip(obs, occupied):
                kind = "dynamic" if o.track_id in dynamic_tracks else "static"
                checked[kind][0] += int(occ)
                checked[kind][1] += 1
        print(f"near boxes with >10 lidar points [occupied, total]: {checked}")
        total = checked["dynamic"][1] + checked["static"][1]
        self.assertGreater(total, 20, f"too few near objects to check: {checked}")
        occupied = checked["dynamic"][0] + checked["static"][0]
        self.assertGreater(occupied / total, 0.7, f"near boxes with >10 lidar points: {checked}")


if __name__ == "__main__":
    unittest.main()
