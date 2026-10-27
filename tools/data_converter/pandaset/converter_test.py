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

"""Integration tests for the PandaSet data converter (V4 format).

Requires the PANDASET_DIR environment variable pointing to a PandaSet root directory containing
sequence folders (``001``, ``002``, ...). Set PANDASET_SEQUENCE to choose the sequence (default: the
first one found).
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
from ncore.impl.data.types import IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.pandaset.converter import PandasetConverter4, PandasetConverter4Config
from tools.data_converter.pandaset.utils import (
    CAMERA_MAP,
    LIDAR_MAP,
    list_sequences,
    pose_from_json,
    read_camera_stream,
    read_json,
    read_pickle_gz,
)


@parameterized_class(
    ("store_type", "zarr_format"),
    [("itar", 2), ("directory", nodes.SUPPORTED_ZARR_FORMATS[-1])],
)
class TestPandasetConverter(unittest.TestCase):
    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    @classmethod
    def setUpClass(cls):
        cls.pandaset_dir = os.environ.get("PANDASET_DIR")
        if cls.pandaset_dir is None:
            raise unittest.SkipTest("PANDASET_DIR not set -- skipping PandaSet integration tests")
        sequences = list_sequences(UPath(cls.pandaset_dir))
        assert sequences, f"No PandaSet sequences found under {cls.pandaset_dir}"
        cls.sequence_id = os.environ.get("PANDASET_SEQUENCE", sequences[0])
        cls.seq_dir = UPath(cls.pandaset_dir) / cls.sequence_id

        cls._tempdir = tempfile.TemporaryDirectory(prefix="pandaset_test_")
        cls.output_dir = cls._tempdir.name

        config = PandasetConverter4Config(
            root_dir=cls.pandaset_dir,
            output_dir=cls.output_dir,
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
        )
        PandasetConverter4.convert(config)

        meta = UPath(cls.output_dir) / cls.sequence_id / f"{cls.sequence_id}.json"
        cls.reader = SequenceComponentGroupsReader([meta])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.T_world_world_global = cls.static[("world", "world_global")].astype(np.float64)

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def _rig_to_pandaset_world(self, timestamps_us: np.ndarray) -> np.ndarray:
        """rig -> PandaSet world poses at the given timestamps."""
        interp = PoseInterpolator(self.T_rig_world.astype(np.float64), self.pose_ts)
        return self.T_world_world_global @ interp.interpolate_to_timestamps(timestamps_us, dtype=np.float64)

    # --- Poses ----------------------------------------------------------------

    def test_poses(self):
        self.assertEqual(self.T_rig_world.shape[1:], (4, 4))
        self.assertGreaterEqual(len(self.pose_ts), 80)
        # anchored first real pose is identity
        deviations = np.linalg.norm(self.T_rig_world - np.eye(4, dtype=np.float32), axis=(1, 2))
        self.assertLess(deviations.min(), 1e-3)
        self.assertIn("gps_data", self.poses.get_generic_data_names())

    def test_rig_is_forward_left_up(self):
        """The rig x axis follows the direction of travel and z points up."""
        positions = self.T_rig_world[:, :3, 3]
        motion = positions[-1] - positions[0]
        if np.linalg.norm(motion) < 5.0:
            self.skipTest("sequence (nearly) stationary")
        x_axis = self.T_rig_world[len(self.T_rig_world) // 2][:3, 0]
        self.assertGreater(float(x_axis @ motion / np.linalg.norm(motion)), 0.9)
        self.assertGreater(float(self.T_rig_world[0][2, 2]), 0.99)

    # --- Cameras --------------------------------------------------------------

    def test_cameras(self):
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        self.assertEqual(set(cameras), set(CAMERA_MAP))
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for cam_id, reader in cameras.items():
            self.assertGreater(reader.frames_count, 0)
            params = intrinsics.get_camera_model_parameters(cam_id)
            self.assertIsInstance(params, IdealPinholeCameraModelParameters)
            self.assertEqual(cast(IdealPinholeCameraModelParameters, params).shutter_type, ShutterType.GLOBAL)

    def test_camera_poses_match_pandaset(self):
        """rig trajectory @ static extrinsic reproduces PandaSet's own camera world poses."""
        for cam_id, cam_name in CAMERA_MAP.items():
            stream = read_camera_stream(self.seq_dir, cam_name)
            inside = (stream.timestamps_us >= self.pose_ts[0]) & (stream.timestamps_us <= self.pose_ts[-1])
            T_world_cam = self._rig_to_pandaset_world(stream.timestamps_us[inside]) @ self.static[(cam_id, "rig")]
            dt = np.linalg.norm(T_world_cam[:, :3, 3] - stream.T_world_camera[inside][:, :3, 3], axis=1)
            R_err = Rotation.from_matrix(
                np.einsum("nji,njk->nik", T_world_cam[:, :3, :3], stream.T_world_camera[inside][:, :3, :3])
            )
            dR = np.degrees(np.linalg.norm(R_err.as_rotvec(), axis=1))
            self.assertLess(float(np.median(dt)), 0.05, f"{cam_id}: median position error {np.median(dt):.3f} m")
            self.assertLess(float(np.median(dR)), 0.5, f"{cam_id}: median rotation error {np.median(dR):.2f} deg")

    # --- Lidar ----------------------------------------------------------------

    def test_lidars_unit_norm(self):
        lidars = self.reader.open_component_readers(LidarSensorComponent.Reader)
        self.assertEqual(set(lidars), set(LIDAR_MAP))
        for lidar_id, reader in lidars.items():
            self.assertGreater(reader.frames_count, 70, lidar_id)
            ts = int(reader.frames_timestamps_us[0, 1])
            norms = np.linalg.norm(reader.get_frame_ray_bundle_data(ts, "direction"), axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    def test_lidar_rays_reproduce_pandaset_world_points(self):
        """Re-compensating the stored per-point sensor rays gives back PandaSet's world-frame points."""
        lidars = self.reader.open_component_readers(LidarSensorComponent.Reader)
        frame = 40
        df = read_pickle_gz(self.seq_dir / "lidar" / f"{frame:02d}.pkl.gz")
        for lidar_id, d in LIDAR_MAP.items():
            reader = lidars[lidar_id]
            keys = [int(t) for t in reader.frames_timestamps_us[:, 1]]
            ts = next(t for t in keys if reader.get_frame_generic_meta_data(t).get("pandaset_frame_index") == frame)
            direction = reader.get_frame_ray_bundle_data(ts, "direction").astype(np.float64)
            distance = reader.get_frame_ray_bundle_return_data(ts, "distance_m", 0).astype(np.float64)
            point_ts = reader.get_frame_ray_bundle_data(ts, "timestamp_us")
            xyz_sensor = direction * distance[:, None]
            T = self._rig_to_pandaset_world(point_ts) @ self.static[(lidar_id, "rig")].astype(np.float64)
            xyz_world = np.einsum("nij,nj->ni", T[:, :3, :3], xyz_sensor) + T[:, :3, 3]

            src = df[df["d"] == d][["x", "y", "z"]].to_numpy()
            self.assertEqual(len(src), len(xyz_world))  # no points dropped for PandaSet (min range ~0.6 m)
            err = np.linalg.norm(xyz_world - src, axis=1)
            self.assertLess(
                float(np.percentile(err, 99)), 0.01, f"{lidar_id}: p99 round-trip error {np.percentile(err, 99):.4f} m"
            )

    def test_lidar_semseg_aligned(self):
        if not (self.seq_dir / "annotations" / "semseg" / "classes.json").exists():
            self.skipTest("sequence without semseg")
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)["lidar_top"]
        ts = int(reader.frames_timestamps_us[0, 1])
        classes = reader.get_frame_generic_data(ts, "semantic_class")
        self.assertEqual(len(classes), reader.get_frame_ray_bundle_count(ts))
        self.assertIn("semantic_classes", reader.generic_meta_data)

    # --- Cuboids --------------------------------------------------------------

    def test_cuboids_contain_lidar_points(self):
        """Cars contain lidar points when the stored world_global cuboids meet the reconstructed rays."""
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        self.assertGreater(len(observations), 0)
        self.assertTrue(all(o.reference_frame_id == "world_global" for o in observations))

        frame = 40
        lidar_ts = int(np.rint(read_json(self.seq_dir / "lidar" / "timestamps.json")[frame] * 1e6))
        cars = [o for o in observations if o.timestamp_us == lidar_ts and o.class_id == "car"]
        self.assertGreater(len(cars), 0)

        # Many annotated parked cars are far away / occluded; judge the boxes on the ones near the ego.
        ego_xyz = self._rig_to_pandaset_world(np.array([lidar_ts], dtype=np.uint64))[0][:3, 3]
        cars = [o for o in cars if np.linalg.norm(o.bbox3.centroid[:2] - ego_xyz[:2]) < 30.0]
        if not cars:
            self.skipTest("no cars near the ego vehicle")

        df = read_pickle_gz(self.seq_dir / "lidar" / f"{frame:02d}.pkl.gz")
        xyz = df[df["d"] == 0][["x", "y", "z"]].to_numpy()
        boxes = np.stack([transform_bbox(o.bbox3.to_array().astype(np.float64), np.eye(4)) for o in cars])
        inside = is_within_3d_bboxes(xyz, boxes)
        occupied = int((inside.sum(axis=0) > 5).sum())
        self.assertGreater(occupied / len(cars), 0.7, f"only {occupied}/{len(cars)} near cars contain >5 points")

    def test_vehicle_pose_is_pandaset_pose(self):
        """The rig trajectory is PandaSet's lidar/poses.json (re-axed)."""
        lidar_ts = np.rint(np.array(read_json(self.seq_dir / "lidar" / "timestamps.json")) * 1e6).astype(np.uint64)
        T_ps = np.stack([pose_from_json(e) for e in read_json(self.seq_dir / "lidar" / "poses.json")])
        T = self._rig_to_pandaset_world(lidar_ts)
        np.testing.assert_allclose(T[:, :3, 3], T_ps[:, :3, 3], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
