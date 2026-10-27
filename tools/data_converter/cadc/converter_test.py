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

"""Integration tests for the CADC data converter (V4 format).

Requires the CADC_DIR environment variable pointing to the CADC root that contains the date folders
(``<CADC_DIR>/<date>/{calib,<drive>}``). Set CADC_SEQUENCE (e.g. ``2019_02_27_0047``) to choose the drive
(default: the first one found).
"""

import os
import tempfile
import unittest

from typing import Literal, cast

import numpy as np

from parameterized import parameterized_class
from upath import UPath

from ncore.impl.common.transformations import MotionCompensator, is_within_3d_bboxes, transform_bbox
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
from tools.data_converter.cadc.converter import CadcConverter4, CadcConverter4Config
from tools.data_converter.cadc.utils import (
    CADC_CATEGORY_MAP,
    CAMERA_MAP,
    LIDAR_ID,
    list_sequences,
    read_annotations,
    read_lidar,
    read_timestamps_us,
    split_sequence_id,
)


# Expected optical-axis azimuth (deg, rig frame) per camera, from the CADC calibration.
EXPECTED_CAMERA_AZIMUTH_DEG = {
    "camera_front": 0.0,
    "camera_front_right": 0.0,
    "camera_right_front": -74.0,
    "camera_right_back": -117.0,
    "camera_back": -177.0,
    "camera_left_back": 123.0,
    "camera_left_front": 70.0,
    "camera_front_left": 1.0,
}


@parameterized_class(
    ("store_type", "zarr_format"),
    [("itar", 2), ("directory", nodes.SUPPORTED_ZARR_FORMATS[-1])],
)
class TestCadcConverter(unittest.TestCase):
    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    @classmethod
    def setUpClass(cls):
        cls.cadc_dir = os.environ.get("CADC_DIR")
        if cls.cadc_dir is None:
            raise unittest.SkipTest("CADC_DIR not set -- skipping CADC integration tests")
        sequences = list_sequences(UPath(cls.cadc_dir))
        assert sequences, f"No CADC drives found under {cls.cadc_dir}"
        cls.sequence_id = os.environ.get("CADC_SEQUENCE", sequences[0])
        date, drive = split_sequence_id(cls.sequence_id)
        cls.drive_dir = UPath(cls.cadc_dir) / date / drive

        cls._tempdir = tempfile.TemporaryDirectory(prefix="cadc_test_")
        config = CadcConverter4Config(
            root_dir=cls.cadc_dir,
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
        )
        CadcConverter4.convert(config)

        meta = UPath(cls._tempdir.name) / cls.sequence_id / f"{cls.sequence_id}.json"
        cls.reader = SequenceComponentGroupsReader([meta])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.lidar_ts = read_timestamps_us(cls.drive_dir / "labeled" / "lidar_points" / "timestamps.txt")

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    # --- Poses ----------------------------------------------------------------

    def test_poses(self):
        self.assertEqual(self.T_rig_world.shape[1:], (4, 4))
        self.assertGreaterEqual(len(self.pose_ts), len(self.lidar_ts))
        deviations = np.linalg.norm(self.T_rig_world - np.eye(4, dtype=np.float32), axis=(1, 2))
        self.assertLess(deviations.min(), 1e-3)
        self.assertIn(("world", "world_global"), self.static)
        self.assertIn("novatel_data", self.poses.get_generic_data_names())
        # rig z axis is up in the ENU-derived world
        self.assertGreater(float(np.median(self.T_rig_world[:, 2, 2])), 0.99)

    def test_rig_x_follows_travel(self):
        positions = self.T_rig_world[:, :3, 3]
        steps = np.diff(positions, axis=0)
        moving = np.linalg.norm(steps, axis=1) > 0.5
        if moving.sum() < 3:
            self.skipTest("drive (nearly) stationary")
        cosines = np.einsum("ni,ni->n", self.T_rig_world[:-1][moving, :3, 0], steps[moving]) / np.linalg.norm(
            steps[moving], axis=1
        )
        self.assertGreater(float(np.median(cosines)), 0.98)

    # --- Cameras --------------------------------------------------------------

    def test_cameras(self):
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        self.assertEqual(set(cameras), set(CAMERA_MAP))
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for cam_id, reader in cameras.items():
            self.assertEqual(reader.frames_count, len(self.lidar_ts), cam_id)
            params = intrinsics.get_camera_model_parameters(cam_id)
            self.assertIsInstance(params, IdealPinholeCameraModelParameters)
            params = cast(IdealPinholeCameraModelParameters, params)
            self.assertEqual(params.shutter_type, ShutterType.GLOBAL)
            np.testing.assert_array_equal(params.resolution, [1280, 1024])
            self.assertIn("cadc_plumb_bob_distortion", reader.generic_meta_data)

    def test_camera_extrinsics_sane(self):
        for cam_id, expected_az in EXPECTED_CAMERA_AZIMUTH_DEG.items():
            T = self.static[(cam_id, "rig")].astype(np.float64)
            optical_axis = T[:3, 2]
            az = np.degrees(np.arctan2(optical_axis[1], optical_axis[0]))
            err = abs((az - expected_az + 180.0) % 360.0 - 180.0)
            self.assertLess(err, 5.0, f"{cam_id}: optical axis azimuth {az:.1f} deg, expected ~{expected_az}")
            self.assertGreater(float(T[2, 3]), 1.0, f"{cam_id}: camera should sit > 1 m above the rig origin")
            self.assertLess(abs(float(optical_axis[2])), 0.2, f"{cam_id}: optical axis should be ~horizontal")

    # --- Lidar ----------------------------------------------------------------

    def test_lidar_frames_unit_norm(self):
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        self.assertEqual(reader.frames_count, len(self.lidar_ts))
        ts = int(reader.frames_timestamps_us[0, 1])
        norms = np.linalg.norm(reader.get_frame_ray_bundle_data(ts, "direction"), axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)
        start, end = (int(x) for x in reader.frames_timestamps_us[0])
        self.assertLess(end - start, 120_000)  # one ~100 ms sweep

    def test_lidar_rays_reproduce_source_points(self):
        """Re-compensating the stored raw rays to the frame timestamp gives back the CADC (compensated) points."""
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        compensator = MotionCompensator.from_sensor_rig(
            LIDAR_ID, self.static[(LIDAR_ID, "rig")], self.T_rig_world, self.pose_ts
        )
        for frame in (0, len(self.lidar_ts) // 2, len(self.lidar_ts) - 1):
            ts = int(reader.frames_timestamps_us[frame, 1])
            meta = reader.get_frame_generic_meta_data(ts)
            self.assertEqual(meta["cadc_frame_index"], frame)
            direction = reader.get_frame_ray_bundle_data(ts, "direction")
            distance = reader.get_frame_ray_bundle_return_data(ts, "distance_m", 0)
            point_ts = reader.get_frame_ray_bundle_data(ts, "timestamp_us")
            start, end = (int(x) for x in reader.frames_timestamps_us[frame])
            reference_ts = meta["reference_timestamp_us"]
            assert isinstance(reference_ts, int)
            res = compensator.motion_compensate_points(
                LIDAR_ID, direction * distance[:, None], point_ts, start, end, reference_timestamp_us=reference_ts
            )
            src = read_lidar(self.drive_dir / "labeled" / "lidar_points" / "data" / f"{frame:010d}.bin")[:, :3]
            self.assertEqual(len(src), len(direction))
            err = np.linalg.norm(res.xyz_e_reftime - src, axis=1)
            self.assertLess(
                float(np.percentile(err, 99)),
                0.01,
                f"frame {frame}: p99 round-trip error {np.percentile(err, 99):.4f} m",
            )

    # --- Cuboids --------------------------------------------------------------

    def test_cuboid_filter_and_track_ids(self):
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        ann = read_annotations(self.drive_dir / "3d_ann.json")
        expected = sum(
            1
            for fr in ann
            for c in fr["cuboids"]
            if (c.get("points_count") or 0) >= 1 and c["label"] in CADC_CATEGORY_MAP
        )
        self.assertEqual(len(observations), expected)
        self.assertTrue(all(o.track_id.startswith(f"{self.sequence_id}_") for o in observations))
        self.assertTrue(all(o.reference_frame_id == "rig" for o in observations))

    def test_near_cars_contain_lidar_points(self):
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        T_lidar_rig = self.static[(LIDAR_ID, "rig")].astype(np.float64)
        occupied, total = 0, 0
        for frame in range(0, len(self.lidar_ts), max(1, len(self.lidar_ts) // 5)):
            ts = int(self.lidar_ts[frame])
            cars = [
                o
                for o in observations
                if o.timestamp_us == ts and o.class_id == "car" and np.hypot(*o.bbox3.centroid[:2]) < 30.0
            ]
            if not cars:
                continue
            src = read_lidar(self.drive_dir / "labeled" / "lidar_points" / "data" / f"{frame:010d}.bin")[:, :3].astype(
                np.float64
            )
            xyz_rig = src @ T_lidar_rig[:3, :3].T + T_lidar_rig[:3, 3]
            boxes = np.stack([transform_bbox(o.bbox3.to_array().astype(np.float64), np.eye(4)) for o in cars])
            inside = is_within_3d_bboxes(xyz_rig, boxes)
            occupied += int((inside.sum(axis=0) > 5).sum())
            total += len(cars)
        if total == 0:
            self.skipTest("no near cars")
        self.assertGreater(occupied / total, 0.8, f"only {occupied}/{total} near cars contain > 5 points")


if __name__ == "__main__":
    unittest.main()
