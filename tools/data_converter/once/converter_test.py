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

"""Integration tests for the ONCE data converter (V4 format).

Requires the ONCE_DIR environment variable pointing to a ONCE root directory containing
``data/<sequence>/``. Set ONCE_SEQUENCE to choose the sequence (default: the first labeled one found); its
shortest clip (a part between recording holes, trimmed to its labelled frames) is converted.
"""

import os
import tempfile
import unittest

from typing import Any, Dict, Literal, cast

import numpy as np

from parameterized import parameterized_class
from upath import UPath

from ncore.impl.common.transformations import PoseInterpolator, is_within_3d_bboxes, transform_bbox
from ncore.impl.data import nodes
from ncore.impl.data.types import OpenCVPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.once.converter import MIN_LABELLED_SECONDS, OnceConverter4, OnceConverter4Config, once_clips
from tools.data_converter.once.utils import (
    CAMERA_MAP,
    HOLE_MIN_US,
    INTENSITY_LUT,
    LABELED_SEQUENCES,
    LIDAR_FOLDER,
    LIDAR_ID,
    SWEEP_DURATION_US,
    T_LIDAR_RIG,
    list_sequences,
    read_lidar_bin,
    read_sequence_json,
    sequence_dir,
)


@parameterized_class(
    ("store_type", "zarr_format"),
    [("itar", 2), ("directory", nodes.SUPPORTED_ZARR_FORMATS[-1])],
)
class TestOnceConverter(unittest.TestCase):
    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    @classmethod
    def setUpClass(cls):
        once_dir = os.environ.get("ONCE_DIR")
        if once_dir is None:
            raise unittest.SkipTest("ONCE_DIR not set -- skipping ONCE integration tests")
        cls.once_root = UPath(once_dir)
        sequences = [s for s in list_sequences(cls.once_root) if s in LABELED_SEQUENCES]
        assert sequences, f"No labeled ONCE sequences found under {once_dir}/data"
        cls.sequence_id = os.environ.get("ONCE_SEQUENCE", sequences[0])
        cls.seq_json = read_sequence_json(cls.once_root, cls.sequence_id)
        all_frames = sorted(cls.seq_json["frames"], key=lambda f: int(f["frame_id"]))
        clips = [
            c
            for c in once_clips(all_frames, cls.sequence_id, HOLE_MIN_US, trim_to_labels=True)
            if c.run is not None and c.run.reaches(MIN_LABELLED_SECONDS)
        ]
        assert clips, f"ONCE sequence {cls.sequence_id} has no clip with a labelled run of {MIN_LABELLED_SECONDS} s"
        clip = min(clips, key=lambda c: c.stop - c.start)
        cls.clip_id = clip.clip_id
        cls.frames = all_frames[clip.start : clip.stop]

        cls._tempdir = tempfile.TemporaryDirectory(prefix="once_test_")
        config = OnceConverter4Config(
            root_dir=once_dir,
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
            sequence_ids=(cls.clip_id,),
            store_type=cls.store_type,
            zarr_format=cls.zarr_format,
        )
        OnceConverter4.convert(config)

        meta = UPath(cls._tempdir.name) / cls.clip_id / f"{cls.clip_id}.json"
        cls.reader = SequenceComponentGroupsReader([meta])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.lidar = cls.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def _rig_world_at(self, timestamps_us: np.ndarray) -> np.ndarray:
        interp = PoseInterpolator(self.T_rig_world.astype(np.float64), self.pose_ts)
        return interp.interpolate_to_timestamps(np.asarray(timestamps_us), dtype=np.float64)

    def _lidar_frame_key(self, frame_id: str) -> int:
        for key in self.lidar.frames_timestamps_us[:, 1]:
            if self.lidar.get_frame_generic_meta_data(int(key)).get("once_frame_id") == frame_id:
                return int(key)
        raise KeyError(frame_id)

    # --- Clip -----------------------------------------------------------------

    def test_clip_is_labelled_and_without_holes(self):
        """The clip runs from a labelled frame to a labelled frame and has no recording hole inside."""
        self.assertTrue(self.frames[0].get("annos") and self.frames[-1].get("annos"))
        frame_ts = np.array([int(f["frame_id"]) * 1000 for f in self.frames], dtype=np.int64)
        self.assertLess(int(np.diff(frame_ts).max()), HOLE_MIN_US)
        window = cast(Dict[str, Any], self.reader.generic_meta_data["label_window"])
        self.assertEqual(window["label_instants"], sum(bool(f.get("annos")) for f in self.frames))
        self.assertEqual(self.reader.generic_meta_data["once_sequence"], self.sequence_id)
        interval = self.reader.sequence_timestamp_interval_us
        self.assertEqual((int(self.pose_ts[0]), int(self.pose_ts[-1])), (interval.start, interval.end))

    # --- Poses ----------------------------------------------------------------

    def test_poses(self):
        self.assertGreaterEqual(len(self.pose_ts), len(self.frames))
        deviations = np.linalg.norm(self.T_rig_world - np.eye(4, dtype=np.float32), axis=(1, 2))
        self.assertLess(deviations.min(), 1e-3)
        self.assertIn(("world", "world_global"), self.static)

    def test_rig_is_forward_left_up(self):
        positions = self.T_rig_world[:, :3, 3]
        steps = np.diff(positions, axis=0)
        moving = np.linalg.norm(steps, axis=1) > 1.0
        self.assertGreater(int(moving.sum()), 0)
        forward = self.T_rig_world[1:][moving][:, :3, 0]
        cos = np.sum(forward * steps[moving], axis=1) / np.linalg.norm(steps[moving], axis=1)
        self.assertGreater(float(np.median(cos)), 0.95)

    # --- Cameras --------------------------------------------------------------

    def test_cameras(self):
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        self.assertEqual(set(cameras), set(CAMERA_MAP))
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for cam_id, reader in cameras.items():
            self.assertEqual(reader.frames_count, len(self.frames), cam_id)
            params = intrinsics.get_camera_model_parameters(cam_id)
            self.assertIsInstance(params, OpenCVPinholeCameraModelParameters)
            params = cast(OpenCVPinholeCameraModelParameters, params)
            self.assertEqual(params.shutter_type, ShutterType.GLOBAL)
            distortion = self.seq_json["calib"][CAMERA_MAP[cam_id]]["distortion"]
            np.testing.assert_allclose(
                params.radial_coeffs[:3], [distortion[0], distortion[1], distortion[4]], rtol=1e-6
            )
            T_expected = T_LIDAR_RIG @ np.asarray(self.seq_json["calib"][CAMERA_MAP[cam_id]]["cam_to_velo"])
            np.testing.assert_allclose(self.static[(cam_id, "rig")], T_expected, atol=1e-5)

    def test_front_camera_exposed_at_frame_id(self):
        """frame_id is the sweep middle, and the front camera is triggered as the beam faces forward."""
        reader = self.reader.open_component_readers(CameraSensorComponent.Reader)["camera_front"]
        ts = reader.frames_timestamps_us[:, 1].astype(np.int64)
        frame_ts = np.array([int(f["frame_id"]) * 1000 for f in self.frames], dtype=np.int64)
        self.assertLess(int(np.max(np.abs(ts - frame_ts))), 2_000)

    # --- Lidar ----------------------------------------------------------------

    def test_lidar_reproduces_raw_sweep(self):
        """The stored rays are the raw sensor-frame points (no compensation) with LUT-coded intensity."""
        self.assertEqual(self.lidar.frames_count, len(self.frames))
        frame = self.frames[len(self.frames) // 2]
        key = self._lidar_frame_key(str(frame["frame_id"]))
        direction = self.lidar.get_frame_ray_bundle_data(key, "direction").astype(np.float64)
        distance = self.lidar.get_frame_ray_bundle_return_data(key, "distance_m", 0).astype(np.float64)
        intensity = self.lidar.get_frame_ray_bundle_return_data(key, "intensity", 0)
        np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-4)

        src = read_lidar_bin(sequence_dir(self.once_root, self.sequence_id) / LIDAR_FOLDER / f"{frame['frame_id']}.bin")
        self.assertEqual(len(src), len(direction))
        np.testing.assert_allclose(direction * distance[:, None], src[:, :3], atol=2e-3)
        code = np.rint(intensity * 254).astype(int)
        np.testing.assert_allclose(INTENSITY_LUT[code], src[:, 3], atol=1e-6)

    def test_lidar_point_times(self):
        key = int(self.lidar.frames_timestamps_us[0, 1])
        start, end = (int(v) for v in self.lidar.get_frame_timestamps_us(key))
        ts = self.lidar.get_frame_ray_bundle_data(key, "timestamp_us").astype(np.int64)
        self.assertTrue(np.all(np.diff(ts) >= 0), "per-point times must follow the firing order")
        self.assertEqual(int(ts.min()), start)
        self.assertEqual(int(ts.max()), end)
        self.assertGreater(end - start, 0.95 * SWEEP_DURATION_US)
        self.assertLess(end - start, SWEEP_DURATION_US)

    # --- Cuboids --------------------------------------------------------------

    def test_cuboids_contain_lidar_points(self):
        """Near boxes (placed via the rig pose at the beam time) contain the raw points (placed per point)."""
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        self.assertGreater(len(observations), 0)
        self.assertTrue(all(o.reference_frame_id == "rig" for o in observations))
        self.assertEqual(len({o.track_id for o in observations}), len(observations))

        frame = next(f for f in self.frames[len(self.frames) // 2 :] if f.get("annos"))
        prefix = f"{frame['frame_id']}_"
        boxes = [o for o in observations if o.track_id.startswith(prefix)]
        boxes = [o for o in boxes if np.linalg.norm(o.bbox3.centroid[:2]) < 30.0]
        if not boxes:
            self.skipTest("no near boxes in the test frame")

        key = self._lidar_frame_key(str(frame["frame_id"]))
        direction = self.lidar.get_frame_ray_bundle_data(key, "direction").astype(np.float64)
        distance = self.lidar.get_frame_ray_bundle_return_data(key, "distance_m", 0).astype(np.float64)
        point_ts = self.lidar.get_frame_ray_bundle_data(key, "timestamp_us")
        T_lidar_rig = self.static[(LIDAR_ID, "rig")].astype(np.float64)
        T = self._rig_world_at(point_ts) @ T_lidar_rig
        xyz_sensor = direction * distance[:, None]
        xyz_world = np.einsum("nij,nj->ni", T[:, :3, :3], xyz_sensor) + T[:, :3, 3]

        world_boxes = np.stack(
            [
                transform_bbox(
                    o.bbox3.to_array().astype(np.float64),
                    self._rig_world_at(np.array([o.reference_frame_timestamp_us]))[0],
                )
                for o in boxes
            ]
        )
        inside = is_within_3d_bboxes(xyz_world, world_boxes)
        occupied = int((inside.sum(axis=0) > 5).sum())
        self.assertGreater(occupied / len(boxes), 0.7, f"only {occupied}/{len(boxes)} near boxes contain >5 points")


if __name__ == "__main__":
    unittest.main()
