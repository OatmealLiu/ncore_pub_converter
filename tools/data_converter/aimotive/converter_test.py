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

"""Integration tests for the aiMotive Multimodal Dataset converter (V4 format).

Requires the AIMOTIVE_DIR environment variable pointing to an aiMotive dataset root organised as
``{AIMOTIVE_DIR}/{split}/{category}/{clip}``. Set AIMOTIVE_SEQUENCE to choose the clip (default: the first
valid clip found).
"""

import os
import tempfile
import unittest

from typing import Any, Dict, Literal, cast

import numpy as np

from parameterized import parameterized_class
from scipy.spatial import KDTree
from upath import UPath

from ncore.impl.common.transformations import PoseInterpolator, is_within_3d_bboxes, transform_bbox
from ncore.impl.data import nodes
from ncore.impl.data.types import OpenCVFisheyeCameraModelParameters, OpenCVPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    RadarSensorComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.aimotive.converter import AimotiveConverter4, AimotiveConverter4Config
from tools.data_converter.aimotive.utils import (
    CAMERA_MAP,
    LIDAR_ID,
    RADAR_MAP,
    FrameClock,
    find_clips,
    is_valid_clip,
    list_frame_files,
    merge_lidar_windows,
    read_ego_poses,
    read_json,
    read_laz_window,
    sensor_to_body,
)


@parameterized_class(
    ("store_type", "zarr_format"),
    [("itar", 2), ("directory", nodes.SUPPORTED_ZARR_FORMATS[-1])],
)
class TestAimotiveConverter(unittest.TestCase):
    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    @classmethod
    def setUpClass(cls):
        cls.aimotive_dir = os.environ.get("AIMOTIVE_DIR")
        if cls.aimotive_dir is None:
            raise unittest.SkipTest("AIMOTIVE_DIR not set -- skipping aiMotive integration tests")
        clips = find_clips(UPath(cls.aimotive_dir))
        valid = [name for name, clip_dir in clips.items() if is_valid_clip(clip_dir)]
        assert valid, f"No valid aiMotive clips found under {cls.aimotive_dir}"
        cls.sequence_id = os.environ.get("AIMOTIVE_SEQUENCE", valid[0])
        cls.clip_dir = clips[cls.sequence_id]
        cls.calibration = read_json(cls.clip_dir / "sensor" / "calibration" / "calibration.json")
        cls.clock = FrameClock(read_json(cls.clip_dir / "sensor" / "camera" / "sync_frame2host.json"))

        cls._tempdir = tempfile.TemporaryDirectory(prefix="aimotive_test_")
        config = AimotiveConverter4Config(
            root_dir=cls.aimotive_dir,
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
            trim_to_labels=False,  # the whole clip, to compare against all source frames
        )
        AimotiveConverter4.convert(config)

        meta = UPath(cls._tempdir.name) / cls.sequence_id / f"{cls.sequence_id}.json"
        cls.reader = SequenceComponentGroupsReader([meta])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.interp = PoseInterpolator(cls.T_rig_world.astype(np.float64), cls.pose_ts)

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    # --- Poses ----------------------------------------------------------------

    def test_poses_reproduce_ecef_egomotion(self):
        """rig -> world -> world_global reproduces the source body -> ECEF poses at camera frame times."""
        T_world_ecef = self.static[("world", "world_global")].astype(np.float64)
        self.assertGreater(float(np.linalg.norm(T_world_ecef[:3, 3])), 6.3e6)  # ECEF anchor
        ego = read_ego_poses(read_json(self.clip_dir / "sensor" / "gnssins" / "egomotion.json"))
        frame_ids = sorted(
            list_frame_files(self.clip_dir / "sensor" / "camera" / CAMERA_MAP["camera_front_stereo_left"])
        )
        ts = np.array([self.clock(f) // 1000 for f in frame_ids], dtype=np.uint64)
        T = T_world_ecef @ self.interp.interpolate_to_timestamps(ts, dtype=np.float64)
        T_src = np.stack([ego[f] for f in frame_ids])
        self.assertLess(float(np.max(np.linalg.norm(T[:, :3, 3] - T_src[:, :3, 3], axis=1))), 0.01)

    def test_rig_follows_travel_direction(self):
        motion = self.T_rig_world[-1, :3, 3] - self.T_rig_world[0, :3, 3]
        if np.linalg.norm(motion) < 5.0:
            self.skipTest("clip (nearly) stationary")
        x_axis = self.T_rig_world[len(self.T_rig_world) // 2, :3, 0]
        self.assertGreater(float(x_axis @ motion / np.linalg.norm(motion)), 0.9)

    # --- Cameras --------------------------------------------------------------

    def test_cameras(self):
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        expected = {
            cid for cid, label in CAMERA_MAP.items() if list_frame_files(self.clip_dir / "sensor" / "camera" / label)
        }
        self.assertEqual(set(cameras), expected)
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for cam_id, reader in cameras.items():
            label = CAMERA_MAP[cam_id]
            self.assertEqual(reader.frames_count, len(list_frame_files(self.clip_dir / "sensor" / "camera" / label)))
            params = intrinsics.get_camera_model_parameters(cam_id)
            model_class = (
                OpenCVPinholeCameraModelParameters
                if self.calibration[label]["model"] == "opencv_pinhole"
                else OpenCVFisheyeCameraModelParameters
            )
            self.assertIsInstance(params, model_class)
            self.assertEqual(params.shutter_type, ShutterType.GLOBAL)
            T_rt, _ = sensor_to_body(self.calibration[label])
            np.testing.assert_allclose(self.static[(cam_id, "rig")], T_rt, atol=1e-5)

    # --- Lidar ----------------------------------------------------------------

    def test_lidar_revolutions(self):
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        self.assertGreater(reader.frames_count, 140)  # ~10 Hz over ~15 s
        spans_ms = np.diff(reader.frames_timestamps_us.astype(np.int64), axis=1)[1:-1, 0] / 1000.0
        self.assertTrue(
            np.all((spans_ms > 95.0) & (spans_ms < 105.0)), f"revolution spans {spans_ms.min()}..{spans_ms.max()} ms"
        )
        ts = int(reader.frames_timestamps_us[10, 1])
        np.testing.assert_allclose(
            np.linalg.norm(reader.get_frame_ray_bundle_data(ts, "direction"), axis=1), 1.0, atol=1e-4
        )
        self.assertIn(reader.generic_meta_data["extrinsic_source"], ("rt", "yaw_pitch_roll"))

    def test_lidar_rays_reproduce_source_points(self):
        """Stored sensor-frame rays mapped back to the body frame equal the source (body-frame) points."""
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        start_us, end_us = (int(v) for v in reader.frames_timestamps_us[len(reader.frames_timestamps_us) // 2])
        key = end_us
        d = reader.get_frame_ray_bundle_data(key, "direction").astype(np.float64)
        r = reader.get_frame_ray_bundle_return_data(key, "distance_m", 0).astype(np.float64)
        T = self.static[(LIDAR_ID, "rig")].astype(np.float64)
        body = (d * r[:, None]) @ T[:3, :3].T + T[:3, 3]

        files = list_frame_files(self.clip_dir / "dynamic" / "raw-revolutions")
        near = [fid for fid in sorted(files) if abs(self.clock(fid) // 1000 - (start_us + end_us) // 2) < 200_000]
        stream = merge_lidar_windows([read_laz_window(files[fid]) for fid in near])
        sel = (stream.timestamp_ns >= start_us * 1000) & (stream.timestamp_ns < (end_us + 1) * 1000)
        src = stream.xyz_body[sel]
        src = src[np.linalg.norm(src - T[:3, 3], axis=1) > 0.1]
        self.assertEqual(len(src), len(body))
        dist, _ = KDTree(src).query(body)
        self.assertLess(float(dist.max()), 0.005)

    # --- Radar ----------------------------------------------------------------

    def test_radars(self):
        radars = self.reader.open_component_readers(RadarSensorComponent.Reader)
        expected = {
            rid for rid, label in RADAR_MAP.items() if list_frame_files(self.clip_dir / "sensor" / "radar" / label)
        }
        self.assertEqual(set(radars), expected)
        for radar_id, reader in radars.items():
            self.assertGreater(reader.frames_count, 100)
            ts = int(reader.frames_timestamps_us[20, 1])
            direction = reader.get_frame_ray_bundle_data(ts, "direction")
            if len(direction):
                np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-4)
            self.assertIn("radial_velocity_m_s", reader.get_frame_generic_data_names(ts))

    # --- Cuboids --------------------------------------------------------------

    def test_cuboids_contain_lidar_points(self):
        """Near cuboids (rig frame at the box timestamp) contain ego-motion compensated lidar points."""
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        self.assertGreater(len(observations), 0)
        self.assertTrue(all(o.reference_frame_id == "rig" for o in observations))
        by_ts: dict = {}
        for o in observations:
            by_ts.setdefault(o.timestamp_us, []).append(o)

        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        frames = reader.frames_timestamps_us
        T_lidar_rig = self.static[(LIDAR_ID, "rig")].astype(np.float64)
        total = occupied = 0
        for ts in sorted(by_ts)[5::20]:
            hit = np.nonzero((frames[:, 0] <= ts) & (frames[:, 1] >= ts))[0]
            near = [o for o in by_ts[ts] if np.linalg.norm(o.bbox3.centroid[:2]) < 30.0]
            if not len(hit) or not near:
                continue
            key = int(frames[hit[0], 1])
            d = reader.get_frame_ray_bundle_data(key, "direction").astype(np.float64)
            r = reader.get_frame_ray_bundle_return_data(key, "distance_m", 0).astype(np.float64)
            t = reader.get_frame_ray_bundle_data(key, "timestamp_us")
            T = self.interp.interpolate_to_timestamps(t, dtype=np.float64) @ T_lidar_rig
            xyz_world = np.einsum("nij,nj->ni", T[:, :3, :3], d * r[:, None]) + T[:, :3, 3]
            T_box = self.interp.interpolate_to_timestamps(np.array([ts], dtype=np.uint64), dtype=np.float64)[0]
            boxes = np.stack([transform_bbox(o.bbox3.to_array().astype(np.float64), T_box) for o in near])
            inside = is_within_3d_bboxes(xyz_world, boxes)
            total += len(near)
            occupied += int((inside.sum(axis=0) > 5).sum())
        if not total:
            self.skipTest("no cuboids near the ego vehicle")
        self.assertGreater(occupied / total, 0.8, f"only {occupied}/{total} near cuboids contain >5 lidar points")


class TestAimotiveTrimmedToLabels(unittest.TestCase):
    """By default only the clip's longest run of labelled frames is converted, labelled from start to end."""

    @classmethod
    def setUpClass(cls):
        aimotive_dir = os.environ.get("AIMOTIVE_DIR")
        if aimotive_dir is None:
            raise unittest.SkipTest("AIMOTIVE_DIR not set -- skipping aiMotive integration tests")
        clips = find_clips(UPath(aimotive_dir))
        valid = [name for name, clip_dir in clips.items() if is_valid_clip(clip_dir)]
        sequence_id = os.environ.get("AIMOTIVE_SEQUENCE", valid[0])
        cls._tempdir = tempfile.TemporaryDirectory(prefix="aimotive_trim_test_")
        AimotiveConverter4.convert(
            AimotiveConverter4Config(
                root_dir=aimotive_dir,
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
                sequence_ids=(sequence_id,),
                zarr_format=2,
            )
        )
        cls.reader = SequenceComponentGroupsReader([UPath(cls._tempdir.name) / sequence_id / f"{sequence_id}.json"])

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def test_clip_is_labelled_throughout(self):
        window = cast(Dict[str, Any], self.reader.generic_meta_data["label_window"])
        interval = self.reader.sequence_timestamp_interval_us
        period = int(window["label_period_us"])
        observations = list(self.reader.open_component_readers(CuboidsComponent.Reader)["default"].get_observations())
        instants = np.unique([o.timestamp_us for o in observations]).astype(np.int64)
        self.assertEqual(len(instants), window["label_instants"])
        self.assertGreaterEqual(window["labelled_s"], 5.0)
        self.assertLess(int(instants[0]) - interval.start, period // 2)
        self.assertLess(interval.end - int(instants[-1]), period // 2)
        self.assertLessEqual(int(np.diff(instants).max()), 1.5 * period)
        # one frame of every camera per box instant (labels are per camera frame)
        for camera_id, camera in self.reader.open_component_readers(CameraSensorComponent.Reader).items():
            ts = camera.frames_timestamps_us[:, 1].astype(np.int64)
            self.assertEqual(len(ts), len(instants), camera_id)
            self.assertLess(int(np.abs(ts - instants).max()), period // 2, camera_id)
        # the trajectory covers exactly the interval
        poses = list(self.reader.open_component_readers(PosesComponent.Reader).values())[0]
        _, pose_ts = poses.get_dynamic_pose("rig", "world")
        self.assertEqual((int(pose_ts[0]), int(pose_ts[-1])), (interval.start, interval.end))


if __name__ == "__main__":
    unittest.main()
