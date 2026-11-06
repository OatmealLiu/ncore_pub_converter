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

"""Integration tests for the Argoverse 2 data converter (V4 format).

Requires the AV2_DIR environment variable pointing to an Argoverse 2 Sensor
Dataset root directory organised as ``{AV2_DIR}/{split}/{log_id}/...``.

Set AV2_SPLIT to override the default split (``val``). The first log in the split
is used for testing.
"""

import os
import tempfile
import unittest

from typing import Any, Dict, Literal, cast

import numpy as np

from parameterized import parameterized_class
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.data import nodes
from ncore.impl.data.types import (
    IdealPinholeCameraModelParameters,
    RowOffsetStructuredSpinningLidarModelParameters,
    ShutterType,
)
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    RadarSensorComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.argoverse2.converter import RIG_ORIGIN_JSON, Argoverse2Converter4, Argoverse2Converter4Config
from tools.data_converter.argoverse2.utils import (
    CAMERA_NAMES,
    LIDAR_NAMES,
    STATIC_CLASSES,
    list_log_ids,
    list_sensor_timestamps,
    read_annotations,
    read_city_se3_ego,
    read_ego_se3_sensor,
)
from tools.data_converter.converter_test_utils import (
    pose_invariance_problems,
    rig_origin_metadata_problems,
    road_height_status,
    sequence_generic_meta,
    sequence_meta_path,
)
from tools.data_converter.converter_utils import load_rig_origin
from tools.data_converter.validate_sequence import PASS


def _convert(av2_dir: str, output_dir: str, split: str, log_id: str, **overrides: Any) -> str:
    kwargs: Dict[str, Any] = dict(
        root_dir=av2_dir,
        output_dir=output_dir,
        no_cameras=False,
        camera_ids=None,
        no_lidars=False,
        lidar_ids=None,
        no_radars=False,
        radar_ids=None,
        verbose=False,
        debug=False,
        debug_port=5678,
        split=split,
        log_id=log_id,
        store_type="itar",
        zarr_format=2,
        component_group_profile="separate-sensors",
        store_sequence_meta=True,
    )
    kwargs.update(overrides)
    Argoverse2Converter4.convert(Argoverse2Converter4Config(**kwargs))
    return sequence_meta_path(output_dir, log_id)


def _json(meta: Any) -> Dict[str, Any]:
    return cast(Dict[str, Any], meta)


def _rotation_deg(R_a: np.ndarray, R_b: np.ndarray) -> np.ndarray:
    return np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", R_a, R_b)).magnitude())


@parameterized_class(
    ("store_type", "zarr_format"),
    [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in nodes.SUPPORTED_ZARR_FORMATS],
)
class TestArgoverse2Converter(unittest.TestCase):
    """Integration tests for the Argoverse 2 data converter.

    Requires AV2_DIR environment variable pointing to an Argoverse 2 Sensor Dataset
    root. Uses the first log in the split for testing.
    """

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    @classmethod
    def setUpClass(cls):
        cls.av2_dir = os.environ.get("AV2_DIR")
        if cls.av2_dir is None:
            raise unittest.SkipTest("AV2_DIR not set -- skipping Argoverse 2 integration tests")

        cls.split = os.environ.get("AV2_SPLIT", "val")

        log_ids = list_log_ids(UPath(cls.av2_dir) / cls.split)
        assert log_ids, f"No logs found under {cls.av2_dir}/{cls.split}"
        cls.log_id = os.environ.get("AV2_LOG", log_ids[0])
        cls.log_dir = UPath(cls.av2_dir) / cls.split / cls.log_id

        cls._tempdir = tempfile.TemporaryDirectory(prefix="argoverse2_test_")
        cls.output_dir = cls._tempdir.name

        config = Argoverse2Converter4Config(
            root_dir=cls.av2_dir,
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
            split=cls.split,
            log_id=cls.log_id,
            store_type=cls.store_type,
            zarr_format=cls.zarr_format,
            component_group_profile="separate-sensors",
            store_sequence_meta=True,
        )
        Argoverse2Converter4.convert(config)

        seq_dirs = [d for d in UPath(cls.output_dir).iterdir() if d.is_dir()]
        assert len(seq_dirs) == 1, f"Expected 1 sequence dir, found {len(seq_dirs)}: {seq_dirs}"
        cls.seq_dir = seq_dirs[0]

        meta_files = list(cls.seq_dir.glob("*.json"))
        assert len(meta_files) == 1, f"Expected 1 meta JSON, found {len(meta_files)}"
        cls.meta = str(meta_files[0])
        cls.reader = SequenceComponentGroupsReader([meta_files[0]])
        cls.loader = SequenceLoaderV4(cls.reader, "default")
        cls.h = -load_rig_origin(RIG_ORIGIN_JSON, mode="dataset").offset_m[2]
        cls.sequence_meta = sequence_generic_meta(cls.meta)

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    # --- Poses ----------------------------------------------------------------

    def test_sequence_has_dynamic_rig_to_world_pose(self):
        poses_readers = self.reader.open_component_readers(PosesComponent.Reader)
        self.assertEqual(len(poses_readers), 1)
        poses_reader = list(poses_readers.values())[0]

        poses, timestamps = poses_reader.get_dynamic_pose("rig", "world")
        self.assertEqual(poses.shape[1:], (4, 4))
        self.assertGreater(poses.shape[0], 0)
        self.assertEqual(timestamps.shape[0], poses.shape[0])

    def test_sequence_has_static_world_to_world_global(self):
        """world_global is the AV2 city frame; verify the static anchor exists."""
        poses_readers = self.reader.open_component_readers(PosesComponent.Reader)
        poses_reader = list(poses_readers.values())[0]

        static_poses = dict(poses_reader.get_static_poses())
        self.assertIn(("world", "world_global"), static_poses)
        self.assertEqual(static_poses[("world", "world_global")].shape, (4, 4))

    def test_first_real_pose_near_identity(self):
        """The anchored ego pose is stored as relative identity in the trajectory.

        The first pose's city_SE3_egovehicle is the world_global anchor, so its relative rig -> world pose is the
        identity: index 0, or 1 when the trajectory was extrapolated before its first pose (one pose prepended).
        """
        poses_readers = self.reader.open_component_readers(PosesComponent.Reader)
        poses_reader = list(poses_readers.values())[0]

        poses, timestamps = poses_reader.get_dynamic_pose("rig", "world")
        head_us = self.sequence_meta["argoverse2_pose_extrapolation_us"][0]
        anchor = 1 if head_us > 0 else 0
        first_pose_us = int(read_city_se3_ego(self.log_dir)[0][0]) // 1000
        self.assertEqual(int(timestamps[anchor]), first_pose_us)
        np.testing.assert_allclose(poses[anchor], np.eye(4), atol=1e-6)

    # --- Cameras --------------------------------------------------------------

    def test_nine_cameras_exist(self):
        """9 cameras minus those without extrinsics (stereo pair of 38 logs)"""
        camera_readers = self.reader.open_component_readers(CameraSensorComponent.Reader)
        missing = self.sequence_meta["argoverse2_cameras_without_extrinsics"]
        self.assertEqual(set(camera_readers.keys()), set(CAMERA_NAMES) - set(missing))
        for camera_id, count in missing.items():
            self.assertEqual(count, len(list_sensor_timestamps(self.log_dir, "cameras", camera_id)))
        for cam_id, cam_reader in camera_readers.items():
            self.assertGreater(cam_reader.frames_count, 0, f"{cam_id} should have frames")

    def test_original_distortion_coefficients_preserved_in_metadata(self):
        # The released imagery is undistorted (so the stored model is distortion-free),
        # but the original lens k1/k2/k3 are preserved per camera as provenance.
        camera_readers = self.reader.open_component_readers(CameraSensorComponent.Reader)
        for cam_id, cam_reader in camera_readers.items():
            meta = cam_reader.generic_meta_data
            self.assertIn("av2_original_distortion", meta, f"{cam_id} missing distortion provenance")
            distortion = meta["av2_original_distortion"]
            assert isinstance(distortion, dict), f"{cam_id} distortion provenance should be a dict"
            self.assertEqual(set(distortion), {"k1", "k2", "k3"}, f"{cam_id} distortion keys")
            for key, value in distortion.items():
                self.assertIsInstance(value, float, f"{cam_id} {key} should be a float")

    def _stored_and_skipped_cameras(self):
        """(cameras stored, cameras skipped for lacking extrinsics: the stereo pair of 38 logs)"""
        stored = set(self.reader.open_component_readers(CameraSensorComponent.Reader))
        skipped = set(self.sequence_meta["argoverse2_cameras_without_extrinsics"])
        self.assertEqual(stored, set(CAMERA_NAMES) - skipped)
        return sorted(stored), sorted(skipped)

    def test_camera_intrinsics_ideal_pinhole_global_shutter(self):
        intrinsics_readers = self.reader.open_component_readers(IntrinsicsComponent.Reader)
        self.assertEqual(len(intrinsics_readers), 1)
        intrinsics_reader = list(intrinsics_readers.values())[0]

        stored, _ = self._stored_and_skipped_cameras()
        for cam_id in stored:
            params = intrinsics_reader.get_camera_model_parameters(cam_id)
            # AV2 imagery is shipped undistorted, so an ideal (distortion-free)
            # pinhole is the exact model.
            self.assertIsInstance(params, IdealPinholeCameraModelParameters)
            params = cast(IdealPinholeCameraModelParameters, params)
            self.assertEqual(params.shutter_type, ShutterType.GLOBAL)
            self.assertTrue(np.all(params.focal_length > 0))

    def test_camera_extrinsics_stored_as_static_poses(self):
        poses_readers = self.reader.open_component_readers(PosesComponent.Reader)
        poses_reader = list(poses_readers.values())[0]

        static_poses = dict(poses_reader.get_static_poses())
        stored, skipped = self._stored_and_skipped_cameras()
        for cam_id in stored:
            self.assertIn((cam_id, "rig"), static_poses)
        for cam_id in skipped:  # no extrinsic in the log: nothing to store
            self.assertNotIn((cam_id, "rig"), static_poses)

    # --- Lidar ----------------------------------------------------------------

    def test_two_lidar_units_exist(self):
        lidar_readers = self.reader.open_component_readers(LidarSensorComponent.Reader)
        self.assertEqual(set(lidar_readers.keys()), set(LIDAR_NAMES))
        for lidar_id, lidar_reader in lidar_readers.items():
            self.assertGreater(lidar_reader.frames_count, 0, f"{lidar_id} should have frames")

    def test_lidar_extrinsics_stored_as_static_poses(self):
        poses_readers = self.reader.open_component_readers(PosesComponent.Reader)
        poses_reader = list(poses_readers.values())[0]

        static_poses = dict(poses_reader.get_static_poses())
        for lidar_id in LIDAR_NAMES:
            self.assertIn((lidar_id, "rig"), static_poses)

    def test_lidar_directions_unit_norm(self):
        lidar_readers = self.reader.open_component_readers(LidarSensorComponent.Reader)
        lidar_reader = lidar_readers["up_lidar"]
        ts = int(lidar_reader.frames_timestamps_us[0, 1])  # end-of-frame timestamp key
        direction = lidar_reader.get_frame_ray_bundle_data(ts, "direction")
        norms = np.linalg.norm(direction, axis=1)
        # Zero-distance rays may have zero direction; check the populated ones.
        nonzero = norms > 0
        np.testing.assert_allclose(norms[nonzero], 1.0, atol=1e-4)

    def test_lidar_unit_split_recovered_from_geometry(self):
        """The two units carry comparable point counts (~half the sweep each).

        Each VLP-32C contributes 32 of the 64 beams, so a correct split yields
        roughly balanced point counts per unit (allowing for differing FOV
        occupancy).
        """
        lidar_readers = self.reader.open_component_readers(LidarSensorComponent.Reader)
        counts = {}
        for unit in ("up_lidar", "down_lidar"):
            reader = lidar_readers[unit]
            ts = int(reader.frames_timestamps_us[0, 1])
            counts[unit] = len(reader.get_frame_ray_bundle_data(ts, "direction"))
        ratio = min(counts.values()) / max(counts.values())
        self.assertGreater(ratio, 0.5, f"Lidar unit point counts unbalanced: {counts}")

    # --- Lidar structured model -----------------------------------------------

    def test_lidar_intrinsics_vlp32c_model_per_unit(self):
        """Each unit stores a VLP-32C structured model (32 rows) as intrinsics."""
        intrinsics_reader = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for unit in LIDAR_NAMES:
            model = intrinsics_reader.get_lidar_model_parameters(unit)
            self.assertIsInstance(model, RowOffsetStructuredSpinningLidarModelParameters)
            model = cast(RowOffsetStructuredSpinningLidarModelParameters, model)
            self.assertEqual(model.n_rows, 32)
            self.assertGreater(model.n_columns, 100)
            self.assertIn(model.spinning_direction, ("cw", "ccw"))

    def test_lidar_model_elements_in_bounds(self):
        """Stored per-point model elements index valid (row, column) cells."""
        intrinsics_reader = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        lidar_readers = self.reader.open_component_readers(LidarSensorComponent.Reader)
        for unit in LIDAR_NAMES:
            model = cast(
                RowOffsetStructuredSpinningLidarModelParameters,
                intrinsics_reader.get_lidar_model_parameters(unit),
            )
            reader = lidar_readers[unit]
            ts = int(reader.frames_timestamps_us[0, 1])
            elem = reader.get_frame_ray_bundle_data(ts, "model_element")
            self.assertEqual(elem.shape[1], 2)
            self.assertEqual(elem.dtype, np.uint16)
            self.assertTrue(np.all(elem[:, 0] < model.n_rows), "row index out of bounds")
            self.assertTrue(np.all(elem[:, 1] < model.n_columns), "column index out of bounds")

    def test_lidar_model_reconstructs_directions(self):
        """Model-predicted directions match stored native directions (far-range).

        Validates the firing-pattern reconstruction: the structured model, indexed
        by the stored per-point (row, column), should reproduce the stored ray
        directions to within a small angular error for far-range returns.
        """
        from ncore.impl.sensors.lidar import StructuredLidarModel

        intrinsics_reader = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        lidar_readers = self.reader.open_component_readers(LidarSensorComponent.Reader)
        for unit in LIDAR_NAMES:
            model_params = cast(
                RowOffsetStructuredSpinningLidarModelParameters,
                intrinsics_reader.get_lidar_model_parameters(unit),
            )
            reader = lidar_readers[unit]
            ts = int(reader.frames_timestamps_us[0, 1])
            direction = reader.get_frame_ray_bundle_data(ts, "direction")
            elem = reader.get_frame_ray_bundle_data(ts, "model_element")
            distance = reader._get_ray_bundle_returns_group(ts).array("distance_m").read()[0]

            far = np.isfinite(distance) & (distance > 20.0) & (np.linalg.norm(direction, axis=1) > 0)
            self.assertGreater(int(far.sum()), 100, f"{unit}: too few far returns to validate")

            model = StructuredLidarModel.maybe_from_parameters(model_params, device="cpu")
            assert model is not None
            predicted = model.elements_to_sensor_points(elem[far], np.ones(int(far.sum()), dtype=np.float32))
            predicted = predicted.cpu().numpy()
            predicted /= np.linalg.norm(predicted, axis=1, keepdims=True)
            cos = np.clip(np.sum(predicted * direction[far], axis=1), -1.0, 1.0)
            median_err_deg = float(np.degrees(np.median(np.arccos(cos))))
            # The structured model is reconstructed from offset_ns + laser_number on the
            # decompensated cloud, with empirical per-row azimuth offsets. This yields
            # sub-0.1 deg far-range reconstruction (on par with native-column sensors).
            self.assertLess(median_err_deg, 0.2, f"{unit}: model direction error {median_err_deg:.3f} deg too high")

    # --- No radar -------------------------------------------------------------

    def test_no_radar(self):
        radar_readers = self.reader.open_component_readers(RadarSensorComponent.Reader)
        self.assertEqual(len(radar_readers), 0)

    # --- Cuboids --------------------------------------------------------------

    def test_cuboids_in_rig_frame(self):
        """Cuboids are stored in the native ``rig`` frame (no ego pose baked in)."""
        cuboid_readers = self.reader.open_component_readers(CuboidsComponent.Reader)
        if not cuboid_readers:
            self.skipTest("No cuboids (test split)")
        cuboid_reader = list(cuboid_readers.values())[0]
        observations = list(cuboid_reader.get_observations())
        self.assertGreater(len(observations), 0)
        for obs in observations[:50]:
            self.assertEqual(obs.reference_frame_id, "rig")

    def test_cuboids_align_with_lidar(self):
        """A reasonable fraction of lidar points fall inside annotated cuboids.

        This is the regression guard for the lidar decompensation reference bug: if
        the points were decompensated against the wrong reference (or the cuboids
        mis-referenced), almost no points would land inside the boxes. We transform
        the stored (decompensated) first-frame lidar points to ``world`` via their
        own per-point rig pose, transform the active cuboids from ``rig`` at the
        sweep timestamp to ``world``, and count points inside.
        """
        from ncore.impl.common.transformations import is_within_3d_bboxes, transform_bbox

        cuboid_readers = self.reader.open_component_readers(CuboidsComponent.Reader)
        if not cuboid_readers:
            self.skipTest("No cuboids (test split)")

        poses_reader = list(self.reader.open_component_readers(PosesComponent.Reader).values())[0]
        lidar_reader = self.reader.open_component_readers(LidarSensorComponent.Reader)["up_lidar"]
        frame_start_us, frame_end_us = (int(v) for v in lidar_reader.frames_timestamps_us[0])
        ts = frame_end_us  # reader frame key is the end-of-frame timestamp

        # The cuboid reference timestamp is the AV2 sweep reference time, which is
        # the start of the point window (offset_ns runs forward from it).
        cuboid_ts = frame_start_us

        # Each lidar point is in its own per-point-time sensor frame; transform via
        # sensor -> rig (static) and rig -> world at the point's own timestamp.
        static = dict(poses_reader.get_static_poses())
        T_up_rig = static[("up_lidar", "rig")]
        rig_poses, pose_ts = poses_reader.get_dynamic_pose("rig", "world")

        direction = lidar_reader.get_frame_ray_bundle_data(ts, "direction")
        distance = lidar_reader._get_ray_bundle_returns_group(ts).array("distance_m").read()[0]
        point_ts = lidar_reader.get_frame_ray_bundle_data(ts, "timestamp_us").astype(np.int64)
        valid = np.isfinite(distance) & (distance > 0)
        pts_sensor = direction[valid] * distance[valid, None]
        pts_rig = (T_up_rig[:3, :3] @ pts_sensor.T).T + T_up_rig[:3, 3]
        # Per-point rig -> world using the nearest stored pose (poses are dense).
        nearest = np.searchsorted(pose_ts.astype(np.int64), point_ts[valid]).clip(0, len(rig_poses) - 1)
        T_pts = rig_poses[nearest]
        pts_world = np.einsum("nij,nj->ni", T_pts[:, :3, :3], pts_rig) + T_pts[:, :3, 3]

        observations = list(list(cuboid_readers.values())[0].get_observations())
        # cuboids active at this sweep (cuboid ref ts == sweep start)
        active = [o for o in observations if abs(o.reference_frame_timestamp_us - cuboid_ts) < 2000]
        self.assertGreater(len(active), 0, "no cuboids active at first lidar frame")

        # Cuboids are in rig at the sweep timestamp; bring them to world via the
        # rig pose at that timestamp.
        cuboid_pose_idx = int(np.argmin(np.abs(pose_ts.astype(np.int64) - cuboid_ts)))
        T_rig_world_cuboid = rig_poses[cuboid_pose_idx]
        boxes = np.stack([transform_bbox(o.bbox3.to_array().astype(np.float64), T_rig_world_cuboid) for o in active])
        inside = is_within_3d_bboxes(pts_world.astype(np.float64), boxes.astype(np.float64))
        n_inside = int(inside.any(axis=1).sum())
        self.assertGreater(
            n_inside, 50, f"only {n_inside} lidar points inside any cuboid -- likely a frame/timestamp shift"
        )

    # --- Rig origin (COM) and AV2 metadata --------------------------------------

    def _itar_only(self) -> None:
        if (self.store_type, self.zarr_format) != ("itar", 2):
            self.skipTest("run once (itar, zarr 2)")

    def test_rig_origin_on_road(self):
        self._itar_only()
        status, message = road_height_status(self.meta)
        self.assertEqual(status, PASS, message)

    def test_rig_origin_metadata(self):
        expected = load_rig_origin(RIG_ORIGIN_JSON, mode="dataset").offset_m
        self.assertEqual(rig_origin_metadata_problems(self.meta, expected), [])

    def test_pose_invariance_to_rig_origin(self):
        self._itar_only()
        source = _convert(str(self.av2_dir), f"{self.output_dir}/source", self.split, self.log_id, rig_origin="source")
        self.assertEqual(pose_invariance_problems(source, self.meta), [])

    def test_extrinsics_are_egovehicle_lowered(self):
        raw = read_ego_se3_sensor(self.log_dir)
        static = dict(list(self.reader.open_component_readers(PosesComponent.Reader).values())[0].get_static_poses())
        for sensor_id in list(self.loader.camera_ids) + list(self.loader.lidar_ids):
            T = static[(sensor_id, "rig")].astype(np.float64)
            np.testing.assert_allclose(T[:3, :3], raw[sensor_id][:3, :3], atol=1e-6, err_msg=sensor_id)
            np.testing.assert_allclose(
                T[:3, 3], raw[sensor_id][:3, 3] + [0.0, 0.0, self.h], atol=1e-5, err_msg=sensor_id
            )

    def test_cuboids_are_egovehicle_lowered(self):
        cols = read_annotations(self.log_dir)
        stored = {
            (o.track_id, int(o.timestamp_us)): o
            for o in list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        }
        checked = 0
        for i in range(min(500, len(cols["track_uuid"]))):
            key = (str(cols["track_uuid"][i]), int(cols["timestamp_ns"][i]) // 1000)
            if key not in stored:
                continue
            expected = [float(cols["tx_m"][i]), float(cols["ty_m"][i]), float(cols["tz_m"][i]) + self.h]
            np.testing.assert_allclose(stored[key].bbox3.centroid, expected, atol=3e-5)
            checked += 1
        # most annotations are stored (only unmapped classes / boxes outside the interval are not)
        self.assertGreater(checked, 0.5 * min(500, len(cols["track_uuid"])))

    def test_sensor_world_global_matches_raw_city_poses(self):
        """T_sensor_world_global = raw city_SE3_egovehicle(t) @ egovehicle_SE3_sensor at camera frames / sweep starts"""
        ts_ns, T_city_ego = read_city_se3_ego(self.log_dir)
        pose_us = np.asarray(ts_ns, dtype=np.int64) // 1000
        raw = read_ego_se3_sensor(self.log_dir)
        sweeps = list_sensor_timestamps(self.log_dir, "lidar")
        checks = [
            ("ring_front_center", list_sensor_timestamps(self.log_dir, "cameras", "ring_front_center")),
            ("up_lidar", [sweeps[i] for i in np.linspace(0, len(sweeps) - 1, 20).astype(int)]),
        ]
        for sensor_id, times_ns in checks:
            t_us = np.asarray(times_ns, dtype=np.int64) // 1000
            idx = np.minimum(np.searchsorted(pose_us, t_us), len(pose_us) - 1)
            ok = pose_us[idx] == t_us
            self.assertGreater(int(ok.sum()), 0, sensor_id)
            expected = T_city_ego[idx[ok]] @ raw[sensor_id]
            stored = np.asarray(
                self.loader.pose_graph.evaluate_poses(sensor_id, "world_global", t_us[ok].astype(np.uint64)),
                dtype=np.float64,
            ).reshape(-1, 4, 4)
            self.assertLess(float(np.abs(stored[:, :3, 3] - expected[:, :3, 3]).max()), 1e-3, sensor_id)
            self.assertLess(float(_rotation_deg(stored[:, :3, :3], expected[:, :3, :3]).max()), 0.01, sensor_id)

    def test_frame_and_timing_metadata(self):
        for camera_id, reader in self.reader.open_component_readers(CameraSensorComponent.Reader).items():
            accounting = _json(reader.generic_meta_data)["frame_accounting"]
            self.assertEqual(accounting["kept"], accounting["source_frames"], camera_id)
            self.assertEqual(accounting["kept"], reader.frames_count, camera_id)
        for lidar_id, reader in self.reader.open_component_readers(LidarSensorComponent.Reader).items():
            self.assertTrue(str(_json(reader.generic_meta_data)["per_point_time"]).startswith("measured"), lidar_id)
        self.assertEqual(self.sequence_meta["static_classes"], list(STATIC_CLASSES))

    def test_city_and_world_global_metadata(self):
        self.assertEqual(self.sequence_meta["world_global"], "argoverse2:city_frame")
        self.assertIn(self.sequence_meta["argoverse2_city"], {"ATX", "DTW", "MIA", "PAO", "PIT", "WDC"})
        qa = self.sequence_meta["argoverse2_map_rig_height"]
        self.assertIsNotNone(qa, "every AV2 log ships map/ with a ground-height raster")
        self.assertLess(abs(qa["median_m"] - self.h), 0.1)

    def test_pose_extrapolation_metadata(self):
        spans = self.sequence_meta["argoverse2_pose_extrapolation_us"]
        self.assertEqual(len(spans), 2)
        self.assertTrue(all(0 <= s <= 150_000 for s in spans), spans)
