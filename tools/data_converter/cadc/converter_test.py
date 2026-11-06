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
(default: the first one found), CADC_MAX_LABEL_FRAMES to convert only the first N label instants, and CADC_RAW=1
to also test ``--frames raw10hz`` (needs ``<drive>/raw``).
"""

import io
import os
import tempfile
import unittest

from typing import Any, Dict, List, Literal, Optional, cast

import numpy as np

from parameterized import parameterized_class
from PIL import Image
from upath import UPath

from ncore.impl.common.transformations import MotionCompensator, is_within_3d_bboxes, transform_bbox
from ncore.impl.data import nodes
from ncore.impl.data.types import IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.cadc.converter import RIG_ORIGIN_JSON, CadcConverter4, CadcConverter4Config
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
from tools.data_converter.compare_sequences import compare
from tools.data_converter.converter_test_utils import (
    pose_invariance_problems,
    rig_origin_metadata_problems,
    road_height_status,
    sequence_generic_meta,
    sequence_meta_path,
)
from tools.data_converter.converter_utils import load_rig_origin
from tools.data_converter.validate_sequence import FAIL, PASS, validate_sequences


def _max_label_frames() -> Optional[int]:
    value = os.environ.get("CADC_MAX_LABEL_FRAMES")
    return int(value) if value else None


def _convert(cadc_dir: str, output_dir: str, sequence_id: str, **overrides: Any) -> str:
    """Convert one drive; returns its sequence meta path"""
    kwargs: Dict[str, Any] = dict(
        root_dir=cadc_dir,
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
        sequence_ids=(sequence_id,),
        max_label_frames=_max_label_frames(),
        store_type="itar",
        zarr_format=2,
    )
    kwargs.update(overrides)
    CadcConverter4.convert(CadcConverter4Config(**kwargs))
    return sequence_meta_path(output_dir, sequence_id)


def _json(meta: Any) -> Dict[str, Any]:
    return cast(Dict[str, Any], meta)


def _cuboids_by_key(meta_path: str) -> Dict[Any, Any]:
    reader = SequenceComponentGroupsReader([UPath(meta_path)])
    observations = list(reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
    return {(o.track_id, int(o.timestamp_us)): o for o in observations}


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
    source_meta: Optional[str] = None  # --rig-origin source conversion, made on first use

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
        cls.output_dir = cls._tempdir.name
        cls.meta = _convert(
            cls.cadc_dir, cls.output_dir, cls.sequence_id, store_type=cls.store_type, zarr_format=cls.zarr_format
        )
        cls.reader = SequenceComponentGroupsReader([UPath(cls.meta)])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.lidar_ts = read_timestamps_us(cls.drive_dir / "labeled" / "lidar_points" / "timestamps.txt")
        cls.lidar_ts = cls.lidar_ts[: _max_label_frames() or len(cls.lidar_ts)]
        cls.h = -load_rig_origin(RIG_ORIGIN_JSON, mode="dataset").offset_m[2]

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
            z = float(T[2, 3])
            self.assertTrue(1.4 <= z <= 2.1, f"{cam_id}: camera z {z:.3f} m above the road-level rig origin")
            self.assertLess(abs(float(optical_axis[2])), 0.2, f"{cam_id}: optical axis should be ~horizontal")

    def test_lidar_extrinsic_on_road_rig(self):
        T = self.static[(LIDAR_ID, "rig")].astype(np.float64)
        np.testing.assert_allclose(T[:3, 3], [1.036723, 0.0, 1.927344 + self.h], atol=1e-5)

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

    # --- Rig origin (COM) -----------------------------------------------------

    def _source_conversion(self) -> str:
        if self.store_type != "itar":
            self.skipTest("additional conversions run with the itar store only")
        cls = type(self)
        if cls.source_meta is None:
            cls.source_meta = _convert(
                str(self.cadc_dir), f"{self.output_dir}/source", self.sequence_id, rig_origin="source"
            )
        return cls.source_meta

    def test_rig_origin_on_road(self):
        status, message = road_height_status(self.meta)
        self.assertEqual(status, PASS, message)

    def test_rig_origin_metadata(self):
        expected = load_rig_origin(RIG_ORIGIN_JSON, mode="dataset").offset_m
        self.assertEqual(rig_origin_metadata_problems(self.meta, expected), [])
        meta = sequence_generic_meta(self.meta)
        self.assertEqual(meta["static_classes"], ["traffic_guidance_objects"])
        self.assertEqual(meta["cadc_frames"], "labelled_3hz")

    def test_pose_invariance_to_rig_origin(self):
        self.assertEqual(pose_invariance_problems(self._source_conversion(), self.meta), [])

    def test_cuboids_shift_with_rig(self):
        source, dataset = _cuboids_by_key(self._source_conversion()), _cuboids_by_key(self.meta)
        self.assertTrue(source, "no cuboids: the comparison would pass vacuously")
        self.assertEqual(set(source), set(dataset))
        for key, a in source.items():
            b = dataset[key]
            self.assertAlmostEqual(float(b.bbox3.centroid[2] - a.bbox3.centroid[2]), self.h, places=5)
            np.testing.assert_array_equal(a.bbox3.centroid[:2], b.bbox3.centroid[:2])
            np.testing.assert_array_equal(a.bbox3.dim, b.bbox3.dim)
            np.testing.assert_array_equal(a.bbox3.rot, b.bbox3.rot)


class TestCadcRaw10Hz(unittest.TestCase):
    """``--frames raw10hz`` against ``--frames labelled`` of the same drive (CADC_RAW=1, needs <drive>/raw)"""

    @classmethod
    def setUpClass(cls):
        cls.cadc_dir = os.environ.get("CADC_DIR")
        if cls.cadc_dir is None or os.environ.get("CADC_RAW") != "1":
            raise unittest.SkipTest("CADC_DIR / CADC_RAW=1 not set -- skipping the raw10hz tests")
        sequences = list_sequences(UPath(cls.cadc_dir), "raw10hz")
        if not sequences:
            raise unittest.SkipTest("no drive with raw streams")
        cls.sequence_id = os.environ.get("CADC_SEQUENCE", sequences[0])
        date, drive = split_sequence_id(cls.sequence_id)
        cls.drive_dir = UPath(cls.cadc_dir) / date / drive
        if not (cls.drive_dir / "raw").exists():
            raise unittest.SkipTest(f"{cls.drive_dir}/raw missing")
        cls._tempdir = tempfile.TemporaryDirectory(prefix="cadc_raw_test_")
        cls.raw_meta = _convert(cls.cadc_dir, f"{cls._tempdir.name}/raw", cls.sequence_id, frames="raw10hz")
        cls.lab_meta = _convert(cls.cadc_dir, f"{cls._tempdir.name}/lab", cls.sequence_id)
        cls.raw = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(cls.raw_meta)]), "default")
        cls.lab = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(cls.lab_meta)]), "default")
        cls.reader = SequenceComponentGroupsReader([UPath(cls.raw_meta)])
        n = len(read_timestamps_us(cls.drive_dir / "labeled" / "lidar_points" / "timestamps.txt"))
        cls.n = min(n, _max_label_frames() or n)

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def test_frame_counts(self):
        readers: Dict[str, Any] = dict(self.reader.open_component_readers(CameraSensorComponent.Reader))
        readers.update(self.reader.open_component_readers(LidarSensorComponent.Reader))
        for sensor_id, reader in readers.items():
            accounting = _json(reader.generic_meta_data)["frame_accounting"]
            self.assertEqual(accounting["kept"], reader.frames_count, sensor_id)
            self.assertEqual(accounting["window"], "label_window")
            self.assertGreaterEqual(reader.frames_count, 0.98 * (3 * self.n - 2), sensor_id)

    def test_labelled_lidar_times_are_frames(self):
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        refs = {
            _json(reader.get_frame_generic_meta_data(int(t)))["reference_timestamp_us"]
            for t in reader.frames_timestamps_us[:, 1]
        }
        labelled = read_timestamps_us(self.drive_dir / "labeled" / "lidar_points" / "timestamps.txt")[: self.n]
        self.assertTrue({int(t) for t in labelled} <= refs)

    def test_cuboids_equal_labelled(self):
        raw, lab = _cuboids_by_key(self.raw_meta), _cuboids_by_key(self.lab_meta)
        self.assertTrue(lab, "no labelled cuboids: the comparison would pass vacuously")
        self.assertEqual(set(raw), set(lab))
        # world_global box poses follow the RTK vs the labelled NovAtel poses: the spec tolerance 0.02 m (and the
        # converter's pose-source bound 0.1 deg), not 1e-3 m / 0.01 deg
        report = compare(self.lab_meta, self.raw_meta, 10, tol_m=0.02, tol_deg=0.1)
        self.assertEqual(report["cuboids"].get("matched"), len(lab))
        self.assertFalse([p for p in report["problems"] if p.startswith("cuboids")], report["problems"])

    def test_poses(self):
        _, ts = list(self.reader.open_component_readers(PosesComponent.Reader).values())[0].get_dynamic_pose(
            "rig", "world"
        )
        self.assertAlmostEqual(float(np.median(np.diff(ts.astype(np.int64)))) / 1e3, 10.0, delta=1.0)
        raw_meta, lab_meta = sequence_generic_meta(self.raw_meta), sequence_generic_meta(self.lab_meta)
        np.testing.assert_allclose(
            raw_meta["world_global_origin_lat_lon_ellipsoidal_height"],
            lab_meta["world_global_origin_lat_lon_ellipsoidal_height"],
            rtol=0,  # the default rtol 1e-7 is ~0.5 m in latitude / longitude
            atol=1e-9,
        )
        poses = list(self.reader.open_component_readers(PosesComponent.Reader).values())[0]
        self.assertLessEqual(_json(poses.generic_meta_data)["pose_source_check"]["max_position_m"], 0.01)
        self.assertEqual(raw_meta["label_window"]["policy"], "cadc_label_span")

    def test_labelled_instants_reproduce_labelled_release(self):
        """At label instants: re-compensated rays = the labelled sweep (1 cm p99), images = the labelled PNG"""
        lidar = self.raw.get_lidar_sensor(LIDAR_ID)
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        poses = list(self.reader.open_component_readers(PosesComponent.Reader).values())[0]
        T_rig_world, pose_ts = poses.get_dynamic_pose("rig", "world")
        static = dict(poses.get_static_poses())
        compensator = MotionCompensator.from_sensor_rig(LIDAR_ID, static[(LIDAR_ID, "rig")], T_rig_world, pose_ts)
        checked = 0
        for i, t in enumerate(lidar.frames_timestamps_us[:, 1].tolist()):
            meta = _json(reader.get_frame_generic_meta_data(int(t)))
            k = int(meta["cadc_labelled_index"])
            if k < 0:
                continue
            start, end = (int(x) for x in lidar.frames_timestamps_us[i])
            xyz = lidar.get_frame_ray_bundle_direction(i) * lidar.get_frame_ray_bundle_return_distance_m(i, 0)[:, None]
            res = compensator.motion_compensate_points(
                LIDAR_ID,
                xyz,
                lidar.get_frame_ray_bundle_timestamp_us(i),
                start,
                end,
                int(meta["reference_timestamp_us"]),
            )
            src = read_lidar(self.drive_dir / "labeled" / "lidar_points" / "data" / f"{k:010d}.bin")[:, :3]
            self.assertEqual(len(src), len(xyz))
            self.assertLess(float(np.percentile(np.linalg.norm(res.xyz_e_reftime - src, axis=1), 99)), 0.01)
            checked += 1
        self.assertGreater(checked, 0)
        for camera_id, (index, _) in CAMERA_MAP.items():
            camera = self.raw.get_camera_sensor(camera_id)
            creader = self.reader.open_component_readers(CameraSensorComponent.Reader)[camera_id]
            mads: List[float] = []
            for i, t in enumerate(camera.frames_timestamps_us[:, 1].tolist()):
                k = int(_json(creader.get_frame_generic_meta_data(int(t)))["cadc_labelled_index"])
                if k < 0:
                    continue
                stored = Image.open(io.BytesIO(camera.get_frame_data(i).get_encoded_image_data())).convert("L")
                with (self.drive_dir / "labeled" / f"image_{index}" / "data" / f"{k:010d}.png").open("rb") as f:
                    labelled = Image.open(io.BytesIO(f.read())).convert("L")
                diff = np.asarray(stored, np.float32) - np.asarray(labelled, np.float32)
                mads.append(float(np.abs(diff).mean()))
            self.assertTrue(mads, camera_id)
            self.assertLessEqual(float(np.median(mads)), 3.0, camera_id)

    def test_validator_no_fail(self):
        report = validate_sequences([self.raw_meta], frames_per_sensor=3, require_metadata=True)[0]
        self.assertNotEqual(report.status, FAIL, report.format())


if __name__ == "__main__":
    unittest.main()
