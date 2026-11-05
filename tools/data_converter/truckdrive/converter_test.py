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

"""Integration tests for the TruckDrive data converter (V4 format).

Requires the TRUCKDRIVE_DIR environment variable pointing to a folder of TruckDrive scene folders
(``scene_<batch>_<n>/*.zip``). Set TRUCKDRIVE_SCENE to choose the scene (default: the first complete one); a selected
scene with Ouster sweeps such as ``scene_28_1`` (10 Hz labels) or ``scene_44_6`` (5 Hz) also runs the production
configuration (``TestTruckDriveProduction``: the 21 sensors, both ego labels). For ``TestTruckDriveSkip`` set
TRUCKDRIVE_SKIP_SCENE to a scene with a camera without frames (e.g. ``scene_35_33``) and TRUCKDRIVE_EGO_SKIP_SCENE to one
without trailer labels (e.g. ``scene_35_6``). Radar checks run only for scenes with ``radar.zip``.
"""

import json
import os
import tempfile
import unittest

from typing import Any, Dict, List, Optional, cast

import numpy as np

from upath import UPath

from ncore.impl.common.transformations import PoseInterpolator, is_within_3d_bboxes, transform_bbox
from ncore.impl.data.types import IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PosesComponent,
    RadarSensorComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.converter_test_utils import (
    pose_invariance_problems,
    rig_origin_metadata_problems,
    sequence_generic_meta,
    sequence_meta_path,
)
from tools.data_converter.converter_utils import read_rig_origin_config
from tools.data_converter.truckdrive.checks import check_clip
from tools.data_converter.truckdrive.converter import RIG_ORIGIN_JSON, TruckDriveConverter4, TruckDriveConverter4Config
from tools.data_converter.truckdrive.utils import (
    AEVA_COL,
    AEVA_DIR,
    AEVA_N_COLUMNS,
    AEVA_REFERENCE_FRAME,
    BBOX_DIR,
    CAMERA_READOUT_US,
    DONE_DIR,
    EGO_CLASSES,
    MASK_EXPECTED_SHARE,
    MASK_NAME_INVALID,
    POSE_MAX_RESIDUAL_M,
    RADAR_COL,
    RADAR_DIR,
    RADAR_N_COLUMNS,
    RADAR_SENSOR_FRAMES,
    RIG_FRAME,
    SENSOR_SETS,
    SceneArchive,
    TFTree,
    box_time_lag_us,
    camera_kind,
    list_scenes,
    ncore_sensor_id,
    ns_to_us,
    parse_trajectory,
    read_points,
    rig_origin_for_scene,
    trim_trajectory,
)
from tools.data_converter.validate_sequence import ROAD_Z_WARN_M, measure_road_height


def _convert(truckdrive_dir: str, output_dir: str, scene: str, **overrides: Any) -> str:
    """Convert one scene; returns its sequence meta path (which need not exist for a skipped scene)"""
    kwargs: Dict[str, Any] = dict(
        root_dir=truckdrive_dir,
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
        sequence_ids=(scene,),
        zarr_format=2,
    )
    kwargs.update(overrides)
    config = TruckDriveConverter4Config(**kwargs)
    TruckDriveConverter4.convert(config)
    return sequence_meta_path(output_dir, scene)


def _expected_rig_origin_offset(tf: TFTree, scene: str) -> List[float]:
    """The per-scene offset the converter must record: base_link in velodyne minus the axle height"""
    config, sha256 = read_rig_origin_config(RIG_ORIGIN_JSON)
    return [float(v) for v in rig_origin_for_scene(tf, int(scene.split("_")[1]), config, sha256).offset_m]


def _assert_rig_on_road(test: unittest.TestCase, meta_path: str) -> None:
    """TD-R7 b: the road plane passes within ROAD_Z_WARN_M (0.15 m) of the rig origin (a banked road may still tilt
    against rig z, which the validator reports as a WARN)"""
    loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(meta_path)]))
    rh = measure_road_height(loader)
    test.assertIsNotNone(rh.road_z_m, "no road plane")
    test.assertLessEqual(
        abs(float(cast(float, rh.road_z_m))),
        ROAD_Z_WARN_M,
        f"road z {rh.road_z_m}, pitch {rh.pitch_deg}, roll {rh.roll_deg}, {rh.frames_with_plane} frames",
    )


def _T_rig_source(meta_path: str) -> np.ndarray:
    rig_origin = cast(Dict[str, Any], sequence_generic_meta(meta_path)["rig_origin"])
    return np.asarray(rig_origin["T_rig_source"], dtype=np.float64).reshape(4, 4)


class TestTruckDriveConverter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truckdrive_dir = os.environ.get("TRUCKDRIVE_DIR")
        if cls.truckdrive_dir is None:
            raise unittest.SkipTest("TRUCKDRIVE_DIR not set -- skipping TruckDrive integration tests")
        cls.scene = os.environ.get("TRUCKDRIVE_SCENE") or ""
        if not cls.scene:
            scenes = list_scenes(UPath(cls.truckdrive_dir))
            assert scenes, f"No complete TruckDrive scenes found under {cls.truckdrive_dir}"
            cls.scene = scenes[0]
        cls.archive = SceneArchive(UPath(cls.truckdrive_dir) / cls.scene)
        cls.tf = TFTree(cls.archive.read_json("calibrations", "calib_tf_tree_full.json"))

        cls._tempdir = tempfile.TemporaryDirectory(prefix="truckdrive_test_")
        # the whole scene with every sensor (--sensor-set all), to compare against the full trajectory and source data
        cls.meta = _convert(cls.truckdrive_dir, cls._tempdir.name, cls.scene, trim_to_labels=False)
        cls.source_meta: Optional[str] = None
        cls.T_rig_source = _T_rig_source(cls.meta)
        cls.reader = SequenceComponentGroupsReader([UPath(cls.meta)])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.T_world_world_global = cls.static[("world", "world_global")].astype(np.float64)
        cls.interp = PoseInterpolator(cls.T_rig_world.astype(np.float64), cls.pose_ts)

        poses_zip = cls.archive.zip("poses")
        assert poses_zip is not None
        cls.traj_sync_keys, t_ns, cls.T_world_aeva = parse_trajectory(poses_zip.read("gt_trajectory.txt").decode())
        cls.traj_ts_us = ns_to_us(t_ns)
        cls.traj_kept = slice(
            *trim_trajectory((t_ns - t_ns[0]) / 1e9, cls.T_world_aeva[:, :3, 3], POSE_MAX_RESIDUAL_M)[:2]
        )

    @classmethod
    def tearDownClass(cls):
        cls.archive.close()
        cls._tempdir.cleanup()

    def _require(self, zip_name: str) -> None:
        if self.archive.zip(zip_name) is None:
            self.skipTest(f"scene has no {zip_name}.zip")

    def _rig_to_scene_world(self, timestamps_us: np.ndarray) -> np.ndarray:
        return self.T_world_world_global @ self.interp.interpolate_to_timestamps(timestamps_us, dtype=np.float64)

    # --- Poses ----------------------------------------------------------------

    def test_rig_trajectory_matches_gt_trajectory(self):
        """rig poses reproduce gt_trajectory (aeva forward center) @ T_aeva_velodyne @ T_rig_source (the velodyne frame
        moved to the road below base_link), except for the end poses trimmed for being off the smooth trajectory."""
        T_expected = (
            self.T_world_aeva[self.traj_kept] @ self.tf.transform(RIG_FRAME, AEVA_REFERENCE_FRAME) @ self.T_rig_source
        )
        T = self._rig_to_scene_world(self.traj_ts_us[self.traj_kept])
        np.testing.assert_allclose(T[:, :3, 3], T_expected[:, :3, 3], atol=5e-3)
        np.testing.assert_allclose(T[:, :3, :3], T_expected[:, :3, :3], atol=1e-4)

    def test_world_global_anchor(self):
        self.assertIn(("world", "world_global"), self.static)
        deviations = np.linalg.norm(self.T_rig_world - np.eye(4, dtype=np.float32), axis=(1, 2))
        self.assertLess(deviations.min(), 1e-3)

    # --- Cameras --------------------------------------------------------------

    def test_cameras_rolling_shutter_pinhole(self):
        self._require("camera")
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        self.assertGreater(len(cameras), 0)
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for camera_id, reader in cameras.items():
            params = intrinsics.get_camera_model_parameters(camera_id)
            self.assertIsInstance(params, IdealPinholeCameraModelParameters)
            params = cast(IdealPinholeCameraModelParameters, params)
            self.assertEqual(params.shutter_type, ShutterType.ROLLING_TOP_TO_BOTTOM)
            np.testing.assert_array_equal(params.resolution, [3848, 2168])
            windows = np.diff(reader.frames_timestamps_us.astype(np.int64), axis=1)
            np.testing.assert_array_equal(windows, CAMERA_READOUT_US)
            self.assertIn((camera_id, "rig"), self.static)

    def test_invalid_masks(self):
        """Each camera has the ``invalid`` mask: mode L, 0 / 255, camera resolution, share in its lens band."""
        self._require("camera")
        masks = list(self.reader.open_component_readers(MasksComponent.Reader).values())[0]
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for camera_id in self.reader.open_component_readers(CameraSensorComponent.Reader):
            self.assertIn(MASK_NAME_INVALID, masks.get_camera_mask_names(camera_id), camera_id)
            image = masks.get_camera_mask_image(camera_id, MASK_NAME_INVALID)
            self.assertEqual(image.mode, "L")
            resolution = intrinsics.get_camera_model_parameters(camera_id).resolution
            self.assertEqual(tuple(image.size), tuple(int(v) for v in resolution))
            values = np.asarray(image)
            self.assertTrue(set(np.unique(values).tolist()) <= {0, 255})
            lo, hi = MASK_EXPECTED_SHARE[camera_kind(camera_id)]
            share = float((values == 255).mean())
            self.assertTrue(lo <= share <= hi, f"{camera_id}: invalid share {share:.4f} outside [{lo}, {hi}]")

    # --- Rig origin (COM) -----------------------------------------------------

    def test_rig_origin_on_road(self):
        _assert_rig_on_road(self, self.meta)

    def test_rig_origin_metadata(self):
        expected = _expected_rig_origin_offset(self.tf, self.scene)
        self.assertEqual(rig_origin_metadata_problems(self.meta, expected), [])
        rig_origin = cast(Dict[str, Any], sequence_generic_meta(self.meta)["rig_origin"])
        self.assertEqual(rig_origin["extra"]["tf_frame"], "base_link")

    def test_pose_invariance_to_rig_origin(self):
        cls = type(self)
        if cls.source_meta is None:
            cls.source_meta = _convert(
                str(self.truckdrive_dir),
                f"{self._tempdir.name}/source",
                self.scene,
                trim_to_labels=False,
                rig_origin="source",
            )
        self.assertEqual(pose_invariance_problems(cls.source_meta, self.meta), [])

    # --- Lidars ---------------------------------------------------------------

    def test_lidars_unit_norm(self):
        self._require("lidar")
        lidars = self.reader.open_component_readers(LidarSensorComponent.Reader)
        self.assertIn("lidar_aeva_forward_center_wide", lidars)
        for lidar_id, reader in lidars.items():
            self.assertGreater(reader.frames_count, 0, lidar_id)
            ts = int(reader.frames_timestamps_us[reader.frames_count // 2, 1])
            norms = np.linalg.norm(reader.get_frame_ray_bundle_data(ts, "direction"), axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    def test_aeva_rays_reproduce_source_world_points(self):
        """Stored Aeva rays (all units) map back to the source joint cloud via the trajectory."""
        self._require("lidar")
        lidars = self.reader.open_component_readers(LidarSensorComponent.Reader)
        members = self.archive.members("lidar", f"{AEVA_DIR}/", ".bin")
        t_ns, _, member = members[len(members) // 2]
        ts = int(ns_to_us(t_ns))
        cloud = read_points(self.archive.read("lidar", member), AEVA_N_COLUMNS, np.float64)
        T_world_aeva = PoseInterpolator(self.T_world_aeva, self.traj_ts_us).interpolate_to_timestamps(
            np.array([ts]), dtype=np.float64
        )[0]
        src_world = cloud[:, :3] @ T_world_aeva[:3, :3].T + T_world_aeva[:3, 3]

        reconstructed = []
        for lidar_id, reader in lidars.items():
            if not lidar_id.startswith("lidar_aeva") or ts not in set(reader.frames_timestamps_us[:, 1].tolist()):
                continue
            d = reader.get_frame_ray_bundle_data(ts, "direction").astype(np.float64)
            r = reader.get_frame_ray_bundle_return_data(ts, "distance_m", 0).astype(np.float64)
            pt_ts = reader.get_frame_ray_bundle_data(ts, "timestamp_us")
            T = self._rig_to_scene_world(pt_ts) @ self.static[(lidar_id, "rig")].astype(np.float64)
            reconstructed.append(np.einsum("nij,nj->ni", T[:, :3, :3], d * r[:, None]) + T[:, :3, 3])
        rec = np.concatenate(reconstructed)
        self.assertGreater(len(rec), 0.99 * len(src_world))  # only near self-returns are dropped
        from scipy.spatial import KDTree

        err = KDTree(src_world).query(rec)[0]
        self.assertLess(
            float(np.percentile(err, 99)), 0.02, f"p99 Aeva round-trip error {np.percentile(err, 99):.4f} m"
        )

    def test_ouster_frames_are_raw_sweeps(self):
        self._require("lidar")
        lidars = self.reader.open_component_readers(LidarSensorComponent.Reader)
        ousters = [lid for lid in lidars if lid.startswith("lidar_ouster")]
        if not ousters:
            self.skipTest("no Ouster sweeps in this scene")
        for lidar_id in ousters:
            spans = np.diff(lidars[lidar_id].frames_timestamps_us.astype(np.int64), axis=1)[:, 0]
            self.assertTrue(np.all((spans > 20_000) & (spans < 110_000)), f"{lidar_id}: unexpected sweep spans")

    # --- Radar ----------------------------------------------------------------

    def test_radar_reproduces_native_polar_coordinates(self):
        radars = self.reader.open_component_readers(RadarSensorComponent.Reader)
        if self.archive.zip("radar") is None:
            self.skipTest("scene has no radar")
        # every stored radar has frames; a radar is left out only if it has no detections in the sequence interval
        interval = self.reader.sequence_timestamp_interval_us
        detecting = set()
        for t_ns, _, member in self.archive.members("radar", f"{RADAR_DIR}/", ".bin"):
            if int(ns_to_us(t_ns)) in interval:
                ids = read_points(self.archive.read("radar", member), RADAR_N_COLUMNS, np.float64)[
                    :, RADAR_COL["sensor_id"]
                ]
                detecting |= {
                    ncore_sensor_id(RADAR_SENSOR_FRAMES[int(s)]) for s in np.unique(ids) if s in RADAR_SENSOR_FRAMES
                }
        self.assertTrue(all(reader.frames_count > 0 for reader in radars.values()))
        self.assertEqual(set(radars), detecting)
        t_ns, _, member = self.archive.members("radar", f"{RADAR_DIR}/", ".bin")[10]
        cloud = read_points(self.archive.read("radar", member), RADAR_N_COLUMNS, np.float64)
        ts = int(ns_to_us(t_ns))
        for sid, frame in RADAR_SENSOR_FRAMES.items():
            reader = radars.get(ncore_sensor_id(frame))
            det = cloud[cloud[:, RADAR_COL["sensor_id"]] == sid]
            if reader is None or not len(det) or ts not in set(reader.frames_timestamps_us[:, 1].tolist()):
                continue
            d = reader.get_frame_ray_bundle_data(ts, "direction")
            r = reader.get_frame_ray_bundle_return_data(ts, "distance_m", 0)
            np.testing.assert_allclose(np.sort(r), np.sort(det[:, RADAR_COL["range_radar"]]), atol=0.01)
            az = np.sort(np.arctan2(d[:, 1], d[:, 0]))
            np.testing.assert_allclose(az, np.sort(det[:, RADAR_COL["azimuth"]]), atol=2e-3)

    # --- Cuboids --------------------------------------------------------------

    def test_cuboids_reference_camera_times_and_contain_points(self):
        cuboid_readers = self.reader.open_component_readers(CuboidsComponent.Reader)
        self.assertEqual(len(cuboid_readers), 1)
        observations = list(list(cuboid_readers.values())[0].get_observations())
        self.assertGreater(len(observations), 0)
        self.assertTrue(
            all(
                o.reference_frame_id == "rig" and o.reference_frame_timestamp_us == o.timestamp_us for o in observations
            )
        )
        self.assertFalse(any(o.class_id.startswith("ego_") for o in observations))

        # box times are the Aeva times of their sync keys minus the scene's box time lag (27.9 ms, or the median
        # annotation file-name lag where those lags are irregular)
        aeva_ts_of_sync = {int(k): int(t) for k, t in zip(self.traj_sync_keys, self.traj_ts_us)}
        file_lags = [
            aeva_ts_of_sync[int(k)] - int(ns_to_us(t))
            for t, k, _ in self.archive.members("annotations", f"{BBOX_DIR}/", ".json")
            if int(k) in aeva_ts_of_sync
        ]
        lag = box_time_lag_us(file_lags)
        aeva_ts_of_box_ts = {t - lag: t for t in aeva_ts_of_sync.values()}
        self.assertTrue(all(o.timestamp_us in aeva_ts_of_box_ts for o in observations), f"lag {lag} us")

        # Static boxes (signs, obstructions) near the truck enclose the Aeva points of their sync key once both are
        # placed in the world with the rig pose at their own time (at highway speed the typical ~28 ms between the two
        # moves the rig by ~1 m)
        if self.archive.zip("lidar") is None:
            return
        members = {int(ns_to_us(t)): m for t, _, m in self.archive.members("lidar", f"{AEVA_DIR}/", ".bin")}
        T_rig_aeva = self.static[(AEVA_REFERENCE_FRAME, "rig")].astype(np.float64)  # stored extrinsic
        by_ts: Dict[int, list] = {}
        for o in observations:
            by_ts.setdefault(o.timestamp_us, []).append(o)
        near = occupied = 0
        for box_ts in sorted(by_ts)[::5][:12]:
            aeva_ts = aeva_ts_of_box_ts[box_ts]
            static = [
                o
                for o in by_ts[box_ts]
                if o.class_id in ("traffic_sign", "road_obstruction") and np.hypot(*o.bbox3.centroid[:2]) < 40.0
            ]
            if not static or aeva_ts not in members:
                continue
            T_world_rig_box, T_world_rig_aeva = self._rig_to_scene_world(np.array([box_ts, aeva_ts], dtype=np.uint64))
            cloud = read_points(self.archive.read("lidar", members[aeva_ts]), AEVA_N_COLUMNS, np.float64)
            T_world_aeva = T_world_rig_aeva @ T_rig_aeva
            xyz_world = cloud[:, :3] @ T_world_aeva[:3, :3].T + T_world_aeva[:3, 3]
            boxes = []
            for o in static:
                box = transform_bbox(o.bbox3.to_array().astype(np.float64), T_world_rig_box)
                box[3:6] += 0.4
                boxes.append(box)
            inside = is_within_3d_bboxes(xyz_world, np.stack(boxes))
            near += len(boxes)
            occupied += int((inside.sum(axis=0) >= 3).sum())
        if near < 5:
            self.skipTest("too few static boxes near the truck")
        self.assertGreater(occupied / near, 0.5, f"{occupied}/{near} static boxes hold Aeva points")

    def test_track_ids_identify_single_objects(self):
        """A track id has at most one box per timestamp and a single class (Tracking_ID is numbered per class)."""
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        per_timestamp: Dict[tuple, int] = {}
        classes: Dict[str, set] = {}
        for o in observations:
            per_timestamp[(o.track_id, o.timestamp_us)] = per_timestamp.get((o.track_id, o.timestamp_us), 0) + 1
            classes.setdefault(o.track_id, set()).add(o.class_id)
        self.assertEqual(sum(1 for v in per_timestamp.values() if v > 1), 0, "track ids shared by several boxes")
        self.assertEqual(sum(1 for v in classes.values() if len(v) > 1), 0, "track ids spanning several classes")

    def test_aeva_intensity_in_unit_range(self):
        self._require("lidar")
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)["lidar_aeva_forward_center_wide"]
        ts = int(reader.frames_timestamps_us[0, 1])
        intensity = reader.get_frame_ray_bundle_return_data(ts, "intensity", 0)
        self.assertTrue(np.all((intensity >= 0) & (intensity <= 1)))
        self.assertIn("aeva_time_offset_us", reader.get_frame_generic_data_names(ts))
        self.assertTrue(str(reader.generic_meta_data["per_point_time"]).startswith("snapshot"))
        self.assertEqual(AEVA_COL["sensor_id"], 7)


class TestTruckDriveTrimmedToLabels(unittest.TestCase):
    """By default only the scene's longest run of label instants is converted, labelled from start to end."""

    @classmethod
    def setUpClass(cls):
        truckdrive_dir = os.environ.get("TRUCKDRIVE_DIR")
        if truckdrive_dir is None:
            raise unittest.SkipTest("TRUCKDRIVE_DIR not set -- skipping TruckDrive integration tests")
        scene = os.environ.get("TRUCKDRIVE_SCENE") or list_scenes(UPath(truckdrive_dir))[0]
        cls._tempdir = tempfile.TemporaryDirectory(prefix="truckdrive_trim_test_")
        TruckDriveConverter4.convert(
            TruckDriveConverter4Config(
                root_dir=truckdrive_dir,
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
                sequence_ids=(scene,),
                zarr_format=2,
                min_labelled_seconds=0.0,  # any scene with labels
            )
        )
        cls.reader = SequenceComponentGroupsReader([UPath(cls._tempdir.name) / scene / f"{scene}.json"])

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def test_scene_is_labelled_throughout(self):
        window = cast(Dict[str, Any], self.reader.generic_meta_data["label_window"])
        interval = self.reader.sequence_timestamp_interval_us
        period = int(window["label_period_us"])
        observations = list(self.reader.open_component_readers(CuboidsComponent.Reader)["default"].get_observations())
        instants = np.unique([o.timestamp_us for o in observations]).astype(np.int64)
        self.assertEqual(len(instants), window["label_instants"])
        self.assertLess(int(instants[0]) - interval.start, period // 2)
        self.assertLess(interval.end - int(instants[-1]), max(period // 2, CAMERA_READOUT_US + 20_000))
        self.assertLessEqual(int(np.diff(instants).max()), 1.5 * period)
        # every camera has a frame starting at each box instant (the box time is the camera readout start)
        for camera_id, camera in self.reader.open_component_readers(CameraSensorComponent.Reader).items():
            starts = camera.frames_timestamps_us[:, 0].astype(np.int64)
            nearest = np.abs(starts[None, :] - instants[:, None]).min(axis=1)
            self.assertLess(int(np.median(nearest)), 20_000, camera_id)
        poses = list(self.reader.open_component_readers(PosesComponent.Reader).values())[0]
        _, pose_ts = poses.get_dynamic_pose("rig", "world")
        self.assertEqual((int(pose_ts[0]), int(pose_ts[-1])), (interval.start, interval.end))


class TestTruckDriveProduction(unittest.TestCase):
    """The 2.0 arguments (convert_args_ncorev2.txt) on a selected scene (ego_labelled_scenes.txt, e.g. scene_28_1):
    exactly the 21 sensors, each covering the clip, both ego tracks, the rig on the road, the Aeva timing and the box
    time."""

    @classmethod
    def setUpClass(cls):
        truckdrive_dir = os.environ.get("TRUCKDRIVE_DIR")
        if truckdrive_dir is None:
            raise unittest.SkipTest("TRUCKDRIVE_DIR not set -- skipping TruckDrive integration tests")
        cls.scene = os.environ.get("TRUCKDRIVE_SCENE") or list_scenes(UPath(truckdrive_dir))[0]
        archive = SceneArchive(UPath(truckdrive_dir) / cls.scene)
        try:
            ouster = archive.subfolders("lidar", "ouster/")
        finally:
            archive.close()
        if len(ouster) < 3:
            raise unittest.SkipTest(f"{cls.scene} has {len(ouster)} Ouster folders, not 3 (a dropped batch)")
        cls._tempdir = tempfile.TemporaryDirectory(prefix="truckdrive_production_test_")
        cls.meta = _convert(
            truckdrive_dir,
            cls._tempdir.name,
            cls.scene,
            sensor_set="cams11_aeva7_ouster3",
            min_sensor_coverage=0.95,
            min_ego_label_share=0.95,
            keep_ego_vehicle=True,
        )
        cls.reader = SequenceComponentGroupsReader([UPath(cls.meta)])

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def test_exactly_the_21_sensors(self):
        cameras = set(self.reader.open_component_readers(CameraSensorComponent.Reader))
        lidars = set(self.reader.open_component_readers(LidarSensorComponent.Reader))
        radars = set(self.reader.open_component_readers(RadarSensorComponent.Reader))
        self.assertEqual(cameras | lidars, set(SENSOR_SETS["cams11_aeva7_ouster3"] or ()))
        self.assertEqual(radars, set())

    def test_coverage(self):
        for readers in (
            self.reader.open_component_readers(CameraSensorComponent.Reader),
            self.reader.open_component_readers(LidarSensorComponent.Reader),
        ):
            for sensor_id, reader in readers.items():
                coverage = cast(Dict[str, Any], reader.generic_meta_data["coverage"])
                self.assertGreaterEqual(float(coverage["value"]), 0.95, sensor_id)
        marker = json.loads((UPath(self._tempdir.name) / DONE_DIR / f"{self.scene}.json").read_text())
        self.assertEqual(marker["produced"], [self.scene])

    def test_ego_tracks(self):
        observations = list(
            list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0].get_observations()
        )
        instants = {o.timestamp_us for o in observations}
        self.assertTrue(all(o.class_id == o.track_id for o in observations if o.class_id in EGO_CLASSES))
        for ego in ("ego_cab", "ego_trailer"):  # M4: both labelled at >= 95 % of the instants
            boxes = [o for o in observations if o.track_id == ego]
            self.assertEqual(len(boxes), len({o.timestamp_us for o in boxes}), ego)  # one box per instant
            self.assertGreaterEqual(len(boxes), 0.95 * len(instants), ego)
        meta = sequence_generic_meta(self.meta)
        self.assertEqual(sorted(cast(List[str], meta["ego_track_classes"])), sorted(EGO_CLASSES))
        ego_tracks = cast(Dict[str, Any], meta["ego_tracks"])
        for ego in ("ego_cab", "ego_trailer"):
            self.assertGreaterEqual(float(ego_tracks[ego]["instants_covered"]), 0.95, ego)

    def test_rig_origin_on_road(self):
        """TD-R7 b with the fused Aeva + Ouster road fit: |z| <= 0.15 m"""
        _assert_rig_on_road(self, self.meta)

    def test_timing(self):
        """Sign plates: the box time is right (|eps| <= 10 ms) and the Aeva cloud is a snapshot (|slope| <= 3 m/s)"""
        result = check_clip(self.meta)
        if result["eps_ms_median"] is None:
            self.skipTest(f"{result['n_signs']} usable sign observations")
        self.assertLessEqual(abs(float(result["eps_ms_median"])), 10.0, result)
        if result["slope_m_s_median"] is not None:
            self.assertLessEqual(abs(float(result["slope_m_s_median"])), 3.0, result)


class TestTruckDriveSkip(unittest.TestCase):
    """Skipped scenes: a done marker with the reason, no output. TRUCKDRIVE_SKIP_SCENE (e.g. scene_35_33) has a camera
    without frames (sensor_coverage); TRUCKDRIVE_EGO_SKIP_SCENE (e.g. scene_35_6) has cab but no trailer labels
    (ego_labels_incomplete)."""

    def _skip(self, env: str, reason: str) -> Dict[str, Any]:
        truckdrive_dir, scene = os.environ.get("TRUCKDRIVE_DIR"), os.environ.get(env)
        if truckdrive_dir is None or scene is None:
            self.skipTest(f"TRUCKDRIVE_DIR / {env} not set")
        with tempfile.TemporaryDirectory(prefix="truckdrive_skip_test_") as out:
            meta = _convert(
                truckdrive_dir, out, scene, sensor_set="cams11_aeva7_ouster3", keep_ego_vehicle=True
            )  # fmt: skip
            self.assertFalse(UPath(meta).exists())
            self.assertFalse((UPath(out) / scene).exists())
            marker = json.loads((UPath(out) / DONE_DIR / f"{scene}.json").read_text())
            self.assertEqual(marker["produced"], [])
            skipped = cast(Dict[str, Any], marker["skipped"])
            self.assertEqual(skipped["reason"], reason)
            self.assertIn(scene, (UPath(out) / "skipped_scenes.tsv").read_text())
            return skipped

    def test_camera_without_frames(self):
        skipped = self._skip("TRUCKDRIVE_SKIP_SCENE", "sensor_coverage")
        zero = [k for k, c in skipped["coverage"].items() if c.get("value") == 0]
        self.assertTrue(any(k.startswith("camera_") for k in zero), skipped["coverage"])

    def test_trailer_not_labelled(self):
        skipped = self._skip("TRUCKDRIVE_EGO_SKIP_SCENE", "ego_labels_incomplete")
        self.assertGreaterEqual(skipped["details"]["ego_cab_share"], 0.95)
        self.assertLess(skipped["details"]["ego_trailer_share"], 0.95)


if __name__ == "__main__":
    unittest.main()
