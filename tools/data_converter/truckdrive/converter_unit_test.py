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

"""Data-free tests of the TruckDrive converter on tiny synthetic scenes (the 21-sensor set, coverage, skips, rig origin,
ego tracks and the ego-label rule, masks, template dims, inventory and summary)."""

import dataclasses
import hashlib
import json
import tempfile
import unittest
import zipfile

from pathlib import Path
from typing import Any, Dict, List, Optional, cast
from unittest import mock

import numpy as np

from click.testing import CliRunner
from upath import UPath

from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PosesComponent,
    RadarSensorComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.cli import cli
from tools.data_converter.truckdrive import converter as td_converter
from tools.data_converter.truckdrive import utils as td_utils
from tools.data_converter.truckdrive.converter import TruckDriveConverter4, TruckDriveConverter4Config
from tools.data_converter.truckdrive.inventory import inventory_scene, summarize_root
from tools.data_converter.truckdrive.synthetic_scene import VELODYNE_TO_BASE_LINK, make_scene, tf_tree
from tools.data_converter.truckdrive.utils import (
    AEVA7,
    CAMS11,
    CAMS15_EXTRA,
    OUSTER3,
    OUSTER_N_COLUMNS,
    SENSOR_SETS,
    TFTree,
    ns_to_us,
    parse_member_stem,
)
from tools.data_converter.validate_sequence import PASS, _judge_road_height, measure_road_height


TWENTY_ONE = SENSOR_SETS["cams11_aeva7_ouster3"] or ()


def _json(value: Any) -> Dict[str, Any]:
    return cast(Dict[str, Any], value)


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="td_unit_")
        self.root = Path(self._tmp.name) / "raw"
        self.out = Path(self._tmp.name) / "out"
        self.rig_origin_json = Path(self._tmp.name) / "rig_origin.json"
        self.write_rig_origin(0.48, {})
        patcher = mock.patch.object(td_converter, "RIG_ORIGIN_JSON", UPath(self.rig_origin_json))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_rig_origin(self, axle: float, by_batch: Dict[str, float]) -> None:
        self.rig_origin_json.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "dataset": "truckdrive",
                    "source_frame": "truckdrive:velodyne",
                    "definition": "test",
                    "method": "tf_frame_on_road",
                    "axle_height_m": axle,
                    "axle_height_m_by_batch": by_batch,
                }
            )
        )

    def convert(self, scenes: List[str], out: Optional[Path] = None, **overrides: Any) -> None:
        kwargs: Dict[str, Any] = dict(
            root_dir=str(self.root),
            output_dir=str(out or self.out),
            no_cameras=False,
            camera_ids=None,
            no_lidars=False,
            lidar_ids=None,
            no_radars=False,
            radar_ids=None,
            verbose=False,
            debug=False,
            debug_port=5678,
            sequence_ids=tuple(scenes),
            store_type="itar",
            zarr_format=2,
            sensor_set="cams11_aeva7_ouster3",
            min_sensor_coverage=0.95,
            min_labelled_seconds=1.0,
            keep_ego_vehicle=True,
        )
        kwargs.update(overrides)
        TruckDriveConverter4.convert(TruckDriveConverter4Config(**kwargs))

    def marker(self, scene: str, out: Optional[Path] = None) -> Dict[str, Any]:
        return json.loads(((out or self.out) / "_done" / f"{scene}.json").read_text())

    def meta(self, scene: str, out: Optional[Path] = None) -> str:
        return str((out or self.out) / scene / f"{scene}.json")

    def assert_skipped(self, scene: str, reason: str) -> Dict[str, Any]:
        self.assertFalse((self.out / scene).exists())
        self.assertFalse((self.out / ".staging" / scene).exists())
        marker = self.marker(scene)
        self.assertEqual(marker["produced"], [])
        self.assertEqual(marker["skipped"]["reason"], reason)
        return marker


class TestSkipPath(_Base):
    def test_scene_missing_one_camera_is_skipped_and_listed(self):
        cams = [c for c in CAMS11 + CAMS15_EXTRA if c != "sideward_left_back_wide"]
        make_scene(self.root, cameras=cams)
        self.convert(["scene_10_900"])
        marker = self.assert_skipped("scene_10_900", "sensor_coverage")
        self.assertEqual(marker["skipped"]["missing_cameras"], ["camera_sideward_left_back_wide"])
        self.assertEqual(marker["skipped"]["coverage"]["camera_sideward_left_back_wide"]["value"], 0.0)
        tsv = (self.out / "skipped_scenes.tsv").read_text()
        self.assertIn("camera_sideward_left_back_wide=0.000", tsv)

    def test_scene_missing_aeva_unit_is_skipped_and_listed(self):
        make_scene(self.root, aeva_ids=[1, 2, 3, 4, 6, 7])
        self.convert(["scene_10_900"])
        marker = self.assert_skipped("scene_10_900", "sensor_coverage")
        self.assertEqual(marker["skipped"]["missing_lidars"], ["lidar_aeva_sideward_left_wide"])
        self.assertEqual(marker["skipped"]["coverage"]["lidar_aeva_sideward_left_wide"]["value"], 0.0)

    def test_run_continues_after_skip(self):
        make_scene(self.root, "scene_10_901", cameras=CAMS11[1:])
        make_scene(self.root, "scene_10_902")
        self.convert(["scene_10_901", "scene_10_902"])
        self.assert_skipped("scene_10_901", "sensor_coverage")
        self.assertEqual(self.marker("scene_10_902")["produced"], ["scene_10_902"])
        self.assertTrue(Path(self.meta("scene_10_902")).exists())
        summary = summarize_root(UPath(self.out))
        self.assertEqual((summary["converted"], summary["skipped"]), (1, 1))

    def test_aeva_unit_without_valid_returns_is_discarded_at_post_check(self):
        make_scene(self.root, close_points_unit=5)
        self.convert(["scene_10_900"])
        marker = self.assert_skipped("scene_10_900", "sensor_coverage")
        self.assertEqual(marker["skipped"]["stage"], "post_check")
        self.assertEqual(marker["skipped"]["coverage"]["lidar_aeva_sideward_left_wide"]["value"], 0.0)

    def test_existing_clip_is_not_overwritten(self):
        make_scene(self.root)
        self.convert(["scene_10_900"])
        files = sorted((self.out / "scene_10_900").iterdir())
        before = {p.name: (p.stat().st_mtime_ns, hashlib.md5(p.read_bytes()).hexdigest()) for p in files}
        self.convert(["scene_10_900"])
        after = {p.name: (p.stat().st_mtime_ns, hashlib.md5(p.read_bytes()).hexdigest()) for p in files}
        self.assertEqual(before, after)


class TestSensorSet(_Base):
    def test_15_camera_scene_writes_exactly_the_21_sensors(self):
        """T-U4: 11 cameras, 7 Aeva, 3 Ouster; the 4 extra cameras and the radars are dropped"""
        make_scene(self.root)
        self.convert(["scene_10_900"])
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])
        cameras = reader.open_component_readers(CameraSensorComponent.Reader)
        lidars = reader.open_component_readers(LidarSensorComponent.Reader)
        self.assertEqual(set(cameras), {f"camera_{n}" for n in CAMS11})
        self.assertEqual(set(lidars), set(AEVA7) | set(OUSTER3))
        self.assertEqual(reader.open_component_readers(RadarSensorComponent.Reader), {})
        static = dict(list(reader.open_component_readers(PosesComponent.Reader).values())[0].get_static_poses())
        sensors = {k[0] for k in static if k[1] == "rig"}
        self.assertEqual(sensors, set(TWENTY_ONE))
        intrinsics = list(reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        masks = list(reader.open_component_readers(MasksComponent.Reader).values())[0]
        for camera_id in cameras:
            self.assertIn("invalid", list(masks.get_camera_mask_names(camera_id)))
        for name in CAMS15_EXTRA:
            with self.assertRaises(Exception):
                intrinsics.get_camera_model_parameters(f"camera_{name}")
        meta = _json(SequenceLoaderV4(reader).generic_meta_data)
        self.assertEqual(
            set(meta["truckdrive_dropped_sensors"]),
            {f"camera_{n}" for n in CAMS15_EXTRA} | {s for s in self._tf_frames() if s.startswith("radar_")},
        )
        self.assertEqual(meta["converter"]["name"], "truckdrive-v4")
        self.assertEqual(cameras["camera_forward_center_medium"].frames_count, 50)
        self.assertEqual(self.marker("scene_10_900")["sensor_set"], "cams11_aeva7_ouster3")

    def _tf_frames(self) -> List[str]:
        return [e["child_frame_id"].replace("radar_conti542_", "radar_") for e in tf_tree(CAMS11).values()]

    def test_ouster_written_with_file_time_plus_rel_time_and_no_radar(self):
        """T-U16: the Ousters hold raw sweeps with per-point time = the file timestamp of the zip listing + rel_time
        (rel_time starts 7 ms after the file time here, so the frame start is not the file time); no radar; with
        --sensor-set all the radars are written too"""
        make_scene(self.root, ouster_rel_offset_ns=7_000_000)
        self.convert(["scene_10_900"])
        names = [p.name for p in (self.out / "scene_10_900").iterdir()]
        self.assertFalse([n for n in names if "radar" in n])
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])
        lidar = reader.open_component_readers(LidarSensorComponent.Reader)["lidar_ouster_forward_center"]
        meta = _json(lidar.generic_meta_data)
        self.assertEqual(meta["per_point_time"], "measured: file timestamp + rel_time")
        self.assertEqual(meta["time_shift_us"], 0)
        self.assertGreaterEqual(_json(meta["coverage"])["value"], 0.95)
        # the expected first sweep from the raw listing: the first file whose whole sweep lies inside the interval
        interval = SequenceLoaderV4(reader).sequence_timestamp_interval_us
        raw = zipfile.ZipFile(self.root / "scene_10_900" / "lidar.zip")
        listing = sorted(
            (parse_member_stem(m)[1], m) for m in raw.namelist() if m.startswith("ouster/forward_center/points/")
        )
        expected = None
        for file_ns, member in listing:
            rel = np.frombuffer(raw.read(member), np.float32).reshape(-1, OUSTER_N_COLUMNS)[:, 4].astype(np.int64)
            times = ns_to_us(file_ns + rel).astype(np.int64)
            if int(times.min()) in interval and int(times.max()) in interval:
                expected = (file_ns, times)
                break
        assert expected is not None
        start, end = (int(v) for v in lidar.frames_timestamps_us[0])
        ts = np.asarray(lidar.get_frame_ray_bundle_data(end, "timestamp_us"), dtype=np.int64)
        np.testing.assert_array_equal(np.sort(ts), np.sort(expected[1]))
        self.assertEqual(start, int(ns_to_us(expected[0] + 7_000_000)))  # file timestamp + the first rel_time
        self.assertEqual((start, end), (int(ts.min()), int(ts.max())))
        all_out = Path(self._tmp.name) / "all"
        self.convert(["scene_10_900"], out=all_out, sensor_set="all")
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900", all_out))])
        lidars = reader.open_component_readers(LidarSensorComponent.Reader)
        self.assertEqual(sum(i.startswith("lidar_ouster_") for i in lidars), 3)
        self.assertEqual(len(reader.open_component_readers(RadarSensorComponent.Reader)), 8)

    def test_sensor_set_mismatch_at_post_check(self):
        """A written sensor the selection does not list (the post-check's bug guard): sensor_set_mismatch, no clip"""
        make_scene(self.root)
        real = td_converter.scene_sensors

        def drop_one(*args: Any, **kwargs: Any) -> Any:
            sensors = real(*args, **kwargs)
            sel = sensors.selection
            listed = tuple(s for s in sel.sensors if s != "lidar_aeva_sideward_left_wide")
            return dataclasses.replace(sensors, selection=dataclasses.replace(sel, sensors=listed))

        with mock.patch.object(td_converter, "scene_sensors", side_effect=drop_one):
            self.convert(["scene_10_900"])
        marker = self.assert_skipped("scene_10_900", "sensor_set_mismatch")
        self.assertEqual(marker["skipped"]["stage"], "post_check")
        self.assertIn("lidar_aeva_sideward_left_wide", marker["skipped"]["details"]["written"])
        self.assertNotIn("lidar_aeva_sideward_left_wide", marker["skipped"]["details"]["expected"])
        self.assertIn("sensor_set_mismatch", (self.out / "skipped_scenes.tsv").read_text())

    def test_sensor_set_all_honours_the_selection_flags(self):
        """--sensor-set all writes only the sensors that --camera-id / --lidar-id / --no-radars leave"""
        make_scene(self.root)
        lidars = ("lidar_aeva_forward_center_wide", "lidar_ouster_sideward_left")
        self.convert(
            ["scene_10_900"], sensor_set="all", camera_ids=("camera_forward_center_medium",), lidar_ids=lidars,
            no_radars=True,
        )  # fmt: skip
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])
        cameras = set(reader.open_component_readers(CameraSensorComponent.Reader))
        self.assertEqual(cameras, {"camera_forward_center_medium"})
        self.assertEqual(set(reader.open_component_readers(LidarSensorComponent.Reader)), set(lidars))
        self.assertEqual(reader.open_component_readers(RadarSensorComponent.Reader), {})
        dropped = set(_json(SequenceLoaderV4(reader).generic_meta_data)["truckdrive_dropped_sensors"])
        for sensor_id in ("camera_forward_left_narrow", "lidar_ouster_forward_center", "radar_forward_left_high"):
            self.assertIn(sensor_id, dropped)
        self.assertEqual(self.marker("scene_10_900")["sensor_set"], "all")


class TestCoverage(_Base):
    def test_aeva_unit_at_90_percent_is_skipped(self):
        make_scene(self.root, aeva_coverage={"lidar_aeva_sideward_left_wide": 0.90})
        self.convert(["scene_10_900"])
        self.assert_skipped("scene_10_900", "sensor_coverage")
        self.assertIn("lidar_aeva_sideward_left_wide=0.900", (self.out / "skipped_scenes.tsv").read_text())

    def test_aeva_unit_at_96_percent_is_converted(self):
        make_scene(self.root, aeva_coverage={"lidar_aeva_sideward_left_wide": 0.96})
        self.convert(["scene_10_900"])
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])
        lidar = reader.open_component_readers(LidarSensorComponent.Reader)["lidar_aeva_sideward_left_wide"]
        self.assertAlmostEqual(_json(lidar.generic_meta_data)["coverage"]["value"], 0.96, places=4)

    def test_ouster_at_90_percent_is_skipped(self):
        make_scene(self.root, ouster_coverage={"forward_center": 0.90})
        self.convert(["scene_10_900"])
        self.assert_skipped("scene_10_900", "sensor_coverage")
        self.assertIn("lidar_ouster_forward_center=0.900", (self.out / "skipped_scenes.tsv").read_text())

    def test_scene_with_ouster_packets_only_is_skipped(self):
        """Batches 5-14 store 3 ms Ouster packets, no sweeps: no Ouster coverage"""
        make_scene(self.root, ouster_mode="packets")
        self.convert(["scene_10_900"])
        marker = self.assert_skipped("scene_10_900", "sensor_coverage")
        for unit in OUSTER3:
            self.assertEqual(marker["skipped"]["coverage"][unit]["value"], 0.0)
            self.assertEqual(marker["skipped"]["coverage"][unit]["reason"], "packets")
        make_scene(self.root, "scene_10_904", ouster=False)
        self.convert(["scene_10_904"])
        self.assertEqual(
            self.assert_skipped("scene_10_904", "sensor_coverage")["skipped"]["missing_lidars"], list(OUSTER3)
        )

    def test_camera_at_94_percent_is_skipped(self):
        make_scene(self.root, camera_coverage={"forward_center_medium": 0.94})
        self.convert(["scene_10_900"])
        marker = self.assert_skipped("scene_10_900", "sensor_coverage")
        self.assertEqual(marker["skipped"]["stage"], "pre_check")
        self.assertFalse((self.out / ".staging").exists() and any((self.out / ".staging").iterdir()))
        self.assertIn("camera_forward_center_medium=0.940", (self.out / "skipped_scenes.tsv").read_text())


class TestRigOrigin(_Base):
    def test_rig_origin_on_road(self):
        make_scene(self.root)
        self.convert(["scene_10_900"])
        source_out = Path(self._tmp.name) / "source"
        self.convert(["scene_10_900"], out=source_out, rig_origin="source")
        new = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))]), "default")
        old = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900", source_out))]), "default")
        o = VELODYNE_TO_BASE_LINK + [0.0, 0.0, -0.48]
        t = np.array([int(new.get_camera_sensor("camera_forward_center_medium").frames_timestamps_us[5, 1])], np.uint64)
        for sensor_id in TWENTY_ONE:
            a = np.asarray(new.pose_graph.evaluate_poses(sensor_id, "world_global", t), dtype=np.float64)
            b = np.asarray(old.pose_graph.evaluate_poses(sensor_id, "world_global", t), dtype=np.float64)
            np.testing.assert_allclose(a, b, atol=1e-5, err_msg=sensor_id)
            ea = np.asarray(new.pose_graph.evaluate_poses(sensor_id, "rig", t), dtype=np.float64).reshape(4, 4)
            eb = np.asarray(old.pose_graph.evaluate_poses(sensor_id, "rig", t), dtype=np.float64).reshape(4, 4)
            np.testing.assert_allclose(ea[:3, 3], eb[:3, 3] - o, atol=1e-5, err_msg=sensor_id)
        meta = _json(new.generic_meta_data)["rig_origin"]
        for key in ("tf_frame", "tf_base_link_in_source_m", "tf_base_link_rotation_deg", "axle_height_m", "batch"):
            self.assertIn(key, meta["extra"])
        cub_new = {(c.track_id, c.timestamp_us): c for c in new.get_cuboid_track_observations()}
        cub_old = {(c.track_id, c.timestamp_us): c for c in old.get_cuboid_track_observations()}
        self.assertEqual(set(cub_new), set(cub_old))
        for key, c in cub_new.items():
            np.testing.assert_allclose(c.bbox3.centroid, np.asarray(cub_old[key].bbox3.centroid) - o, atol=1e-4)
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])
        poses = list(reader.open_component_readers(PosesComponent.Reader).values())[0]
        T, _ = poses.get_dynamic_pose("rig", "world")
        np.testing.assert_allclose(T[0], np.eye(4), atol=1e-6)
        status, message = _judge_road_height(measure_road_height(new), 0.15, 0.25)
        self.assertEqual(status, PASS, message)
        # the re-origin changes poses only: the rays of every LiDAR are identical
        for lidar_id in AEVA7 + OUSTER3:
            a, b = new.get_lidar_sensor(lidar_id), old.get_lidar_sensor(lidar_id)
            np.testing.assert_array_equal(a.frames_timestamps_us, b.frames_timestamps_us)
            for i in (0, a.frames_count - 1):
                np.testing.assert_array_equal(a.get_frame_ray_bundle_direction(i), b.get_frame_ray_bundle_direction(i))
                np.testing.assert_array_equal(
                    a.get_frame_ray_bundle_return_distance_m(i, 0), b.get_frame_ray_bundle_return_distance_m(i, 0)
                )

    def test_axle_height_by_batch_and_missing_base_link(self):
        self.write_rig_origin(0.48, {"10": 0.52})
        make_scene(self.root)
        self.convert(["scene_10_900"])
        meta = _json(
            SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])).generic_meta_data
        )
        self.assertAlmostEqual(meta["rig_origin"]["offset_m"][2], VELODYNE_TO_BASE_LINK[2] - 0.52, places=6)
        make_scene(self.root, "scene_10_903", with_base_link=False)
        self.convert(["scene_10_903"])
        self.assert_skipped("scene_10_903", "no_base_link")

    def test_source_mode_reproduces_old_layout(self):
        make_scene(self.root)
        self.convert(["scene_10_900"], rig_origin="source")
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])
        static = dict(list(reader.open_component_readers(PosesComponent.Reader).values())[0].get_static_poses())
        tf = TFTree(tf_tree(CAMS11 + CAMS15_EXTRA))
        for sensor_id in TWENTY_ONE:
            frame = sensor_id.replace("camera_", "camera_leopard_") if sensor_id.startswith("camera_") else sensor_id
            np.testing.assert_allclose(static[(sensor_id, "rig")], tf.transform(frame, "velodyne"), atol=1e-6)
        meta = _json(SequenceLoaderV4(reader).generic_meta_data)
        self.assertEqual(meta["rig_origin"]["offset_m"], [0.0, 0.0, 0.0])
        self.assertEqual({k[0] for k in static if k[1] == "rig"}, set(TWENTY_ONE))


class TestEgo(_Base):
    def test_ego_tracks_fixed_ids_one_per_instant(self):
        """M4: both shares 1.0 -> converted; the shares are recorded in ego_tracks"""
        make_scene(self.root)
        self.convert(["scene_10_900"])
        loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))]), "default")
        observations = list(loader.get_cuboid_track_observations())
        ego = [o for o in observations if o.class_id in ("ego_cab", "ego_trailer")]
        self.assertTrue(ego)
        self.assertTrue(all(o.track_id == o.class_id for o in ego))
        keys = [(o.track_id, o.timestamp_us) for o in ego]
        self.assertEqual(len(keys), len(set(keys)))
        meta = _json(loader.generic_meta_data)
        self.assertEqual(meta["ego_track_classes"], ["ego_cab", "ego_trailer"])
        self.assertNotIn("vehicle-bbox", meta)
        self.assertEqual(meta["ego_tracks"]["ego_cab"]["instants_covered"], 1.0)
        self.assertEqual(meta["ego_tracks"]["ego_trailer"]["instants_covered"], 1.0)

    def test_incomplete_ego_labels_are_skipped(self):
        """M4: trailer at 0.5, cab at 0.9, or no ego boxes at all -> ego_labels_incomplete, no output, shares listed"""
        make_scene(self.root, "scene_35_930", ego_shares={"ego_trailer": 0.5})
        make_scene(self.root, "scene_35_931", ego_shares={"ego_cab": 0.9})
        make_scene(self.root, "scene_35_932", ego_shares={"ego_cab": 0.0, "ego_trailer": 0.0})
        self.convert(["scene_35_930", "scene_35_931", "scene_35_932"])
        details = {}
        for scene in ("scene_35_930", "scene_35_931", "scene_35_932"):
            marker = self.assert_skipped(scene, "ego_labels_incomplete")
            details[scene] = marker["skipped"]["details"]
            self.assertEqual(marker["skipped"]["threshold"], 0.95)
        self.assertEqual(details["scene_35_930"], {"ego_cab_share": 1.0, "ego_trailer_share": 0.5})
        self.assertEqual(details["scene_35_931"], {"ego_cab_share": 0.9, "ego_trailer_share": 1.0})
        self.assertEqual(details["scene_35_932"], {"ego_cab_share": 0.0, "ego_trailer_share": 0.0})
        tsv = (self.out / "skipped_scenes.tsv").read_text()
        self.assertIn("ego_labels_incomplete", tsv)
        self.assertIn("ego_trailer_share", tsv)
        # no effect with --sensor-set all
        plain = Path(self._tmp.name) / "all"
        self.convert(["scene_35_930"], out=plain, sensor_set="all")
        self.assertEqual(self.marker("scene_35_930", plain)["produced"], ["scene_35_930"])

    def test_ego_labels_checked_again_at_the_post_check(self):
        """The post-check reads the written ego_tracks: with the pre-check passed (patched here), a 0.5 trailer share
        is still caught (stage post_check), and nothing stays in place"""
        make_scene(self.root, "scene_35_940", ego_shares={"ego_trailer": 0.5})
        with mock.patch.object(td_converter, "ego_label_shares", return_value={"ego_cab": 1.0, "ego_trailer": 1.0}):
            self.convert(["scene_35_940"])
        marker = self.assert_skipped("scene_35_940", "ego_labels_incomplete")
        self.assertEqual(marker["skipped"]["stage"], "post_check")
        self.assertEqual(marker["skipped"]["details"], {"ego_cab_share": 1.0, "ego_trailer_share": 0.5})

    def test_excluded_scene_is_skipped(self):
        """scene_41_3 (vehicle boxes below the road) is skipped with bad_labels by the converter and the inventory;
        the inventory still measures its label sanity"""
        make_scene(self.root, "scene_41_3")
        self.convert(["scene_41_3"])
        marker = self.assert_skipped("scene_41_3", "bad_labels")
        self.assertIn("below the road", marker["skipped"]["details"])
        self.assertIn("bad_labels", (self.out / "skipped_scenes.tsv").read_text())
        result = inventory_scene((str(self.root), "scene_41_3", {"sensor_set": "cams11_aeva7_ouster3"}))
        row = result["row"]
        self.assertEqual((row["status"], row["reason"]), ("skipped", "bad_labels"))
        self.assertEqual(row["sunken_tracks"], 0)  # the synthetic boxes sit on the road
        self.assertGreater(result["sanity"]["near_tracks"], 0)
        # no effect with --sensor-set all
        plain = Path(self._tmp.name) / "all"
        self.convert(["scene_41_3"], out=plain, sensor_set="all")
        self.assertEqual(self.marker("scene_41_3", plain)["produced"], ["scene_41_3"])

    def test_v2_sensor_set_requires_keep_ego_vehicle(self):
        make_scene(self.root)
        with self.assertRaises(ValueError):
            self.convert(["scene_10_900"], keep_ego_vehicle=False)

    def test_label_window_unchanged_by_keep_ego(self):
        make_scene(self.root)
        keep = Path(self._tmp.name) / "keep"
        self.convert(["scene_10_900"], out=keep, sensor_set="all")
        plain = Path(self._tmp.name) / "plain"
        self.convert(["scene_10_900"], out=plain, sensor_set="all", keep_ego_vehicle=False)
        a = _json(
            SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900", keep))])).generic_meta_data
        )
        b = _json(
            SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900", plain))])).generic_meta_data
        )
        self.assertEqual(a["label_window"], b["label_window"])
        self.assertEqual(self.marker("scene_10_900", keep)["coverage"], self.marker("scene_10_900", plain)["coverage"])


class TestMasks(_Base):
    def test_invalid_masks_written(self):
        make_scene(self.root)
        self.convert(["scene_10_900"])
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))])
        masks = list(reader.open_component_readers(MasksComponent.Reader).values())[0]
        for name in CAMS11:
            arr = np.asarray(masks.get_camera_mask_image(f"camera_{name}", "invalid"))
            self.assertEqual(arr.shape, (54, 96))
            self.assertEqual(set(np.unique(arr).tolist()) - {0, 255}, set())
            self.assertEqual(int(arr[0, 48]), 255)  # top cap
            self.assertEqual(int(arr[27, 48]), 0)  # image centre
        plain = Path(self._tmp.name) / "nomask"
        self.convert(["scene_10_900"], out=plain, invalid_masks=False)
        reader = SequenceComponentGroupsReader([UPath(self.meta("scene_10_900", plain))])
        masks = list(reader.open_component_readers(MasksComponent.Reader).values())[0]
        self.assertEqual(list(masks.get_camera_mask_names("camera_forward_center_medium")), [])


class TestLabels(_Base):
    def test_template_dims_reclassified(self):
        table = Path(self._tmp.name) / "template_dims.tsv"
        table.write_text("class_id\tl\tw\th\tnote\nVehicle\t5.0\t2.8\t3.8\ttest\n")
        make_scene(self.root)
        self.convert(["scene_10_900"], template_dims_table=str(table))
        loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))]), "default")
        classes = {o.track_id: o.class_id for o in loader.get_cuboid_track_observations()}
        self.assertEqual(classes["Vehicle:3"], "unknown_vehicle")
        keep = Path(self._tmp.name) / "keep"
        self.convert(["scene_10_900"], out=keep, template_dims_table=str(table), template_dims_policy="keep")
        loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900", keep))]), "default")
        classes = {o.track_id: o.class_id for o in loader.get_cuboid_track_observations()}
        self.assertEqual(classes["Vehicle:3"], "vehicle")

    def test_fine_taxonomy(self):
        """--class-taxonomy fine: the snake_cased class-id; ego tracks and the template rule are unchanged"""
        table = Path(self._tmp.name) / "template_dims.tsv"
        table.write_text("class_id\tl\tw\th\tnote\nVehicle\t5.0\t2.8\t3.8\ttest\n")
        make_scene(self.root)
        self.convert(["scene_10_900"], class_taxonomy="fine", template_dims_table=str(table))
        loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900"))]), "default")
        classes = {o.track_id: o.class_id for o in loader.get_cuboid_track_observations()}
        self.assertEqual(
            classes,
            {"GeneralTrafficSign:1": "general_traffic_sign", "Vehicle-Passenger:2": "vehicle_passenger",
             "Vehicle:3": "unknown_vehicle", "ego_cab": "ego_cab", "ego_trailer": "ego_trailer"},
        )  # fmt: skip
        coarse = Path(self._tmp.name) / "coarse"
        self.convert(["scene_10_900"], out=coarse)
        loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(self.meta("scene_10_900", coarse))]), "default")
        coarse_classes = {o.track_id: o.class_id for o in loader.get_cuboid_track_observations()}
        self.assertEqual(coarse_classes["GeneralTrafficSign:1"], "traffic_sign")
        self.assertEqual(coarse_classes["Vehicle-Passenger:2"], "passenger_car")


class TestSummary(_Base):
    def test_summary_and_expected_diff(self):
        from tools.data_converter.truckdrive.inventory import summarize_root

        make_scene(self.root, "scene_10_910", cameras=CAMS11[1:])
        make_scene(self.root, "scene_10_911")
        self.convert(["scene_10_910", "scene_10_911"])
        summary = summarize_root(UPath(self.out), ["scene_10_910", "scene_10_911"])
        self.assertEqual((summary["converted"], summary["skipped"], summary["sensors_not_ok"]), (1, 1, 0))
        rows = (self.out / "converted_scenes.tsv").read_text().splitlines()
        row = dict(zip(rows[0].split("\t"), rows[1].split("\t")))
        self.assertEqual((row["scene"], row["sensors_ok"]), ("scene_10_911", "True"))
        self.assertIn("lidar_aeva_forward_center_wide=1.000", row["coverage"])
        diff = (self.out / "expected_diff.tsv").read_text().splitlines()
        self.assertEqual(len(diff), 2)
        self.assertIn("scene_10_910\tTrue\tFalse\tsensor_coverage\t0.0000", diff[1])

    def test_summary_counts_clips_without_their_sensor_set(self):
        """sensors_not_ok counts a clip whose sensors differ from its marker's sensor set; the command exits 1"""
        make_scene(self.root, "scene_10_912")
        make_scene(self.root, "scene_10_913", cameras=CAMS11[1:])
        self.convert(["scene_10_912", "scene_10_913"])
        marker_path = self.out / "_done" / "scene_10_912.json"
        marker = json.loads(marker_path.read_text())
        marker["sensor_set"] = "cams11_aeva7"  # 18 sensors; the clip holds 21
        marker_path.write_text(json.dumps(marker))
        summary = summarize_root(UPath(self.out), ["scene_10_912", "scene_10_913"])
        self.assertEqual((summary["converted"], summary["skipped"], summary["sensors_not_ok"]), (1, 1, 1))
        rows = (self.out / "converted_scenes.tsv").read_text().splitlines()
        self.assertEqual(dict(zip(rows[0].split("\t"), rows[1].split("\t")))["sensors_ok"], "False")
        result = CliRunner().invoke(cli, ["--output-dir", str(self.out), "truckdrive-summary"])
        self.assertEqual(result.exit_code, 1, result.output)


class TestStaleClips(_Base):
    def test_existing_clip_of_an_excluded_scene_is_removed(self):
        """A clip converted before its scene was excluded is not kept as already converted"""
        make_scene(self.root, "scene_41_3")
        with mock.patch.dict(td_utils.EXCLUDED_SCENES, {}, clear=True):
            self.convert(["scene_41_3"])
        self.assertTrue(Path(self.meta("scene_41_3")).exists())
        self.convert(["scene_41_3"])
        marker = self.assert_skipped("scene_41_3", "bad_labels")
        self.assertTrue(marker["skipped"]["removed_clip"])

    def test_existing_clip_failing_the_ego_rule_is_removed(self):
        """A clip written without the ego rule (--sensor-set all) does not pass as already converted with a v2 set"""
        make_scene(self.root, "scene_35_941", ego_shares={"ego_trailer": 0.5})
        self.convert(["scene_35_941"], sensor_set="all")
        self.assertTrue(Path(self.meta("scene_35_941")).exists())
        self.convert(["scene_35_941"])
        marker = self.assert_skipped("scene_35_941", "ego_labels_incomplete")
        self.assertTrue(marker["skipped"]["removed_clip"])

    def test_overwrite_with_a_skip_removes_the_old_clip(self):
        make_scene(self.root)
        self.convert(["scene_10_900"])
        make_scene(self.root, cameras=CAMS11[1:])  # the raw scene now lacks a camera
        self.convert(["scene_10_900"], overwrite=True)
        marker = self.assert_skipped("scene_10_900", "sensor_coverage")
        self.assertTrue(marker["skipped"]["removed_clip"])

    def test_ouster_time_scenes_are_skipped_by_converter_and_inventory(self):
        """OUSTER_TIME_SCENES (the per-clip Ouster check FAILs them): reason ouster_time, never shifted"""
        make_scene(self.root, "scene_28_995")
        with mock.patch.dict(td_utils.OUSTER_TIME_SCENES, {"scene_28_995": "test evidence"}):
            self.convert(["scene_28_995"])
            row = inventory_scene(
                (str(self.root), "scene_28_995", {"sensor_set": "cams11_aeva7_ouster3", "label_sanity": False})
            )["row"]
        marker = self.assert_skipped("scene_28_995", "ouster_time")
        self.assertEqual(marker["skipped"]["details"], "test evidence")
        self.assertEqual((row["status"], row["reason"]), ("skipped", "ouster_time"))
        plain = Path(self._tmp.name) / "all"
        with mock.patch.dict(td_utils.OUSTER_TIME_SCENES, {"scene_28_995": "test evidence"}):
            self.convert(["scene_28_995"], out=plain, sensor_set="all")
        self.assertEqual(self.marker("scene_28_995", plain)["produced"], ["scene_28_995"])


class TestInventory(_Base):
    def test_inventory_records_a_planning_skip(self):
        """A scene that plan_scene refuses (here: a labelled run shorter than the minimum) is a skipped row, never an
        exception that aborts a --workers inventory (round-3 review: inventory.py had lost ``as skip``); a scene
        skipped by name keeps its name reason"""
        make_scene(self.root, "scene_10_926")
        make_scene(self.root, "scene_41_3")
        opts = {"sensor_set": "cams11_aeva7_ouster3", "min_labelled_seconds": 100.0, "label_sanity": False}
        result = inventory_scene((str(self.root), "scene_10_926", opts))
        self.assertEqual((result["row"]["status"], result["row"]["reason"]), ("skipped", "short_labelled_run"))
        self.assertEqual(result["skip"]["reason"], "short_labelled_run")
        row = inventory_scene((str(self.root), "scene_41_3", opts))["row"]
        self.assertEqual((row["status"], row["reason"]), ("skipped", "bad_labels"))

    def test_inventory_selects_and_lists(self):
        from tools.data_converter.truckdrive.inventory import write_inventory

        make_scene(self.root, "scene_10_920")
        make_scene(self.root, "scene_35_921", cameras=CAMS11, radar=False)
        make_scene(self.root, "scene_10_922", cameras=CAMS11[:-1])
        make_scene(self.root, "scene_10_923", aeva_coverage={"lidar_aeva_sideward_left_wide": 0.90})
        make_scene(self.root, "scene_10_924", ouster=False)
        make_scene(self.root, "scene_35_925", ego_shares={"ego_trailer": 0.5})
        scenes = ["scene_10_920", "scene_35_921", "scene_10_922", "scene_10_923", "scene_10_924", "scene_35_925"]
        opts = dict(
            sensor_set="cams11_aeva7_ouster3",
            threshold=0.95,
            min_ego_label_share=0.95,
            trim_to_labels=True,
            min_labelled_seconds=1.0,
            max_pose_residual_m=0.5,
            label_stats=True,
        )
        results = [inventory_scene((str(self.root), s, opts)) for s in scenes]
        inv = Path(self._tmp.name) / "inv"
        summary = write_inventory(UPath(inv), results, scenes)
        self.assertEqual(summary["selected"], 2)
        self.assertEqual((inv / "selected_scenes.txt").read_text().split(), ["scene_10_920", "scene_35_921"])
        skipped = {line.split("\t")[0]: line for line in (inv / "skipped_scenes.tsv").read_text().splitlines()[1:]}
        self.assertEqual(sorted(skipped), ["scene_10_922", "scene_10_923", "scene_10_924", "scene_35_925"])
        self.assertIn("lidar_aeva_sideward_left_wide=0.900", skipped["scene_10_923"])
        self.assertIn("lidar_ouster_forward_center=0.000", skipped["scene_10_924"])
        self.assertIn("ego_labels_incomplete", skipped["scene_35_925"])
        rows = {r["row"]["scene"]: r["row"] for r in results}
        self.assertEqual((rows["scene_35_925"]["ego_cab_share"], rows["scene_35_925"]["ego_trailer_share"]), (1.0, 0.5))
        anchors = json.loads((inv / "base_link_anchors.json").read_text())
        self.assertEqual(sorted(anchors), ["scene_10_920", "scene_35_921"])
        for anchor in anchors.values():
            np.testing.assert_allclose(anchor["xy_m"] + [anchor["z_m"]], VELODYNE_TO_BASE_LINK, atol=1e-9)
        # the converter measures the same coverage for the selected scenes
        self.convert(["scene_10_920"])
        converted = self.marker("scene_10_920")["coverage"]
        inventory = next(r for r in results if r["row"]["scene"] == "scene_10_920")["row"]["coverage"]
        for item in inventory.split(","):
            sensor, value = item.split("=")
            self.assertAlmostEqual(converted[sensor]["value"], float(value), places=3, msg=sensor)


if __name__ == "__main__":
    unittest.main()
