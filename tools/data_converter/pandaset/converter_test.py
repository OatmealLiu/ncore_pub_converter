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
first one found); run it on 001 (no repeated camera frames) and 054 (sparse cameras).

The ``itar`` run also converts the sequence with ``--rig-origin source`` (pose invariance).
"""

import dataclasses
import os
import tempfile
import unittest

from typing import Any, Dict, List, Literal, cast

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
from tools.data_converter.converter_test_utils import (
    pose_invariance_problems,
    rig_origin_metadata_problems,
    road_height_status,
    sequence_generic_meta,
    sequence_meta_path,
)
from tools.data_converter.converter_utils import FRAME_DROP_REASONS, RigOrigin, load_rig_origin
from tools.data_converter.pandaset.converter import RIG_ORIGIN_JSON, PandasetConverter4, PandasetConverter4Config
from tools.data_converter.pandaset.utils import (
    CAMERA_MAP,
    LIDAR_MAP,
    PANDASET_CATEGORY_MAP,
    T_POSE_RIG,
    list_sequences,
    pandargt_rows_fingerprint,
    pose_from_json,
    read_json,
    read_pickle_gz,
    select_cuboids,
)
from tools.data_converter.validate_sequence import PASS


def _convert(pandaset_dir: str, output_dir: str, sequence_id: str, **overrides: Any) -> str:
    """Convert one sequence; returns its sequence meta path"""
    kwargs: Dict[str, Any] = dict(
        root_dir=pandaset_dir,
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
    )
    kwargs.update(overrides)
    PandasetConverter4.convert(PandasetConverter4Config(**kwargs))
    return sequence_meta_path(output_dir, sequence_id)


def _json(meta: Any) -> Dict[str, Any]:
    """Generic metadata as a plain dict"""
    return cast(Dict[str, Any], meta)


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

        cls.meta = _convert(
            cls.pandaset_dir,
            cls.output_dir,
            cls.sequence_id,
            store_type=cls.store_type,
            zarr_format=cls.zarr_format,
        )
        cls.reader = SequenceComponentGroupsReader([UPath(cls.meta)])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")
        cls.T_world_world_global = cls.static[("world", "world_global")].astype(np.float64)

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def _extra_conversion(self, name: str, **overrides: Any) -> str:
        """Additional conversion of the test sequence (itar run only)"""
        if self.store_type != "itar":
            self.skipTest("additional conversions run with the itar store only")
        overrides = {"store_type": self.store_type, "zarr_format": self.zarr_format, **overrides}
        return _convert(str(self.pandaset_dir), f"{self.output_dir}/{name}", self.sequence_id, **overrides)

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

    def test_camera_frame_accounting(self):
        """Every source frame accounted for; stored times strictly increasing, on the trigger grid or recovered."""
        t_L = np.rint(np.array(read_json(self.seq_dir / "lidar" / "timestamps.json")) * 1e6).astype(np.int64)
        for cam_id, reader in self.reader.open_component_readers(CameraSensorComponent.Reader).items():
            meta = _json(reader.generic_meta_data)
            accounting, detail = meta["frame_accounting"], meta["pandaset_camera_frames"]
            self.assertEqual(accounting["source_frames"], len(t_L), cam_id)
            self.assertEqual(accounting["kept"] + sum(accounting["dropped"].values()), accounting["source_frames"])
            self.assertEqual(accounting["kept"], reader.frames_count, cam_id)
            self.assertTrue(set(accounting["dropped"]) <= set(FRAME_DROP_REASONS), cam_id)
            ends = reader.frames_timestamps_us[:, 1].astype(np.int64)
            self.assertTrue(np.all(np.diff(ends) > 0), cam_id)
            trigger = detail["trigger"]
            for t in ends.tolist():
                source = _json(reader.get_frame_generic_meta_data(t))["timestamp_source"]
                if source == "recovered_trigger" or not trigger["ok"]:
                    continue
                residual = np.abs(t - (t_L + trigger["offset_us"])).min()
                self.assertLessEqual(residual, trigger["tolerance_us"], f"{cam_id} frame at {t} off the trigger grid")

    def test_camera_poses_match_pandaset(self):
        """rig trajectory @ static extrinsic reproduces PandaSet's own camera world poses (PandaSet-timed frames;
        the pose of the member whose index is the capture's sweep, else of the first member)."""
        t_L = np.rint(np.array(read_json(self.seq_dir / "lidar" / "timestamps.json")) * 1e6).astype(np.int64)
        for cam_id, reader in self.reader.open_component_readers(CameraSensorComponent.Reader).items():
            poses = read_json(self.seq_dir / "camera" / CAMERA_MAP[cam_id] / "poses.json")
            offset_us = _json(reader.generic_meta_data)["pandaset_camera_frames"]["trigger"]["offset_us"]
            times, T_source = [], []
            for t in reader.frames_timestamps_us[:, 1].astype(np.int64).tolist():
                frame_meta = _json(reader.get_frame_generic_meta_data(t))
                if frame_meta["timestamp_source"] != "pandaset" or not (self.pose_ts[0] <= t <= self.pose_ts[-1]):
                    continue
                members: List[int] = list(frame_meta["pandaset_source_indices"])
                sweep = int(np.abs(t - (t_L + offset_us)).argmin())
                times.append(t)
                T_source.append(pose_from_json(poses[sweep if sweep in members else members[0]]))
            self.assertGreater(len(times), 0, cam_id)
            T_world_cam = self._rig_to_pandaset_world(np.array(times, dtype=np.uint64)) @ self.static[(cam_id, "rig")]
            T_ps = np.stack(T_source)
            dt = np.linalg.norm(T_world_cam[:, :3, 3] - T_ps[:, :3, 3], axis=1)
            R_err = Rotation.from_matrix(np.einsum("nji,njk->nik", T_world_cam[:, :3, :3], T_ps[:, :3, :3]))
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

    def test_lidar_frame_accounting(self):
        """Both LiDARs account for every source frame; skipped lidar_front frames are listed with a reason; the
        duplicate_window skips are exactly the frames whose sweep repeats the previous frame's (per-point times;
        lidar_front frame 79 in 001, frames 1 and 79 in 054)."""
        repeats: Dict[str, List[int]] = {lidar_id: [] for lidar_id in LIDAR_MAP}
        previous: Dict[str, Any] = {}
        for frame in range(len(read_json(self.seq_dir / "lidar" / "timestamps.json"))):
            df = read_pickle_gz(self.seq_dir / "lidar" / f"{frame:02d}.pkl.gz")
            for lidar_id, d in LIDAR_MAP.items():
                fp = pandargt_rows_fingerprint(df[df["d"] == d])
                if fp[0] and fp == previous.get(lidar_id):
                    repeats[lidar_id].append(frame)
                previous[lidar_id] = fp
        for lidar_id, reader in self.reader.open_component_readers(LidarSensorComponent.Reader).items():
            meta = _json(reader.generic_meta_data)
            accounting = meta["frame_accounting"]
            self.assertEqual(accounting["kept"] + sum(accounting["dropped"].values()), accounting["source_frames"])
            self.assertEqual(accounting["kept"], reader.frames_count, lidar_id)
            skipped = meta.get("skipped_frames", [])
            self.assertEqual(len(skipped), sum(accounting["dropped"].values()), lidar_id)
            for entry in skipped:
                self.assertIn(entry["reason"], ("duplicate_window", "non_monotonic_window", "outside_interval"))
            self.assertIn("measured", meta["per_point_time"])
            duplicates = [e["pandaset_frame_index"] for e in skipped if e["reason"] == "duplicate_window"]
            self.assertEqual(duplicates, repeats[lidar_id], lidar_id)
            self.assertEqual(accounting["dropped"].get("duplicate_window", 0), len(repeats[lidar_id]), lidar_id)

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
        t_L = np.rint(np.array(read_json(self.seq_dir / "lidar" / "timestamps.json")) * 1e6).astype(np.int64)
        lidar_ts = int(t_L[frame])
        # The frame's boxes: stamped at t_L (lidar-frame) or at their capture time in [t_L - 105 ms, t_L + 5 ms]
        lo, hi = int(t_L[frame - 1]) + 5_000, lidar_ts + 5_000
        cars = [o for o in observations if lo < o.timestamp_us <= hi and o.class_id == "car"]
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

    def test_cuboid_capture_times(self):
        """``--cuboid-time capture`` (the default): Pandar64 boxes stamped within [t_L - 105 ms, t_L + 5 ms], PandarGT
        boxes within their sweep window +- 5 ms; boxes of a lidar whose sweep repeats the previous frame's are dropped;
        every track's stamps strictly increase in frame (storage) order."""
        default = {f.name: f.default for f in dataclasses.fields(PandasetConverter4Config)}["cuboid_time"]
        if default == "capture":
            meta_path = self.meta
        else:
            meta_path = self._extra_conversion("capture", cuboid_time="capture", no_cameras=True, no_lidars=True)
        cuboids = list(
            SequenceComponentGroupsReader([UPath(meta_path)]).open_component_readers(CuboidsComponent.Reader).values()
        )[0]
        meta = _json(cuboids.generic_meta_data)["cuboid_time"]
        self.assertEqual(meta["mode"], "capture")
        stamps: Dict[str, List[int]] = {}  # in storage order
        for o in cuboids.get_observations():
            self.assertEqual(o.timestamp_us, o.reference_frame_timestamp_us)
            stamps.setdefault(o.track_id, []).append(int(o.timestamp_us))
        self.assertEqual(sum(meta["sources"].values()), sum(len(v) for v in stamps.values()))
        for uuid, ts in stamps.items():
            self.assertTrue(all(b > a for a, b in zip(ts, ts[1:])), f"{uuid}: stamps not strictly increasing {ts}")

        t_L = np.rint(np.array(read_json(self.seq_dir / "lidar" / "timestamps.json")) * 1e6).astype(np.int64)
        expected: Dict[str, List[Any]] = {}  # uuid -> [window] in frame order
        dropped: Dict[str, int] = {}  # frame -> boxes of a repeated sweep (frames that drop any)
        previous: Dict[int, Any] = {}
        for k, t in enumerate(t_L.tolist()):
            lidar = read_pickle_gz(self.seq_dir / "lidar" / f"{k:02d}.pkl.gz")
            repeated = set()
            for d in (0, 1):  # every frame's sweeps, with or without boxes
                fp = pandargt_rows_fingerprint(lidar[lidar["d"] == d])
                if fp[0] and previous.get(d) == (k - 1, fp):
                    repeated.add(d)
                previous[d] = (k, fp)
            path = self.seq_dir / "annotations" / "cuboids" / f"{k:02d}.pkl.gz"
            if not path.exists():
                continue
            rows = select_cuboids(read_pickle_gz(path), True)
            rows = rows[[PANDASET_CATEGORY_MAP.get(label) is not None for label in rows["label"]]]  # stored labels
            gt_t = lidar[lidar["d"] == 1]["t"].to_numpy()
            gt_window = (round(gt_t.min() * 1e6), round(gt_t.max() * 1e6)) if len(gt_t) else (t, t)
            for uuid, sensor in zip(rows["uuid"].astype(str), rows["cuboids.sensor_id"]):
                if (1 if sensor == 1 else 0) in repeated:
                    dropped[str(k)] = dropped.get(str(k), 0) + 1
                    continue
                window = (gt_window[0] - 5_000, gt_window[1] + 5_000) if sensor == 1 else (t - 105_000, t + 5_000)
                expected.setdefault(uuid, []).append(window)
        self.assertEqual(meta["dropped_repeated_sweep"]["frames"], dropped)
        self.assertEqual(meta["dropped_repeated_sweep"]["boxes"], sum(dropped.values()))
        # the stored stamps fall in their frames' windows in order; the missing ones were stamped at or before their
        # track's previous box (sweep seam) and are counted in the meta
        not_after = 0
        for uuid, windows in expected.items():
            if uuid not in stamps:  # unmapped label
                continue
            k = 0
            for stamp in stamps[uuid]:
                while k < len(windows) and not windows[k][0] <= stamp <= windows[k][1]:
                    k += 1
                self.assertLess(k, len(windows), f"{uuid}: stamp {stamp} outside its frames' windows {windows}")
                k += 1
            not_after += len(windows) - len(stamps[uuid])
        not_after_meta = meta["dropped_not_after_previous"]
        self.assertEqual(not_after, not_after_meta["boxes"])
        # every such drop is listed with its LiDAR and its step from the track's previous stamp (<= 0)
        self.assertEqual(len(not_after_meta["drops"]), not_after)
        self.assertEqual(sum(not_after_meta["frames"].values()), not_after)
        for drop in not_after_meta["drops"]:
            self.assertIn(drop["lidar"], LIDAR_MAP)
            self.assertLessEqual(drop["step_us"], 0, drop)
            self.assertIn(str(drop["frame"]), not_after_meta["frames"])

    def test_vehicle_pose_is_pandaset_pose(self):
        """The rig trajectory is PandaSet's lidar/poses.json (re-axed), moved by the rig origin."""
        lidar_ts = np.rint(np.array(read_json(self.seq_dir / "lidar" / "timestamps.json")) * 1e6).astype(np.uint64)
        T_ps = np.stack([pose_from_json(e) for e in read_json(self.seq_dir / "lidar" / "poses.json")])
        T_rig_source = RigOrigin.from_meta(sequence_generic_meta(self.meta)["rig_origin"]).T_rig_source
        T = self._rig_to_pandaset_world(lidar_ts)
        np.testing.assert_allclose(T[:, :3, 3], (T_ps @ T_POSE_RIG @ T_rig_source)[:, :3, 3], atol=1e-3)

    # --- Rig origin (COM) -----------------------------------------------------

    def test_rig_origin_on_road(self):
        status, message = road_height_status(self.meta)
        self.assertEqual(status, PASS, message)

    def test_rig_origin_metadata(self):
        expected = load_rig_origin(RIG_ORIGIN_JSON, mode="dataset").offset_m
        self.assertEqual(rig_origin_metadata_problems(self.meta, expected), [])

    def test_pose_invariance_to_rig_origin(self):
        source_meta = self._extra_conversion("source", rig_origin="source")
        self.assertEqual(pose_invariance_problems(source_meta, self.meta), [])


if __name__ == "__main__":
    unittest.main()
