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

"""Data-free unit tests for the shared converter helpers."""

import dataclasses
import json
import os
import subprocess
import tempfile
import unittest

from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, cast

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, MotionCompensator, se3_inverse, transform_bbox
from ncore.impl.data.types import BBox3, CuboidTrackObservation, LabelSource
from ncore.impl.data.v4.components import PosesComponent, SequenceComponentGroupsReader, SequenceComponentGroupsWriter
from tools.data_converter.converter_utils import (
    FRAME_DROP_REASONS,
    FrameAccounting,
    LabelRun,
    PublicConverterConfig,
    RigOrigin,
    RigOriginPosesWriter,
    converter_provenance,
    deskew_anchor_points,
    extend_pose_timeline,
    json_safe,
    label_runs,
    label_window_meta,
    load_rig_origin,
    longest_label_run,
    points_to_rays,
    read_sequence_list,
    restrict_pose_timeline,
    select_sequence_ids,
    sequence_meta_extras,
    source_git_state,
    static_pose_mean,
    unique_increasing,
    vehicle_bbox_meta,
)


def _pose(yaw: float, x: float, y: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = [x, y, 0.0]
    return T


class TestExtendPoseTimeline(unittest.TestCase):
    def test_constant_velocity_extrapolation(self):
        # rig moving at 10 m/s along x, poses every 100 ms
        ts = np.array([1_000_000, 1_100_000, 1_200_000], dtype=np.uint64)
        T = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.0, 1.0, 0.0), _pose(0.0, 2.0, 0.0)]).astype(np.float32)

        T_ext, ts_ext = extend_pose_timeline(T, ts, 950_000, 1_250_000)

        self.assertEqual(int(ts_ext[0]), 950_000)
        self.assertEqual(int(ts_ext[-1]), 1_250_000)
        self.assertEqual(T_ext.dtype, np.float32)
        np.testing.assert_allclose(T_ext[0][:3, 3], [-0.5, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(T_ext[-1][:3, 3], [2.5, 0.0, 0.0], atol=1e-5)

    def test_rotation_is_scaled_with_time(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.1, 0.0, 0.0)])
        T_ext, _ = extend_pose_timeline(T, ts, 0, 150_000)
        yaw = Rotation.from_matrix(T_ext[-1][:3, :3]).as_euler("xyz")[2]
        self.assertAlmostEqual(yaw, 0.15, places=6)

    def test_no_extension_needed(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([np.eye(4), np.eye(4)])
        T_ext, ts_ext = extend_pose_timeline(T, ts, 0, 100_000)
        self.assertEqual(len(T_ext), 2)
        np.testing.assert_array_equal(ts_ext, ts)

    def test_extend_pose_timeline_uses_time_and_baseline(self):
        # 15 m/s straight drive, irregular 2-10 ms pose spacing, 3 mm jitter, 100 ms extension at the end
        rng = np.random.default_rng(0)
        ts = np.cumsum(np.r_[0, rng.integers(2_000, 10_001, 400)]).astype(np.uint64)
        x = 15.0 * ts.astype(np.float64) / 1e6 + rng.normal(0.0, 0.003, len(ts))
        T = np.stack([_pose(0.0, float(v), 0.0) for v in x]).astype(np.float32)
        end = int(ts[-1]) + 100_000
        truth = 15.0 * end / 1e6
        T_ext, ts_ext = extend_pose_timeline(T, ts, int(ts[0]), end, min_baseline_us=100_000)
        self.assertEqual(int(ts_ext[-1]), end)
        self.assertLess(abs(float(T_ext[-1][0, 3]) - truth), 0.02)
        # the old Argoverse 2 rule: one pose step whatever the gap
        step = se3_inverse(T[-2].astype(np.float64)) @ T[-1].astype(np.float64)
        old = T[-1].astype(np.float64) @ step
        self.assertGreater(abs(float(old[0, 3]) - truth), 1.0)
        # baseline 0 keeps the adjacent-pair rule
        T0, _ = extend_pose_timeline(T, ts, int(ts[0]), end)
        expected = _pose(0.0, 0.0, 0.0)
        expected[0, 3] = float(T[-1][0, 3]) + (float(T[-1][0, 3]) - float(T[-2][0, 3])) * 100_000 / int(ts[-1] - ts[-2])
        self.assertAlmostEqual(float(T0[-1][0, 3]), float(expected[0, 3]), places=3)

    def test_extend_pose_timeline_baseline_at_start_and_no_gap(self):
        ts = np.arange(0, 1_000_000, 5_000, dtype=np.uint64) + 200_000
        T = np.stack([_pose(0.0, 10.0 * t / 1e6, 0.0) for t in ts.astype(np.float64)]).astype(np.float32)
        T_ext, ts_ext = extend_pose_timeline(T, ts, 50_000, int(ts[-1]), min_baseline_us=100_000)
        self.assertEqual((int(ts_ext[0]), len(ts_ext)), (50_000, len(ts) + 1))
        self.assertAlmostEqual(float(T_ext[0][0, 3]), 0.5, places=4)
        T_same, ts_same = extend_pose_timeline(T, ts, int(ts[0]), int(ts[-1]), min_baseline_us=100_000)
        np.testing.assert_array_equal(ts_same, ts)


class TestRestrictPoseTimeline(unittest.TestCase):
    def test_interpolates_boundaries_and_drops_outside_poses(self):
        # rig moving at 10 m/s along x while turning, poses every 100 ms
        ts = np.arange(0, 600_000, 100_000, dtype=np.uint64)
        T = np.stack([_pose(0.1 * i, float(i), 0.0) for i in range(len(ts))]).astype(np.float32)

        T_cut, ts_cut = restrict_pose_timeline(T, ts, 150_000, 349_999)

        np.testing.assert_array_equal(ts_cut, [150_000, 200_000, 300_000, 349_999])
        self.assertEqual(T_cut.dtype, np.float32)
        np.testing.assert_allclose(T_cut[0][:3, 3], [1.5, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(T_cut[-1][:3, 3], [3.49999, 0.0, 0.0], atol=1e-4)
        self.assertAlmostEqual(Rotation.from_matrix(T_cut[0][:3, :3]).as_euler("xyz")[2], 0.15, places=5)
        np.testing.assert_allclose(T_cut[1:3], T[2:4], atol=1e-6)

    def test_extrapolates_beyond_the_trajectory(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.0, 1.0, 0.0)])
        T_cut, ts_cut = restrict_pose_timeline(T, ts, 50_000, 150_000)
        np.testing.assert_array_equal(ts_cut, [50_000, 100_000, 150_000])
        np.testing.assert_allclose(T_cut[:, 0, 3], [0.5, 1.0, 1.5], atol=1e-9)


class TestLabelRuns(unittest.TestCase):
    def test_runs_split_at_missing_annotations(self):
        # 5 Hz annotations with one missing instant after 1.0 s and a long gap after 2.0 s
        ts = [0, 200_000, 400_000, 600_000, 800_000, 1_000_000, 1_400_000, 1_600_000, 1_800_000, 2_000_000, 5_000_000]
        runs = label_runs(ts)
        self.assertEqual(
            runs,
            [
                LabelRun(0, 1_000_000, 6, 200_000),
                LabelRun(1_400_000, 2_000_000, 4, 200_000),
                LabelRun(5_000_000, 5_000_000, 1, 200_000),
            ],
        )
        self.assertEqual(runs[0].duration_us, 1_200_000)
        # 6 instants at 5 Hz reach 1.2 s (also with jitter: 1.198 s), not 1.4 s (7 instants)
        self.assertTrue(runs[0].reaches(1.2))
        self.assertTrue(LabelRun(0, 998_000, 6, 200_000).reaches(1.2))
        self.assertFalse(runs[0].reaches(1.4))
        self.assertEqual(longest_label_run(ts), runs[0])
        # an explicit gap allowance keeps the missing instant inside the run
        self.assertEqual(label_runs(ts, max_gap_us=500_000)[0], LabelRun(0, 2_000_000, 10, 200_000))

    def test_degenerate_inputs(self):
        self.assertEqual(label_runs([]), [])
        self.assertIsNone(longest_label_run([]))
        single = longest_label_run([7, 7])
        self.assertEqual(single, LabelRun(7, 7, 1, 0))
        assert single is not None
        self.assertEqual(single.duration_us, 0)
        # equally long runs: the earliest wins
        self.assertEqual(longest_label_run([0, 100, 1_000, 1_100]), LabelRun(0, 100, 2, 100))

    def test_label_window_meta(self):
        meta = label_window_meta(LabelRun(1_000, 9_000, 5, 2_000), 0, 20_000, 3_000, 5.0, "longest_run", note="x")
        self.assertEqual(meta["labelled_s"], 0.01)
        self.assertEqual(meta["source_interval_us"], [0, 20_000])
        self.assertEqual(meta["max_label_gap_us"], 3_000)
        self.assertEqual(meta["note"], "x")
        json.dumps(meta)


class TestDeskewAnchorPoints(unittest.TestCase):
    def test_matches_motion_compensator_roundtrip(self):
        """De-skewed points re-compensated with NCore's MotionCompensator give back the anchor points."""
        ts = np.array([0, 100_000, 200_000], dtype=np.uint64)
        T_rig_world = np.stack([_pose(0.0, 0.0, 0.0), _pose(0.05, 1.5, 0.1), _pose(0.1, 3.0, 0.3)]).astype(np.float32)
        T_sensor_rig = np.eye(4, dtype=np.float32)
        T_sensor_rig[:3, 3] = [0.8, 0.0, 1.9]
        T_sensor_rig[:3, :3] = Rotation.from_euler("z", np.pi).as_matrix()

        rng = np.random.default_rng(0)
        n = 500
        pt_ts = rng.integers(0, 200_000, size=n).astype(np.uint64)
        xyz_world = rng.uniform(-30, 30, size=(n, 3))

        xyz_sensor = deskew_anchor_points(xyz_world, pt_ts, T_rig_world, ts, T_sensor_rig)

        # compensate the per-point sensor-frame points to the sensor frame at t=200 ms, then to world
        mc = MotionCompensator.from_sensor_rig("lidar", T_sensor_rig, T_rig_world, ts)
        res = mc.motion_compensate_points("lidar", xyz_sensor.astype(np.float32), pt_ts, 0, 200_000)
        T_sensor_world_end = T_rig_world[-1].astype(np.float64) @ T_sensor_rig.astype(np.float64)
        xyz_back = (T_sensor_world_end[:3, :3] @ res.xyz_e_reftime.T).T + T_sensor_world_end[:3, 3]
        np.testing.assert_allclose(xyz_back, xyz_world, atol=5e-4)

    def test_rejects_out_of_range_timestamps(self):
        ts = np.array([0, 100_000], dtype=np.uint64)
        T = np.stack([np.eye(4), np.eye(4)])
        with self.assertRaises(AssertionError):
            deskew_anchor_points(np.zeros((1, 3)), np.array([200_000], dtype=np.uint64), T, ts, np.eye(4))


class TestMisc(unittest.TestCase):
    def test_points_to_rays_filters_short_and_normalizes(self):
        xyz = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [3.0, 4.0, 0.0]])
        direction, distance, keep = points_to_rays(xyz, min_range_m=0.5)
        np.testing.assert_array_equal(keep, [False, False, True])
        np.testing.assert_allclose(distance, [5.0])
        np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-6)

    def test_sequence_list_and_selection(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("# header\n001\n\n002  # trailing comment\n")
        self.assertEqual(read_sequence_list(f.name), ["001", "002"])
        self.assertEqual(select_sequence_ids(["001", "002", "003"], None, f.name), ["001", "002"])
        self.assertEqual(select_sequence_ids(["001", "002"], ["002"], f.name), ["002"])
        self.assertEqual(select_sequence_ids(["001", "002"], None, None), ["001", "002"])
        with self.assertRaises(ValueError):
            select_sequence_ids(["001"], ["404"], None)

    def test_static_pose_mean_and_unique_increasing(self):
        T = np.stack([_pose(0.01, 1.0, 0.0), _pose(-0.01, 1.2, 0.0), _pose(0.0, 1.1, 0.0)])
        mean = static_pose_mean(T)
        np.testing.assert_allclose(mean[:3, 3], [1.1, 0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(Rotation.from_matrix(mean[:3, :3]).as_euler("xyz")[2], 0.0, places=6)
        np.testing.assert_array_equal(unique_increasing(np.array([5, 5, 6, 4, 7, 7])), [0, 2, 4])


def _random_pose(rng: np.random.Generator, scale: float = 10.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rng.normal(size=3) * 0.3).as_matrix()
    T[:3, 3] = rng.normal(size=3) * scale
    return T


def _box(reference: str, xyz=(10.0, 2.0, 0.5), yaw: float = 0.3) -> CuboidTrackObservation:
    return CuboidTrackObservation(
        track_id="t1",
        class_id="car",
        timestamp_us=1_000,
        reference_frame_id=reference,
        reference_frame_timestamp_us=1_000,
        bbox3=BBox3(centroid=(float(xyz[0]), float(xyz[1]), float(xyz[2])), dim=(4.5, 2.0, 1.5), rot=(0.0, 0.0, yaw)),
        source=LabelSource.EXTERNAL,
        source_version="v7",
    )


class TestRigOrigin(unittest.TestCase):
    OFFSET = (0.1, -0.2, -0.35)

    def _origin(self, rotation_xyz_deg=(0.0, 0.0, 0.0)) -> RigOrigin:
        return RigOrigin.from_offset(
            self.OFFSET,
            source_frame="test:src",
            definition="test",
            method="explicit",
            rotation_xyz_deg=rotation_xyz_deg,
        )

    def test_identity_is_bitwise_noop(self):
        origin = RigOrigin.identity("test:src")
        self.assertTrue(origin.is_identity)
        rng = np.random.default_rng(0)
        T32 = _random_pose(rng).astype(np.float32)
        T_traj = np.stack([_random_pose(rng) for _ in range(3)])
        for fn, T in ((origin.sensor_to_rig, T32), (origin.rig_to_world, T_traj), (origin.world_to_world_global, T32)):
            out = fn(T)
            self.assertEqual(out.dtype, T.dtype)
            np.testing.assert_array_equal(out, T)
        xyz = rng.normal(size=(5, 3)).astype(np.float32)
        np.testing.assert_array_equal(origin.points_in_rig(xyz), xyz)
        np.testing.assert_array_equal(origin.vectors_in_rig(xyz), xyz)
        boxes = [_box("rig"), _box("world_global")]
        self.assertEqual(origin.cuboid_observations(boxes), boxes)

    def test_translation_moves_extrinsics(self):
        origin = self._origin()
        T = _random_pose(np.random.default_rng(1)).astype(np.float32)
        out = origin.sensor_to_rig(T)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[:3, 3], T[:3, 3] - np.array(self.OFFSET), atol=1e-6)
        np.testing.assert_array_equal(out[:3, :3], T[:3, :3])
        np.testing.assert_array_equal(out[3], [0.0, 0.0, 0.0, 1.0])

    def test_trajectory_conjugation_keeps_anchor_identity(self):
        origin = self._origin()
        rng = np.random.default_rng(2)
        T = np.stack([_random_pose(rng), np.eye(4), _random_pose(rng)])
        out = origin.rig_to_world(T)
        np.testing.assert_array_equal(out[1], np.eye(4))
        o = np.array(self.OFFSET)
        for i in (0, 2):
            np.testing.assert_allclose(out[i][:3, :3], T[i][:3, :3], atol=1e-12)
            np.testing.assert_allclose(out[i][:3, 3], T[i][:3, 3] + (T[i][:3, :3] - np.eye(3)) @ o, atol=1e-9)

    def test_sensor_world_global_invariant(self):
        rng = np.random.default_rng(3)
        origin = RigOrigin(_random_pose(rng, 2.0), "test:src", "random", "explicit")
        T_sensor_src = _random_pose(rng)
        T_traj = np.stack([_random_pose(rng) for _ in range(5)])
        T_wg = _random_pose(rng, 1000.0)
        new = origin.world_to_world_global(T_wg) @ origin.rig_to_world(T_traj) @ origin.sensor_to_rig(T_sensor_src)
        np.testing.assert_allclose(new, T_wg @ T_traj @ T_sensor_src, atol=1e-9)

    def test_cuboids_by_reference_frame(self):
        origin = self._origin()
        for reference in ("rig", "world"):
            (out,) = origin.cuboid_observations([_box(reference)])
            np.testing.assert_allclose(out.bbox3.centroid, np.array(_box(reference).bbox3.centroid) - self.OFFSET)
            self.assertEqual((out.bbox3.dim, out.bbox3.rot), (_box(reference).bbox3.dim, _box(reference).bbox3.rot))
            self.assertEqual(dataclasses.replace(out, bbox3=_box(reference).bbox3), _box(reference))
        for reference in ("world_global", "lidar_top"):
            self.assertEqual(origin.cuboid_observations([_box(reference)]), [_box(reference)])
        # with a rotation the result equals transform_bbox
        rotated = self._origin(rotation_xyz_deg=(0.0, 0.0, 5.0))
        (out,) = rotated.cuboid_observations([_box("rig")])
        expected = transform_bbox(np.asarray(_box("rig").bbox3.to_array(), dtype=np.float64), rotated.T_source_rig)
        np.testing.assert_allclose(out.bbox3.to_array(), expected.astype(np.float32), atol=1e-5)

    def test_world_global_cuboid_lands_in_place(self):
        rng = np.random.default_rng(4)
        origin = self._origin()
        T_wg_src = _random_pose(rng, 100.0)
        box_wg = _box("world_global")
        T_box_wg = np.eye(4)
        T_box_wg[:3, :3] = Rotation.from_euler("xyz", box_wg.bbox3.rot).as_matrix()
        T_box_wg[:3, 3] = box_wg.bbox3.centroid
        # expressed in the new world through the new world -> world_global edge ...
        new = se3_inverse(origin.world_to_world_global(T_wg_src)) @ T_box_wg
        # ... equals the re-expressed old world pose
        old_world = se3_inverse(T_wg_src) @ T_box_wg
        np.testing.assert_allclose(new, origin.T_source_rig @ old_world, atol=1e-9)

    def test_meta_roundtrip(self):
        origin = RigOrigin.from_offset(
            (0.0, 0.0, -0.335),
            source_frame="argoverse2:egovehicle",
            definition="road below the egovehicle origin",
            method="dataset_constant",
            rotation_xyz_deg=(0.1, 0.0, 0.0),
            measured_road_z_m=-0.336,
            extra={"batch": 6, "xy": (1.0, 2.0)},
        )
        meta = json.loads(json.dumps(origin.to_meta()))
        back = RigOrigin.from_meta(meta)
        np.testing.assert_allclose(back.T_rig_source, origin.T_rig_source, atol=1e-12)
        self.assertEqual(
            (back.source_frame, back.definition, back.method, back.measured_road_z_m),
            ("argoverse2:egovehicle", "road below the egovehicle origin", "dataset_constant", -0.336),
        )
        self.assertEqual(dict(back.extra), {"batch": 6, "xy": [1.0, 2.0]})
        self.assertEqual(meta["offset_m"], [0.0, 0.0, -0.335])
        self.assertTrue(RigOrigin.identity("x").is_identity)

    def test_load_rig_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = UPath(tmp) / "rig_origin.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "dataset": "test",
                        "source_frame": "test:src",
                        "definition": "road below the origin",
                        "method": "dataset_constant",
                        "offset_m": [0.0, 0.0, -0.33],
                        "rotation_xyz_deg": [0.0, 0.0, 0.0],
                        "measurement": {"road_z_median_m": -0.331},
                        "vehicle": None,
                    }
                )
            )
            dataset = load_rig_origin(path, mode="dataset")
            self.assertEqual(dataset.offset_m, (0.0, 0.0, -0.33))
            self.assertEqual((dataset.method, dataset.measured_road_z_m), ("dataset_constant", -0.331))
            self.assertEqual(len(dataset.config_file_sha256 or ""), 64)
            self.assertTrue(load_rig_origin(path, mode="source").is_identity)
            explicit = load_rig_origin(path, mode="dataset", offset_override_m=(0.0, 0.0, -0.4))
            self.assertEqual((explicit.method, explicit.offset_m), ("explicit", (0.0, 0.0, -0.4)))
            with self.assertRaises(ValueError):
                load_rig_origin(path, mode="road")


def _poses_sequence(root: str, origin: RigOrigin, with_world_global: bool = True):
    interval = HalfClosedInterval.from_start_end(0, 1_000_000)
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(root) / "seq",
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=interval,
        generic_meta_data={},
        store_type="directory",
    )
    poses = writer.register_component_writer(
        RigOriginPosesWriter, "default", generic_meta_data={"calibration_type": "test"}, rig_origin=origin
    )
    T_camera_src = np.eye(4, dtype=np.float32)
    T_camera_src[:3, 3] = [1.5, 0.0, 1.6]
    rig_world = np.stack([np.eye(4), np.eye(4)]).astype(np.float32)
    rig_world[1, :3, 3] = [10.0, 1.0, 0.0]
    rig_world[1, :3, :3] = Rotation.from_euler("z", 0.2).as_matrix()
    T_wg = np.eye(4)
    T_wg[:3, 3] = [100.0, 200.0, 5.0]
    poses.store_static_pose("camera", "rig", T_camera_src)
    poses.store_dynamic_pose("rig", "world", rig_world, np.array([0, 1_000_000], dtype=np.uint64))
    if with_world_global:
        poses.store_static_pose("world", "world_global", T_wg)
    return writer, T_camera_src, rig_world, T_wg


class TestRigOriginPosesWriter(unittest.TestCase):
    def test_reexpresses_on_store(self):
        origin = RigOrigin.from_offset((0.0, 0.0, -0.35), source_frame="t", definition="t", method="explicit")
        with tempfile.TemporaryDirectory() as tmp:
            writer, T_camera_src, rig_world, T_wg = _poses_sequence(tmp, origin)
            reader = SequenceComponentGroupsReader(writer.finalize())
            poses = list(reader.open_component_readers(PosesComponent.Reader).values())[0]
            static = dict(poses.get_static_poses())
            T_rig_world, _ = poses.get_dynamic_pose("rig", "world")
            np.testing.assert_allclose(static[("camera", "rig")][:3, 3], [1.5, 0.0, 1.95], atol=1e-6)
            np.testing.assert_array_equal(T_rig_world[0], np.eye(4))
            for i in range(2):
                old = T_wg @ rig_world[i].astype(np.float64) @ T_camera_src.astype(np.float64)
                new = static[("world", "world_global")] @ T_rig_world[i] @ static[("camera", "rig")]
                np.testing.assert_allclose(new, old, atol=1e-5)
            rig_origin_meta = cast(Dict[str, Any], poses.generic_meta_data["rig_origin"])
            self.assertEqual(rig_origin_meta["offset_m"], [0.0, 0.0, -0.35])
            self.assertEqual(poses.generic_meta_data["calibration_type"], "test")

    def test_refuses_unsupported_rig_poses(self):
        origin = RigOrigin.from_offset((0.0, 0.0, -0.35), source_frame="t", definition="t", method="explicit")
        with tempfile.TemporaryDirectory() as tmp:
            writer, *_ = _poses_sequence(tmp, origin)
            poses = writer._component_writers["poses:default"]
            with self.assertRaises(ValueError):
                poses.store_static_pose("rig", "lidar", np.eye(4))
            with self.assertRaises(ValueError):
                poses.store_dynamic_pose("lidar", "world", np.stack([np.eye(4)] * 2), np.array([0, 1], dtype=np.uint64))
            poses.store_static_pose("lidar", "camera", np.eye(4))  # sensor to sensor passes

    def test_finalize_requires_world_global(self):
        origin = RigOrigin.from_offset((0.0, 0.0, -0.35), source_frame="t", definition="t", method="explicit")
        with tempfile.TemporaryDirectory() as tmp:
            writer, *_ = _poses_sequence(tmp, origin, with_world_global=False)
            with self.assertRaises(ValueError):
                writer.finalize()


class TestFrameAccounting(unittest.TestCase):
    def test_counts_and_invariant(self):
        acc = FrameAccounting(source_frames=80, window="label_window")
        acc.keep(21)
        acc.drop("outside_window", 4)
        acc.drop("duplicate_image", 50)
        acc.drop("repeated_timestamp", 5)
        self.assertEqual((acc.in_window, acc.duplicates, acc.lost), (76, 50, 5))
        self.assertEqual(
            acc.to_meta(),
            {
                "source_frames": 80,
                "in_window": 76,
                "kept": 21,
                "duplicates": 50,
                "lost": 5,
                "dropped": {"duplicate_image": 50, "outside_window": 4, "repeated_timestamp": 5},
                "window": "label_window",
            },
        )
        with self.assertRaises(ValueError):
            acc.drop("no_such_reason")
        acc.keep()
        with self.assertRaises(ValueError):  # an exception, not an assert: python -O keeps it
            acc.to_meta()
        self.assertEqual(FRAME_DROP_REASONS["duplicate_image"], "duplicate")
        self.assertEqual(FRAME_DROP_REASONS["repeated_timestamp"], "lost")


@dataclasses.dataclass(kw_only=True, slots=True)
class _TestConfig(PublicConverterConfig):
    split: Literal["train", "val"] = "val"
    window: Tuple[int, int] = (1, 2)
    path: Optional[UPath] = None


class TestProvenance(unittest.TestCase):
    def test_options_and_json(self):
        config = _TestConfig(
            output_dir="/out",
            no_cameras=False,
            camera_ids=("camera_front",),
            no_lidars=False,
            lidar_ids=None,
            no_radars=True,
            radar_ids=None,
            verbose=False,
            debug=False,
            debug_port=5678,
            zarr_format=2,
            root_dir="/raw",
            rig_origin_offset_m=(0.0, 0.0, -0.3),
            path=UPath("/a/b"),
        )
        meta = converter_provenance(config, converter_name="test-v4")
        json.dumps(meta)
        for key in ("name", "version", "git_commit", "git_dirty", "git_source", "python", "argv", "options"):
            self.assertIn(key, meta)
        self.assertEqual(meta["options"]["camera_ids"], ["camera_front"])
        self.assertEqual(meta["options"]["rig_origin_offset_m"], [0.0, 0.0, -0.3])
        self.assertEqual((meta["options"]["root_dir"], meta["options"]["path"]), ("/raw", "/a/b"))
        extras = sequence_meta_extras(
            provenance=meta, rig_origin=RigOrigin.identity("t"), static_classes=["sign", "cone", "sign"]
        )
        self.assertEqual(extras["static_classes"], ["cone", "sign"])
        self.assertTrue(json.dumps(extras))
        self.assertEqual(json_safe({"a": (1, np.float32(2.5))}), {"a": [1, 2.5]})
        self.assertEqual(vehicle_bbox_meta((1, 0, 0.8), (4.5, 2, 1.6))["dim"], [4.5, 2.0, 1.6])

    def test_frame_accounting_rejects_negative_counts(self):
        acc = FrameAccounting(source_frames=3)
        with self.assertRaises(ValueError):
            acc.keep(-1)
        with self.assertRaises(ValueError):
            acc.drop("missing_file", -2)
        with self.assertRaises(ValueError):
            FrameAccounting(source_frames=-1).to_meta()

    def test_public_config_rejects_contradicting_options(self):
        base: Dict[str, Any] = dict(root_dir="/r", output_dir="/o", no_cameras=False, camera_ids=None, no_lidars=False, lidar_ids=None,
                    no_radars=False, radar_ids=None, verbose=False, debug=False, debug_port=5678, zarr_format=2)  # fmt: skip
        PublicConverterConfig(**base)
        with self.assertRaises(ValueError):
            PublicConverterConfig(**base, rig_origin="source", rig_origin_offset_m=(0.0, 0.0, -0.3))
        with self.assertRaises(ValueError):
            PublicConverterConfig(**base, vehicle_bbox="dataset")

    def test_git_state_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / "env.json"
            env.write_text(json.dumps({"git_commit": "a" * 40, "git_dirty": False}))
            stamp = Path(tmp) / "stamp.json"
            stamp.write_text(json.dumps({"git_commit": "b" * 40, "git_dirty": True}))
            no_repo = Path(tmp) / "no_repo"
            no_repo.mkdir()
            self.assertEqual(source_git_state(str(env), stamp, no_repo)["git_source"], "env")
            self.assertEqual(source_git_state("", stamp, no_repo)["git_commit"], "b" * 40)
            self.assertEqual(source_git_state("", Path(tmp) / "missing.json", no_repo)["git_commit"], "unknown")
            # a real repository
            subprocess.run(["git", "init", "-q", str(no_repo)], check=True)
            (no_repo / "f").write_text("x")
            env_vars = {
                **os.environ,
                "GIT_AUTHOR_NAME": "t",
                "GIT_AUTHOR_EMAIL": "t@t",
                "GIT_COMMITTER_NAME": "t",
                "GIT_COMMITTER_EMAIL": "t@t",
            }
            subprocess.run(["git", "-C", str(no_repo), "add", "f"], check=True, env=env_vars)
            subprocess.run(["git", "-C", str(no_repo), "commit", "-q", "-m", "m"], check=True, env=env_vars)
            state = source_git_state("", Path(tmp) / "missing.json", no_repo)
            self.assertEqual((state["git_source"], len(state["git_commit"]), state["git_dirty"]), ("git", 40, False))
            # a stray file in an ignored local folder (the repository's .gitignore) leaves the tree clean (R2-M6)
            gitignore = Path(__file__).parents[2] / ".gitignore"
            (no_repo / ".gitignore").write_text(gitignore.read_text())
            subprocess.run(["git", "-C", str(no_repo), "add", ".gitignore"], check=True, env=env_vars)
            subprocess.run(["git", "-C", str(no_repo), "commit", "-q", "-m", "ignore"], check=True, env=env_vars)
            for folder in (".claude", ".venv", ".worktrees", "modules"):
                (no_repo / folder).mkdir()
                (no_repo / folder / "stray.json").write_text("{}")
            state = source_git_state("", Path(tmp) / "missing.json", no_repo)
            self.assertEqual((state["git_dirty"], state["git_untracked_files"]), (False, 0))
            # an untracked file makes the tree dirty (M6) and is named (R2-M6)
            (no_repo / "sub").mkdir()
            (no_repo / "sub" / "new_file.json").write_text("{}")
            state = source_git_state("", Path(tmp) / "missing.json", no_repo)
            self.assertEqual((state["git_dirty"], state["git_untracked_files"]), (True, 1))
            self.assertEqual(state["git_untracked_names"], ["sub/new_file.json"])
            # the ORD stamp path records the count and the names too
            stamp.write_text(
                json.dumps({"git_commit": "c" * 40, "git_dirty": True, "git_untracked_files": 2,
                            "git_untracked_names": ["a.py", "b/c.py"]})
            )  # fmt: skip
            state = source_git_state("", stamp, no_repo)
            self.assertEqual((state["git_untracked_files"], state["git_untracked_names"]), (2, ["a.py", "b/c.py"]))


if __name__ == "__main__":
    unittest.main()
