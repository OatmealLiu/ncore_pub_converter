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

"""Data-free unit tests for the KITTI-360 converter utilities and the converter's cuboid and label-window code."""

import dataclasses
import itertools
import tempfile
import unittest
import xml.etree.ElementTree as ET

from typing import Dict, List, Optional, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.types import BBox3, CuboidTrackObservation, LabelSource
from tools.data_converter.kitti360.converter import (
    Kitti360Converter4,
    Kitti360Converter4Config,
    merge_repeated_observations,
    segment_label_window,
)
from tools.data_converter.kitti360.utils import (
    DETECTION_LABELS,
    STATIC_CLASSES,
    T_POSE_RIG,
    DriveFrames,
    Kitti360Box,
    MeiCalibration,
    SegmentPlanParams,
    box_to_bbox3_array,
    camera_frame_mask,
    class_id_from_name,
    crop_trajectory,
    decompose_box_transform,
    fit_opencv_fisheye_to_mei,
    frame_period_us,
    gap_fill_poses,
    parse_box,
    parse_segment_id,
    plan_drive_segments,
    plan_sha1,
    plausible_pose_mask,
    read_segment_table,
    read_semantic_windows,
    segment_id,
    segment_time_limits,
    static_box_frames,
    write_segment_table,
)
from tools.data_converter.validate_sequence import FAIL, PASS, SequenceValidator


def _box_xml(transform: np.ndarray, semantic_id: int = 13, instance_id: int = 7, timestamp: int = -1) -> ET.Element:
    data = " ".join(f"{v:.9e}" for v in transform.flatten())
    return ET.fromstring(
        f"""<object1>
          <index>1</index><label>car</label><semanticId>{semantic_id}</semanticId>
          <instanceId>{instance_id}</instanceId><timestamp>{timestamp}</timestamp><dynamic>0</dynamic>
          <transform type_id="opencv-matrix"><rows>4</rows><cols>4</cols><dt>f</dt><data>{data}</data></transform>
          <start_frame>10</start_frame><end_frame>20</end_frame>
        </object1>"""
    )


def _cube_vertices(M: np.ndarray) -> np.ndarray:
    template = np.array(list(itertools.product([-0.5, 0.5], repeat=3)))
    return template @ M[:3, :3].T + M[:3, 3]


class TestKitti360Utils(unittest.TestCase):
    def test_rig_axes(self):
        # pose frame (x fwd, y right, z down) -> rig (x fwd, y left, z up)
        np.testing.assert_allclose(T_POSE_RIG[:3, 1], [0, -1, 0])
        np.testing.assert_allclose(T_POSE_RIG[:3, 2], [0, 0, -1])
        self.assertAlmostEqual(np.linalg.det(T_POSE_RIG[:3, :3]), 1.0)

    def test_box_decomposition_reproduces_vertices(self):
        R = Rotation.from_euler("xyz", [0.02, -0.01, 1.2]).as_matrix()
        M = np.eye(4)
        M[:3, :3] = R @ np.diag([4.4, 1.9, 1.6])
        M[:3, 3] = [3000.0, 370.0, 128.0]
        box = parse_box(_box_xml(M), {})
        assert box is not None
        self.assertEqual(box.name, "car")
        self.assertEqual(box.global_id, 26 * 1000 + 7)
        self.assertEqual((box.start_frame, box.end_frame, box.frame), (10, 20, -1))
        np.testing.assert_allclose(box.dim, [4.4, 1.9, 1.6], atol=1e-6)
        np.testing.assert_allclose(box.centroid, [3000.0, 370.0, 128.0])
        # rebuilding the cube from (rotation, dim, centroid) gives the same vertex set
        M2 = np.eye(4)
        M2[:3, :3] = box.rotation @ np.diag(box.dim)
        M2[:3, 3] = box.centroid
        np.testing.assert_allclose(np.sort(_cube_vertices(M), axis=0), np.sort(_cube_vertices(M2), axis=0), atol=1e-6)

    def test_mirrored_transform_keeps_vertices_heading_and_up(self):
        R = Rotation.from_euler("z", 0.7).as_matrix()
        M = np.eye(4)
        M[:3, :3] = R @ np.diag([2.0, -1.0, 3.0])  # det < 0
        rotation, dim = decompose_box_transform(M)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)
        np.testing.assert_allclose(dim, [2.0, 1.0, 3.0], atol=1e-9)
        np.testing.assert_allclose(rotation[:, 0], R[:, 0], atol=1e-9)  # heading kept
        np.testing.assert_allclose(rotation[:, 2], R[:, 2], atol=1e-9)  # up kept
        M2 = np.eye(4)
        M2[:3, :3] = rotation @ np.diag(dim)
        np.testing.assert_allclose(np.sort(_cube_vertices(M), axis=0), np.sort(_cube_vertices(M2), axis=0), atol=1e-9)

    def test_bbox3_array(self):
        M = np.eye(4)
        M[:3, :3] = Rotation.from_euler("z", 0.5).as_matrix() @ np.diag([4.0, 2.0, 1.5])
        box = parse_box(_box_xml(M, timestamp=12), {})
        assert box is not None
        arr = box_to_bbox3_array(box)
        np.testing.assert_allclose(arr[3:6], [4.0, 2.0, 1.5], rtol=1e-6)
        self.assertAlmostEqual(float(arr[8]), 0.5, places=5)
        self.assertEqual(box.frame, 12)

    def test_non_detection_class_skipped(self):
        self.assertIsNone(parse_box(_box_xml(np.eye(4), semantic_id=11), {}))  # building

    def test_class_ids(self):
        self.assertEqual(len(DETECTION_LABELS), 19)
        self.assertEqual(class_id_from_name("traffic sign"), "traffic_sign")
        for name, _ in DETECTION_LABELS.values():
            self.assertRegex(class_id_from_name(name), r"^[a-z_]+$")

    def test_plausible_pose_mask(self):
        good = np.diag([1.0, -1.0, -1.0, 1.0])  # z down
        bad = np.eye(4)
        bad[:3, :3] = Rotation.from_euler("x", 75, degrees=True).as_matrix() @ good[:3, :3]
        np.testing.assert_array_equal(plausible_pose_mask(np.stack([good, bad])), [True, False])

    def test_crop_trajectory_interpolates_boundaries(self):
        ts = np.array([0, 100_000, 200_000, 300_000], dtype=np.uint64)
        T = np.tile(np.eye(4), (4, 1, 1))
        T[:, 0, 3] = [0.0, 1.0, 2.0, 3.0]
        T_c, ts_c = crop_trajectory(T, ts, 50_000, 250_000)
        np.testing.assert_array_equal(ts_c, [50_000, 100_000, 200_000, 250_000])
        np.testing.assert_allclose(T_c[:, 0, 3], [0.5, 1.0, 2.0, 2.5])
        # boundary outside the trajectory is left for extrapolation
        T_c, ts_c = crop_trajectory(T, ts, 50_000, 400_000)
        np.testing.assert_array_equal(ts_c, [50_000, 100_000, 200_000, 300_000])

    def test_fisheye_fit_matches_mei(self):
        # calibration/image_02.yaml of KITTI-360
        mei = MeiCalibration(
            width=1400,
            height=1400,
            xi=2.2134047507854890,
            k1=1.6798235660113681e-02,
            k2=1.6548773243373522,
            p1=4.2223943394772046e-04,
            p2=4.2462134260997584e-04,
            gamma1=1.3363220825849971e03,
            gamma2=1.3357883350012958e03,
            u0=7.1694323510126321e02,
            v0=7.0576498308221585e02,
        )
        fit = fit_opencv_fisheye_to_mei(mei)
        self.assertGreater(np.degrees(fit.max_angle), 110.0)  # covers the image corners
        self.assertLess(fit.max_residual_px, 0.5)
        # independent check of the projected radius at 80 deg
        theta = np.radians(80.0)
        k = fit.radial_coeffs.astype(np.float64)
        r_kb = fit.focal_length[0] * theta * (1 + k[0] * theta**2 + k[1] * theta**4 + k[2] * theta**6 + k[3] * theta**8)
        r_mei = mei.gamma1 * mei.radial_image_distance(np.array(theta))
        self.assertLess(abs(float(r_kb) - float(r_mei)), 0.5)


P_US = 104_613  # KITTI-360 frame period


def _drive(
    n: int,
    posed: Optional[np.ndarray] = None,
    ts: Optional[np.ndarray] = None,
    lidar: Optional[np.ndarray] = None,
    cameras: Optional[Dict[str, np.ndarray]] = None,
    labelled: Optional[np.ndarray] = None,
) -> DriveFrames:
    ts = np.arange(n, dtype=np.int64) * P_US + 1_000_000 if ts is None else ts
    return DriveFrames(
        drive="2013_05_28_drive_0003_sync",
        frame_ts_us=ts,
        lidar=np.ones(n, dtype=bool) if lidar is None else lidar,
        cameras={"camera_stereo_left": np.ones(n, dtype=bool)} if cameras is None else cameras,
        posed_frames=np.arange(n) if posed is None else posed,
        labelled=labelled,
        coverage_source="none" if labelled is None else "static-boxes",
    )


def _covers(test: unittest.TestCase, frames: DriveFrames, params: SegmentPlanParams = SegmentPlanParams()):
    segments, dropped, _ = plan_drive_segments(frames, params)
    seen = np.zeros(len(frames.frame_ts_us), dtype=int)
    for s in segments:
        seen[s.first_frame : s.last_frame + 1] += 1
    for d in dropped:
        seen[d.first_frame : d.last_frame + 1] += 1
    test.assertTrue(np.all(seen == 1), np.flatnonzero(seen != 1)[:10])
    return segments, dropped


class TestSegmentPlanner(unittest.TestCase):
    def test_segment_id_roundtrip(self):
        drive = "2013_05_28_drive_0003_sync"
        self.assertEqual(parse_segment_id(segment_id(drive, 2)), (drive, 2))
        self.assertEqual(segment_id(drive, 2), "2013_05_28_drive_0003_sync_000002")
        self.assertEqual(parse_segment_id(drive), (drive, None))
        for bad in ("2013_05_28_drive_0003", "2013_05_28_drive_0003_sync_12", "x"):
            with self.assertRaises(ValueError):
                parse_segment_id(bad)

    def test_plan_partitions_frames(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            n = int(rng.integers(50, 1500))
            posed = np.sort(rng.choice(n, size=int(n * rng.uniform(0.5, 1.0)), replace=False))
            lidar = rng.uniform(size=n) > 0.01
            labelled = rng.uniform(size=n) > 0.02
            _covers(self, _drive(n, posed=posed, lidar=lidar, labelled=labelled))

    def test_plan_fixed_length_and_tail_merge(self):
        segments, _ = _covers(self, _drive(1000))
        self.assertEqual(len(segments), 5)
        k = np.floor(np.arange(1000) * P_US / 20_000_000).astype(int)
        firsts = [int(np.flatnonzero(k == j)[0]) for j in range(5)]
        self.assertEqual([s.first_frame for s in segments], firsts)
        self.assertAlmostEqual(segments[-1].duration_us / 1e6, (999 - firsts[-1]) * P_US / 1e6 + P_US / 1e6, places=3)
        self.assertTrue(24.0 < segments[-1].duration_us / 1e6 < 25.0)
        for s in segments:
            self.assertTrue(10.0 <= s.duration_us / 1e6 < 30.0)

    def test_plan_keeps_long_tail_and_drops_short_run(self):
        n = int(round(115e6 / P_US))
        segments, _ = _covers(self, _drive(n))
        self.assertEqual(len(segments), 6)
        self.assertTrue(14.0 < segments[-1].duration_us / 1e6 < 16.0)
        segments, dropped = _covers(self, _drive(int(round(9e6 / P_US))))
        self.assertEqual(segments, [])
        self.assertEqual([d.reason for d in dropped], ["short_run"])

    def test_plan_bridges_short_pose_gaps(self):
        n = 500
        posed = np.ones(n, dtype=bool)
        posed[[50, 100, 101] + list(range(200, 208)) + list(range(300, 309))] = False
        segments, dropped = _covers(self, _drive(n, posed=np.flatnonzero(posed)))
        bridged = {(a, b) for s in segments for a, b, _ in s.bridged_gaps}
        self.assertTrue({(49, 51), (99, 102), (199, 208)} <= bridged)
        self.assertIn(("pose_gap", 300, 308), {(d.reason, d.first_frame, d.last_frame) for d in dropped})
        self.assertTrue(any(s.first_frame == 309 for s in segments))

    def test_plan_splits_long_gap_and_recording_hole(self):
        n = 600
        ts = np.arange(n, dtype=np.int64) * P_US
        ts[300:] += 1_460_000 - P_US  # recording hole between 299 and 300 (posed on both sides)
        segments, dropped = _covers(self, _drive(n, ts=ts))
        self.assertEqual([s.cut_after for s in segments if s.last_frame == 299], ["pose_gap"])
        self.assertTrue(any(s.first_frame == 300 for s in segments))
        self.assertEqual(dropped, [])
        posed = np.ones(n, dtype=bool)
        posed[350:365] = False  # 1.57 s without a pose
        _, dropped = _covers(self, _drive(n, posed=np.flatnonzero(posed)))
        self.assertIn(("pose_gap", 350, 364), {(d.reason, d.first_frame, d.last_frame) for d in dropped})

    def test_plan_missing_sensor_frames(self):
        n = 600
        lidar = np.ones(n, dtype=bool)
        lidar[250] = False
        cam = np.ones(n, dtype=bool)
        cam[400] = False
        posed = np.ones(n, dtype=bool)
        posed[100:120] = False
        posed[121:140] = False  # frame 120: isolated posed frame between two split gaps
        segments, dropped = _covers(
            self, _drive(n, posed=np.flatnonzero(posed), lidar=lidar, cameras={"camera_stereo_left": cam})
        )
        reasons = {(d.reason, d.first_frame, d.last_frame) for d in dropped}
        self.assertIn(("missing_lidar", 250, 250), reasons)
        self.assertIn(("missing_camera:camera_stereo_left", 400, 400), reasons)
        self.assertIn(("short_run", 120, 120), reasons)
        self.assertTrue(all(not (s.first_frame <= 250 <= s.last_frame) for s in segments))

    def test_plan_label_coverage(self):
        n = 500
        labelled = np.zeros(n, dtype=bool)
        labelled[2:450] = True
        segments, dropped = _covers(self, _drive(n, labelled=labelled))
        self.assertEqual(segments[0].first_frame, 2)
        self.assertEqual(segments[0].cut_before, "unlabelled")
        self.assertEqual({d.reason for d in dropped}, {"unlabelled"})
        segments, dropped = _covers(self, _drive(n))
        self.assertEqual((segments[0].first_frame, dropped), (0, []))

    def test_gap_fill_poses_oxts_speed(self):
        T_a, T_b = np.eye(4), np.eye(4)
        T_b[0, 3] = 1.0
        T_b[:3, :3] = Rotation.from_euler("z", 10, degrees=True).as_matrix()
        t = np.array([100_000, 200_000, 300_000, 400_000])
        speeds = np.array([0.0, 0.0, 0.0, 2.0, 2.0, 2.0])  # standing for the first half
        T, method = gap_fill_poses(T_a, T_b, t, 0, 500_000, speeds)
        self.assertEqual(method, "oxts_speed")
        self.assertAlmostEqual(T[0, 0, 3], 0.0)
        self.assertAlmostEqual(T[1, 0, 3], 0.0)
        self.assertTrue(np.all(np.diff(T[:, 0, 3]) >= 0))
        T_const, method = gap_fill_poses(T_a, T_b, t, 0, 500_000, np.full(6, 3.0))
        T_lin, _ = gap_fill_poses(T_a, T_b, t, 0, 500_000, None)
        np.testing.assert_allclose(T_const, T_lin, atol=1e-9)
        yaw = Rotation.from_matrix(T_lin[:, :3, :3]).as_euler("xyz", degrees=True)[:, 2]
        np.testing.assert_allclose(yaw, [2, 4, 6, 8], atol=1e-6)

    def test_gap_fill_poses_linear_fallback(self):
        T_a, T_b = np.eye(4), np.eye(4)
        T_b[0, 3] = 1.0
        t = np.array([250_000])
        for speeds in (np.array([1.0, np.nan, 1.0]), np.zeros(3)):
            T, method = gap_fill_poses(T_a, T_b, t, 0, 500_000, speeds)
            self.assertEqual(method, "linear")
            self.assertAlmostEqual(T[0, 0, 3], 0.5)

    def test_static_box_frames_in_segment(self):
        box = Kitti360Box("pole", 21017, -1, 10, 300, np.array([0.0, 0.0, 0.0]), np.ones(3), np.eye(3))
        frames = np.arange(192, 384)
        ego_xy = np.stack([np.where(frames < 250, 10.0, 200.0), np.zeros(len(frames))], axis=1)
        np.testing.assert_array_equal(static_box_frames(box, frames, ego_xy, 80.0), np.arange(192, 250))
        # the window end cuts when the ego stays near: frames 192..300 (end_frame inclusive)
        near = np.zeros((len(frames), 2))
        np.testing.assert_array_equal(static_box_frames(box, frames, near, 80.0), np.arange(192, 301))
        # and the window start: a segment starting before frame 10 emits from frame 10
        early = np.arange(0, 50)
        np.testing.assert_array_equal(static_box_frames(box, early, np.zeros((50, 2)), 80.0), np.arange(10, 50))

    def test_segment_table_roundtrip_and_sha1(self):
        frames = _drive(1000)
        segments, dropped, period = plan_drive_segments(frames, SegmentPlanParams())
        with tempfile.TemporaryDirectory() as tmp:
            path = UPath(tmp) / "kitti360_segments.tsv"
            write_segment_table(path, segments, dropped, {"segment_s": 20.0}, {frames.drive: frames.frame_ts_us})
            back = read_segment_table(path)
            # every field the table stores (bridged gaps: only their count; segments_in_run: not; duration: in ms)
            expected = [
                dataclasses.replace(
                    s,
                    bridged_gaps=(),
                    segments_in_run=-1,
                    duration_us=int(round(float(f"{s.duration_us / 1e6:.3f}") * 1e6)),
                )
                for s in segments
            ]
            self.assertEqual(expected, back)
            self.assertTrue((UPath(str(path) + ".dropped.tsv")).exists())
        sha = plan_sha1(segments)
        changed = list(segments)
        changed[0] = dataclasses.replace(segments[0], last_frame=segments[0].last_frame - 1)
        self.assertNotEqual(sha, plan_sha1(changed))
        self.assertEqual(sha, plan_sha1(list(segments)))

    def test_frame_period_ignores_holes(self):
        ts = np.arange(500, dtype=np.int64) * P_US
        ts[250:] += 1_460_000
        self.assertEqual(frame_period_us(ts), P_US)

    def test_segment_time_limits(self):
        """M5: a sub-second recording hole (2 periods, as in drive 0009 8842..8844) widens the segment's gap limit and
        is listed; a segment without holes keeps 1.5 P"""
        ts = np.arange(200, dtype=np.int64) * P_US
        self.assertEqual(segment_time_limits(ts, 10, 150, P_US), (int(1.5 * P_US), []))
        ts[101:] += P_US  # frame 100 -> 101 is 2 P apart
        limit, holes = segment_time_limits(ts, 10, 150, P_US)
        self.assertEqual(holes, [[100, 101, 2 * P_US]])
        self.assertEqual(limit, 2 * P_US + 1)
        self.assertEqual(segment_time_limits(ts, 110, 150, P_US)[1], [])  # the hole lies outside this segment

    def test_semantic_window_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = UPath(tmp)
            for name in ("0000000002_0000000385.ply", "0000000386_0000000400.ply", "readme.txt", "1_2.ply"):
                (d / name).write_text("")
            self.assertEqual(read_semantic_windows(d), [(2, 385), (386, 400)])
            self.assertIsNone(read_semantic_windows(d / "missing"))

    def test_static_classes_are_detection_classes(self):
        names = {class_id_from_name(name) for name, _ in DETECTION_LABELS.values()}
        self.assertTrue(set(STATIC_CLASSES) <= names)

    def test_camera_frame_mask(self):
        """Round-1 F3: an image counts for its frame only with an increasing camera time within 10 ms of the frame's
        Velodyne time; a timestamps.txt shifted by one line (one frame period) drops every frame"""
        velo = np.arange(8, dtype=np.int64) * P_US + 1_000_000
        cam = velo + 3_000  # 3 ms after the Velodyne (measured: <= ~3.4 ms)
        cam[5] += 8_000  # 11 ms off
        present = np.ones(8, dtype=bool)
        present[2] = False
        mask, max_dt = camera_frame_mask(present, cam[:7], velo)  # no timestamp line for frame 7
        np.testing.assert_array_equal(mask, [True, True, False, True, True, False, True, False])
        self.assertEqual(max_dt, 11_000)
        cam_back = cam[:7].copy()
        cam_back[4] = cam_back[3] - 1  # camera time not increasing
        self.assertFalse(camera_frame_mask(present, cam_back, velo)[0][4])
        shifted, max_dt = camera_frame_mask(present, velo[1:] + 3_000, velo)
        self.assertFalse(shifted.any())
        self.assertEqual(max_dt, P_US + 3_000)

    def test_segment_shorter_than_minimum_refused(self):
        with self.assertRaises(ValueError):
            SegmentPlanParams(segment_us=5_000_000, min_segment_us=10_000_000)
        SegmentPlanParams(segment_us=0, min_segment_us=10_000_000)  # 0: one segment per run
        SegmentPlanParams(segment_us=10_000_000, min_segment_us=10_000_000)


def _observation(
    track: str, t: int, xyz: Tuple[float, float, float] = (5.0, 3.0, 1.0), yaw: float = 0.0
) -> CuboidTrackObservation:
    return CuboidTrackObservation(
        track_id=track,
        class_id="car",
        timestamp_us=int(t),
        reference_frame_id="world_global",
        reference_frame_timestamp_us=int(t),
        bbox3=BBox3(centroid=xyz, dim=(4.0, 2.0, 1.5), rot=(0.0, 0.0, float(yaw))),
        source=LabelSource.EXTERNAL,
    )


class TestSegmentLabelWindow(unittest.TestCase):
    """R2-S5: the validator's label_coverage on a segment with a sub-second recording hole"""

    def _label_coverage(self, observations, interval, window, ends) -> str:
        validator = SequenceValidator("unused")
        validator._judge_label_coverage(observations, interval, window, {"lidar_top": ends})
        self.assertEqual(validator.report.checks[-1].name, "label_coverage")
        return validator.report.checks[-1].status

    def test_recording_hole(self):
        ts = np.arange(200, dtype=np.int64) * P_US + 1_000_000
        ts[101:] += P_US  # frame 100 -> 101 is 2 P apart (as drive 0009 frames 8842 -> 8843 -> 8844)
        f0, f1 = 10, 150
        frames = np.arange(f0, f1 + 1)
        empty = [int(ts[40])]  # a frame without any box
        window, holes = segment_label_window(ts, f0, f1, P_US, 10_000_000, empty)
        self.assertEqual(holes, [[100, 101, 2 * P_US]])
        self.assertEqual((window["max_label_gap_us"], window["max_data_gap_us"]), (2 * P_US + 1, 2 * P_US + 1))
        self.assertEqual((window["label_period_us"], window["label_instants"]), (P_US, f1 - f0 + 1))
        self.assertEqual((window["policy"], window["empty_label_instants_us"]), ("kitti360_segments", empty))
        # the converter's interval and LiDAR frames: one frame period centred on each frame time
        interval = HalfClosedInterval.from_start_end(int(ts[f0]) - P_US // 2, int(ts[f1]) - P_US // 2 + P_US)
        ends = ts[frames] - P_US // 2 + P_US
        observations = [_observation("a", t) for t in ts[frames] if int(t) not in empty]
        self.assertEqual(self._label_coverage(observations, interval, window, ends), PASS)
        # the old fixed limits (1.5 P) FAIL on the hole: label gap and LiDAR data gap
        old = {**window, "max_label_gap_us": int(1.5 * P_US), "max_data_gap_us": int(1.5 * P_US)}
        self.assertEqual(self._label_coverage(observations, interval, old, ends), FAIL)
        # without the hole the limits stay 1.5 P
        plain, _ = segment_label_window(np.arange(200, dtype=np.int64) * P_US, f0, f1, P_US, 10_000_000, [])
        self.assertEqual((plain["max_label_gap_us"], plain["max_data_gap_us"]), (int(1.5 * P_US), int(1.5 * P_US)))


def _object_xml(index: int, semantic_id: int, instance_id: int, timestamp: int, start: int, end: int, xyz) -> str:
    M = np.eye(4)
    M[:3, :3] = np.diag([0.4, 0.4, 6.0] if timestamp < 0 else [4.0, 2.0, 1.5])
    M[:3, 3] = xyz
    data = " ".join(f"{v:.9e}" for v in M.flatten())
    return (
        f"<object{index}><index>{index}</index><label>x</label><semanticId>{semantic_id}</semanticId>"
        f"<instanceId>{instance_id}</instanceId><timestamp>{timestamp}</timestamp>"
        f'<transform type_id="opencv-matrix"><rows>4</rows><cols>4</cols><dt>f</dt><data>{data}</data></transform>'
        f"<start_frame>{start}</start_frame><end_frame>{end}</end_frame></object{index}>"
    )


class TestRepeatedBoxes(unittest.TestCase):
    """R2-M2: one observation per (track, timestamp), in time order"""

    DRIVE = "2013_05_28_drive_0009_sync"

    def test_merge_tolerance(self):
        obs = [_observation("a", 100), _observation("b", 100), _observation("a", 200)]
        kept, meta = merge_repeated_observations(obs + [_observation("a", 100, xyz=(5.004, 3.0, 1.0))])
        self.assertEqual([(o.track_id, o.timestamp_us) for o in kept], [("a", 100), ("b", 100), ("a", 200)])
        self.assertEqual(meta["repeated_boxes_dropped"], 1)
        self.assertAlmostEqual(meta["max_repeat_offset_m"], 0.004, places=5)
        self.assertIs(kept[0], obs[0])  # the first box of the pair is kept
        # 2 cm, or 0.2 deg, apart: not the same box; no repeat at all: nothing dropped
        with self.assertRaisesRegex(ValueError, "track a at 100 us"):
            merge_repeated_observations(obs + [_observation("a", 100, xyz=(5.02, 3.0, 1.0))])
        with self.assertRaisesRegex(ValueError, "0.20 deg"):
            merge_repeated_observations(obs + [_observation("a", 100, yaw=np.radians(0.2))])
        self.assertEqual(merge_repeated_observations(obs)[1]["repeated_boxes_dropped"], 0)

    def _cuboids(self, objects: List[str]):
        with tempfile.TemporaryDirectory() as tmp:
            xml = UPath(tmp) / "data_3d_bboxes" / "train" / f"{self.DRIVE}.xml"
            xml.parent.mkdir(parents=True)
            xml.write_text('<?xml version="1.0"?><opencv_storage>' + "".join(objects) + "</opencv_storage>")
            config = Kitti360Converter4Config(
                root_dir=tmp,
                output_dir=f"{tmp}/out",
                no_cameras=True,
                camera_ids=None,
                no_lidars=True,
                lidar_ids=None,
                no_radars=True,
                radar_ids=None,
                verbose=False,
                debug=False,
                debug_port=5678,
                zarr_format=2,
            )
            ts = np.arange(40, dtype=np.int64) * P_US + 1_000_000
            poses = np.tile(np.eye(4, dtype=np.float32), (40, 1, 1))  # ego at the origin: every box is near
            return Kitti360Converter4(config)._cuboid_observations(
                self.DRIVE, np.arange(10, 31), ts, poses, ts.astype(np.uint64), np.eye(4)
            ), ts

    def test_overlapping_windows_and_xml_order(self):
        # a pole (global id 17005) listed in two annotation windows that overlap at frames 18-20, and a car (26003)
        # whose boxes are listed out of frame order (25, 12, 13; frame 35 lies outside the segment 10..30)
        objects = [
            _object_xml(1, 21, 5, -1, 10, 20, (5.0, 3.0, 1.0)),
            _object_xml(2, 13, 3, 25, 25, 25, (9.0, 0.0, 0.8)),
            _object_xml(3, 21, 5, -1, 18, 30, (5.0, 3.0, 1.0)),
            _object_xml(4, 13, 3, 12, 12, 12, (1.0, 0.0, 0.8)),
            _object_xml(5, 13, 3, 13, 13, 13, (1.5, 0.0, 0.8)),
            _object_xml(6, 13, 3, 35, 35, 35, (12.0, 0.0, 0.8)),
        ]
        (observations, empty, meta), ts = self._cuboids(objects)
        keys = [(o.track_id, o.timestamp_us) for o in observations]
        self.assertEqual(len(keys), len(set(keys)))  # one observation per (track, timestamp)
        pole = [t for k, t in keys if k == "17005"]
        car = [t for k, t in keys if k == "26003"]
        self.assertEqual(pole, [int(t) for t in ts[10:31]])
        self.assertEqual(car, [int(ts[12]), int(ts[13]), int(ts[25])])  # storage order is time order
        self.assertEqual([o.timestamp_us for o in observations], sorted(o.timestamp_us for o in observations))
        self.assertEqual(empty, [])
        self.assertEqual(
            {k: meta[k] for k in ("dynamic_observations", "static_observations", "repeated_boxes_dropped")},
            {"dynamic_observations": 3, "static_observations": 24, "repeated_boxes_dropped": 3},
        )
        self.assertEqual(meta["tracks_reordered_by_time"], 1)  # the car
        self.assertEqual(meta["max_repeat_offset_m"], 0.0)

    def test_overlapping_windows_with_different_boxes_raise(self):
        objects = [
            _object_xml(1, 21, 5, -1, 10, 20, (5.0, 3.0, 1.0)),
            _object_xml(2, 21, 5, -1, 18, 30, (5.05, 3.0, 1.0)),  # 5 cm apart
        ]
        with self.assertRaisesRegex(ValueError, "3 boxes repeat their track's timestamp"):
            self._cuboids(objects)


if __name__ == "__main__":
    unittest.main()
