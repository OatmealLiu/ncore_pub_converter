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

"""Data-free unit tests for the TruckDrive converter utilities."""

import io
import json
import tempfile
import unittest

import numpy as np

from PIL import Image
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from tools.data_converter.truckdrive.synthetic_scene import VELODYNE_TO_BASE_LINK, tf_tree
from tools.data_converter.truckdrive.utils import (
    AEVA7,
    AEVA_SENSOR_FRAMES,
    BOX_TIME_LAG_US,
    CAMS11,
    CAMS15_EXTRA,
    COARSE_CLASS_NAMES,
    EXCLUDED_SCENES,
    LABEL_MAPPING,
    OUSTER3,
    OUSTER_BATCH_WAIVERS,
    OUSTER_CLIP_WAIVERS,
    OUSTER_TIME_SCENES,
    RADAR_SENSOR_FRAMES,
    SENSOR_SETS,
    TIME_OFFSET_US,
    SceneSkipped,
    SensorCoverage,
    TFTree,
    aeva_intensity,
    base_link_anchor,
    black_border_mask,
    box_time_lag_for_scene,
    box_time_lag_us,
    box_to_bbox3_array,
    camera_frames_in_interval,
    chassis_hash,
    dedupe_ego_boxes,
    expected_frames,
    map_class,
    mask_image,
    matches_template,
    ncore_sensor_id,
    nominal_period_us,
    ns_to_us,
    ouster_unit_coverage,
    parse_member_stem,
    parse_trajectory,
    pose_residuals,
    read_done_markers,
    read_points,
    rig_origin_for_scene,
    scene_exclusion,
    select_sensors,
    snake_case,
    trim_trajectory,
    write_done_marker,
    write_skipped_tsv,
)


def _tf_entry(parent: str, child: str, t, q_xyzw):
    return {
        "header": {"frame_id": parent},
        "child_frame_id": child,
        "transform": {
            "translation": dict(zip("xyz", t)),
            "rotation": dict(zip("xyzw", q_xyzw)),
        },
    }


class TestTruckDriveUtils(unittest.TestCase):
    def test_parse_trajectory_header_variants(self):
        body = "0000 0.0 0 0 0 0 0 0 1\n0001 0.1 3.0 0.0 0.0 0 0 0 1\n"
        for header in (
            "# SYNC_KEY, TIMESTAMP, X, Y, Z, R_X, R_Y, R_Z, R_W\nrefined_gt_trajectory t_sec x y z qx qy qz qw\n",
            "SYNC_KEY, TIMESTAMP, X, Y, Z, R_X, R_Y, R_Z, R_W\n",
            "",
        ):
            keys, t_ns, T = parse_trajectory(header + body)
            np.testing.assert_array_equal(keys, [0, 1])
            np.testing.assert_array_equal(t_ns, [0, 100_000_000])
            np.testing.assert_allclose(T[1][:3, 3], [3.0, 0.0, 0.0])

    def test_trajectory_trimming(self):
        # 10 Hz truck at 30 m/s, gently curving; 2 cm jitter
        t = np.arange(170) * 0.1
        rng = np.random.default_rng(0)
        xyz = np.stack([30 * t, 0.2 * t**2, np.zeros_like(t)], axis=1) + rng.normal(0, 0.02, (170, 3))
        self.assertLess(pose_residuals(t, xyz).max(), 0.2)
        self.assertEqual(trim_trajectory(t, xyz, 0.5)[:2], (0, 170))
        # the first three poses 3 m off (as in many scenes) are trimmed, and the rest is clean
        start_off = xyz.copy()
        start_off[:3, 0] -= 3.0
        lo, hi, max_residual = trim_trajectory(t, start_off, 0.5)
        self.assertEqual((lo, hi), (3, 170))
        self.assertLess(max_residual, 0.2)
        # a 2 m glitch inside stays (and refuses the scene)
        inside = xyz.copy()
        inside[80:83, 1] += 2.0
        lo, hi, max_residual = trim_trajectory(t, inside, 0.5)
        self.assertEqual((lo, hi), (0, 170))
        self.assertGreater(max_residual, 0.5)

    def test_box_time_lag(self):
        # steady file lags (~28 ms, or ~-1.5 ms where cameras fire with the Aeva): the fixed 27.9 ms
        self.assertEqual(box_time_lag_us([27_800, 27_900, 28_000] * 20), 27_900)
        self.assertEqual(box_time_lag_us([-1_500, -1_400, -1_600] * 20 + [3_000]), 27_900)
        # batch 1: lags cycling through ~-6 / 11 / 27 ms -> their median
        self.assertEqual(box_time_lag_us([-6_000, 10_800, 27_500] * 20), 10_800)
        self.assertEqual(box_time_lag_us([]), 27_900)

    def test_trajectory_quaternion_is_xyzw(self):
        q = Rotation.from_euler("z", 0.3).as_quat()  # scipy: x y z w
        _, _, T = parse_trajectory(f"0 0.0 0 0 0 {q[0]} {q[1]} {q[2]} {q[3]}\n1 0.1 0 0 0 0 0 0 1\n")
        self.assertAlmostEqual(Rotation.from_matrix(T[0][:3, :3]).as_euler("xyz")[2], 0.3, places=9)

    def test_tf_tree_maps_child_to_parent(self):
        tf = TFTree(
            {
                "a": _tf_entry("cab", "velodyne", (0.0, 0.0, -1.9), Rotation.from_euler("x", np.pi).as_quat()),
                "b": _tf_entry("cab", "sensor", (2.0, 0.5, -2.0), (0, 0, 0, 1)),
            }
        )
        # the velodyne origin is at cab (0, 0, -1.9)
        np.testing.assert_allclose(tf.transform("velodyne", "cab")[:3, 3], [0, 0, -1.9], atol=1e-12)
        # sensor origin in the (y, z flipped) velodyne frame: 0.1 m above the velodyne origin
        p = tf.transform("sensor", "velodyne") @ np.array([0, 0, 0, 1.0])
        np.testing.assert_allclose(p[:3], [2.0, -0.5, 0.1], atol=1e-12)
        np.testing.assert_allclose(
            tf.transform("sensor", "velodyne") @ tf.transform("velodyne", "sensor"), np.eye(4), atol=1e-12
        )

    def test_names_and_time(self):
        self.assertEqual(parse_member_stem("aeva/joint_lidars/points/0042_4202330496.bin"), (42, 4202330496))
        self.assertEqual(ncore_sensor_id("camera_leopard_forward_center_medium"), "camera_forward_center_medium")
        self.assertEqual(ncore_sensor_id("radar_conti542_sideward_left"), "radar_sideward_left")
        self.assertEqual(ncore_sensor_id("lidar_aeva_forward_center_wide"), "lidar_aeva_forward_center_wide")
        self.assertEqual(int(ns_to_us(1_234_567)), 1_234 + TIME_OFFSET_US)
        self.assertEqual(len(set(AEVA_SENSOR_FRAMES.values())), 7)
        self.assertEqual(len(set(RADAR_SENSOR_FRAMES.values())), 8)

    def test_classes(self):
        self.assertEqual(snake_case("SemiTruck-Cab"), "semi_truck_cab")
        self.assertIsNone(map_class("Vehicle-EgoVehicle-Cab", "coarse", keep_ego=False))
        self.assertEqual(map_class("Vehicle-EgoVehicle-Trailer", "coarse", keep_ego=True), "ego_trailer")
        self.assertIsNone(map_class("DelineatorGroupDontCare", "coarse", keep_ego=False))
        self.assertIsNone(map_class("NotAClass", "coarse", keep_ego=False))
        for fine, coarse in LABEL_MAPPING.items():
            if coarse >= 0:
                self.assertEqual(map_class(fine, "coarse", False), COARSE_CLASS_NAMES[coarse])
                self.assertRegex(map_class(fine, "fine", False) or "", r"^[a-z0-9_]+$")

    def test_box_validity(self):
        box = {"x": 10.0, "y": -2.0, "z": 1.0, "l": 4.5, "w": 1.9, "h": 1.6, "yaw": 0.3}
        arr = box_to_bbox3_array(box)
        assert arr is not None
        np.testing.assert_allclose(arr, [10.0, -2.0, 1.0, 4.5, 1.9, 1.6, 0.0, 0.0, 0.3], rtol=1e-6)
        self.assertIsNone(box_to_bbox3_array({**box, "x": -1000}))
        self.assertIsNone(box_to_bbox3_array({**box, "l": "nan"}))
        self.assertIsNone(box_to_bbox3_array({**box, "x": 5000.0}))
        self.assertIsNone(box_to_bbox3_array({k: v for k, v in box.items() if k != "h"}))

    def test_points_and_intensity(self):
        data = np.arange(22, dtype=np.float64).tobytes()
        self.assertEqual(read_points(data, 11, np.float64).shape, (2, 11))
        with self.assertRaises(ValueError):
            read_points(data, 7, np.float64)
        i = aeva_intensity(np.array([0.0, 14.0, 1e4, 1e6]))
        self.assertTrue(np.all((i >= 0) & (i <= 1)))
        self.assertAlmostEqual(float(i[2]), 1.0, places=6)


DEVKIT_CAMERAS = {
    "forward_center_medium", "forward_left_medium", "forward_left_narrow", "forward_left_wide", "forward_right_medium",
    "forward_right_narrow", "forward_right_wide", "rearward_left_bottom_medium", "rearward_left_top_medium",
    "rearward_right_bottom_medium", "rearward_right_top_medium", "sideward_left_front_wide", "sideward_left_back_wide",
    "sideward_right_front_wide", "sideward_right_back_wide",
}  # fmt: skip


def _cov(sensor_id: str, kept, expected: int = 50, reason: str = "") -> SensorCoverage:
    return SensorCoverage(sensor_id, kept, expected, 200_000, reason)


class TestSensorSet(unittest.TestCase):
    def test_sensor_sets(self):
        """T-S1: the production set is exactly the 21 ids (11 cameras, 7 Aeva, 3 Ouster), no radar"""
        ids = SENSOR_SETS["cams11_aeva7_ouster3"]
        assert ids is not None
        self.assertEqual(len(ids), 21)
        self.assertEqual(ids[:11], tuple(f"camera_{n}" for n in CAMS11))
        self.assertEqual(ids[11:18], AEVA7)
        self.assertEqual(
            ids[18:], ("lidar_ouster_forward_center", "lidar_ouster_sideward_left", "lidar_ouster_sideward_right")
        )
        self.assertFalse([i for i in ids if i.startswith("radar_")])
        self.assertEqual(SENSOR_SETS["cams11_aeva7"], ids[:18])
        self.assertEqual(set(CAMS11) & set(CAMS15_EXTRA), set())
        self.assertEqual(set(CAMS11) | set(CAMS15_EXTRA), DEVKIT_CAMERAS)

    def test_select_sensors_coverage(self):
        cams = {f"camera_{n}": _cov(f"camera_{n}", 50) for n in CAMS11}
        aeva = {u: _cov(u, 100, 100) for u in AEVA7}
        found = list(cams) + list(AEVA7) + [f"camera_{n}" for n in CAMS15_EXTRA] + ["lidar_ouster_x", "radar_y"]
        sel = select_sensors(cams, aeva, found, "cams11_aeva7", 0.95)
        self.assertTrue(sel.complete)
        self.assertEqual(set(sel.dropped), {f"camera_{n}" for n in CAMS15_EXTRA} | {"lidar_ouster_x", "radar_y"})
        # the 21-sensor set: Ouster coverage counts; a sensor with nothing to expect fails (not only "not_measured")
        ouster = {u: _cov(u, 100, 100) for u in OUSTER3}
        sel = select_sensors(cams, aeva, found + list(OUSTER3), "cams11_aeva7_ouster3", 0.95, ouster)
        self.assertTrue(sel.complete)
        self.assertEqual(sel.ouster, OUSTER3)
        ouster["lidar_ouster_sideward_left"] = _cov("lidar_ouster_sideward_left", 0, 0)
        sel = select_sensors(cams, aeva, found + list(OUSTER3), "cams11_aeva7_ouster3", 0.95, ouster)
        self.assertEqual(sel.failing, ("lidar_ouster_sideward_left",))
        cams["camera_forward_center_medium"] = _cov("camera_forward_center_medium", 47)
        aeva["lidar_aeva_sideward_left_wide"] = _cov("lidar_aeva_sideward_left_wide", 0, 100, "no_returns")
        aeva["lidar_aeva_forward_left_narrow"] = _cov("lidar_aeva_forward_left_narrow", None, 100, "not_measured")
        sel = select_sensors(cams, aeva, found, "cams11_aeva7", 0.95)
        self.assertEqual(sel.failing, ("camera_forward_center_medium", "lidar_aeva_sideward_left_wide"))
        self.assertEqual(sel.coverage["lidar_aeva_sideward_left_wide"].value, 0.0)
        self.assertIsNone(sel.coverage["lidar_aeva_forward_left_narrow"].value)

    def test_ouster_unit_coverage(self):
        interval = HalfClosedInterval.from_start_end(0, 9_900_001)  # 100 sweeps expected at 100 ms
        sweeps = list(range(0, 9_900_001, 100_000))
        self.assertEqual(ouster_unit_coverage("u", sweeps, interval, True).value, 1.0)
        self.assertEqual(ouster_unit_coverage("u", sweeps[:90], interval, True).value, 0.9)
        packets = sorted(t + d for t in sweeps for d in (0, 3_000, 6_000))
        cov = ouster_unit_coverage("u", packets, interval, True)
        self.assertEqual((cov.value, cov.reason), (0.0, "packets"))
        self.assertEqual(ouster_unit_coverage("u", [], interval, True).reason, "no_sweeps")
        self.assertEqual(ouster_unit_coverage("u", sweeps, interval, False).reason, "no_tf")

    def test_coverage_expected_counts(self):
        rng = np.random.default_rng(0)

        def scene(label_us, camera_us, aeva_us, n, phase_us=0):
            t_aeva = np.arange(0, (n + 20) * label_us, aeva_us)
            first = 10 * label_us
            box = first + label_us * np.arange(n) - 27_900  # label instants (box time)
            margin = int(0.45 * label_us)
            interval = HalfClosedInterval.from_start_end(int(box[0]) - margin, int(box[-1]) + max(margin, 65_800))
            cams = [np.arange(0, (n + 20) * label_us, camera_us) - 27_900 + phase_us + rng.uniform(-200, 200, 1)[0]
                    for _ in range(11)]  # fmt: skip
            return interval, cams, t_aeva

        for label_us, camera_us, n, cam_exp, aeva_exp in (
            (200_000, 200_000, 50, (50, 50), (100, 100)),  # 5 / 5 Hz
            (100_000, 100_000, 200, (200, 200), (201, 200)),  # 10 / 10 Hz
            (200_000, 100_000, 100, (200, 199), (200, 200)),  # 5 Hz labels / 10 Hz cameras
        ):
            interval, cams, t_aeva = scene(label_us, camera_us, 100_000, n)
            period = nominal_period_us(cams)
            self.assertAlmostEqual(period, camera_us, delta=1)
            expected = expected_frames(interval, period, 55_800)
            frames, accounting = camera_frames_in_interval(cams[0].astype(np.int64), interval)
            self.assertEqual((expected, len(frames)), cam_exp, (label_us, camera_us))
            self.assertEqual(expected_frames(interval, nominal_period_us([t_aeva])), aeva_exp[0])
        # cameras firing with the Aeva (+29.4 ms, +-0.2 ms jitter per frame) keep all 50 frames; a 200 ms gap lowers
        # only that camera
        interval, cams, _ = scene(200_000, 200_000, 100_000, 50, phase_us=29_400)
        jittered = cams[0] + rng.uniform(-200, 200, len(cams[0]))
        kept = len(camera_frames_in_interval(jittered.astype(np.int64), interval)[0])
        self.assertEqual(kept, 50)
        gap = cams[1][np.abs(cams[1] - cams[1][30]) > 1]
        self.assertEqual(len(camera_frames_in_interval(gap.astype(np.int64), interval)[0]), 49)

    def test_base_link_anchor_and_chassis_hash(self):
        tf = TFTree(tf_tree(CAMS11))
        origin, rotation = base_link_anchor(tf)
        np.testing.assert_allclose(origin, VELODYNE_TO_BASE_LINK, atol=1e-9)
        np.testing.assert_allclose(rotation, 0.0, atol=1e-9)
        with self.assertRaises(KeyError):
            base_link_anchor(TFTree(tf_tree(CAMS11, with_base_link=False)))
        recalibrated = tf_tree(CAMS11)
        for entry in recalibrated.values():
            if entry["child_frame_id"].startswith("camera_leopard_"):
                entry["transform"]["translation"]["x"] += 0.01
        self.assertEqual(chassis_hash(tf), chassis_hash(TFTree(recalibrated)))
        moved = tf_tree(CAMS11)
        for entry in moved.values():
            if entry["child_frame_id"] == "velodyne":
                entry["transform"]["translation"]["z"] -= 0.05
        self.assertNotEqual(chassis_hash(tf), chassis_hash(TFTree(moved)))

    def test_rig_origin_from_tf_tree(self):
        tf = TFTree(tf_tree(CAMS11))
        config = {"axle_height_m": 0.48, "axle_height_m_by_batch": {"21": 0.50}}
        origin = rig_origin_for_scene(tf, 10, config)
        np.testing.assert_allclose(origin.offset_m, VELODYNE_TO_BASE_LINK + [0, 0, -0.48], atol=1e-9)
        self.assertEqual(origin.extra["tf_frame"], "base_link")
        self.assertAlmostEqual(rig_origin_for_scene(tf, 21, config).offset_m[2], VELODYNE_TO_BASE_LINK[2] - 0.50)
        with self.assertRaises(KeyError):
            rig_origin_for_scene(TFTree(tf_tree(CAMS11, with_base_link=False)), 10, config)

    def test_camera_frames_in_interval_accounting(self):
        ts = np.array([0, 200_000, 200_000, 400_000, 600_000, 2_000_000], dtype=np.int64)
        frames, accounting = camera_frames_in_interval(ts, HalfClosedInterval.from_start_end(0, 650_000))
        self.assertEqual([i for i, _ in frames], [0, 1, 3])
        meta = accounting.to_meta()
        self.assertEqual(meta["dropped"], {"repeated_timestamp": 1, "outside_window": 2})
        self.assertEqual(meta["kept"] + meta["duplicates"] + meta["lost"], meta["in_window"])


class TestMasksAndLabels(unittest.TestCase):
    def test_black_border_mask(self):
        h, w = 216, 384
        frames = np.full((3, h, w), 120, dtype=np.uint8)
        cols = np.arange(w)
        cap = np.round(30 * (1 - ((cols - (w - 1) / 2) / ((w - 1) / 2)) ** 2)).astype(int)
        for c, k in zip(cols, cap):
            frames[:, :k, c] = 0
            frames[:, h - k :, c] = 0
            frames[:, k : k + 3, c] = 30  # dark soft ring
        frames[:, 100:110, 150:160] = 0  # interior blob
        mask = black_border_mask(frames)
        self.assertTrue(mask[0, w // 2] and mask[h - 1, w // 2])
        self.assertTrue(mask[cap[w // 2] + 2, w // 2])  # ring covered by the dilation
        self.assertFalse(mask[105, 155])  # blob excluded
        self.assertFalse(mask[h // 2, w // 2])
        png = io.BytesIO()
        mask_image(mask).save(png, format="PNG")
        back = Image.open(io.BytesIO(png.getvalue()))
        self.assertEqual(back.mode, "L")
        self.assertEqual(set(np.unique(np.asarray(back)).tolist()), {0, 255})

    def test_ego_ids_and_dedupe(self):
        cab = np.array([-1.0, 0, -1.2, 3, 2.6, 3.4, 0, 0, 0], dtype=np.float32)
        far = cab.copy()
        far[0] = 5.0
        frames = [(t, [({}, "ego_cab", cab)]) for t in range(5)] + [(9, [({}, "ego_cab", cab), ({}, "ego_cab", far)])]
        out, dropped = dedupe_ego_boxes(frames)
        self.assertEqual(dropped["ego_cab"], 1)
        self.assertEqual(len(out[-1][1]), 1)
        np.testing.assert_array_equal(out[-1][1][0][2], cab)

    def test_template_dims_match(self):
        table = {"Vehicle": frozenset({(5.0, 2.8, 3.8)})}
        self.assertTrue(matches_template("Vehicle", [5.0, 2.8, 3.8], table))
        self.assertFalse(matches_template("Vehicle", [5.02, 2.8, 3.8], table))
        self.assertFalse(matches_template("Vehicle-Bus", [5.0, 2.8, 3.8], table))

    def test_box_time_lag_for_scene(self):
        from tools.data_converter.truckdrive import utils

        self.assertEqual(box_time_lag_for_scene([27_900] * 20, 10), (BOX_TIME_LAG_US, "default"))
        self.assertEqual(box_time_lag_for_scene([-6_000, 11_000, 27_000] * 10, 1)[1], "file_lag_median")
        utils.BOX_TIME_LAG_US_BY_BATCH[44] = 20_000
        try:
            self.assertEqual(box_time_lag_for_scene([27_900] * 20, 44), (20_000, "batch_table"))
        finally:
            del utils.BOX_TIME_LAG_US_BY_BATCH[44]

    def test_done_markers_and_tsv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = UPath(tmp)
            coverage = {"camera_forward_center_medium": _cov("camera_forward_center_medium", 47)}
            skip = SceneSkipped("scene_10_1", "sensor_coverage", coverage=coverage, threshold=0.95)
            write_done_marker(out, "scene_10_1", [], skip, {"sensor_set": "cams11_aeva7"})
            write_done_marker(out, "scene_10_2", ["scene_10_2"], None, {})
            markers = {m["source_id"]: m for m in read_done_markers(out)}
            self.assertEqual(markers["scene_10_1"]["skipped"]["missing_cameras"], ["camera_forward_center_medium"])
            self.assertEqual(markers["scene_10_2"]["produced"], ["scene_10_2"])
            lines = write_skipped_tsv(out).read_text().splitlines()
            self.assertEqual(len(lines), 2)
            row = dict(zip(lines[0].split("\t"), lines[1].split("\t")))
            self.assertEqual(row["missing_cameras"], "camera_forward_center_medium")
            self.assertIn("camera_forward_center_medium=0.940", row["coverage"])
            self.assertIn("lidar_aeva_forward_center_wide=na", row["coverage"])
            json.loads(json.dumps(markers))  # JSON-safe


class TestSkipDecisions(unittest.TestCase):
    """The scene skips and the Ouster waivers of the user decisions of 2026-11-05 / 2026-11-06 (R2-M3, R2-M4)"""

    def test_scene_exclusion(self):
        self.assertEqual(sorted(EXCLUDED_SCENES), ["scene_41_3"])  # R2-M4: the label-sanity rule is not applied
        self.assertEqual(sorted(OUSTER_TIME_SCENES), ["scene_28_9"])
        self.assertEqual(scene_exclusion("scene_41_3"), ("bad_labels", EXCLUDED_SCENES["scene_41_3"]))
        self.assertEqual(scene_exclusion("scene_28_9"), ("ouster_time", OUSTER_TIME_SCENES["scene_28_9"]))
        self.assertIsNone(scene_exclusion("scene_44_23"))  # its trailer, not its time base, failed the fixed box

    def test_ouster_waivers_are_named_clip_units(self):
        self.assertEqual(OUSTER_BATCH_WAIVERS, {})  # every unit x batch cell is measured and passes
        self.assertEqual(len(OUSTER_CLIP_WAIVERS), 42)
        self.assertEqual(len({clip for clip, _ in OUSTER_CLIP_WAIVERS}), 30)
        for (clip, unit), reason in OUSTER_CLIP_WAIVERS.items():
            self.assertRegex(clip, r"^scene_\d+_\d+$")
            self.assertIn(unit, OUSTER3)
            self.assertIn("not measured per clip", reason)
            # a waived clip is converted, so it must not be skipped as well
            self.assertIsNone(scene_exclusion(clip), clip)


if __name__ == "__main__":
    unittest.main()
