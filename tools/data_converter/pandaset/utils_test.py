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

"""Data-free unit tests for the PandaSet converter utilities."""

import io
import unittest

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from PIL import Image

from ncore.impl.common.transformations import HalfClosedInterval
from tools.data_converter.converter_utils import unique_increasing
from tools.data_converter.pandaset.utils import (
    CAMERA_FROM_MAIN_LIDAR,
    CAMERA_MAP,
    PANDASET_CATEGORY_MAP,
    STATIC_CLASSES,
    T_POSE_RIG,
    CameraFrameRecord,
    TriggerModel,
    after_previous_stamp,
    assign_camera_captures,
    check_image_size,
    classify_lidar_skip,
    cuboid_capture_times_us,
    estimate_T_pose_sensor,
    estimate_trigger_model,
    pandargt_rows_fingerprint,
    pandaset_box_to_bbox3_array,
    pose_implied_time_us,
    recovered_time_inconsistent,
    se3_from_xyz_qwxyz,
    seconds_to_us,
    select_cuboids,
)


class TestPandasetUtils(unittest.TestCase):
    def test_rig_axes(self):
        # rig x (forward) is PandaSet pose +y, rig y (left) is pose -x, z stays up
        np.testing.assert_allclose(T_POSE_RIG[:3, 0], [0, 1, 0])
        np.testing.assert_allclose(T_POSE_RIG[:3, 1], [-1, 0, 0])
        np.testing.assert_allclose(T_POSE_RIG[:3, 2], [0, 0, 1])
        self.assertAlmostEqual(np.linalg.det(T_POSE_RIG[:3, :3]), 1.0)

    def test_box_conversion_heading_and_dims(self):
        # A car 4.5 m long (dims.y) and 1.8 m wide (dims.x) with yaw 0 faces world +y
        row = {
            "position.x": 1.0,
            "position.y": 2.0,
            "position.z": 0.5,
            "dimensions.x": 1.8,
            "dimensions.y": 4.5,
            "dimensions.z": 1.5,
            "yaw": 0.0,
        }
        bbox = pandaset_box_to_bbox3_array(row)
        np.testing.assert_allclose(bbox[3:6], [4.5, 1.8, 1.5], rtol=1e-6)
        heading = np.array([np.cos(bbox[8]), np.sin(bbox[8])])
        np.testing.assert_allclose(heading, [0.0, 1.0], atol=1e-6)

    def test_box_rotation_wrapped(self):
        row = {
            "position.x": 0.0,
            "position.y": 0.0,
            "position.z": 0.0,
            "dimensions.x": 1.0,
            "dimensions.y": 2.0,
            "dimensions.z": 1.0,
            "yaw": 3.0,
        }
        self.assertTrue(-np.pi <= pandaset_box_to_bbox3_array(row)[8] <= np.pi)

    def test_calibration_rotations_are_proper(self):
        for name, e in CAMERA_FROM_MAIN_LIDAR.items():
            T = se3_from_xyz_qwxyz(*e)
            self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0, places=6, msg=name)
        self.assertEqual(set(CAMERA_FROM_MAIN_LIDAR), set(CAMERA_MAP.values()))

    def test_front_camera_looks_forward_from_main_lidar(self):
        # The main lidar frame is (x left, y back, z up); the front camera optical axis (+z) must point
        # along lidar -y (forward), its image y axis (+y, down) along lidar -z.
        T_cam_from_lidar = se3_from_xyz_qwxyz(*CAMERA_FROM_MAIN_LIDAR["front_camera"])
        R_lidar_from_cam = T_cam_from_lidar[:3, :3].T
        np.testing.assert_allclose(R_lidar_from_cam[:, 2], [0, -1, 0], atol=0.05)
        np.testing.assert_allclose(R_lidar_from_cam[:, 1], [0, 0, -1], atol=0.05)

    def test_seconds_to_us_rounds(self):
        np.testing.assert_array_equal(seconds_to_us([1557539924.4998106]), [1557539924499811])

    def test_select_cuboids_drops_gt_duplicates_only(self):
        df = pd.DataFrame(
            {
                "uuid": ["a", "b", "c", "d"],
                "cuboids.sensor_id": [0, 1, 1, -1],
                "cuboids.sibling_id": ["b", "a", "zzz", "-"],
            }
        )
        self.assertEqual(list(select_cuboids(df, True).uuid), ["a", "c", "d"])
        self.assertEqual(list(select_cuboids(df, False).uuid), ["a", "b", "c", "d"])

    def test_estimate_static_transform(self):
        ts = np.array([0, 100_000, 200_000], dtype=np.uint64)
        T_world_pose = np.stack([np.eye(4)] * 3)
        for i in range(3):
            T_world_pose[i][:3, 3] = [0.0, float(i), 0.0]
        T_pose_sensor = np.eye(4)
        T_pose_sensor[:3, 3] = [0.1, 0.8, 1.9]
        sensor_ts = np.array([50_000, 150_000, 250_000], dtype=np.uint64)  # last one is outside the range
        T_world_sensor = np.stack([np.eye(4)] * 3)
        for i, t in enumerate(sensor_ts):
            T_world_sensor[i] = np.eye(4)
            T_world_sensor[i][:3, 3] = [0.1, 0.8 + t / 100_000, 1.9]
        est = estimate_T_pose_sensor(T_world_pose, ts, T_world_sensor, sensor_ts)
        assert est is not None
        np.testing.assert_allclose(est, T_pose_sensor, atol=1e-9)

    def test_category_map_is_snake_case(self):
        for v in PANDASET_CATEGORY_MAP.values():
            self.assertRegex(v, r"^[a-z0-9_]+$")


# --- camera captures --------------------------------------------------------------------------------------------

# F1 offsets (ms) of the six cameras and the F2 forward-fill runs of 054 (kept source index -> m)
F1_OFFSETS_MS = (-99.91, -81.22, -60.65, -49.85, -39.07, -18.55)
F2_RUNS = {
    0: 5,
    6: 1,
    8: 3,
    12: 1,
    14: 2,
    17: 2,
    20: 1,
    22: 2,
    25: 7,
    33: 5,
    39: 0,
    40: 4,
    45: 2,
    48: 7,
    56: 5,
    62: 0,
    63: 0,
    64: 11,
    76: 1,
    78: 0,
    79: 0,
}


def _lidar_times(n: int = 80, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (1_600_000_000_000_000 + np.cumsum(np.r_[0, 100_000 + rng.uniform(-150, 150, n - 1)])).astype(np.int64)


def _frames(
    t_L: np.ndarray, offset_us: int, sweeps: Sequence[int], md5s: Sequence[str], jitter_us: int = 0, seed: int = 1
) -> List[CameraFrameRecord]:
    """Camera frames i stamped with the trigger time of ``sweeps[i]``; identical md5 = identical image"""
    rng = np.random.default_rng(seed)
    out = []
    jitter: Dict[int, int] = {}
    for i, (s, md5) in enumerate(zip(sweeps, md5s)):
        jitter.setdefault(s, int(rng.integers(-jitter_us, jitter_us + 1)) if jitter_us else 0)
        T = np.eye(4)
        T[0, 3] = float(i)
        out.append(CameraFrameRecord(i, int(t_L[s]) + offset_us + jitter[s], md5, T))
    return out


def _f2_sweeps_and_md5s(distinct: bool):
    sweeps, md5s = [], []
    for k, m in F2_RUNS.items():
        for i in range(k, k + m + 1):
            sweeps.append(k + m)
            md5s.append(f"img{i}" if distinct else f"img{k + m}")
    return sweeps, md5s


def _interval(t_L: np.ndarray) -> HalfClosedInterval:
    return HalfClosedInterval.from_start_end(int(t_L[0]) - 150_000, int(t_L[-1]) + 150_000)


def _check_accounting(test: unittest.TestCase, accounting, n: int = 80) -> None:
    meta = accounting.to_meta()  # asserts kept + duplicates + lost == in_window
    test.assertEqual(meta["source_frames"], n)
    test.assertEqual(meta["kept"] + sum(meta["dropped"].values()), n)


class TestTriggerModel(unittest.TestCase):
    def test_trigger_model_offsets_and_wrap(self):
        t_L = _lidar_times()
        sweeps, _ = _f2_sweeps_and_md5s(distinct=False)
        for offset_ms in F1_OFFSETS_MS:
            offset_us = int(round(offset_ms * 1000))
            stamps = [f.timestamp_us for f in _frames(t_L, offset_us, sweeps, [""] * 80, jitter_us=200)]
            model = estimate_trigger_model(stamps, t_L)
            self.assertTrue(model.ok, offset_ms)
            self.assertLess(abs(model.offset_us - offset_us), 300, offset_ms)
            self.assertEqual([model.sweep_of(t, t_L) for t in stamps], sweeps, offset_ms)

    def test_trigger_model_fails_on_free_running_camera(self):
        t_L = _lidar_times()
        rng = np.random.default_rng(3)
        stamps = sorted(int(t) for t in rng.uniform(t_L[0], t_L[-1], 80))
        model = estimate_trigger_model(stamps, t_L)
        self.assertFalse(model.ok)
        # distinct images sharing timestamps: nothing is recovered without a usable trigger model
        frames = [CameraFrameRecord(i, stamps[i - i % 2], f"img{i}", np.eye(4)) for i in range(80)]
        captures, accounting, detail = assign_camera_captures(frames, t_L, model, _interval(t_L))
        self.assertEqual(detail["recovered_frames"], 0)
        self.assertTrue(all(c.timestamp_source == "pandaset" for c in captures))
        self.assertGreater(accounting.dropped.get("uncertain_time", 0), 0)
        _check_accounting(self, accounting)


class TestCameraCaptures(unittest.TestCase):
    OFFSET = -49_850  # camera_front

    def _model(self, t_L: np.ndarray) -> TriggerModel:
        return TriggerModel(self.OFFSET, 100_000, 1.0, 0, True)

    def test_captures_forward_fill_054_pattern(self):
        t_L = _lidar_times()
        sweeps, md5s = _f2_sweeps_and_md5s(distinct=False)
        frames = _frames(t_L, self.OFFSET, sweeps, md5s)
        captures, accounting, detail = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L))
        legacy, _, _ = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L), policy="legacy")
        self.assertEqual(len(captures), 21)
        self.assertEqual([c.timestamp_us for c in captures], [c.timestamp_us for c in legacy])
        self.assertEqual([c.source_indices for c in captures], [tuple(range(k, k + m + 1)) for k, m in F2_RUNS.items()])
        self.assertEqual((accounting.dropped, detail["recovered_frames"]), ({"duplicate_image": 59}, 0))
        self.assertEqual([c.pose_index for c in captures], [k + m for k, m in F2_RUNS.items()])
        _check_accounting(self, accounting)

    def test_captures_stale_timestamps_recovered(self):
        t_L = _lidar_times()
        sweeps, md5s = _f2_sweeps_and_md5s(distinct=True)
        frames = _frames(t_L, self.OFFSET, sweeps, md5s)
        captures, accounting, detail = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L))
        self.assertEqual(len(captures), 80)
        self.assertEqual(detail["recovered_frames"], 59)
        times = [c.timestamp_us for c in captures]
        self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
        for c in captures:
            i = c.source_indices[0]
            if c.timestamp_source == "recovered_trigger":
                self.assertEqual(c.timestamp_us, int(t_L[i]) + self.OFFSET)
                self.assertIsNone(c.pose_index)
        _check_accounting(self, accounting)

    def test_captures_stray_copy_out_of_order(self):
        t_L = _lidar_times()
        sweeps, md5s = list(range(80)), [f"img{i}" for i in range(80)]
        sweeps[10], md5s[10] = 13, "img13"  # frame 10 is a copy of frame 13 (same image and time)
        frames = _frames(t_L, self.OFFSET, sweeps, md5s)
        captures, accounting, _ = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L))
        self.assertEqual(len(captures), 79)
        self.assertIn((10, 13), [c.source_indices for c in captures])
        self.assertTrue({11, 12} <= {i for c in captures for i in c.source_indices})
        self.assertEqual(accounting.dropped, {"duplicate_image": 1})
        _check_accounting(self, accounting)

    def test_captures_first_and_last_frame(self):
        t_L = _lidar_times()
        sweeps, md5s = list(range(80)), [f"img{i}" for i in range(80)]
        sweeps[0:3], md5s[0:3] = [2, 2, 2], ["img2"] * 3  # frame 0 filled forward
        sweeps[79], md5s[79] = 78, "img78"  # frame 79 a copy of 78
        frames = _frames(t_L, self.OFFSET, sweeps, md5s)
        captures, accounting, _ = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L))
        self.assertEqual(captures[0].source_indices, (0, 1, 2))
        self.assertEqual(captures[-1].source_indices, (78, 79))
        # a distinct image stamped with sweep 1's time whose recovered time lies before the interval
        frames = _frames(t_L, self.OFFSET, [1] + list(range(1, 80)), [f"img{i}" for i in range(80)])
        late_interval = HalfClosedInterval.from_start_end(int(t_L[0]) + 1, int(t_L[-1]) + 150_000)
        captures, accounting, _ = assign_camera_captures(frames, t_L, self._model(t_L), late_interval)
        self.assertEqual(accounting.dropped, {"outside_interval": 1})
        self.assertEqual(len(captures), 79)
        _check_accounting(self, accounting)

    def test_captures_conflicting_timestamps_in_group(self):
        t_L = _lidar_times()
        sweeps, md5s = list(range(80)), [f"img{i}" for i in range(80)]
        md5s[20] = "img21"  # one image carried by frames 20 and 21 with their own (different) timestamps
        frames = _frames(t_L, self.OFFSET, sweeps, md5s)
        captures, accounting, detail = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L))
        group = next(c for c in captures if c.source_indices == (20, 21))
        self.assertEqual(group.timestamp_us, frames[21].timestamp_us)
        self.assertEqual(detail["timestamp_conflicts"], 1)
        _check_accounting(self, accounting)

    def test_captures_recovered_collision_dropped(self):
        t_L = _lidar_times()
        sweeps, md5s = list(range(80)), [f"img{i}" for i in range(80)]
        sweeps[5] = 6  # frame 5: own image, stale timestamp of sweep 6 -> recovered at t_L[5] + offset ...
        frames = _frames(t_L, self.OFFSET, sweeps, md5s)
        # ... where frame 4 (a distinct capture) was stamped 0.3 ms away
        frames[4] = CameraFrameRecord(4, int(t_L[5]) + self.OFFSET + 300, "img4", frames[4].T_world_camera)
        captures, accounting, _ = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L))
        self.assertEqual(accounting.dropped, {"uncertain_time": 1})
        self.assertNotIn(5, {i for c in captures for i in c.source_indices})
        _check_accounting(self, accounting)

    def test_captures_pixels_compare_merges_reencoded(self):
        t_L = _lidar_times()
        sweeps, md5s = list(range(80)), [f"img{i}" for i in range(80)]
        sweeps[30], md5s[30] = 31, "img31-reencoded"  # another encoding of frame 31's image, same time
        frames = _frames(t_L, self.OFFSET, sweeps, md5s)
        image = np.full((40, 40), 100, dtype=np.uint8)
        captures, _, _ = assign_camera_captures(
            frames,
            t_L,
            self._model(t_L),
            _interval(t_L),
            image_compare="pixels",
            load_gray=lambda i: image if i in (30, 31) else np.full((40, 40), i, dtype=np.uint8),
        )
        self.assertIn((30, 31), [c.source_indices for c in captures])
        captures_md5, _, _ = assign_camera_captures(frames, t_L, self._model(t_L), _interval(t_L))
        self.assertNotIn((30, 31), [c.source_indices for c in captures_md5])

    def test_legacy_policy_matches_read_camera_stream(self):
        t_L = _lidar_times()
        sweeps, md5s = _f2_sweeps_and_md5s(distinct=True)
        for frames in (
            _frames(t_L, self.OFFSET, sweeps, md5s),
            [CameraFrameRecord(i, int(t_L[0]) + v, f"img{i}", np.eye(4)) for i, v in enumerate([5, 5, 6, 4, 7, 7])],
        ):
            captures, accounting, _ = assign_camera_captures(
                frames, t_L, self._model(t_L), _interval(t_L), policy="legacy"
            )
            stamps = np.array([f.timestamp_us for f in frames])
            expected = unique_increasing(stamps)
            self.assertEqual([c.source_indices[0] for c in captures], expected.tolist())
            self.assertEqual([c.timestamp_us for c in captures], stamps[expected].tolist())
            _check_accounting(self, accounting, len(frames))
        self.assertEqual(accounting.dropped, {"repeated_timestamp": 2, "non_increasing_timestamp": 1})


class TestPandasetTiming(unittest.TestCase):
    def test_pose_implied_time(self):
        ts = np.arange(0, 2_000_001, 100_000, dtype=np.int64)
        T = np.tile(np.eye(4), (len(ts), 1, 1))
        T[:, 0, 3] = 5.0 * ts / 1e6  # 5 m/s along x
        T_pose_camera = np.eye(4)
        T_pose_camera[2, 3] = 1.6
        implied = pose_implied_time_us(T, ts, T_pose_camera, np.array([5.0 * 1.234, 0.0, 1.6]), 1_200_000)
        assert implied is not None
        self.assertLess(abs(implied[0] - 1_234_000), 2_000)
        self.assertTrue(recovered_time_inconsistent(1_000_000, implied))
        self.assertFalse(recovered_time_inconsistent(1_230_000, implied))
        stationary = np.tile(np.eye(4), (len(ts), 1, 1))
        implied = pose_implied_time_us(stationary, ts, T_pose_camera, np.array([0.0, 0.0, 1.6]), 1_000_000)
        self.assertFalse(recovered_time_inconsistent(500_000, implied))

    def test_cuboid_capture_time_sources(self):
        rng = np.random.default_rng(0)
        inside = rng.uniform(-0.5, 0.5, (20, 3)) + [10.0, 0.0, 0.5]
        sector = np.c_[np.zeros(20), np.linspace(-40, -30, 20), np.full(20, 5.0)]  # beyond box 2 (azimuth -90 deg)
        rows = np.r_[inside, sector, [[-10.0, 0.0, 0.0]]]
        lidar = pd.DataFrame(
            {
                "x": rows[:, 0],
                "y": rows[:, 1],
                "z": rows[:, 2],
                "t": np.r_[np.full(20, 1.0), np.full(20, 2.0), [3.0]],
                "d": np.r_[np.zeros(40), [1]].astype(int),
            }
        )
        boxes = pd.DataFrame(
            [
                {
                    "position.x": 10.0,
                    "position.y": 0.0,
                    "position.z": 0.5,
                    "dimensions.x": 2.0,
                    "dimensions.y": 2.0,
                    "dimensions.z": 2.0,
                    "yaw": 0.0,
                    "cuboids.sensor_id": 0,
                },
                {
                    "position.x": 0.0,
                    "position.y": -20.0,
                    "position.z": 0.5,
                    "dimensions.x": 1.0,
                    "dimensions.y": 1.0,
                    "dimensions.z": 1.0,
                    "yaw": 0.0,
                    "cuboids.sensor_id": -1,
                },
                {
                    "position.x": 0.0,
                    "position.y": 25.0,
                    "position.z": 0.5,
                    "dimensions.x": 1.0,
                    "dimensions.y": 1.0,
                    "dimensions.z": 1.0,
                    "yaw": 0.0,
                    "cuboids.sensor_id": 0,
                },
                {
                    "position.x": 10.0,
                    "position.y": 0.0,
                    "position.z": 0.5,
                    "dimensions.x": 2.0,
                    "dimensions.y": 2.0,
                    "dimensions.z": 2.0,
                    "yaw": 0.0,
                    "cuboids.sensor_id": 1,
                },
            ]
        )
        times, sources = cuboid_capture_times_us(lidar, boxes, np.zeros(3))
        self.assertEqual(sources, ["points", "sector", "frame", "frame"])
        self.assertEqual(times.tolist(), [1_000_000, 2_000_000, 1_500_000, 3_000_000])

    def test_after_previous_stamp(self):
        # 048 track 7e5dc166: a static box on the Pandar64 seam, seen at the end of one sweep and the start of the next
        last: Dict[str, int] = {}
        self.assertEqual(after_previous_stamp(["a", "b"], [1_200_639, 1_150_000], last), [True, True])
        self.assertEqual(after_previous_stamp(["a", "b"], [1_200_460, 1_250_000], last), [False, True])
        self.assertEqual(after_previous_stamp(["a"], [1_200_639], last), [False])  # an equal stamp is not kept either
        self.assertEqual(after_previous_stamp(["a"], [1_300_000], last), [True])
        self.assertEqual(last, {"a": 1_300_000, "b": 1_250_000})
        # the step from the track's last kept stamp (logged per drop); a box later in the same frame sees the kept one
        steps: List[Optional[int]] = []
        keep = after_previous_stamp(["a", "c", "a", "a"], [1_299_820, 5, 1_400_000, 1_400_000], last, steps)
        self.assertEqual((keep, steps), ([False, True, True, False], [-180, None, 100_000, 0]))

    def test_pandargt_duplicate_window(self):
        rows = pd.DataFrame({"t": [1.0, 2.0], "x": [1.0, 2.0], "y": [0.0, 0.0], "z": [0.0, 0.1]})
        same = rows.iloc[::-1].reset_index(drop=True)  # row order does not matter ...
        same = same.assign(x=same["x"] + 0.05)  # ... nor the re-compensated coordinates of a repeated sweep
        shifted = rows.assign(t=rows["t"] + 0.1)
        fp = pandargt_rows_fingerprint(rows)
        self.assertEqual(classify_lidar_skip(pandargt_rows_fingerprint(same), fp, True), "duplicate_window")
        self.assertEqual(classify_lidar_skip(pandargt_rows_fingerprint(shifted), fp, True), "non_monotonic_window")
        self.assertEqual(classify_lidar_skip(pandargt_rows_fingerprint(shifted), fp, False), "outside_interval")
        self.assertEqual(classify_lidar_skip(fp, None, True), "non_monotonic_window")

    def test_image_size_check(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 48)).save(buffer, format="JPEG")
        check_image_size(buffer.getvalue(), (64, 48), "cam")
        with self.assertRaises(ValueError):
            check_image_size(buffer.getvalue(), (1920, 1080), "cam")

    def test_static_classes_in_category_map(self):
        self.assertTrue(set(STATIC_CLASSES) <= set(PANDASET_CATEGORY_MAP.values()))


if __name__ == "__main__":
    unittest.main()
