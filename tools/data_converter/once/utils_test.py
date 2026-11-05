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

"""Data-free unit tests for the ONCE converter utilities."""

import unittest

import numpy as np

from tools.data_converter.converter_utils import LabelRun
from tools.data_converter.once.converter import once_clips
from tools.data_converter.once.utils import (
    INTENSITY_LUT,
    LABELED_SEQUENCES,
    SWEEP_DURATION_US,
    SWEEP_N_BLOCKS,
    SWEEP_START_AZIMUTH_DEG,
    T_LIDAR_RIG,
    TEST_SEQUENCES,
    azimuth_sweep_offset_us,
    camera_trigger_offset_us,
    intensity_from_reflectivity,
    once_box_to_rig_bbox3_array,
    parse_part_sequence_id,
    part_sequence_id,
    pose_to_matrix,
    split_at_holes,
    sweep_block_index,
    sweep_offsets_us,
)


def _synthetic_sweep(n_lasers: int = 8, with_offsets: bool = True) -> np.ndarray:
    """Points in firing order: 1800 clockwise blocks from the start azimuth, lasers with +-4.17 deg offsets."""
    rng = np.random.default_rng(0)
    points = []
    for block in range(SWEEP_N_BLOCKS):
        block_az = SWEEP_START_AZIMUTH_DEG - 0.2 * block
        for laser in range(n_lasers):
            if rng.random() < 0.1:  # missing return
                continue
            offset = [4.17, -4.17, 0.0, 0.0][laser % 4] if with_offsets else 0.0
            az = np.radians(block_az + offset)
            r = 10.0 + laser
            points.append([r * np.cos(az), r * np.sin(az), -1.0 + 0.1 * laser])
    return np.asarray(points)


class TestOnceUtils(unittest.TestCase):
    def test_rig_axes(self):
        # rig x (forward) is lidar -y, rig y (left) is lidar +x
        np.testing.assert_allclose(T_LIDAR_RIG[:3, :3] @ [0, -1, 0], [1, 0, 0])
        np.testing.assert_allclose(T_LIDAR_RIG[:3, :3] @ [1, 0, 0], [0, 1, 0])
        self.assertAlmostEqual(np.linalg.det(T_LIDAR_RIG[:3, :3]), 1.0)

    def test_block_index_recovers_firing_order_despite_laser_offsets(self):
        xyz = _synthetic_sweep()
        block = sweep_block_index(xyz)
        az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        expected = np.rint(((SWEEP_START_AZIMUTH_DEG - az) % 360.0) / 0.2) % SWEEP_N_BLOCKS
        # points of zero-offset lasers must land on their exact block; offset lasers on their block
        # within the running-median tolerance
        self.assertTrue(np.all(np.diff(block) >= 0))
        self.assertEqual(block[0], 0)
        self.assertEqual(block[-1], SWEEP_N_BLOCKS - 1)
        zero_offset = np.isclose(np.abs(((SWEEP_START_AZIMUTH_DEG - az) % 0.2) - 0.1), 0.1, atol=1e-6)
        self.assertLessEqual(np.abs(block[zero_offset] - expected[zero_offset]).max(), 1)

    def test_offsets_span_one_revolution(self):
        offsets = sweep_offsets_us(_synthetic_sweep(with_offsets=False))
        self.assertEqual(offsets.min(), 0)
        self.assertLess(offsets.max(), SWEEP_DURATION_US)
        self.assertGreater(offsets.max(), SWEEP_DURATION_US * 0.99)

    def test_azimuth_offset_of_directions(self):
        # directly behind (start) -> 0, straight ahead (lidar -y) -> half a revolution
        behind = [np.cos(np.radians(SWEEP_START_AZIMUTH_DEG)), np.sin(np.radians(SWEEP_START_AZIMUTH_DEG)), 0]
        self.assertAlmostEqual(azimuth_sweep_offset_us(np.array(behind)), 0.0, places=3)
        self.assertAlmostEqual(azimuth_sweep_offset_us(np.array([0.0, -1.0, 0.0])), 50_261.1, delta=1.0)

    def test_camera_trigger_wraps_at_the_sweep_boundary(self):
        # a camera looking straight back, just "before" the start azimuth, fires at the sweep start
        back = np.radians(SWEEP_START_AZIMUTH_DEG + 0.06)
        self.assertAlmostEqual(camera_trigger_offset_us(np.array([np.cos(back), np.sin(back), 0.0])), -16.7, delta=0.1)
        self.assertAlmostEqual(camera_trigger_offset_us(np.array([0.0, -1.0, 0.0])), 50_261.1, delta=1.0)

    def test_intensity_lut(self):
        self.assertEqual(len(INTENSITY_LUT), 255)
        self.assertTrue(np.all(np.diff(INTENSITY_LUT) > 0))
        mapped = intensity_from_reflectivity(INTENSITY_LUT)
        np.testing.assert_allclose(mapped, np.arange(255) / 254.0, atol=1e-7)
        self.assertEqual(intensity_from_reflectivity(np.array([0.0]))[0], 0.0)
        self.assertEqual(intensity_from_reflectivity(np.array([242.0]))[0], 1.0)
        # an off-table value snaps to the nearest entry
        self.assertAlmostEqual(float(intensity_from_reflectivity(np.array([1.06]))[0]), 25 / 254.0, places=6)

    def test_box_to_rig(self):
        # a car 10 m ahead (lidar -y) heading forward (yaw = -pi/2 in the lidar frame)
        box = [0.0, -10.0, -1.0, 4.5, 1.8, 1.6, 3 * np.pi / 2]
        bbox = once_box_to_rig_bbox3_array(box)
        np.testing.assert_allclose(bbox[:3], [10.0, 0.0, -1.0], atol=1e-5)
        np.testing.assert_allclose(bbox[3:6], [4.5, 1.8, 1.6], rtol=1e-6)
        self.assertAlmostEqual(float(bbox[8]), 0.0, places=5)

    def test_pose_is_scalar_last(self):
        T = pose_to_matrix([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4), 1.0, 2.0, 3.0])
        np.testing.assert_allclose(T[:3, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], [1, 2, 3])

    def test_splits(self):
        self.assertEqual(len(LABELED_SEQUENCES), 10)
        self.assertFalse(set(LABELED_SEQUENCES) & set(TEST_SEQUENCES))


def _frames(times_s, labelled):
    """ONCE-like frames at the given times [s], annotated at the given frame indices"""
    return [
        {"frame_id": str(int(round(t * 1000))), **({"annos": {"names": []}} if i in labelled else {})}
        for i, t in enumerate(times_s)
    ]


class TestSequenceParts(unittest.TestCase):
    def test_split_at_holes(self):
        ts = np.array([0, 500_000, 1_000_000, 7_000_000, 7_500_000, 9_000_000], dtype=np.uint64)
        self.assertEqual(split_at_holes(ts, 5_000_000), [(0, 3), (3, 6)])
        self.assertEqual(split_at_holes(ts, 1_500_000), [(0, 3), (3, 5), (5, 6)])
        self.assertEqual(split_at_holes(ts[:3], 5_000_000), [(0, 3)])

    def test_part_ids(self):
        self.assertEqual(part_sequence_id("000076", 3), "000076_03")
        self.assertEqual(parse_part_sequence_id("000076_03"), ("000076", 3))
        self.assertEqual(parse_part_sequence_id("000112"), ("000112", None))

    def test_clips_trimmed_to_labels(self):
        # 2 Hz frames labelled at 1 Hz: 20 s, a 13.5 s hole, then 4 s + a 1 s gap (a dropped frame) + 2.5 s whose
        # labels start at its second frame and stop 3 s before its end
        times = [0.5 * i for i in range(40)] + [33.0 + 0.5 * i for i in range(8)] + [37.5 + 0.5 * i for i in range(5)]
        frames = _frames(times, set(range(0, 40, 2)) | {41, 43, 45})
        clips = once_clips(frames, "000076", 5_000_000, trim_to_labels=True)
        self.assertEqual([c.clip_id for c in clips], ["000076_00", "000076_01"])
        first, second = clips
        self.assertEqual((first.part, first.part_bounds, first.start, first.stop), (0, (0, 40), 0, 39))
        self.assertEqual(first.run, LabelRun(0, 19_000_000, 20, 1_000_000))
        # unlabelled frames at both ends of the second part are trimmed
        self.assertEqual((second.part, second.part_bounds, second.start, second.stop), (1, (40, 53), 41, 46))
        self.assertEqual(second.run, LabelRun(33_500_000, 35_500_000, 3, 1_000_000))
        # unsplit: the sequence id; untrimmed: all frames
        self.assertEqual(
            [(c.clip_id, c.start, c.stop) for c in once_clips(frames, "000076", 0, True)], [("000076", 0, 46)]
        )
        self.assertEqual([(c.start, c.stop) for c in once_clips(frames, "000076", 0, False)], [(0, 53)])
        # a part without labels has no run
        self.assertIsNone(once_clips(_frames(times[:3], set()), "000027", 5_000_000, True)[0].run)


if __name__ == "__main__":
    unittest.main()
