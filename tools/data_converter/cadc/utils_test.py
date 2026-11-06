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

"""Data-free unit tests for the CADC converter utilities."""

import io
import json
import tempfile
import unittest

import numpy as np

from PIL import Image
from upath import UPath

from ncore.impl.data.types import IdealPinholeCameraModelParameters, OpenCVPinholeCameraModelParameters
from tools.data_converter.cadc.utils import (
    CADC_CATEGORY_MAP,
    CAMERA_MAP,
    NOVATEL_FIELDS,
    STATIC_CLASSES,
    CadcUndistorter,
    CameraCalibration,
    LabelledFrameDropped,
    RawStream,
    cadc_box_to_bbox3_array,
    drop_decoded_frame,
    encode_png,
    ideal_params_from_calib,
    list_sequences,
    load_cadc_yaml,
    match_timestamps,
    novatel_attitude_matrix,
    novatel_records_to_inspvax_layout,
    novatel_to_T_enu_imu,
    opencv_params_from_calib,
    parse_timestamp_us,
    read_dataformat,
    read_raw_stream,
    select_label_span,
    split_sequence_id,
    stored_camera_params,
    sweep_point_times_us,
)
from tools.data_converter.converter_utils import FrameAccounting, load_rig_origin


# camera_F (CAM00) of 2019_02_27 (calib/00.yaml)
CAM00_2019 = CameraCalibration(
    name="camera_F",
    width=1280,
    height=1024,
    K=np.array(
        [[653.956033188809, -0.235925653043616, 653.221172545916], [0, 655.540088617960, 508.732863993917], [0, 0, 1]]
    ),
    distortion=np.array(
        [-0.211078226790761, 0.101157542400588, -0.000329515817247860, 0.000330423801388672, -0.0232053947325804]
    ),
    T_lidar_camera=np.eye(4),
)


def _plumb_bob(cam: CameraCalibration, u: float, v: float) -> np.ndarray:
    """Raw pixel of the ray through undistorted pixel (u, v) (ideal pinhole with K, skew dropped)"""
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    k1, k2, p1, p2, k3 = cam.distortion
    x, y = (u - cx) / fx, (v - cy) / fy
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.array([fx * xd + cx, fy * yd + cy])


def _write(path: UPath, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _ts_line(t_us: int) -> str:
    s, us = divmod(t_us, 1_000_000)
    return f"2019-02-27 14:{s // 60 % 60:02d}:{s % 60:02d}.{us:06d}000"


class TestCadcUtils(unittest.TestCase):
    def test_yaml_quirks(self):
        text = "%YAML 1.0\n---\n{\n  T_A_B: [[1.0,0.0,0.0,1.5],\n    [0.0,1.0,0.0,0.0],\n    [0.0,0.0,1.0,2.0],\n    [0.0,0.0,0.0,1.0,]],\n}\n"
        d = load_cadc_yaml(text)
        T = np.asarray(d["T_A_B"])
        self.assertEqual(T.shape, (4, 4))
        self.assertEqual(T[0, 3], 1.5)

    def test_timestamp_parsing(self):
        self.assertEqual(parse_timestamp_us("1970-01-01 00:00:01.000000500"), 1_000_001)
        self.assertEqual(parse_timestamp_us("1970-01-01 00:00:00.699970000"), 699_970)
        a = parse_timestamp_us("2018-03-07 10:49:02.699970000")
        b = parse_timestamp_us("2018-03-07 10:49:02.999896000")
        self.assertEqual(b - a, 299_926)

    def test_sequence_id(self):
        self.assertEqual(split_sequence_id("2019_02_27_0033"), ("2019_02_27", "0033"))
        with self.assertRaises(ValueError):
            split_sequence_id("2019_02_27/0033")

    def test_novatel_attitude_axes(self):
        # azimuth 0 -> body y (forward) points north, x (right) east; azimuth 90 -> forward points east
        R0 = novatel_attitude_matrix(0.0, 0.0, 0.0)
        np.testing.assert_allclose(R0[:, 1], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(R0[:, 0], [1, 0, 0], atol=1e-12)
        R90 = novatel_attitude_matrix(0.0, 0.0, 90.0)
        np.testing.assert_allclose(R90[:, 1], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(R90[:, 0], [0, -1, 0], atol=1e-12)
        # positive pitch raises the nose (forward axis gets +up)
        self.assertGreater(novatel_attitude_matrix(0.0, 5.0, 0.0)[2, 1], 0.0)

    def test_novatel_enu_positions(self):
        rows = np.zeros((3, 15))
        rows[:, 0] = [43.5, 43.5 + 1e-3, 43.5]  # lat
        rows[:, 1] = [-80.5, -80.5, -80.5 + 1e-3]  # lon
        rows[:, 2] = [300.0, 300.0, 310.0]  # MSL altitude
        rows[:, 3] = -36.0  # undulation
        T, origin = novatel_to_T_enu_imu(rows)
        np.testing.assert_allclose(T[0, :3, 3], 0.0, atol=1e-6)
        self.assertAlmostEqual(origin[2], 264.0)
        self.assertAlmostEqual(T[1, 1, 3], 111.1, delta=0.5)  # ~111 m north per 0.001 deg latitude
        self.assertAlmostEqual(T[1, 0, 3], 0.0, delta=0.01)
        self.assertAlmostEqual(T[2, 0, 3], 80.7, delta=0.5)  # ~80.7 m east per 0.001 deg longitude at 43.5 N
        self.assertAlmostEqual(T[2, 2, 3], 10.0, delta=0.05)

    def test_sweep_point_times_forward_at_reference(self):
        # synthetic clockwise sweep starting behind-left (az 176 deg), 0.2 deg firing columns of 32 lasers
        az = np.radians(176.0 - np.repeat(np.arange(0.0, 359.0, 0.2), 32))
        xyz = np.stack([10 * np.cos(az), 10 * np.sin(az), np.zeros_like(az)], axis=1)
        t = sweep_point_times_us(xyz, 1_000_000).astype(np.int64)
        self.assertTrue(np.all(np.diff(t) >= 0))
        forward = np.argmin(np.abs(np.degrees(np.angle(np.exp(1j * az)))))
        self.assertLess(abs(int(t[forward]) - 1_000_000), 100)
        self.assertAlmostEqual((t[-1] - t[0]) / 1000.0, 99.7, delta=0.15)
        # a sweep starting behind-right (az -158 deg) is forward-facing ~56 % into the sweep
        az2 = np.radians(-158.0 - np.repeat(np.arange(0.0, 359.0, 0.2), 32))
        xyz2 = np.stack([10 * np.cos(az2), 10 * np.sin(az2), np.zeros_like(az2)], axis=1)
        t2 = sweep_point_times_us(xyz2, 0).astype(np.int64)
        self.assertAlmostEqual(-t2[0] / 1000.0, 56.1, delta=0.2)

    def test_box_conversion(self):
        cuboid = {
            "position": {"x": 1.0, "y": -3.0, "z": -1.5},
            "dimensions": {"x": 1.85, "y": 4.8, "z": 1.6},
            "yaw": 0.3,
        }
        T = np.eye(4)
        T[:3, 3] = [1.0, 0.0, 1.9]
        bbox = cadc_box_to_bbox3_array(cuboid, T)
        np.testing.assert_allclose(bbox[:3], [2.0, -3.0, 0.4], atol=1e-6)
        np.testing.assert_allclose(bbox[3:6], [4.8, 1.85, 1.6], atol=1e-6)  # length first
        self.assertAlmostEqual(float(bbox[8]), 0.3, places=6)

    def test_maps(self):
        self.assertEqual(len(CAMERA_MAP), 8)
        self.assertEqual(sorted(i for i, _ in CAMERA_MAP.values()), [f"{i:02d}" for i in range(8)])
        for v in CADC_CATEGORY_MAP.values():
            self.assertRegex(v, r"^[a-z0-9_]+$")


class TestCadcRaw(unittest.TestCase):
    def test_list_sequences_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = UPath(tmp)
            _write(root / "2019_02_27" / "calib" / "extrinsics.yaml", "{}")
            for drive in ("0001", "0002"):
                d = root / "2019_02_27" / drive
                _write(d / "3d_ann.json", "[]")
                for s in ("lidar_points", "novatel"):
                    _write(d / "labeled" / s / "timestamps.txt", "")
            for name in ["lidar_points_corrected", "novatel_rtk"] + [f"image_{i:02d}" for i in range(8)]:
                _write(root / "2019_02_27" / "0002" / "raw" / name / "timestamps.txt", "")
            self.assertEqual(list_sequences(root), ["2019_02_27_0001", "2019_02_27_0002"])
            self.assertEqual(list_sequences(root, "raw10hz"), ["2019_02_27_0002"])

    def test_read_raw_stream_and_dataformat(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = UPath(tmp)
            _write(raw / "s" / "timestamps.txt", "\n".join(_ts_line(t) for t in (0, 100_000, 200_000)) + "\n")
            for i in range(3):
                _write(raw / "s" / "data" / f"{i:010d}.bin", "x")
            stream = read_raw_stream(raw, "s")
            self.assertEqual(stream.extension, ".bin")
            self.assertEqual(np.diff(stream.timestamps_us.astype(np.int64)).tolist(), [100_000, 100_000])
            self.assertTrue(stream.has_file(2))
            (raw / "s" / "data" / f"{2:010d}.bin").unlink()
            with self.assertRaises(ValueError):
                read_raw_stream(raw, "s")
            _write(raw / "dataformat.txt", "latitude: deg\nlongitude: deg\nheight\n")
            self.assertEqual(read_dataformat(raw / "dataformat.txt"), ["latitude", "longitude", "height"])

    def test_match_timestamps(self):
        raw = np.arange(0, 3_000_000, 100_000, dtype=np.uint64)
        labelled = raw[::3]
        np.testing.assert_array_equal(match_timestamps(labelled, raw, 1), np.arange(0, 30, 3))
        bad = labelled.astype(np.int64).copy()
        bad[4] += 2
        with self.assertRaisesRegex(ValueError, "labelled timestamp 4"):
            match_timestamps(bad, raw, 1)
        rtk = np.arange(0, 3_000_000, 10_000, dtype=np.int64) + 400
        np.testing.assert_array_equal(match_timestamps(labelled, rtk, 1_000), np.arange(0, 300, 30))

    def test_select_label_span_accounting(self):
        ts = np.arange(0, 2_000_000, 100_000, dtype=np.uint64)  # 20 records
        ts[9] = ts[8]  # repeated timestamp
        files = frozenset(f"{i:010d}.png" for i in range(20) if i != 6)  # one dropped file
        stream = RawStream("image_00", ts, UPath("/nonexistent"), ".png", files)
        kept, accounting = select_label_span(stream, np.array([3, 6, 9, 12, 15]))
        self.assertEqual(kept, [3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15])
        meta = accounting.to_meta()
        self.assertEqual(meta["dropped"], {"outside_window": 7, "missing_file": 1, "repeated_timestamp": 1})
        self.assertEqual((meta["in_window"], meta["kept"], meta["window"]), (13, 11, "label_window"))
        self.assertEqual(meta["kept"] + sum(meta["dropped"].values()), meta["source_frames"])

    def test_rtk_layout_mapping(self):
        rng = np.random.default_rng(0)
        rows = np.zeros((5, 15))
        rows[:, 0], rows[:, 1] = 43.5 + rng.uniform(0, 1e-3, 5), -80.5 + rng.uniform(0, 1e-3, 5)
        rows[:, 2], rows[:, 3] = 330.0, -36.4
        rows[:, 4:7] = 0.01
        rows[:, 7:10] = rng.uniform(-3, 3, (5, 3))
        rows[:, 10:13] = 0.005
        rows[:, 13:15] = [3, 56]
        # an RTK-like order and naming, with undulation
        names = ["Azimuth", "Pitch", "Roll", "Undulation", "Height", "Longitude", "Latitude"]
        cols = [9, 8, 7, 3, 2, 1, 0]
        mapped = novatel_records_to_inspvax_layout(rows[:, cols], names)
        np.testing.assert_array_equal(mapped[:, :4], rows[:, :4])
        np.testing.assert_array_equal(mapped[:, 7:10], rows[:, 7:10])
        self.assertTrue(np.isnan(mapped[:, 4:7]).all() and np.isnan(mapped[:, 10:13]).all())
        T_a, _ = novatel_to_T_enu_imu(rows)
        T_b, _ = novatel_to_T_enu_imu(mapped)
        np.testing.assert_allclose(T_a, T_b, atol=1e-9)
        # without undulation the height is ellipsoidal (undulation 0): same ENU poses
        ellipsoidal = rows.copy()
        ellipsoidal[:, 2], ellipsoidal[:, 3] = rows[:, 2] + rows[:, 3], 0.0
        mapped = novatel_records_to_inspvax_layout(
            ellipsoidal[:, [0, 1, 2, 7, 8, 9]], ["latitude", "longitude", "height", "roll", "pitch", "azimuth"]
        )
        T_c, _ = novatel_to_T_enu_imu(mapped)
        np.testing.assert_allclose(T_a, T_c, atol=1e-9)
        with self.assertRaisesRegex(ValueError, "roll_deg"):
            novatel_records_to_inspvax_layout(rows[:, :3], ["latitude", "longitude", "height"])
        self.assertEqual(len(NOVATEL_FIELDS), 15)

    def test_novatel_origin_index(self):
        rows = np.zeros((4, 15))
        rows[:, 0] = 43.5 + np.arange(4) * 1e-4
        rows[:, 1] = -80.5 + np.arange(4) * 2e-4
        rows[:, 2] = 300.0 + np.arange(4)
        rows[:, 9] = [10, 20, 30, 40]
        T0, _ = novatel_to_T_enu_imu(rows)
        T2, origin = novatel_to_T_enu_imu(rows, origin_index=2)
        np.testing.assert_allclose(T2[2, :3, 3], 0.0, atol=1e-9)
        self.assertAlmostEqual(origin[0], rows[2, 0])
        rel0 = np.linalg.inv(T0[2]) @ T0
        rel2 = np.linalg.inv(T2[2]) @ T2
        # the two ENU tangent planes differ by the arc between the origins (~6e-6 rad here): 0.2 mm over 40 m
        np.testing.assert_allclose(rel0[:, :3, 3], rel2[:, :3, 3], atol=1e-3)

    def test_undistorter_geometry(self):
        undistorter = CadcUndistorter(CAM00_2019)
        self.assertTrue(bool(undistorter.valid_mask.all()))
        sample = undistorter.rectificator.sample_map.cpu().numpy().astype(np.float64)
        cx, cy = CAM00_2019.K[0, 2], CAM00_2019.K[1, 2]
        u0, v0 = int(np.floor(cx)), int(np.floor(cy))  # pixel whose centre is nearest the principal point
        np.testing.assert_allclose(sample[v0, u0], _plumb_bob(CAM00_2019, u0 + 0.5, v0 + 0.5), atol=0.01)
        self.assertLess(float(np.abs(sample[v0, u0] - [u0 + 0.5, v0 + 0.5]).max()), 0.01)
        for u, v in ((0.5, 0.5), (1279.5, 511.5), (639.5, 1023.5)):
            np.testing.assert_allclose(sample[int(v), int(u)], _plumb_bob(CAM00_2019, u, v), atol=0.01)
        shift = sample[511, 0, 0] - 0.5  # left edge samples a raw point this far nearer the centre
        self.assertTrue(86.0 <= shift <= 88.0, shift)

    def test_undistort_straight_lines(self):
        import torch

        from ncore.impl.sensors.camera import camera_model_from_parameters
        from ncore.impl.sensors.rectification import Rectificator

        image = np.zeros((1024, 1280, 3), dtype=np.uint8)
        image[299:302, 100:1180] = 255  # horizontal line
        image[100:924, 249:252] = 255  # vertical line
        cpu = torch.device("cpu")
        distort = Rectificator(
            camera_model_from_parameters(ideal_params_from_calib(CAM00_2019), cpu, torch.float32),
            camera_model_from_parameters(opencv_params_from_calib(CAM00_2019), cpu, torch.float32),
        )
        raw = distort.apply(image).cpu().numpy().astype(np.uint8)
        out = CadcUndistorter(CAM00_2019).apply(raw).astype(np.float64)[..., 0]
        cols = np.r_[110:240, 262:1170]  # away from the crossing with the vertical line
        band = out[290:311, cols]
        v = (band * np.arange(290, 311)[:, None]).sum(axis=0) / band.sum(axis=0)
        fit = np.polyval(np.polyfit(cols, v, 1), cols)
        self.assertLess(float(np.abs(v - fit).max()), 0.5)
        rows = np.r_[110:289, 312:914]
        band = out[rows, 240:261]
        u = (band * np.arange(240, 261)[None, :]).sum(axis=1) / band.sum(axis=1)
        fit = np.polyval(np.polyfit(rows, u, 1), rows)
        self.assertLess(float(np.abs(u - fit).max()), 0.5)

    def test_encode_png_roundtrip(self):
        rgb = np.zeros((4, 5, 3), dtype=np.uint8)
        rgb[..., 0], rgb[1, 2] = 200, (1, 2, 3)
        decoded = np.asarray(Image.open(io.BytesIO(encode_png(rgb, 3))).convert("RGB"))
        np.testing.assert_array_equal(decoded, rgb)

    def test_rig_origin_json(self):
        path = UPath(__file__).parent / "rig_origin.json"
        origin = load_rig_origin(path, mode="dataset")
        x, y, z = origin.offset_m
        self.assertEqual((x, y), (0.0, 0.0))
        self.assertTrue(-0.42 <= z <= -0.30, z)
        self.assertTrue(load_rig_origin(path, mode="source").is_identity)
        meta = origin.to_meta()
        self.assertEqual(type(origin).from_meta(meta).to_meta(), meta)
        self.assertEqual(meta["source_frame"], "cadc:base_link")
        # CADC-A2 / A3: the accepted constant, groups by cadc_date, the two known road-height false FAILs
        config = json.loads(path.read_text())
        self.assertIn("accepted by the user", config["measurement"]["decision"])
        self.assertTrue(all(len(g) == 10 and g[4] == "_" for g in config["measurement"]["groups"]))
        known = config["known_validator_fails"]
        self.assertEqual(sorted(known), ["2019_02_27_0045", "2019_02_27_0046"])
        self.assertTrue(all(list(checks) == ["rig_road_height"] for checks in known.values()))

    def test_labelled_frame_drop_raises(self):
        """CADC-A5: a frame between labels is counted as dropped; a frame of a label instant raises"""
        accounting = FrameAccounting(source_frames=3, kept=3)
        drop_decoded_frame(accounting, "outside_interval", -1, "lidar frame 4")
        self.assertEqual((accounting.kept, accounting.dropped), (2, {"outside_interval": 1}))
        with self.assertRaises(LabelledFrameDropped):
            drop_decoded_frame(accounting, "non_monotonic_window", 0, "lidar frame 5")
        self.assertEqual((accounting.kept, accounting.dropped), (2, {"outside_interval": 1}))

    def test_model_switch(self):
        cam = CAM00_2019
        params = stored_camera_params(cam, "camera_back", "passthrough", frozenset({"camera_back"}))
        self.assertIsInstance(params, OpenCVPinholeCameraModelParameters)
        assert isinstance(params, OpenCVPinholeCameraModelParameters)
        np.testing.assert_allclose(params.radial_coeffs[:3], cam.distortion[[0, 1, 4]], rtol=1e-6)
        np.testing.assert_allclose(params.tangential_coeffs, cam.distortion[2:4], rtol=1e-6)
        for camera_id, mode in (("camera_front", "passthrough"), ("camera_back", "undistort")):
            self.assertIsInstance(
                stored_camera_params(cam, camera_id, mode, frozenset({"camera_back"})),
                IdealPinholeCameraModelParameters,
            )
        self.assertIsInstance(
            stored_camera_params(cam, "camera_back", "passthrough"), IdealPinholeCameraModelParameters
        )

    def test_static_classes_in_category_map(self):
        self.assertTrue(set(STATIC_CLASSES) <= set(CADC_CATEGORY_MAP.values()))


if __name__ == "__main__":
    unittest.main()
