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

"""Data-free end-to-end tests of the CADC-clear converter on a synthetic CADC+ release."""

import io
import json
import tempfile
import unittest

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from PIL import Image
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import MotionCompensator
from ncore.impl.data.types import IdealPinholeCameraModelParameters
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.cadc.utils import CAMERA_MAP, LIDAR_ID, T_BASELINK_LIDAR_TRANSLATION_M
from tools.data_converter.cadc_clear.converter import RIG_ORIGIN_JSON, CadcClearConverter4, CadcClearConverter4Config
from tools.data_converter.cadc_clear.utils import GRID_CONVERGENCE_DEG, GRID_SCALE
from tools.data_converter.converter_test_utils import rig_origin_metadata_problems, sequence_generic_meta
from tools.data_converter.converter_utils import load_rig_origin
from tools.data_converter.validate_sequence import FAIL, validate_sequences


SEQUENCE = "2018_03_05_0099"
H = 0.32  # rig origin below base_link (rig_origin.json)
LIDAR_Z = T_BASELINK_LIDAR_TRANSLATION_M[2]
SPEED = 5.0  # m/s along world x
CAMERA_YAW_DEG = {"camera_F": 0, "camera_FR": -10, "camera_RF": -74, "camera_RB": -112, "camera_B": 180,
                  "camera_LB": 112, "camera_LF": 74, "camera_FL": 10}  # fmt: skip
K = [[650.0, 0.0, 640.0], [0.0, 652.0, 512.0], [0.0, 0.0, 1.0]]


@dataclass(frozen=True)
class Box:
    track_id: int
    category_id: int
    centre: Tuple[float, float, float]
    dims: Tuple[float, float, float]
    R: Rotation


# world boxes on a road at world z = -H (base_link at z = 0): a car (upright) and a pedestrian (pitched)
BOXES = [
    Box(7, 1, (20.0, 1.0, -H + 0.75), (4.5, 1.8, 1.5), Rotation.from_euler("z", 0.2)),
    Box(9, 6, (12.0, -3.0, -H + 0.9), (0.8, 0.8, 1.8), Rotation.from_euler("z", 1.0) * Rotation.from_euler("y", 0.05)),
]


# OpenCV camera axes (x right, y down, z forward) of a camera looking along LiDAR +x
R_LIDAR_OPENCV = Rotation.from_matrix(np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))


def _quat(R: Rotation) -> Dict[str, float]:
    x, y, z, w = R.as_quat()
    return {"qx": float(x), "qy": float(y), "qz": float(z), "qw": float(w)}


def _T_world_lidar(t_s: float) -> np.ndarray:
    """The released LiDAR pose: base_link drives along true-north x at (v t, 0, 0) with an identity attitude, and its
    position is published on UTM grid axes about the first fix (s * Rz(gamma), as in the CADC+ release)"""
    g = np.radians(GRID_CONVERGENCE_DEG)
    T = np.eye(4)
    T[:3, 3] = (T_BASELINK_LIDAR_TRANSLATION_M[0], 0.0, LIDAR_Z)
    T[:2, 3] += GRID_SCALE * SPEED * t_s * np.array([np.cos(g), np.sin(g)])
    return T


def _sweep(T_world_lidar: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A synthetic CADC sweep in firing order (clockwise from the cut angle behind the car): a road ring 4-15 m and
    points inside both boxes, in the LiDAR frame, intensity 0.5"""
    az = rng.uniform(-np.pi, np.pi, 4000)
    r = rng.uniform(4.0, 15.0, 4000)
    road = np.stack([r * np.cos(az), r * np.sin(az), np.full_like(r, -LIDAR_Z - H)], axis=1)
    inside = []
    T_lidar_world = np.linalg.inv(T_world_lidar)
    for box in BOXES:
        local = rng.uniform(-0.4, 0.4, (150, 3)) * np.asarray(box.dims)
        world = box.R.apply(local) + np.asarray(box.centre)
        inside.append(world @ T_lidar_world[:3, :3].T + T_lidar_world[:3, 3])
    xyz = np.concatenate([road] + inside)
    progress = np.mod(np.radians(170.0) - np.arctan2(xyz[:, 1], xyz[:, 0]), 2 * np.pi)
    xyz = xyz[np.argsort(progress, kind="stable")]
    return np.concatenate([xyz, np.full((len(xyz), 1), 0.5)], axis=1).astype(np.float32)


def make_release(
    root: UPath, n_frames: int = 3, period_us: int = 100_000, timestamps_us: Optional[List[int]] = None,
    change_calibration: bool = False,
) -> UPath:  # fmt: skip
    """A synthetic CADC+ release ``<root>/val/abc123/`` of one drive (``SEQUENCE``)"""
    folder = root / "val" / "abc123"
    (folder / "assets").mkdir(parents=True)
    buffer = io.BytesIO()
    Image.new("RGB", (1280, 1024), (90, 90, 90)).save(buffer, format="PNG", compress_level=1)
    (folder / "assets" / "image.png").write_bytes(buffer.getvalue())
    asset_map = {}
    rng = np.random.default_rng(0)
    t0_us = 1_520_252_049_800_133
    ts_us = timestamps_us or [t0_us + k * period_us for k in range(n_frames)]
    frames, label_frames = [], []
    for k, t_us in enumerate(ts_us):
        T = _T_world_lidar((t_us - ts_us[0]) / 1e6)
        url = f"https://example/{k}.bin"
        asset_map[url] = f"assets/{k}.bin"
        (folder / "assets" / f"{k}.bin").write_bytes(_sweep(T, rng).tobytes())
        images = []
        for name, yaw in CAMERA_YAW_DEG.items():
            yaw_deg = yaw + (5 if change_calibration and k else 0)
            R = Rotation.from_euler("z", yaw_deg, degrees=True) * R_LIDAR_OPENCV
            img_url = f"https://example/{k}_{name}.png"
            asset_map[img_url] = "assets/image.png"
            images.append({
                "url": img_url, "row": 0, "col": 0, "name": name, "camera_convention": "OpenCV",
                "intrinsics": {"intrinsic_matrix": K},
                "extrinsics": {"translation": {"x": 0.5, "y": 0.0, "z": -0.6}, "rotation": _quat(R)},
            })  # fmt: skip
        frames.append({
            "pcd": {"url": url, "type": "binary-xyzi"}, "images": images,
            "ego_pose": {"position": dict(zip("xyz", T[:3, 3].tolist())), "heading": _quat(Rotation.identity())},
            "default_z": 0.0, "name": f"{t_us / 1e6:.6f}", "timestamp": t_us * 1000,
        })  # fmt: skip
        label_frames.append({
            "timestamp": str(t_us * 1000), "format_version": "0.1",
            "annotations": [{
                "id": 100 * k + i, "category_id": b.category_id, "type": "cuboid", "track_id": b.track_id,
                "position": dict(zip("xyz", b.centre)), "dimensions": dict(zip("xyz", b.dims)),
                "yaw": float(b.R.as_euler("xyz")[2]), "rotation": _quat(b.R), "is_keyframe": k == 0,
                "attributes": {"processed": "corrected" if i == 0 else "unprocessed"},
            } for i, b in enumerate(BOXES)],
        })  # fmt: skip
    release = {
        "name": "v1.0",
        "created_at": "2025-03-22 20:06:00+00:00",
        "dataset": {
            "name": "public-cadc-clear-val",
            "owner": "wiselab",
            "task_type": "pointcloud-cuboid-sequence",
            "task_attributes": {"categories": [{"name": "car", "id": 1}, {"name": "pedestrian", "id": 6}]},
            "samples": [
                {
                    "uuid": "u-1",
                    "name": f"{SEQUENCE[:10]}/{SEQUENCE[11:]}",
                    "attributes": {"frames": frames},
                    "labels": {"ground-truth": {"label_status": "PRELABELED", "attributes": {"frames": label_frames}}},
                }
            ],
        },
    }
    (folder / "release.json").write_text(json.dumps(release))
    (folder / "asset-map.json").write_text(json.dumps(asset_map))
    info = {"dataset": "wiselab/public-cadc-clear-val", "release": "v1.0"}
    (folder / "download-info.json").write_text(json.dumps(info))
    return folder


def convert(root: UPath, output_dir: UPath, **overrides: Any) -> str:
    kwargs: Dict[str, Any] = dict(
        root_dir=str(root), output_dir=str(output_dir), no_cameras=False, camera_ids=None, no_lidars=False,
        lidar_ids=None, no_radars=False, radar_ids=None, verbose=False, debug=False, debug_port=5678,
        sequence_ids=(SEQUENCE,), store_type="itar", zarr_format=2,
    )  # fmt: skip
    kwargs.update(overrides)
    CadcClearConverter4.convert(CadcClearConverter4Config(**kwargs))
    return str(output_dir / SEQUENCE / f"{SEQUENCE}.json")


class TestCadcClearConverter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="cadc_clear_test_")
        root = UPath(cls._tmp.name)
        cls.release = make_release(root / "raw")
        cls.meta = convert(root / "raw", root / "out")
        cls.reader = SequenceComponentGroupsReader([UPath(cls.meta)])
        cls.poses = list(cls.reader.open_component_readers(PosesComponent.Reader).values())[0]
        cls.static = dict(cls.poses.get_static_poses())
        cls.T_rig_world, cls.pose_ts = cls.poses.get_dynamic_pose("rig", "world")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_sensors(self):
        cameras = self.reader.open_component_readers(CameraSensorComponent.Reader)
        self.assertEqual(set(cameras), set(CAMERA_MAP))
        intrinsics = list(self.reader.open_component_readers(IntrinsicsComponent.Reader).values())[0]
        for camera_id, reader in cameras.items():
            self.assertEqual(reader.frames_count, 3)
            params = intrinsics.get_camera_model_parameters(camera_id)
            assert isinstance(params, IdealPinholeCameraModelParameters)
            np.testing.assert_allclose(params.focal_length, [650.0, 652.0])
            np.testing.assert_array_equal(params.resolution, [1280, 1024])
        front = self.static[("camera_front", "rig")]
        x0 = T_BASELINK_LIDAR_TRANSLATION_M[0]
        np.testing.assert_allclose(front[:3, 3], [x0 + 0.5, 0.0, LIDAR_Z + H - 0.6], atol=1e-5)
        np.testing.assert_allclose(front[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)  # optical axis forward
        lidar = self.static[(LIDAR_ID, "rig")]
        np.testing.assert_allclose(lidar[:3, 3], [x0, 0.0, LIDAR_Z + H], atol=1e-5)

    def test_poses(self):
        """The rig poses follow the true-north track (the released UTM grid positions turned back, R3-2a); the
        released poses are kept as generic data"""
        ego = self.poses.get_generic_data("cadc_plus_ego_poses")
        self.assertEqual(ego.shape, (3, 7))
        for k in range(3):
            np.testing.assert_allclose(ego[k, :3], _T_world_lidar(0.1 * k)[:3, 3], atol=1e-9)  # as released
        self.assertGreater(abs(float(ego[2, 1] - ego[0, 1])), 4e-3)  # the grid turns the 1 m track by 5.4 mm
        lidar = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        refs = [
            lidar.get_frame_generic_meta_data(int(t))["reference_timestamp_us"]
            for t in lidar.frames_timestamps_us[:, 1]
        ]
        for k, ref in enumerate(refs):
            assert isinstance(ref, int)
            i = int(np.flatnonzero(self.pose_ts == ref)[0])
            np.testing.assert_allclose(self.T_rig_world[i, :3, 3], [SPEED * 0.1 * k, 0.0, 0.0], atol=1e-4)
        self.assertIn(("world", "world_global"), self.static)

    def test_cuboids(self):
        cuboids = list(self.reader.open_component_readers(CuboidsComponent.Reader).values())[0]
        observations = list(cuboids.get_observations())
        self.assertEqual(len(observations), 6)
        stamps = [int(o.timestamp_us) for o in observations]
        self.assertEqual(stamps, sorted(stamps))
        for o in observations:
            k = int(round((o.timestamp_us - observations[0].timestamp_us) / 100_000))
            box = BOXES[0] if o.track_id == f"{SEQUENCE}_7" else BOXES[1]
            self.assertEqual(o.reference_frame_id, "rig")
            # moved with the released pose of its frame (exact on that frame's points); rig on the road below base_link
            T = _T_world_lidar(0.1 * k)
            expected = np.asarray(box.centre) - T[:3, 3] + [T_BASELINK_LIDAR_TRANSLATION_M[0], 0.0, LIDAR_Z + H]
            np.testing.assert_allclose(o.bbox3.centroid, expected, atol=1e-4)
            np.testing.assert_allclose(o.bbox3.dim, box.dims, atol=1e-6)
            R = Rotation.from_euler("xyz", o.bbox3.rot)
            self.assertLess((R.inv() * box.R).magnitude(), 1e-5)  # tilt kept (ego attitude is identity)
            kind = "keyframe" if k == 0 else "interpolated"
            processed = "corrected" if box is BOXES[0] else "unprocessed"
            self.assertEqual(o.source_version, f"wiselab/public-cadc-clear-val@v1.0:{processed}:{kind}")

    def test_lidar_rays_reproduce_source_points(self):
        reader = self.reader.open_component_readers(LidarSensorComponent.Reader)[LIDAR_ID]
        compensator = MotionCompensator.from_sensor_rig(
            LIDAR_ID, self.static[(LIDAR_ID, "rig")], self.T_rig_world, self.pose_ts
        )
        self.assertEqual(reader.frames_count, 3)
        for frame in range(3):
            ts = int(reader.frames_timestamps_us[frame, 1])
            reference_ts = reader.get_frame_generic_meta_data(ts)["reference_timestamp_us"]
            assert isinstance(reference_ts, int)
            direction = reader.get_frame_ray_bundle_data(ts, "direction")
            distance = reader.get_frame_ray_bundle_return_data(ts, "distance_m", 0)
            start, end = (int(x) for x in reader.frames_timestamps_us[frame])
            res = compensator.motion_compensate_points(
                LIDAR_ID, direction * distance[:, None], reader.get_frame_ray_bundle_data(ts, "timestamp_us"),
                start, end, reference_timestamp_us=reference_ts,
            )  # fmt: skip
            src = np.frombuffer((self.release / "assets" / f"{frame}.bin").read_bytes(), dtype=np.float32).reshape(
                -1, 4
            )
            self.assertEqual(len(src), len(direction))
            self.assertLess(float(np.percentile(np.linalg.norm(res.xyz_e_reftime - src[:, :3], axis=1), 99)), 0.01)

    def test_metadata_and_validator(self):
        meta = sequence_generic_meta(self.meta)
        self.assertEqual(meta["source_dataset"], "cadc_clear")
        self.assertEqual(meta["cadc_frame_period_us"], 100_000)
        self.assertEqual(meta["cadc_plus_labels"]["boxes"], 6)
        self.assertEqual(meta["cadc_plus_release"]["segments_dataset"], "wiselab/public-cadc-clear-val")
        correction = meta["cadc_plus_grid_correction"]
        self.assertEqual((correction["rotation_about_z_deg"], correction["horizontal_scale_divisor"]), (-0.31, 0.99957))
        expected = load_rig_origin(RIG_ORIGIN_JSON, mode="dataset").offset_m
        self.assertEqual(rig_origin_metadata_problems(self.meta, expected), [])
        report = validate_sequences([self.meta], frames_per_sensor=3, require_metadata=True)[0]
        self.assertNotEqual(report.status, FAIL, report.format())

    def test_bad_inputs_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = UPath(tmp)
            make_release(root / "dup", timestamps_us=[1_000_000, 1_100_000, 1_100_000])
            with self.assertRaises(ValueError):
                convert(root / "dup", root / "out_dup")
            make_release(root / "cal", change_calibration=True)
            with self.assertRaises(ValueError):
                convert(root / "cal", root / "out_cal")


if __name__ == "__main__":
    unittest.main()
