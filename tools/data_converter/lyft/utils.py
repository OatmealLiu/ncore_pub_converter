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

"""Lyft Level 5 perception (Kaggle release) constants, table readers and helpers for the NCore V4 converter.

The Kaggle release follows the nuScenes schema (``<split>_data/*.json`` tables) but stores the
sensor files under ``<split>_images/`` and ``<split>_lidar/`` instead of the ``images/`` and
``lidar/`` folders referenced by ``sample_data.filename``. The JSON tables are read directly; the
``lyft_dataset_sdk`` devkit is not required.
"""

from __future__ import annotations

import bisect
import json

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath


# --- Sensor IDs ------------------------------------------------------------------
# NCore sensor id -> Lyft channel
CAMERA_MAP: Dict[str, str] = {
    "camera_front": "CAM_FRONT",
    "camera_front_zoomed": "CAM_FRONT_ZOOMED",
    "camera_front_left": "CAM_FRONT_LEFT",
    "camera_front_right": "CAM_FRONT_RIGHT",
    "camera_back": "CAM_BACK",
    "camera_back_left": "CAM_BACK_LEFT",
    "camera_back_right": "CAM_BACK_RIGHT",
}

LIDAR_MAP: Dict[str, str] = {
    "lidar_top": "LIDAR_TOP",
    "lidar_front_left": "LIDAR_FRONT_LEFT",  # hosts a101 / a102 only, mounted upside-down
    "lidar_front_right": "LIDAR_FRONT_RIGHT",  # hosts a101 / a102 only, mounted upside-down
}

# One lidar revolution (10 Hz); every file holds exactly one revolution.
LIDAR_SWEEP_DURATION_US = 100_000

# Minimum spacing of the trajectory's ego poses. Rows of different sensors 0.01-1 ms apart carry ego poses that
# can differ by localization jitter (> 5 cm for 9 pairs over the 180 train scenes, worst 31 cm); kept that close
# together they make the trajectory zig-zag at hundreds of m/s. Lidar poses win over camera poses: where one pose of
# such a pair is clearly off the smooth trajectory it is the camera's, and boxes are annotated in the lidar frame.
POSE_MIN_SPACING_US = 2_000

# Camera frame timestamp correction per host vehicle, measured by projecting lidar depth edges (lidar
# compensated to its sweep timestamp, which the annotations are consistent with) into the images and
# sweeping the camera time offset (-80..+40 ms) for the sharpest alignment with image edges. Survey over
# 82 train scenes (all 32 a101/a102 scenes, all 12 train vehicles, 10 moving keyframes x 7 cameras each):
# - a101 (20 scenes, 2019-05-01..05-28) and a102 (12 scenes, 05-09..05-24): images match the trajectory
#   40 ms *before* their sample_data timestamps (scene medians -39..-42 ms, constant within scenes and over
#   dates, significant on 79-86 % of scene x camera pairs);
# - all other train vehicles: 0 ms (scene medians 0..+3 ms, never significantly different from 0).
# Vehicles not listed (e.g. test-only hosts a010 / a014) were not measured and get no correction.
CAMERA_TIME_CORRECTION_US: Dict[str, int] = {
    "a004": 0,
    "a005": 0,
    "a006": 0,
    "a007": 0,
    "a008": 0,
    "a009": 0,
    "a011": 0,
    "a012": 0,
    "a015": 0,
    "a017": 0,
    "a101": -40_000,
    "a102": -40_000,
}

# Lyft category name -> NCore class id (the 9 native categories, already snake_case).
LYFT_CATEGORY_MAP: Dict[str, str] = {
    "animal": "animal",
    "bicycle": "bicycle",
    "bus": "bus",
    "car": "car",
    "emergency_vehicle": "emergency_vehicle",
    "motorcycle": "motorcycle",
    "other_vehicle": "other_vehicle",
    "pedestrian": "pedestrian",
    "truck": "truck",
}

TABLE_NAMES = (
    "scene",
    "sample",
    "sample_data",
    "ego_pose",
    "calibrated_sensor",
    "sensor",
    "log",
    "instance",
    "category",
    "sample_annotation",
)


# --- Geometry helpers ----------------------------------------------------------------


def se3_from_translation_wxyz(translation, rotation_wxyz) -> np.ndarray:
    """4x4 float64 transform from a translation and a scalar-first (nuScenes) quaternion."""
    T = np.eye(4, dtype=np.float64)
    w, x, y, z = rotation_wxyz
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = translation
    return T


def lyft_box_to_bbox3_array(translation, size_wlh, rotation_wxyz) -> np.ndarray:
    """Lyft annotation -> NCore ``BBox3`` array ``[cx, cy, cz, l, w, h, rx, ry, rz]``.

    Lyft (nuScenes) stores the size as ``[width, length, height]`` with the box x axis along the
    length; NCore orders the extents (x, y, z) = (length, width, height). The full rotation is kept
    (Lyft boxes are yaw-only in practice).
    """
    w, x, y, z = rotation_wxyz
    rx, ry, rz = Rotation.from_quat([x, y, z, w]).as_euler("xyz")
    width, length, height = size_wlh
    return np.array(
        [translation[0], translation[1], translation[2], length, width, height, rx, ry, rz], dtype=np.float32
    )


def sweep_fraction(xyz_sensor: np.ndarray) -> Tuple[np.ndarray, float]:
    """Per-point position in the revolution (``[0, 1)``) from the beam-major point order of a Lyft sweep.

    Every Lyft lidar file stores one revolution beam by beam: within a beam the azimuth advances
    monotonically through 360 deg, and all beams start at the same azimuth. The fraction is the
    azimuth travelled since the first point, in the spin direction found in the data (it differs
    between hosts). Returns ``(fraction, spin_direction)`` with direction +1 (azimuth increasing, ccw)
    or -1 (cw) in the sensor frame.

    The first valid return of a beam varies by a few degrees (missing returns, per-laser azimuth
    offsets), so points within a few degrees of the revolution seam can be assigned the opposite end of
    the sweep. The ray geometry stays consistent (de- and re-compensation use the same time); only their
    raw-ray origin is off by the ego motion over one revolution.
    """
    if len(xyz_sensor) < 2:
        return np.zeros(len(xyz_sensor)), 1.0
    unwrapped = np.unwrap(np.arctan2(xyz_sensor[:, 1], xyz_sensor[:, 0]))
    direction = 1.0 if unwrapped[-1] >= unwrapped[0] else -1.0
    travelled = (unwrapped - unwrapped[0]) * direction
    fraction = (travelled % (2 * np.pi)) / (2 * np.pi)
    # a beam starting exactly one revolution later must map to 0, not to 1 - eps
    return np.where(fraction > 1.0 - 1e-9, 0.0, fraction), direction


def round_us(timestamp: float) -> int:
    """Lyft timestamps are float microseconds (fractions of .25/.5/.75 occur); round to integer us."""
    return int(round(float(timestamp)))


def thin_pose_samples(timestamps_us: Sequence[int], priorities: Sequence[int], min_spacing_us: int) -> List[int]:
    """Indices of the pose samples to keep, in time order.

    Samples are taken greedily by (priority, time), lower priority values first; a sample closer than
    ``min_spacing_us`` to an already kept one is skipped (so is any repeated timestamp).
    """
    order = sorted(range(len(timestamps_us)), key=lambda i: (priorities[i], timestamps_us[i]))
    kept_ts: List[int] = []
    kept: List[int] = []
    for i in order:
        t = int(timestamps_us[i])
        j = bisect.bisect_left(kept_ts, t)
        if (j > 0 and t - kept_ts[j - 1] < min_spacing_us) or (j < len(kept_ts) and kept_ts[j] - t < min_spacing_us):
            continue
        kept_ts.insert(j, t)
        kept.insert(j, i)
    return kept


# --- Tables ---------------------------------------------------------------------------


@dataclass
class LyftTables:
    """Token-indexed Lyft tables of one split."""

    scenes: Dict[str, Dict[str, Any]]
    samples: Dict[str, Dict[str, Any]]
    sample_data: Dict[str, Dict[str, Any]]
    ego_poses: Dict[str, Dict[str, Any]]
    calibrated_sensors: Dict[str, Dict[str, Any]]
    sensors: Dict[str, Dict[str, Any]]
    logs: Dict[str, Dict[str, Any]]
    instances: Dict[str, Dict[str, Any]]
    categories: Dict[str, Dict[str, Any]]
    sample_data_by_sample: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    annotations_by_sample: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    def channel(self, sample_data: Dict[str, Any]) -> str:
        calibrated = self.calibrated_sensors[sample_data["calibrated_sensor_token"]]
        return self.sensors[calibrated["sensor_token"]]["channel"]

    def scene_by_name(self, name: str) -> Dict[str, Any]:
        for scene in self.scenes.values():
            if scene["name"] == name:
                return scene
        raise KeyError(f"Scene {name} not found")

    def scene_samples(self, scene: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Keyframe samples of a scene in temporal order (following the ``next`` links)."""
        out = []
        token = scene["first_sample_token"]
        while token:
            sample = self.samples[token]
            out.append(sample)
            token = sample["next"]
        return out


def _read_table(data_dir: UPath, name: str) -> List[Dict[str, Any]]:
    path = data_dir / f"{name}.json"
    if not path.exists():
        return []
    with path.open("r") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def load_tables(data_dir: str) -> LyftTables:
    """Load and index the JSON tables of ``<root>/<split>_data`` (cached; the tables are large)."""
    d = UPath(data_dir)
    by_token = lambda rows: {r["token"]: r for r in rows}  # noqa: E731
    tables = LyftTables(
        scenes=by_token(_read_table(d, "scene")),
        samples=by_token(_read_table(d, "sample")),
        sample_data=by_token(_read_table(d, "sample_data")),
        ego_poses=by_token(_read_table(d, "ego_pose")),
        calibrated_sensors=by_token(_read_table(d, "calibrated_sensor")),
        sensors=by_token(_read_table(d, "sensor")),
        logs=by_token(_read_table(d, "log")),
        instances=by_token(_read_table(d, "instance")),
        categories=by_token(_read_table(d, "category")),
    )
    for sd in tables.sample_data.values():
        tables.sample_data_by_sample.setdefault(sd["sample_token"], []).append(sd)
    for ann in _read_table(d, "sample_annotation"):
        tables.annotations_by_sample.setdefault(ann["sample_token"], []).append(ann)
    return tables


def list_scene_names(data_dir: UPath) -> List[str]:
    """Scene names of a split (reads only ``scene.json``)."""
    return sorted(s["name"] for s in _read_table(data_dir, "scene"))


def resolve_sensor_file(root_dir: UPath, split: str, filename: str) -> UPath:
    """Map a ``sample_data.filename`` (``images/...`` / ``lidar/...``) to the Kaggle split folders.

    Falls back to the devkit layout (``<root>/images``, ``<root>/lidar``) if the split folder is absent.
    """
    folder, _, basename = filename.partition("/")
    kaggle = root_dir / f"{split}_{folder}" / basename
    if kaggle.exists():
        return kaggle
    return root_dir / filename


def read_lidar_points(path: UPath) -> np.ndarray:
    """Read a Lyft ``.bin`` sweep as [N, 5] float32 ``(x, y, z, intensity, ring)`` in the sensor frame.

    Some Kaggle files are truncated; like the devkit, the buffer is cut to a multiple of 5 values.
    """
    with path.open("rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.float32)
    return raw[: len(raw) // 5 * 5].reshape(-1, 5)


def image_resolution(path: UPath) -> Tuple[int, int]:
    """(width, height) of an image, read from its header."""
    from PIL import Image

    with path.open("rb") as f:
        with Image.open(f) as image:
            return int(image.width), int(image.height)


def camera_time_correction_us(vehicle: Optional[str]) -> int:
    """Camera frame timestamp correction for a host vehicle (0 if none is known)."""
    return CAMERA_TIME_CORRECTION_US.get(vehicle or "", 0)
