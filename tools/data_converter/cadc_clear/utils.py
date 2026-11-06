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

"""CADC-clear (CADC+ on Segments.ai) constants, readers and geometry helpers for the NCore V4 converter.

CADC-clear is the clear-weather extension of CADC (same vehicle, sensors and calibration; drives of 2018-02-22,
2018-03-05 and 2018-03-21), published by the WISE lab as Segments.ai datasets (``wiselab/public-cadc-clear-train``,
``-val``). A downloaded release is ``<root>/<split>/<release hash>/{release.json, asset-map.json, download-info.json,
assets/<sha256(url)>.<ext>}``: ``release.json`` (task type ``pointcloud-cuboid-sequence``) holds one sample per drive
(``<date>/<drive>``) with its frames (LiDAR ``binary-xyzi`` asset, eight camera images with ``K`` and extrinsics,
``ego_pose``, timestamp in ns) and the ground-truth label set (cuboids per frame with integer track ids);
``asset-map.json`` maps each asset URL to its local file. The snowy CADC+ releases (``wiselab/public-cadc-*``) share
the layout and hold the original CADC labelled data.

Conventions, verified on the snowy CADC+ val drives against the original CADC release (README):

- Point clouds and images are the CADC labelled files (byte-identical for the snowy drives): float32 x, y, z,
  intensity in the LiDAR frame, motion-compensated to the frame timestamp; 1280x1024 PNGs in the labelled geometry.
- ``ego_pose`` is the LiDAR pose ``T_world_lidar``. Its attitude is the NovAtel attitude (true north); its position is
  the UTM (zone 17) grid position relative to the first fix, which differs from a true-north ENU frame by the grid
  convergence (+0.29..+0.33 deg at Waterloo) and the UTM scale (0.9995-0.9997), as in the CADC devkit. The converter
  turns the positions to true north (``grid_to_true_north``) before it builds the rig poses.
- Camera extrinsics are ``T_LIDAR_CAMxx`` (camera -> LiDAR, OpenCV camera axes); intrinsics are CADC's ``K`` with the
  skew dropped and no distortion.
- Cuboids are in the world frame: ``position`` is the centre, ``dimensions`` x / y / z the length (along the box
  heading) / width / height, ``rotation`` (quaternion; snowy releases: ``yaw`` only) orients the box in the world
  frame. Snowy boxes are the original CADC boxes moved into the world with ``ego_pose`` (centres within 1e-10 m).
- Timestamps are CADC's (local EST strings parsed as UTC); the LiDAR frame timestamp is the frame time.
"""

from __future__ import annotations

import json

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath

from tools.data_converter.cadc.utils import CAMERA_MAP


# CADC+ camera name -> NCore camera id (the CADC converter's ids: camera_F = image_00 = camera_front, ...)
CAMERA_IDS: Dict[str, str] = {name: camera_id for camera_id, (_, name) in CAMERA_MAP.items()}

# Segments.ai category name -> NCore class id (the CADC converter's snake_cased CADC labels)
CATEGORY_MAP: Dict[str, str] = {
    "animal": "animals",
    "bicycle": "bicycle",
    "bus": "bus",
    "car": "car",
    "garbage-container-on-wheels": "garbage_containers_on_wheels",
    "horse-and-buggy": "horse_and_buggy",
    "pedestrian": "pedestrian",
    "pedestrian-with-object": "pedestrian_with_object",
    "traffic-guidance-object": "traffic_guidance_objects",
    "truck": "truck",
}

LABEL_SET = "ground-truth"

WORLD_GLOBAL_NOTE = (
    "cadc_plus:world_at_first_fix: origin at the GPS/IMU of the first frame, true-north axes (NovAtel attitude); "
    "the released ego_pose positions lie on UTM zone 17 grid axes (grid convergence +0.29..+0.33 deg, scale "
    "0.9995-0.9997 against true-north ENU; CADC devkit convention) and are turned to true north, see "
    "cadc_plus_grid_correction; no geodetic origin is released"
)
# The released ego_pose positions are s * Rz(gamma) times true-north ENU positions (UTM grid convergence and point
# scale), while the attitudes are true north. Fitted on 13 snowy CADC+ val drives against true-north ENU from the
# original CADC GPS: gamma +0.293..+0.330 deg, s 0.99951..0.99967, heights equal within 6 mm (round-3 review R3-2a).
# Applying the release as is would map a static point to places 5.4 mm apart per metre driven (mostly sideways).
GRID_CONVERGENCE_DEG = 0.31
GRID_SCALE = 0.99957
GRID_CORRECTION_META: Dict[str, Any] = {
    "applied_to": "rig poses: the horizontal ego_pose positions, relative to the first frame",
    "rotation_about_z_deg": -GRID_CONVERGENCE_DEG,
    "horizontal_scale_divisor": GRID_SCALE,
    "residual": "<= 0.02 deg (0.35 mm per metre driven) and <= 1.0e-4 in scale over the fitted drives",
    "boxes": "moved into the rig frame with the released ego_pose of their frame (exact on that frame's points)",
    "evidence": "13 snowy CADC+ val drives against true-north ENU from the CADC GPS: grid convergence "
    "+0.293..+0.330 deg, scale 0.99951..0.99967",
}
TIMESTAMPS_NOTE = (
    "CADC+ frame timestamps (ns, equal to the CADC LiDAR timestamps: local EST strings parsed as UTC; add 18000 s "
    "for true UTC); every camera image is stored at its frame timestamp (CADC cameras trigger 0.2-1.2 ms before it)"
)
IMAGE_GEOMETRY_NOTE = (
    "CADC labelled geometry: undistorted with the new camera matrix K (the CADC+ release gives K without skew and no "
    "distortion); stored as IdealPinhole(K) as for CADC (decision 2026-11-05)"
)


# --- Release ------------------------------------------------------------------------------------


def find_release(root: UPath, split: Optional[str] = None) -> UPath:
    """The release folder (holding ``release.json``) at or below ``root``: ``root`` itself, or the single
    ``<split>/<release hash>`` folder (of ``split``, if given)."""
    if (root / "release.json").exists():
        return root
    candidates = sorted(p.parent for p in root.glob("*/*/release.json"))
    if split is not None:
        candidates = [c for c in candidates if c.parent.name == split]
    if len(candidates) != 1:
        found = ", ".join(str(c) for c in candidates) or "none"
        raise ValueError(f"expected one CADC+ release below {root} (split {split}); found {found}")
    return candidates[0]


@dataclass
class Release:
    """A downloaded CADC+ release: ``release.json`` and the local asset files"""

    folder: UPath
    data: Dict[str, Any]
    asset_map: Dict[str, str]
    info: Dict[str, Any]

    @property
    def dataset(self) -> Dict[str, Any]:
        return self.data["dataset"]

    @property
    def categories(self) -> Dict[int, str]:
        return {int(c["id"]): str(c["name"]) for c in self.dataset["task_attributes"]["categories"]}

    def samples(self) -> Dict[str, Dict[str, Any]]:
        """sequence id -> sample"""
        return {sequence_id_of(s["name"]): s for s in self.dataset["samples"]}

    def asset(self, url: str) -> UPath:
        if url not in self.asset_map:
            raise KeyError(f"asset not in asset-map.json: {url}")
        return self.folder / self.asset_map[url]

    def provenance(self) -> Dict[str, Any]:
        return {
            "segments_dataset": str(self.info.get("dataset", f"{self.dataset.get('owner')}/{self.dataset['name']}")),
            "release": str(self.info.get("release", self.data.get("name"))),
            "release_created_at": str(self.data.get("created_at")),
            "release_folder": self.folder.name,
            "split": self.folder.parent.name,
        }


def load_release(folder: UPath) -> Release:
    with (folder / "release.json").open("r") as f:
        data = json.load(f)
    with (folder / "asset-map.json").open("r") as f:
        asset_map = json.load(f)
    info_path = folder / "download-info.json"
    info: Dict[str, Any] = {}
    if info_path.exists():
        with info_path.open("r") as f:
            info = json.load(f)
    if data["dataset"].get("task_type") != "pointcloud-cuboid-sequence":
        raise ValueError(
            f"{folder}: task type {data['dataset'].get('task_type')!r}, expected pointcloud-cuboid-sequence"
        )
    return Release(folder=folder, data=data, asset_map=asset_map, info=info)


def sequence_id_of(sample_name: str) -> str:
    """``2018_03_05/0025`` -> ``2018_03_05_0025`` (the CADC sequence id)"""
    date, _, drive = sample_name.partition("/")
    if len(date) != 10 or len(drive) != 4 or not drive.isdigit():
        raise ValueError(f"not a CADC+ sample name (<YYYY_MM_DD>/<NNNN>): {sample_name}")
    return f"{date}_{drive}"


# --- Geometry -------------------------------------------------------------------------------------


def pose_to_T(pose: Mapping[str, Any]) -> np.ndarray:
    """CADC+ ``ego_pose`` (``position``, ``heading`` quaternion) -> [4, 4] float64"""
    p, q = pose["position"], pose["heading"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q["qx"], q["qy"], q["qz"], q["qw"]]).as_matrix()
    T[:3, 3] = [p["x"], p["y"], p["z"]]
    return T


def grid_to_true_north(positions: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Released (UTM grid) positions [N, 3] -> true-north positions [N, 3]: the horizontal offsets from ``origin``
    are rotated by -GRID_CONVERGENCE_DEG about z and divided by GRID_SCALE; heights stay as released"""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    a = np.radians(-GRID_CONVERGENCE_DEG)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    out = p.copy()
    out[:, :2] = o[:2] + ((p[:, :2] - o[:2]) @ R.T) / GRID_SCALE
    return out


EGO_POSE_FIELDS: Tuple[str, ...] = ("x", "y", "z", "qx", "qy", "qz", "qw")


def ego_pose_row(pose: Mapping[str, Any]) -> List[float]:
    """CADC+ ``ego_pose`` -> ``EGO_POSE_FIELDS`` values (poses generic data)"""
    p, q = pose["position"], pose["heading"]
    return [float(p[c]) for c in "xyz"] + [float(q[c]) for c in ("qx", "qy", "qz", "qw")]


def extrinsics_to_T(extrinsics: Mapping[str, Any]) -> np.ndarray:
    """CADC+ image ``extrinsics`` (``translation``, ``rotation`` quaternion) -> camera -> LiDAR [4, 4] float64"""
    t, q = extrinsics["translation"], extrinsics["rotation"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q["qx"], q["qy"], q["qz"], q["qw"]]).as_matrix()
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return T


def box_rotation_world(annotation: Mapping[str, Any]) -> np.ndarray:
    """[3, 3] box -> world rotation: the ``rotation`` quaternion if present, else ``yaw`` about world z"""
    q = annotation.get("rotation")
    if q:
        return Rotation.from_quat([q["qx"], q["qy"], q["qz"], q["qw"]]).as_matrix()
    return Rotation.from_euler("z", float(annotation["yaw"])).as_matrix()


def box_world_to_rig_array(
    annotation: Mapping[str, Any], T_world_lidar: np.ndarray, T_rig_lidar: np.ndarray
) -> np.ndarray:
    """A world-frame CADC+ cuboid -> NCore ``BBox3`` array ``[cx, cy, cz, dx, dy, dz, rx, ry, rz]`` in the rig frame of
    its frame (via that frame's ``ego_pose``: exact for the LiDAR points the box was labelled on)."""
    T_rig_world = T_rig_lidar @ np.linalg.inv(T_world_lidar)
    p = annotation["position"]
    c = T_rig_world @ np.array([p["x"], p["y"], p["z"], 1.0])
    R = T_rig_world[:3, :3] @ box_rotation_world(annotation)
    rot = Rotation.from_matrix(R).as_euler("xyz")
    d = annotation["dimensions"]
    return np.array([c[0], c[1], c[2], d["x"], d["y"], d["z"], *rot], dtype=np.float32)


def frame_period_us(timestamps_us: np.ndarray) -> int:
    """Median frame step (CADC-clear drives are labelled every 100, 200 or 300 ms)"""
    steps = np.diff(np.asarray(timestamps_us, dtype=np.int64))
    return int(np.median(steps)) if len(steps) else 0


def label_statistics(label_frames: List[Dict[str, Any]], categories: Mapping[int, str]) -> Dict[str, Any]:
    """Counts of a sample's ground-truth boxes: keyframes, ``processed`` values, unprocessed tracks, unmapped classes"""
    boxes = keyframes = 0
    processed: Dict[str, int] = {}
    unprocessed_tracks = set()
    unmapped: Dict[str, int] = {}
    for frame in label_frames:
        for a in frame.get("annotations") or []:
            boxes += 1
            keyframes += bool(a.get("is_keyframe"))
            value = str((a.get("attributes") or {}).get("processed"))
            processed[value] = processed.get(value, 0) + 1
            if value == "unprocessed":
                unprocessed_tracks.add(int(a["track_id"]))
            name = categories.get(int(a["category_id"]), str(a["category_id"]))
            if name not in CATEGORY_MAP:
                unmapped[name] = unmapped.get(name, 0) + 1
    return {
        "boxes": boxes,
        "keyframe_share": round(keyframes / boxes, 4) if boxes else None,
        "processed": dict(sorted(processed.items())),
        "unprocessed_track_ids": sorted(unprocessed_tracks),
        "unmapped": unmapped,
    }


def source_version(release: Mapping[str, Any], annotation: Mapping[str, Any]) -> str:
    """Per-box provenance: ``<segments dataset>@<release>:<processed>:<keyframe|interpolated>``"""
    processed = (annotation.get("attributes") or {}).get("processed") or "na"
    kind = "keyframe" if annotation.get("is_keyframe") else "interpolated"
    return f"{release['segments_dataset']}@{release['release']}:{processed}:{kind}"


def image_size(png: bytes) -> Tuple[int, int]:
    """(width, height) from a PNG header"""
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise ValueError("not a PNG image")
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
