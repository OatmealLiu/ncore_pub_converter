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

"""Tiny synthetic TruckDrive scene (real zips) for the data-free converter tests.

A labelled run of ``n_label_instants`` at ``label_hz`` inside ``aeva_margin_s`` of extra Aeva frames on each side,
so the converter's interval holds exactly ``n_label_instants`` camera frames (5 Hz) and ``2 * n_label_instants``
Aeva frames (10 Hz). ``camera_coverage`` / ``aeva_coverage`` / ``ouster_coverage`` drop ``round((1 - f) * expected)``
frames of a sensor from the middle of the run. ``ouster_mode`` "sweeps" writes one 100 ms Ouster sweep per Aeva frame,
"packets" 3 ms packet files (batches 2-18). ``ego_shares`` removes an ego class's box from ``round((1 - f) * n)``
label files. ``structures`` adds vertical plates facing along track beside the route, seen consistently with the
motion: by the Aeva as snapshots at the file timestamp and by the Ousters with per-point times file timestamp +
``rel_time`` (``rel_time`` follows the azimuth over 100 ms; ``ouster_rel_offset_ns`` is added to every ``rel_time``).
``trailer_swing_deg`` labels a 6 m trailer swung by that angle about the kingpin instead of the straight 15 m one;
``trailer_returns`` adds its long sides to every Aeva and Ouster frame (self-returns: they move with the truck).
"""

from __future__ import annotations

import io
import json
import zipfile

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from PIL import Image
from scipy.spatial.transform import Rotation

from tools.data_converter.truckdrive.utils import (
    AEVA_N_COLUMNS,
    AEVA_REFERENCE_FRAME,
    AEVA_SENSOR_FRAMES,
    CAMS11,
    CAMS15_EXTRA,
    OUSTER_N_COLUMNS,
    RADAR_N_COLUMNS,
    RADAR_SENSOR_FRAMES,
    TFTree,
)


AEVA_PERIOD_NS = 100_000_000
CAMERA_LAG_NS = 27_900_000  # camera file timestamp before the Aeva timestamp of the sync key
VELODYNE_TO_BASE_LINK = np.array([-2.177, 0.0, -2.528])
OUSTER_NAMES = ("forward_center", "sideward_left", "sideward_right")

# sensor frames on the cab (FRD): translation; rotation from the FLU sensor frames to FRD (180 deg about x)
_FLU_IN_FRD = (1.0, 0.0, 0.0, 0.0)  # quaternion x, y, z, w
_OPTICAL_FORWARD_IN_FRD = tuple(Rotation.from_euler("xyz", [-90, 0, -90], degrees=True).as_quat())


def _entry(parent: str, child: str, xyz: Sequence[float], quat_xyzw: Sequence[float]) -> Dict:
    x, y, z, w = quat_xyzw
    return {
        "header": {"frame_id": parent},
        "child_frame_id": child,
        "transform": {
            "translation": {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])},
            "rotation": {"x": float(x), "y": float(y), "z": float(z), "w": float(w)},
        },
    }


def tf_tree(cameras: Iterable[str], with_base_link: bool = True, ouster: bool = True, radar: bool = True) -> Dict:
    """The chassis of spec 02 2.2 plus sensors on the cab"""
    entries = [
        _entry("vehicle", "cab", (2.177, 0.0, -0.628), (0, 0, 0, 1)),
        _entry("cab", "velodyne", (0.0, 0.0, -1.9), _FLU_IN_FRD),
    ]
    if with_base_link:
        entries.append(_entry("vehicle", "base_link", (0.0, 0.0, 0.0), _FLU_IN_FRD))
    for i, name in enumerate(cameras):
        entries.append(_entry("cab", f"camera_leopard_{name}", (0.5 + 0.1 * i, 0.0, -2.0), _OPTICAL_FORWARD_IN_FRD))
    for sid, frame in AEVA_SENSOR_FRAMES.items():
        entries.append(_entry("cab", frame, (0.3 * sid, 0.2 * (sid % 2), -1.5), _FLU_IN_FRD))
    if ouster:
        for i, name in enumerate(OUSTER_NAMES):
            parent = "vehicle" if name == "forward_center" else "cab"
            entries.append(_entry(parent, f"lidar_ouster_{name}", (1.0, 0.5 * i, -2.5), _FLU_IN_FRD))
    if radar:
        for sid, frame in RADAR_SENSOR_FRAMES.items():
            entries.append(_entry("cab", frame, (0.2 * sid, 0.0, -0.5), _FLU_IN_FRD))
    return {str(i): e for i, e in enumerate(entries)}


def _jpeg(h: int, w: int, cap_px: int) -> bytes:
    """Grey image with black bow caps at the top and bottom (cap_px in the middle column, 0 at the edges)"""
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    cols = np.arange(w)
    cap = np.round(cap_px * (1.0 - ((cols - (w - 1) / 2) / ((w - 1) / 2)) ** 2)).astype(int)
    for c, k in zip(cols, cap):
        if k > 0:
            img[:k, c] = 0
            img[h - k :, c] = 0
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=100)
    return buf.getvalue()


KINGPIN_VELODYNE = (-1.0, 0.0)  # (x, y) the swung trailer turns about
SWUNG_TRAILER_LWH = (6.0, 2.6, 4.0)


def swung_trailer_box(swing_deg: float) -> Dict[str, float]:
    """Label geometry (velodyne frame) of a SWUNG_TRAILER_LWH trailer swung by ``swing_deg`` about the kingpin; at
    40 deg it reaches |y| = 4.9 m, beyond the fixed truck box (|y| <= 2.8 m) and short of the plates (|y| >= 6 m)"""
    a = float(np.radians(swing_deg))
    length, width, height = SWUNG_TRAILER_LWH
    x = KINGPIN_VELODYNE[0] - length / 2 * float(np.cos(a))
    y = KINGPIN_VELODYNE[1] - length / 2 * float(np.sin(a))
    return {"x": x, "y": y, "z": -1.0, "l": length, "w": width, "h": height, "yaw": a}


def trailer_sides(box: Dict[str, float], step_m: float = 0.2) -> np.ndarray:
    """The two long sides of a trailer label (velodyne frame) as points"""
    gx, gz = np.meshgrid(
        np.arange(-box["l"] / 2, box["l"] / 2 + 1e-9, step_m), np.arange(-box["h"] / 2, box["h"] / 2 + 1e-9, step_m)
    )
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    sides = []
    for side in (1.0, -1.0):
        local = np.stack([gx.ravel(), np.full(gx.size, side * box["w"] / 2), gz.ravel()], axis=1)
        x = local[:, 0] * c - local[:, 1] * s + box["x"]
        y = local[:, 0] * s + local[:, 1] * c + box["y"]
        sides.append(np.stack([x, y, local[:, 2] + box["z"]], axis=1))
    return np.concatenate(sides)


def plates(x_min: float, x_max: float, spacing_m: float = 10.0, step_m: float = 0.2) -> np.ndarray:
    """Vertical plates (1.4 x 2.4 m, normal along x) every ``spacing_m`` on both sides of the route (|y| 6-7.4 m), in
    the trajectory's world frame (the forward-center Aeva frame at time 0: x along the route, z up)"""
    gy, gz = np.meshgrid(np.arange(6.0, 7.5, step_m), np.arange(-2.0, 0.5, step_m))
    plate = np.stack([np.zeros(gy.size), gy.ravel(), gz.ravel()], axis=1)
    xs = np.arange(x_min, x_max + 1e-9, spacing_m)
    return np.concatenate([plate * [1.0, side, 1.0] + [x, 0.0, 0.0] for x in xs for side in (1, -1)])


def _ouster_sweep(
    world: np.ndarray, T_aeva_sensor: np.ndarray, t_ns: int, speed_mps: float, rel_offset_ns: int, max_range_m: float
) -> np.ndarray:
    """One sweep of the world points within ``max_range_m``: per-point time t_ns + rel (rel from the azimuth over
    100 ms, plus ``rel_offset_ns``), each point in the sensor frame at its own time"""
    T_sensor_aeva = np.linalg.inv(T_aeva_sensor)

    def in_sensor(points: np.ndarray, t: np.ndarray) -> np.ndarray:
        p_aeva = points - np.stack([speed_mps * t / 1e9, np.zeros_like(t), np.zeros_like(t)], axis=1)
        return p_aeva @ T_sensor_aeva[:3, :3].T + T_sensor_aeva[:3, 3]

    p0 = in_sensor(world, np.full(len(world), float(t_ns)))
    near = np.linalg.norm(p0, axis=1) < max_range_m
    rel = ((np.arctan2(p0[near, 1], p0[near, 0]) + np.pi) / (2 * np.pi) * 1e8).astype(np.int64) + rel_offset_ns
    out = np.zeros((int(near.sum()), OUSTER_N_COLUMNS), dtype=np.float32)
    out[:, :3] = in_sensor(world[near], (t_ns + rel).astype(np.float64))
    out[:, 4] = rel
    out[:, 5] = 100
    return out


def _dropped(indices: Sequence[int], coverage: Optional[float]) -> set:
    """``round((1 - f) * n)`` indices from the middle"""
    if coverage is None:
        return set()
    n = int(round((1.0 - coverage) * len(indices)))
    mid = len(indices) // 2 - n // 2
    return set(indices[mid : mid + n])


def make_scene(
    root: Path,
    scene_id: str = "scene_10_900",
    *,
    cameras: Sequence[str] = CAMS11 + CAMS15_EXTRA,
    aeva_ids: Iterable[int] = range(1, 8),
    n_label_instants: int = 50,
    label_hz: int = 5,
    aeva_margin_s: float = 1.0,
    ouster: bool = True,
    radar: bool = True,
    camera_coverage: Optional[Dict[str, float]] = None,
    aeva_coverage: Optional[Dict[str, float]] = None,
    ouster_coverage: Optional[Dict[str, float]] = None,
    ouster_mode: str = "sweeps",
    ego_trailer: bool = True,
    ego_shares: Optional[Dict[str, float]] = None,
    ego_only_files_before: int = 3,
    image_hw: Tuple[int, int] = (54, 96),
    cap_px: int = 6,
    speed_mps: float = 30.0,
    axle_height_m: float = 0.48,
    template_vehicle: bool = True,
    close_points_unit: Optional[int] = None,
    with_base_link: bool = True,
    structures: bool = False,
    ouster_rel_offset_ns: int = 0,
    trailer_swing_deg: Optional[float] = None,
    trailer_returns: bool = False,
) -> Path:
    scene = Path(root) / scene_id
    scene.mkdir(parents=True, exist_ok=True)
    aeva_ids = list(aeva_ids)
    step = 10 // label_hz  # Aeva frames per label instant
    first = int(round(aeva_margin_s * 10))
    label_idx = [first + step * k for k in range(n_label_instants)]
    n_frames = label_idx[-1] + first + 1
    t_ns = [i * AEVA_PERIOD_NS for i in range(n_frames)]
    sync = [1000 + i for i in range(n_frames)]
    run = set(range(label_idx[0] - 1, label_idx[-1] + 1))  # Aeva frames inside the interval
    camera_idx = list(range(0, n_frames, step))  # cameras at 5 Hz (every other Aeva frame)
    tf = tf_tree(cameras, with_base_link, ouster, radar)

    # --- calibrations / poses ---
    h, w = image_hw
    with zipfile.ZipFile(scene / "calibrations.zip", "w") as z:
        z.writestr("calib_tf_tree_full.json", json.dumps(tf))
        for name in cameras:
            calib = {"K": [50.0, 0, w / 2, 0, 50.0, h / 2, 0, 0, 1], "width": w, "height": h, "D": [0.0] * 5}
            z.writestr(f"calib_camera_leopard_{name}.json", json.dumps({**calib, "distortion_model": "plumb_bob"}))
    lines = ["# SYNC_KEY, TIMESTAMP, X, Y, Z, QX, QY, QZ, QW"]
    for k, t in zip(sync, t_ns):
        lines.append(f"{k} {t / 1e9:.9f} {speed_mps * t / 1e9:.6f} 0 0 0 0 0 1")
    with zipfile.ZipFile(scene / "poses.zip", "w") as z:
        z.writestr("gt_trajectory.txt", "\n".join(lines) + "\n")

    # --- cameras ---
    image = _jpeg(h, w, cap_px)
    run_camera = [i for i in camera_idx if i in run]
    with zipfile.ZipFile(scene / "camera.zip", "w") as z:
        for name in cameras:
            drop = _dropped(run_camera, (camera_coverage or {}).get(name))
            for i in camera_idx:
                if i not in drop:
                    z.writestr(f"leopard/{name}/images/{sync[i]}_{t_ns[i] - CAMERA_LAG_NS}.jpg", image)

    # --- Aeva joint cloud: road around the truck, one sign plate (world x = 150 m), in the reference frame ---
    # the reference unit (forward_center_wide, FLU) sits at cab (2.1, 0.2, -1.5); velodyne at cab (0, 0, -1.9)
    ref_in_velodyne = np.array([2.1, -0.2, -0.4])
    road_z = VELODYNE_TO_BASE_LINK[2] - axle_height_m
    gx, gy = np.meshgrid(np.arange(-20.0, 20.5, 1.0), np.arange(-20.0, 20.5, 1.0))
    road = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, road_z)], axis=1)
    road = road[np.hypot(road[:, 0], road[:, 1]) >= 4.0] - ref_in_velodyne
    unit_drop = {sid: _dropped(sorted(run), (aeva_coverage or {}).get(AEVA_SENSOR_FRAMES[sid])) for sid in aeva_ids}
    ouster_drop = {name: _dropped(sorted(run), (ouster_coverage or {}).get(name)) for name in OUSTER_NAMES}
    world = plates(-70.0, speed_mps * n_frames * AEVA_PERIOD_NS / 1e9 + 70.0) if structures else np.zeros((0, 3))
    trailer = swung_trailer_box(trailer_swing_deg) if trailer_swing_deg is not None else None
    # the trailer's sides in the Aeva frame (fixed: they move with the truck); appended last, so every other return
    # keeps its Aeva unit
    self_returns = trailer_sides(trailer) - ref_in_velodyne if trailer is not None and trailer_returns else None
    tree = TFTree(tf)
    T_aeva_ouster = {
        name: tree.transform(f"lidar_ouster_{name}", AEVA_REFERENCE_FRAME) for name in OUSTER_NAMES if ouster
    }
    with zipfile.ZipFile(scene / "lidar.zip", "w") as z:
        for i, (k, t) in enumerate(zip(sync, t_ns)):
            rows: List[np.ndarray] = []
            x_ego = speed_mps * t / 1e9
            plate = np.array([[150.0 - x_ego, 3.0 + dy, 1.0 + dz] for dy in (0, 0.3, 0.6) for dz in (0, 0.3, 0.6)])
            seen = world - [x_ego, 0.0, 0.0]  # the plates in the Aeva frame at the file time (a snapshot)
            pts = np.concatenate([road, plate, seen[np.linalg.norm(seen, axis=1) < 80.0]])
            if self_returns is not None:
                pts = np.concatenate([pts, self_returns])
            for j, sid in enumerate(aeva_ids):
                if i in unit_drop[sid]:
                    continue
                mine = pts[j :: len(aeva_ids)]
                if sid == close_points_unit:  # within 1 m of the unit: removed by the range filter
                    unit = np.array([0.3 * sid, 0.2 * (sid % 2), -1.5]) - np.array([2.1, 0.2, -1.5])
                    mine = np.tile(np.array([[unit[0], -unit[1], -unit[2]]]) + 0.2, (len(mine), 1))
                block = np.zeros((len(mine), AEVA_N_COLUMNS))
                block[:, :3] = mine
                block[:, 3] = 0.5
                block[:, 5] = 20.0
                block[:, 6] = np.linspace(1e6, 1e8, len(mine))
                block[:, 7] = sid
                rows.append(block)
            data = np.concatenate(rows) if rows else np.zeros((0, AEVA_N_COLUMNS))
            z.writestr(f"aeva/joint_lidars/points/{k}_{t}.bin", data.astype(np.float64).tobytes())
            if ouster:
                for name in OUSTER_NAMES:
                    if i in ouster_drop[name]:
                        continue
                    if ouster_mode == "packets":  # 3 ms packets with a 2 ms span: never a full sweep
                        for p in range(3):
                            packet = np.zeros((20, OUSTER_N_COLUMNS), dtype=np.float32)
                            packet[:, :3] = road[:20] + [0.0, 0.0, -1.0]
                            packet[:, 4] = np.linspace(0, 2e6, 20)
                            z.writestr(f"ouster/{name}/points/{k}_{t + p * 3_000_000}.bin", packet.tobytes())
                        continue
                    if structures:
                        sweep = _ouster_sweep(world, T_aeva_ouster[name], t, speed_mps, ouster_rel_offset_ns, 60.0)
                        if self_returns is not None:  # at speed 0: fixed in the sensor frame
                            own = _ouster_sweep(self_returns, T_aeva_ouster[name], t, 0.0, ouster_rel_offset_ns, 60.0)
                            sweep = np.concatenate([sweep, own])
                    else:
                        sweep = np.zeros((200, OUSTER_N_COLUMNS), dtype=np.float32)
                        sweep[:, :3] = road[:200] + [0.0, 0.0, -1.0]
                        sweep[:, 4] = np.linspace(0, 1e8, 200) + ouster_rel_offset_ns
                        sweep[:, 5] = 100
                    z.writestr(f"ouster/{name}/points/{k}_{t}.bin", sweep.tobytes())

    # --- radar (20 Hz) ---
    if radar:
        with zipfile.ZipFile(scene / "radar.zip", "w") as z:
            for i, (k, t) in enumerate(zip(sync, t_ns)):
                for half in (0, AEVA_PERIOD_NS // 2):
                    det = np.zeros((16, RADAR_N_COLUMNS))
                    det[:, 0] = 20.0
                    det[:, 26] = np.arange(16) % 8 + 1
                    z.writestr(f"conti542/joint_radars/detections/{k}_{t + half}.bin", det.tobytes())

    # --- annotations (5 Hz, velodyne frame) ---
    ann_idx = [label_idx[0] - step * (m + 1) for m in range(ego_only_files_before)][::-1] + label_idx
    shares = {"ego_cab": 1.0, "ego_trailer": 1.0 if ego_trailer else 0.0, **(ego_shares or {})}
    ego_drop = {cls: _dropped(label_idx, share) for cls, share in shares.items()}
    with zipfile.ZipFile(scene / "annotations.zip", "w") as z:
        for i in ann_idx:
            t_box = (t_ns[i] - CAMERA_LAG_NS) / 1e9
            x_ego = speed_mps * t_box
            objects = []
            if i not in ego_drop["ego_cab"]:
                objects.append({"class-id": "Vehicle-EgoVehicle-Cab", "id": "c", "x": -1.0, "y": 0.0, "z": -1.2,
                                "l": 3.0, "w": 2.6, "h": 3.4, "yaw": 0.0})  # fmt: skip
            if i not in ego_drop["ego_trailer"] and trailer is not None:
                objects.append({"class-id": "Vehicle-EgoVehicle-Trailer", "id": "t", **trailer})
            elif i not in ego_drop["ego_trailer"]:
                yaw = 0.02 * np.sin(t_box)
                objects.append({"class-id": "Vehicle-EgoVehicle-Trailer", "id": "t", "x": -10.0, "y": 0.0, "z": -1.0,
                                "l": 15.0, "w": 2.6, "h": 4.0, "yaw": float(yaw)})  # fmt: skip
            if i in label_idx:
                objects += [
                    {"class-id": "GeneralTrafficSign", "Tracking_ID": 1, "id": "GeneralTrafficSign:1",
                     "x": 150.0 - x_ego + 2.1, "y": 3.3 - 0.2, "z": 1.3 - 0.4, "l": 0.1, "w": 0.6, "h": 0.6,
                     "yaw": 0.0},
                    {"class-id": "Vehicle-Passenger", "Tracking_ID": 2, "id": "Vehicle-Passenger:2",
                     "x": 20.0 + 5.0 * t_box, "y": -3.5, "z": -2.0, "l": 4.5, "w": 1.9, "h": 1.6, "yaw": 0.0},
                ]  # fmt: skip
                if template_vehicle:
                    objects.append({"class-id": "Vehicle", "Tracking_ID": 3, "id": "Vehicle:3", "x": 40.0,
                                    "y": 3.5, "z": -1.0, "l": 5.0, "w": 2.8, "h": 3.8, "yaw": 0.0})  # fmt: skip
            z.writestr(f"bounding_boxes/{sync[i]}_{t_ns[i] - CAMERA_LAG_NS}.json", json.dumps(objects))
    return scene
