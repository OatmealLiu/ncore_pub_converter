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

"""DriveWorks rig helpers for Hyperion 10 (H10) ClipGT clips: release calibration, sensor -> rig, ego-vehicle box."""

from __future__ import annotations

import json

from typing import Any, Dict, Mapping, Tuple

import numpy as np

from scipy.spatial.transform import Rotation
from upath import UPath


# DriveWorks camera frame (x right, y down, z forward) -> FLU sensor frame; other sensors are FLU already
CAMERA_TO_FLU = np.array(
    [[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64
)


def _rpy_deg(rpy: Any) -> np.ndarray:
    return Rotation.from_euler("xyz", np.asarray(rpy, dtype=np.float64), degrees=True).as_matrix()


def sensor_to_rig(sensor: Mapping[str, Any]) -> np.ndarray:
    """Sensor -> rig transform of a DriveWorks rig sensor entry: nominal pose composed with the calibration correction
    (R = R_nominal @ R_correction, t = t_nominal + t_correction), in float64."""
    nominal = sensor["nominalSensor2Rig_FLU"]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rpy_deg(nominal["roll-pitch-yaw"]) @ _rpy_deg(
        sensor.get("correction_sensor_R_FLU", {}).get("roll-pitch-yaw", [0.0, 0.0, 0.0])
    )
    T[:3, 3] = np.asarray(nominal["t"], dtype=np.float64) + np.asarray(
        sensor.get("correction_rig_T", [0.0, 0.0, 0.0]), dtype=np.float64
    )
    if sensor["name"].startswith("camera:"):
        T = T @ CAMERA_TO_FLU
    return T


def sensor_parameters(sensor: Mapping[str, Any]) -> Dict[str, str]:
    """``key=value`` pairs of a rig sensor's ``parameter`` string (e.g. ``file`` and ``codec``)"""
    return dict(p.split("=", 1) for p in str(sensor.get("parameter", "")).split(",") if "=" in p)


def release_rig(clip_dir: UPath) -> Tuple[Dict[str, Any], str]:
    """The clip's ground-truth calibration rig (``clip.parquet`` names it, ``calibration_estimate.parquet`` holds it),
    the same rig the camera-only export used for its extrinsics (``camera_extrinsics_source: release``)."""
    import pyarrow.parquet as pq

    clip = pq.read_table(str(clip_dir / "clip.parquet")).to_pylist()
    if len(clip) != 1:
        raise ValueError(f"{clip_dir}: expected exactly one clip.parquet row, got {len(clip)}")
    source = clip[0]["clip"]["ground_truth_calibration"]
    rows = [
        r
        for r in pq.read_table(str(clip_dir / "calibration_estimate.parquet")).to_pylist()
        if r["key"]["label_class_id"] == source
    ]
    if len(rows) != 1:
        raise ValueError(f"{clip_dir}: expected one calibration of source {source}, got {len(rows)}")
    return json.loads(rows[0]["calibration_estimate"]["rig_json"]), source


def rig_sensors(rig: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {s["name"]: s for s in rig["rig"]["sensors"]}


def vehicle_box(rig: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Ego-vehicle body box in the rig frame (centre, dimensions length / width / height), axis-aligned: the body's
    ``boundingBoxPosition`` is its rear-bottom-centre point."""
    body = rig["rig"]["vehicle"]["value"]["body"]
    dims = np.array([body["length"], body["width"], body["height"]], dtype=np.float64)
    centre = np.asarray(body["boundingBoxPosition"], dtype=np.float64) + np.array([dims[0] / 2, 0.0, dims[2] / 2])
    return centre, dims
