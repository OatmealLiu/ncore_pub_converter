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

"""Shared checks of the converter integration tests: the stored rig origin is on the road, its metadata matches the
dataset's ``rig_origin.json``, and the rig origin does not move anything in ``world_global``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from upath import UPath

from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import SequenceComponentGroupsReader
from tools.data_converter.compare_sequences import compare
from tools.data_converter.validate_sequence import (
    ROAD_FRAMES,
    ROAD_Z_FAIL_M,
    ROAD_Z_WARN_M,
    _judge_road_height,
    measure_road_height,
)


def sequence_meta_path(output_dir: str, sequence_id: str) -> str:
    """Sequence meta JSON written by a converter for ``sequence_id`` under ``output_dir``"""
    return str(UPath(output_dir) / sequence_id / f"{sequence_id}.json")


def sequence_generic_meta(sequence_meta: str) -> Dict[str, Any]:
    """Sequence-level generic metadata of a converted sequence"""
    return dict(SequenceLoaderV4(SequenceComponentGroupsReader([UPath(sequence_meta)])).generic_meta_data)


def road_height_status(sequence_meta: str, frames: int = ROAD_FRAMES) -> Tuple[str, str]:
    """The validator's ``rig_road_height`` status and message"""
    loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(sequence_meta)]))
    return _judge_road_height(measure_road_height(loader, frames), ROAD_Z_WARN_M, ROAD_Z_FAIL_M)


def rig_origin_metadata_problems(sequence_meta: str, expected_offset_m: Optional[Sequence[float]]) -> List[str]:
    """Problems with the sequence meta ``rig_origin`` / ``converter`` blocks; ``expected_offset_m`` None skips the
    offset comparison (e.g. per-scene offsets)"""
    meta = sequence_generic_meta(sequence_meta)
    problems: List[str] = []
    for key in ("rig_origin", "converter", "static_classes"):
        if key not in meta:
            problems.append(f"sequence meta lacks {key}")
    rig_origin = meta.get("rig_origin")
    if isinstance(rig_origin, dict):
        offset = np.asarray(rig_origin.get("offset_m", [np.nan] * 3), dtype=np.float64)
        T = np.asarray(rig_origin.get("T_rig_source", np.full((4, 4), np.nan)), dtype=np.float64).reshape(4, 4)
        if not np.allclose(T[:3, 3], offset, atol=1e-9):
            problems.append(f"offset_m {offset.tolist()} != T_rig_source translation {T[:3, 3].tolist()}")
        if expected_offset_m is not None and not np.allclose(offset, expected_offset_m, atol=1e-9):
            problems.append(f"offset_m {offset.tolist()} != expected {list(expected_offset_m)}")
    return problems


def pose_invariance_problems(source_meta: str, dataset_meta: str, frames: int = 10) -> List[str]:
    """``compare_sequences`` problems between a ``--rig-origin source`` and a ``--rig-origin dataset`` conversion"""
    report = compare(source_meta, dataset_meta, frames, tol_m=1e-3, tol_deg=0.01)
    problems = list(report["problems"])
    if not report["cuboids"].get("matched") and report["cuboids"].get("old"):
        problems.append("no cuboid matched by (track_id, timestamp_us)")
    return problems
