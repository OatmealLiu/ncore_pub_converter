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

"""Compare two conversions of one sequence, OLD vs NEW (e.g. before / after the rig re-origin; COM-R23, COM-R6).

Re-origining the rig moves ``rig`` and ``world`` but not ``world_global``, so poses are compared there. Every item is
a PROBLEM when it fails (exit code 1), and every difference is reported with its magnitude:

- IDs: the sequence id (unless ``--partial`` or ``--allow-id-change``) and the camera / LiDAR / radar ids: a sensor
  only in OLD passes only if it matches a ``--removed-sensor PATTERN`` (fnmatch; listed), a sensor only in NEW never
  passes, and no common sensor at all fails;
- the sequence interval: equal (``--partial``: NEW inside OLD, for a NEW sequence that covers part of OLD, e.g. a
  KITTI-360 segment of an old whole-drive conversion);
- per sensor in both:
  - frames matched by their END timestamp: every NEW frame has an OLD match and every OLD frame inside NEW's span a
    NEW match (equal counts); a sensor without frames, or without common frames, fails;
  - ``T_sensor_world_global`` at every matched frame within ``--tol-m`` / ``--tol-deg``;
  - camera intrinsics and LiDAR models equal;
  - the implied offset ``t(T_sensor_rig_old) - t(T_sensor_rig_new)`` equals the change of the recorded
    ``rig_origin`` offset (pure translations);
  - the data of ``--data-frames`` (>= 1) sampled matched frames: image bytes; ray directions, distances, per-ray
    times and intensities;
- cuboids, matched by ``(track_id, timestamp_us)`` (``capture_stamps``: see below): no match while either side has
  cuboids, unmatched OLD (dropped) or NEW (added) observations, class or size changes, ``world_global`` box poses
  beyond the tolerance.

Intended changes are declared with ``--intended NAME`` (repeatable); each relaxes one item and is listed in the report:

- ``capture_stamps``: cuboid stamps moved to their capture times (PandaSet): after the exact matches, the boxes of a
  track whose stamps lie within ``--cuboid-time-tol-us`` are paired by the smallest ``world_global`` translation
  difference (a re-stamped box keeps its pose; the nearest time alone mis-pairs boxes captured near the previous
  frame); OLD boxes the new conversion drops for a repeated sweep or a stamp not after the track's previous one
  (cuboid meta ``cuboid_time.dropped_repeated_sweep`` and ``dropped_not_after_previous``) may stay unmatched;
- ``sweep_period``: LiDAR frame windows and per-ray times moved by up to 5 ms (KITTI-360 sweep = frame period); frames
  are matched by the nearest END, rays must still agree in direction and distance;
- ``bridged_gaps``: sensor poses inside NEW's bridged pose gaps (``kitti360_segment.bridged_pose_gaps``; each window is
  the gap's own span plus the 60 ms camera lead, at most 1 s + 60 ms) may differ by up to 0.02 m / 0.1 deg;
- ``pose_extension``: sensor poses inside NEW's extrapolated head / tail spans (``argoverse2_pose_extrapolation_us``,
  at most 150 ms + 60 ms) may differ by up to 0.02 m / 0.1 deg;
- ``deskew_rounding``: rays de-skewed by the converter with the re-expressed trajectory differ by float rounding: each
  ray within 1e-3 deg in direction or 1e-4 m in point position (float32 positions of near rays turn into large
  angles), and distances within 1e-4 m;

Rays of frames inside a declared window are reported apart (``window_frames``) but judged like all others: a window
relaxes poses only.
- ``ego_tracks``: NEW-only ``ego_*`` tracks (TruckDrive ``--keep-ego-vehicle``);
- ``ouster_time_shift``: Ouster per-ray times shifted by NEW's ``time_shift_us``.

    bazel run //tools/data_converter:compare_sequences -- OLD_META NEW_META [--intended capture_stamps] [--json-out F]
"""

from __future__ import annotations

import dataclasses
import fnmatch
import io
import json
import logging

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import click
import numpy as np

from PIL import Image
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import CuboidsComponent, LidarSensorComponent, SequenceComponentGroupsReader
from tools.data_converter.validate_sequence import _sample_indices


INTENDED_CHANGES = (
    "capture_stamps",
    "sweep_period",
    "bridged_gaps",
    "pose_extension",
    "deskew_rounding",
    "ego_tracks",
    "ouster_time_shift",
)
SWEEP_PERIOD_TOL_US = 5_000
WINDOW_POSE_TOL_M = 0.02  # bridged gaps / extrapolated spans (round 1 measured 0.011 m / 0.044 deg)
WINDOW_POSE_TOL_DEG = 0.1
CAMERA_LEAD_US = 60_000  # camera frame ENDs precede the LiDAR END of their KITTI-360 frame
MAX_BRIDGED_GAP_US = 1_000_000  # the KITTI-360 converter bridges pose gaps of at most 1 s (max_pose_gap_seconds)
MAX_POSE_EXTENSION_US = 150_000  # AV2 warns beyond this extrapolation (POSE_EXTRAPOLATION_WARN_US)
DESKEW_TOL_DEG = 1e-3  # per ray: direction within this ...
DESKEW_TOL_M = 1e-4  # ... or point position (and distance) within this
CUBOID_DIM_TOL_M = 1e-4


def _open(meta: str) -> Tuple[SequenceLoaderV4, SequenceComponentGroupsReader]:
    reader = SequenceComponentGroupsReader([UPath(meta)])
    has_cuboids = "default" in reader.open_component_readers(CuboidsComponent.Reader)
    return SequenceLoaderV4(reader, cuboids_component_group_name="default" if has_cuboids else None), reader


def _frame_ends(sensor: Any) -> np.ndarray:
    """END timestamps of a sensor's frames (empty for a sensor component without frames, which NCore refuses to
    index)"""
    try:
        return np.asarray(sensor.frames_timestamps_us, dtype=np.int64).reshape(-1, 2)[:, 1]
    except (IndexError, RuntimeError):
        return np.zeros(0, dtype=np.int64)


def _pose_errors(T_a: np.ndarray, T_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pose translation [m] and rotation [deg] differences of two stacks of poses"""
    T_a, T_b = np.asarray(T_a, dtype=np.float64).reshape(-1, 4, 4), np.asarray(T_b, dtype=np.float64).reshape(-1, 4, 4)
    if not len(T_a):
        return np.zeros(0), np.zeros(0)
    dt = np.linalg.norm(T_a[:, :3, 3] - T_b[:, :3, 3], axis=1)
    R = np.einsum("nji,njk->nik", T_a[:, :3, :3], T_b[:, :3, :3])
    return dt, np.degrees(Rotation.from_matrix(R).magnitude())


def _rig_origin_offset(loader: SequenceLoaderV4) -> np.ndarray:
    meta = cast(Dict[str, Any], dict(loader.generic_meta_data)).get("rig_origin")
    if isinstance(meta, dict) and "offset_m" in meta:
        return np.asarray(meta["offset_m"], dtype=np.float64)
    return np.zeros(3)


@dataclasses.dataclass
class Box:
    """A cuboid observation with its ``world_global`` pose"""

    track_id: str
    timestamp_us: int
    class_id: str
    dim: np.ndarray
    T_world_global: np.ndarray


def _boxes(loader: SequenceLoaderV4) -> List[Box]:
    try:
        observations = list(loader.get_cuboid_track_observations())
    except (AssertionError, KeyError, ValueError):  # no cuboids component
        observations = []
    if not observations:
        return []
    refs = np.array([o.reference_frame_id for o in observations])
    ref_ts = np.array([o.reference_frame_timestamp_us for o in observations], dtype=np.uint64)
    T_ref_box = np.tile(np.eye(4), (len(observations), 1, 1))
    for i, o in enumerate(observations):
        T_ref_box[i, :3, :3] = Rotation.from_euler("xyz", o.bbox3.rot).as_matrix()
        T_ref_box[i, :3, 3] = o.bbox3.centroid
    T_wg = np.zeros_like(T_ref_box)
    for ref in np.unique(refs):
        mask = np.flatnonzero(refs == ref)
        T = np.asarray(loader.pose_graph.evaluate_poses(str(ref), "world_global", ref_ts[mask]), dtype=np.float64)
        T_wg[mask] = T.reshape(-1, 4, 4) @ T_ref_box[mask]
    return [
        Box(o.track_id, int(o.timestamp_us), o.class_id, np.asarray(o.bbox3.dim, dtype=np.float64), T_wg[i])
        for i, o in enumerate(observations)
    ]


def match_ends(ends_old: np.ndarray, ends_new: np.ndarray, tol_us: int) -> List[Tuple[int, int]]:
    """(old index, new index) of frames whose END timestamps are equal (``tol_us`` 0) or nearest within ``tol_us``;
    one-to-one, in time order"""
    old, new = np.asarray(ends_old, dtype=np.int64), np.asarray(ends_new, dtype=np.int64)
    pairs: List[Tuple[int, int]] = []
    if not len(old):
        return pairs
    used: Set[int] = set()
    for j, t in enumerate(new.tolist()):
        k = int(np.searchsorted(old, t))
        best = min((c for c in (k - 1, k) if 0 <= c < len(old)), key=lambda c: abs(int(old[c]) - t))
        if abs(int(old[best]) - t) <= tol_us and best not in used:
            used.add(best)
            pairs.append((best, j))
    return pairs


def match_boxes(
    old: Sequence[Box], new: Sequence[Box], time_tol_us: int
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """(matched (old, new) index pairs, unmatched old, unmatched new): exact (track, time) first; then, per track,
    candidates within ``time_tol_us`` paired by the smallest world_global translation difference (a re-stamped box
    keeps its pose, while the time alone is ambiguous: a capture 95 ms before its frame lies nearer the previous
    frame's stamp)"""
    exact = {(b.track_id, b.timestamp_us): j for j, b in enumerate(new)}
    pairs: List[Tuple[int, int]] = []
    rest_old: List[int] = []
    taken: Set[int] = set()
    for i, b in enumerate(old):
        j = exact.get((b.track_id, b.timestamp_us))
        if j is not None and j not in taken:
            pairs.append((i, j))
            taken.add(j)
        else:
            rest_old.append(i)
    by_track: Dict[str, List[int]] = defaultdict(list)
    for j, b in enumerate(new):
        if j not in taken:
            by_track[b.track_id].append(j)
    candidates: List[Tuple[float, int, int]] = []
    if time_tol_us > 0:
        for i in rest_old:
            for j in by_track.get(old[i].track_id, []):
                if abs(new[j].timestamp_us - old[i].timestamp_us) <= time_tol_us:
                    d = float(np.linalg.norm(old[i].T_world_global[:3, 3] - new[j].T_world_global[:3, 3]))
                    candidates.append((d, i, j))
    matched_old: Set[int] = set()
    for _, i, j in sorted(candidates):
        if i not in matched_old and j not in taken:
            pairs.append((i, j))
            matched_old.add(i)
            taken.add(j)
    unmatched_old = [i for i in rest_old if i not in matched_old]
    unmatched_new = [j for j in range(len(new)) if j not in taken]
    return pairs, unmatched_old, unmatched_new


def params_equal(a: Any, b: Any) -> bool:
    """Equality of (dataclass) model parameters, float arrays and floats within 1e-6"""
    if a is None or b is None:
        return a is None and b is None
    if type(a) is not type(b):
        return False
    if dataclasses.is_dataclass(a):
        return all(params_equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, (np.ndarray, list, tuple)):
        x, y = np.asarray(a), np.asarray(b)
        if x.shape != y.shape:
            return False
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            return bool(np.allclose(x, y, atol=1e-6, rtol=0))
        return bool(np.array_equal(x, y))
    if isinstance(a, float):
        return abs(a - float(b)) <= 1e-6
    return bool(a == b)


def _time_windows(new: SequenceLoaderV4, intended: Set[str], problems: List[str]) -> List[Tuple[int, int]]:
    """Time spans of NEW where sensor poses may differ (bridged pose gaps, extrapolated head / tail), each bounded by
    the span it declares; a declared span beyond the converters' limits is a problem and is not relaxed"""
    windows: List[Tuple[int, int]] = []
    meta = cast(Dict[str, Any], dict(new.generic_meta_data))
    interval = new.sequence_timestamp_interval_us
    start, end = int(interval.start), int(interval.end)
    if "pose_extension" in intended:
        head, tail = (list(meta.get("argoverse2_pose_extrapolation_us") or []) + [0, 0])[:2]
        for name, span in (("head", int(head)), ("tail", int(tail))):
            if span > MAX_POSE_EXTENSION_US:
                problems.append(f"declared pose extension {name} {span} us > {MAX_POSE_EXTENSION_US} us: not relaxed")
            elif span > 0:
                windows.append(
                    (start, start + span + CAMERA_LEAD_US) if name == "head" else (end - span - CAMERA_LEAD_US, end)
                )
    if "bridged_gaps" in intended:
        seg = meta.get("kitti360_segment") or {}
        gaps = seg.get("bridged_pose_gaps") or []
        lidars = list(new.lidar_ids)
        if gaps and lidars:
            # frame f of the segment ends at the lidar frame f - first_frame (one lidar frame per KITTI-360 frame)
            ends = new.get_lidar_sensor(lidars[0]).frames_timestamps_us[:, 1].astype(np.int64)
            f0 = int(seg.get("first_frame", 0))
            for gap in gaps:
                a, b = int(gap[0]) - f0, int(gap[1]) - f0
                span = int(gap[2]) if len(gap) > 2 else MAX_BRIDGED_GAP_US
                if span > MAX_BRIDGED_GAP_US:
                    problems.append(
                        f"declared bridged gap {list(gap)[:3]} longer than {MAX_BRIDGED_GAP_US} us: not relaxed"
                    )
                    continue
                if 0 <= a < len(ends):  # [END of the frame before the gap, + the gap's own span]
                    lo, hi = int(ends[a]), int(ends[a]) + span
                elif 0 <= b < len(ends):  # the gap starts before the segment
                    lo, hi = int(ends[b]) - span, int(ends[b])
                else:
                    continue
                windows.append((max(lo - CAMERA_LEAD_US, start), min(hi, end)))
    return windows


def _in_windows(t: np.ndarray, windows: Sequence[Tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(len(t), dtype=bool)
    for lo, hi in windows:
        mask |= (t >= lo) & (t <= hi)
    return mask


def _declared_dropped(reader: SequenceComponentGroupsReader) -> int:
    """Boxes the conversion dropped for repeated sweeps or non-increasing stamps (PandaSet capture-time cuboids)"""
    cuboids = reader.open_component_readers(CuboidsComponent.Reader).get("default")
    meta = cast(Dict[str, Any], dict(cuboids.generic_meta_data)) if cuboids is not None else {}
    block = meta.get("cuboid_time") or {}
    return sum(
        int((block.get(key) or {}).get("boxes", 0)) for key in ("dropped_repeated_sweep", "dropped_not_after_previous")
    )


def compare(
    old_meta: str,
    new_meta: str,
    frames: int = 10,
    tol_m: float = 1e-3,
    tol_deg: float = 0.01,
    partial: bool = False,
    removed_sensors: Sequence[str] = (),
    intended: Sequence[str] = (),
    allow_id_change: bool = False,
    data_frames: int = 3,
    cuboid_time_tol_us: int = 110_000,
) -> Dict[str, Any]:
    """The comparison report of OLD vs NEW (``problems`` empty: OK). Poses are compared at every matched frame;
    ``frames`` is kept for API compatibility. ``removed_sensors``: fnmatch patterns of the OLD sensors NEW may lack."""
    del frames
    unknown = set(intended) - set(INTENDED_CHANGES)
    if unknown:
        raise ValueError(f"unknown intended change(s) {sorted(unknown)}; known: {INTENDED_CHANGES}")
    intended_set = set(intended)
    problems: List[str] = []
    report: Dict[str, Any] = {
        "old": old_meta,
        "new": new_meta,
        "intended": sorted(intended_set),
        "sensors": {},
        "problems": problems,
    }
    try:
        (old, _), (new, new_reader) = _open(old_meta), _open(new_meta)
    except (AssertionError, IndexError, KeyError, RuntimeError, ValueError) as e:  # e.g. a sensor without frames
        problems.append(f"cannot open both sequences: {type(e).__name__}: {e}")
        report.update(ok=False, cuboids={}, removed_sensors=[], sequence_ids=[], interval_old=[], interval_new=[],
                      expected_offset_m=[])  # fmt: skip
        return report
    interval_old, interval_new = old.sequence_timestamp_interval_us, new.sequence_timestamp_interval_us

    # --- IDs and interval -------------------------------------------------------------------------------------------
    report["sequence_ids"] = [old.sequence_id, new.sequence_id]
    if old.sequence_id != new.sequence_id and not (partial or allow_id_change):
        problems.append(f"sequence id changed: {old.sequence_id} -> {new.sequence_id}")
    removed: List[str] = []
    for kind in ("camera_ids", "lidar_ids", "radar_ids"):
        a, b = set(getattr(old, kind)), set(getattr(new, kind))
        not_allowed = sorted(s for s in a - b if not any(fnmatch.fnmatchcase(s, p) for p in removed_sensors))
        if b - a or not_allowed:
            problems.append(
                f"{kind} differ: only old {not_allowed} (not on the removed list), only new {sorted(b - a)}"
            )
        removed += sorted((a - b) - set(not_allowed))
    report["removed_sensors"] = removed
    if data_frames < 1:
        problems.append(f"sensor data not compared (data_frames {data_frames} < 1)")
    report["interval_old"] = [int(interval_old.start), int(interval_old.end)]
    report["interval_new"] = [int(interval_new.start), int(interval_new.end)]
    if partial:
        if int(interval_new.start) < int(interval_old.start) or int(interval_new.end) > int(interval_old.end):
            problems.append(f"NEW interval {report['interval_new']} not inside OLD {report['interval_old']}")
    elif report["interval_old"] != report["interval_new"]:
        problems.append(f"sequence interval changed: {report['interval_old']} -> {report['interval_new']}")

    # --- sensors ----------------------------------------------------------------------------------------------------
    expected_offset = _rig_origin_offset(new) - _rig_origin_offset(old)
    report["expected_offset_m"] = expected_offset.tolist()
    windows = _time_windows(new, intended_set, problems)
    report["windows_us"] = [list(w) for w in windows]
    sensors = [(s, "camera") for s in sorted(set(old.camera_ids) & set(new.camera_ids))]
    sensors += [(s, "lidar") for s in sorted(set(old.lidar_ids) & set(new.lidar_ids))]
    sensors += [(s, "radar") for s in sorted(set(old.radar_ids) & set(new.radar_ids))]
    if not sensors:
        problems.append("no common sensor")
    lidar_meta: Dict[str, Dict[str, Any]] = {
        lid: cast(Dict[str, Any], dict(r.generic_meta_data))
        for lid, r in new_reader.open_component_readers(LidarSensorComponent.Reader).items()
    }
    for sensor_id, kind in sensors:
        get = {"camera": "get_camera_sensor", "lidar": "get_lidar_sensor", "radar": "get_radar_sensor"}[kind]
        s_old, s_new = getattr(old, get)(sensor_id), getattr(new, get)(sensor_id)
        shift_us = 0
        if kind == "lidar" and "ouster_time_shift" in intended_set and sensor_id.startswith("lidar_ouster_"):
            shift_us = int(lidar_meta.get(sensor_id, {}).get("time_shift_us", 0))
        report["sensors"][sensor_id] = _compare_sensor(
            sensor_id, kind, s_old, s_new, old, new, partial, intended_set, windows, expected_offset, tol_m, tol_deg,
            data_frames, problems, shift_us,
        )  # fmt: skip

    # --- cuboids ----------------------------------------------------------------------------------------------------
    boxes_old, boxes_new = _boxes(old), _boxes(new)
    if partial:
        boxes_old = [b for b in boxes_old if b.timestamp_us in interval_new]
    time_tol = cuboid_time_tol_us if "capture_stamps" in intended_set else 0
    pairs, unmatched_old, unmatched_new = match_boxes(boxes_old, boxes_new, time_tol)
    cub: Dict[str, Any] = {
        "old": len(boxes_old),
        "new": len(boxes_new),
        "matched": len(pairs),
        "unmatched_old": len(unmatched_old),
        "unmatched_new": len(unmatched_new),
    }
    report["cuboids"] = cub
    if (boxes_old or boxes_new) and not pairs:
        problems.append("cuboids: nothing matched")
    if pairs:
        dt, dr = _pose_errors(
            np.stack([boxes_old[i].T_world_global for i, _ in pairs]),
            np.stack([boxes_new[j].T_world_global for _, j in pairs]),
        )
        classes = sum(boxes_old[i].class_id != boxes_new[j].class_id for i, j in pairs)
        dims = max(float(np.abs(boxes_old[i].dim - boxes_new[j].dim).max()) for i, j in pairs)
        shift = max(abs(boxes_old[i].timestamp_us - boxes_new[j].timestamp_us) for i, j in pairs)
        # boxes stored relative to the rig move with the poses: a declared window relaxes their poses too
        in_win = _in_windows(np.array([boxes_new[j].timestamp_us for _, j in pairs], dtype=np.int64), windows)
        out = ~in_win
        cub.update(world_global_dt_m=float(dt[out].max()) if out.any() else 0.0,
                   world_global_dr_deg=float(dr[out].max()) if out.any() else 0.0, class_changes=int(classes),
                   dim_diff_m_max=dims, time_shift_us_max=int(shift))  # fmt: skip
        if out.any() and (dt[out].max() > tol_m or dr[out].max() > tol_deg):
            problems.append(
                f"cuboids: world_global box poses differ by {dt[out].max():.2e} m / {dr[out].max():.2e} deg"
            )
        if in_win.any():
            cub.update(window_dt_m=float(dt[in_win].max()), window_dr_deg=float(dr[in_win].max()),
                       window_observations=int(in_win.sum()))  # fmt: skip
            if dt[in_win].max() > WINDOW_POSE_TOL_M or dr[in_win].max() > WINDOW_POSE_TOL_DEG:
                problems.append(
                    f"cuboids: world_global box poses inside declared windows differ by {dt[in_win].max():.3f} m / "
                    f"{dr[in_win].max():.3f} deg (> {WINDOW_POSE_TOL_M} m / {WINDOW_POSE_TOL_DEG} deg)"
                )
        if classes:
            problems.append(f"cuboids: {classes} matched observations changed class")
        if dims > CUBOID_DIM_TOL_M:
            problems.append(f"cuboids: box sizes differ by up to {dims:.4f} m")
    if unmatched_old:
        allowed = _declared_dropped(new_reader) if "capture_stamps" in intended_set else 0
        cub["declared_dropped"] = allowed
        if len(unmatched_old) > allowed:
            example = boxes_old[unmatched_old[0]]
            problems.append(
                f"cuboids: {len(unmatched_old)} OLD observations have no NEW match ({allowed} declared dropped; "
                f"e.g. {example.track_id} at {example.timestamp_us})"
            )
    if unmatched_new:
        extra = [boxes_new[j] for j in unmatched_new]
        if "ego_tracks" in intended_set:
            extra = [b for b in extra if not b.class_id.startswith("ego_")]
            cub["new_ego_observations"] = len(unmatched_new) - len(extra)
        if extra:
            problems.append(
                f"cuboids: {len(extra)} NEW observations have no OLD match (e.g. {extra[0].track_id} at "
                f"{extra[0].timestamp_us})"
            )
    report["ok"] = not problems
    return report


def _compare_sensor(
    sensor_id: str,
    kind: str,
    s_old: Any,
    s_new: Any,
    old: SequenceLoaderV4,
    new: SequenceLoaderV4,
    partial: bool,
    intended: Set[str],
    windows: Sequence[Tuple[int, int]],
    expected_offset: np.ndarray,
    tol_m: float,
    tol_deg: float,
    data_frames: int,
    problems: List[str],
    shift_us: int = 0,
) -> Dict[str, Any]:
    ends_old, ends_new = _frame_ends(s_old), _frame_ends(s_new)
    if not len(ends_old) or not len(ends_new):
        problems.append(f"{sensor_id}: no frames in {'OLD' if not len(ends_old) else 'NEW'}")
        return {"frames_old": len(ends_old), "frames_new": len(ends_new), "matched": 0, "data": {"frames": 0}}
    tol_us = SWEEP_PERIOD_TOL_US if (kind == "lidar" and "sweep_period" in intended) else 0
    pairs = match_ends(ends_old, ends_new, tol_us)
    expected_old = np.arange(len(ends_old))
    if partial and len(ends_new):
        span = (ends_old >= int(ends_new.min()) - tol_us) & (ends_old <= int(ends_new.max()) + tol_us)
        expected_old = expected_old[span]
    matched_old = {i for i, _ in pairs}
    lost = [int(i) for i in expected_old if int(i) not in matched_old]
    added = len(ends_new) - len(pairs)
    entry: Dict[str, Any] = {
        "frames_old": len(ends_old),
        "frames_new": len(ends_new),
        "matched": len(pairs),
        "old_frames_missing_in_new": len(lost),
        "new_frames_missing_in_old": added,
    }
    if not pairs:
        problems.append(f"{sensor_id}: no common frames")
    if lost:
        problems.append(f"{sensor_id}: {len(lost)} OLD frames have no NEW match (e.g. end {int(ends_old[lost[0]])})")
    if added:
        problems.append(f"{sensor_id}: {added} NEW frames have no OLD match")
    if tol_us and pairs:
        entry["end_shift_us_max"] = int(max(abs(int(ends_old[i]) - int(ends_new[j])) for i, j in pairs))
    if pairs:  # poses in world_global at every matched NEW frame END
        t = np.array([int(ends_new[j]) for _, j in pairs], dtype=np.uint64)
        dt, dr = _pose_errors(
            old.pose_graph.evaluate_poses(sensor_id, "world_global", t),
            new.pose_graph.evaluate_poses(sensor_id, "world_global", t),
        )
        in_win = _in_windows(t.astype(np.int64), windows)
        out = ~in_win
        entry.update(
            world_global_dt_m=float(dt[out].max()) if out.any() else 0.0,
            world_global_dr_deg=float(dr[out].max()) if out.any() else 0.0,
        )
        if out.any() and (dt[out].max() > tol_m or dr[out].max() > tol_deg):
            bad = int(((dt > tol_m) | (dr > tol_deg))[out].sum())
            problems.append(
                f"{sensor_id}: world_global pose differs by {dt[out].max():.2e} m / {dr[out].max():.2e} deg "
                f"({bad} of {int(out.sum())} frames)"
            )
        if in_win.any():
            entry.update(window_dt_m=float(dt[in_win].max()), window_dr_deg=float(dr[in_win].max()),
                         window_frames=int(in_win.sum()))  # fmt: skip
            if dt[in_win].max() > WINDOW_POSE_TOL_M or dr[in_win].max() > WINDOW_POSE_TOL_DEG:
                problems.append(
                    f"{sensor_id}: world_global pose inside declared windows differs by {dt[in_win].max():.3f} m / "
                    f"{dr[in_win].max():.3f} deg (> {WINDOW_POSE_TOL_M} m / {WINDOW_POSE_TOL_DEG} deg)"
                )
    # implied offset (pure translations) from the static extrinsics
    T_old = np.asarray(old.pose_graph.evaluate_poses(sensor_id, "rig", np.array(int(ends_old[0]), np.uint64)))
    T_new = np.asarray(new.pose_graph.evaluate_poses(sensor_id, "rig", np.array(int(ends_new[0]), np.uint64)))
    implied = T_old.reshape(4, 4)[:3, 3] - T_new.reshape(4, 4)[:3, 3]
    entry["implied_offset_m"] = implied.tolist()
    if np.abs(implied - expected_offset).max() > tol_m:
        problems.append(f"{sensor_id}: implied offset {np.round(implied, 4).tolist()} != {expected_offset.tolist()}")
    if kind != "radar" and not params_equal(
        getattr(s_old, "model_parameters", None), getattr(s_new, "model_parameters", None)
    ):
        problems.append(f"{sensor_id}: {'intrinsics' if kind == 'camera' else 'lidar model'} changed")
    frame_new = s_new.frames_timestamps_us.astype(np.int64)
    in_windows = [
        bool(any(int(frame_new[j][0]) <= hi and int(frame_new[j][1]) >= lo for lo, hi in windows)) for _, j in pairs
    ]
    # each side's rays in its own rig frame (the OLD rig = the NEW rig + the expected offset): what remains of a ray
    # difference once an extrinsic change is taken out
    T_rig_sensor = (T_old.reshape(4, 4).astype(np.float64), T_new.reshape(4, 4).astype(np.float64), expected_offset)
    entry["data"] = _compare_data(
        sensor_id, kind, s_old, s_new, pairs, data_frames, intended, problems, shift_us, in_windows, T_rig_sensor
    )
    return entry


def _compare_data(
    sensor_id: str,
    kind: str,
    s_old: Any,
    s_new: Any,
    pairs: Sequence[Tuple[int, int]],
    data_frames: int,
    intended: Set[str],
    problems: List[str],
    shift_us: int = 0,
    in_windows: Sequence[bool] = (),
    T_rig_sensor: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Data equality of up to ``data_frames`` matched frames, with the max differences (per-ray times after removing
    a declared Ouster ``shift_us``). Rays must be equal, or with ``deskew_rounding`` each within ``DESKEW_TOL_DEG`` in
    direction or ``DESKEW_TOL_M`` in point position, and within ``DESKEW_TOL_M`` in distance (``rays_beyond_tolerance``
    counts the others). Frames inside a declared pose window (``in_windows``) are always among the compared ones and
    reported apart (``window_frames``), but judged the same way. ``T_rig_sensor`` (OLD, NEW extrinsics and the
    expected rig offset) adds ``rig_point_m_max``: the point difference in the rig frame, which isolates an extrinsic
    change (reported, not judged)."""
    out: Dict[str, Any] = {"frames": 0}
    if not pairs or data_frames <= 0:
        return out
    time_tol = SWEEP_PERIOD_TOL_US if (kind == "lidar" and "sweep_period" in intended) else 0
    deskew = "deskew_rounding" in intended
    diffs: Dict[str, float] = defaultdict(float)
    window_diffs: Dict[str, float] = defaultdict(float)
    picks = sorted(set(_sample_indices(len(pairs), data_frames)) | {k for k, w in enumerate(in_windows) if w})
    for k in picks:
        i, j = pairs[k]
        out["frames"] += 1
        target = window_diffs if (k < len(in_windows) and in_windows[k]) else diffs
        if kind == "camera":
            a = s_old.get_frame_data(i).get_encoded_image_data()
            b = s_new.get_frame_data(j).get_encoded_image_data()
            if a != b:
                pix = np.abs(
                    np.asarray(Image.open(io.BytesIO(a)), dtype=np.int16)
                    - np.asarray(Image.open(io.BytesIO(b)), dtype=np.int16)
                )
                diffs["image_bytes_differ"] += 1
                diffs["pixel_diff_max"] = max(diffs["pixel_diff_max"], float(pix.max()) if pix.size else 0.0)
            continue
        d_old = np.asarray(s_old.get_frame_ray_bundle_direction(i), np.float64)
        d_new = np.asarray(s_new.get_frame_ray_bundle_direction(j), np.float64)
        if len(d_old) != len(d_new):
            diffs["ray_count_differs"] += 1
            continue
        # 2 asin(|a - b| / 2): exact 0 for equal rays (arccos of a float32 dot product is not)
        chord = np.linalg.norm(d_old - d_new, axis=1)
        ang = np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)))
        r_old = np.asarray(s_old.get_frame_ray_bundle_return_distance_m(i, 0), np.float64)
        r_new = np.asarray(s_new.get_frame_ray_bundle_return_distance_m(j, 0), np.float64)
        t_old = np.asarray(s_old.get_frame_ray_bundle_timestamp_us(i), np.int64)
        t_new = np.asarray(s_new.get_frame_ray_bundle_timestamp_us(j), np.int64)
        point = np.linalg.norm(d_old * r_old[:, None] - d_new * r_new[:, None], axis=1)
        dist = np.abs(r_old - r_new)
        if deskew:
            beyond = ((ang > DESKEW_TOL_DEG) & (point > DESKEW_TOL_M)) | (dist > DESKEW_TOL_M)
        else:
            beyond = (ang > 0.0) | (dist > 0.0)
        target["rays_beyond_tolerance"] += int(beyond.sum())
        target["direction_deg_max"] = max(target["direction_deg_max"], float(ang.max()) if len(ang) else 0.0)
        target["distance_m_max"] = max(target["distance_m_max"], float(dist.max()) if len(dist) else 0.0)
        target["point_m_max"] = max(target["point_m_max"], float(point.max()) if len(point) else 0.0)
        if T_rig_sensor is not None and len(point):
            T_o, T_n, offset = T_rig_sensor
            p_old = (d_old * r_old[:, None]) @ T_o[:3, :3].T + T_o[:3, 3]
            p_new = (d_new * r_new[:, None]) @ T_n[:3, :3].T + T_n[:3, 3] + offset
            target["rig_point_m_max"] = max(
                target["rig_point_m_max"], float(np.linalg.norm(p_old - p_new, axis=1).max())
            )
        dtime = np.abs(t_new - t_old - shift_us)
        diffs["time_us_max"] = max(diffs["time_us_max"], float(dtime.max()) if len(dtime) else 0.0)
        if kind == "lidar":
            i_old = np.asarray(s_old.get_frame_ray_bundle_return_intensity(i, 0), np.float64)
            i_new = np.asarray(s_new.get_frame_ray_bundle_return_intensity(j, 0), np.float64)
            diffs["intensity_max"] = max(
                diffs["intensity_max"], float(np.abs(i_old - i_new).max()) if len(i_old) else 0.0
            )
    out.update(diffs)
    if window_diffs:
        out["window_frames"] = dict(window_diffs)
        if window_diffs["rays_beyond_tolerance"]:
            problems.append(
                f"{sensor_id}: rays in declared pose windows differ by up to {window_diffs['direction_deg_max']:.2e} deg"
                f" / {window_diffs['point_m_max']:.2e} m ({int(window_diffs['rays_beyond_tolerance'])} rays beyond "
                f"tolerance)"
            )
    if diffs.get("image_bytes_differ"):
        problems.append(f"{sensor_id}: image bytes differ in {int(diffs['image_bytes_differ'])} frames "
                        f"(max pixel difference {diffs['pixel_diff_max']:.0f})")  # fmt: skip
    if diffs.get("ray_count_differs"):
        problems.append(f"{sensor_id}: ray counts differ in {int(diffs['ray_count_differs'])} frames")
    if diffs.get("rays_beyond_tolerance"):
        problems.append(
            f"{sensor_id}: rays differ by up to {diffs['direction_deg_max']:.2e} deg / {diffs['distance_m_max']:.2e} m "
            f"distance / {diffs['point_m_max']:.2e} m point ({int(diffs['rays_beyond_tolerance'])} rays beyond "
            f"tolerance)"
        )
    if diffs.get("time_us_max", 0.0) > time_tol:
        problems.append(f"{sensor_id}: per-ray times differ by up to {diffs['time_us_max']:.0f} us")
    if diffs.get("intensity_max", 0.0) > 1e-6:
        problems.append(f"{sensor_id}: intensities differ by up to {diffs['intensity_max']:.2e}")
    return out


@click.command()
@click.argument("old_meta")
@click.argument("new_meta")
@click.option("--tol-m", type=float, default=1e-3, show_default=True, help="Pose translation tolerance")
@click.option("--tol-deg", type=float, default=0.01, show_default=True, help="Pose rotation tolerance")
@click.option(
    "--data-frames", type=click.IntRange(min=1), default=3, show_default=True, help="Matched frames compared ray by ray"
)
@click.option("--json-out", type=str, default=None, help="Write the report as JSON here")
@click.option(
    "--partial", is_flag=True, default=False, help="NEW covers part of OLD (frames and cuboids in NEW's interval)"
)
@click.option(
    "removed_sensors",
    "--removed-sensor",
    multiple=True,
    type=str,
    help="fnmatch pattern of an OLD sensor NEW may lack (repeatable; e.g. 'radar_*'); listed, not a problem",
)
@click.option("--allow-id-change", is_flag=True, default=False, help="A changed sequence id is listed, not a problem")
@click.option("intended", "--intended", multiple=True, type=click.Choice(INTENDED_CHANGES), help="Declared change")
@click.option("--cuboid-time-tol-us", type=int, default=110_000, show_default=True, help="capture_stamps matching")
def main(
    old_meta, new_meta, tol_m, tol_deg, data_frames, json_out, partial, removed_sensors, allow_id_change,
    intended, cuboid_time_tol_us,
) -> None:  # fmt: skip
    """Compare OLD_META and NEW_META (two conversions of one sequence) in world_global."""
    logging.basicConfig(level=logging.WARNING)
    report = compare(
        old_meta, new_meta, tol_m=tol_m, tol_deg=tol_deg, partial=partial, removed_sensors=removed_sensors,
        intended=intended, allow_id_change=allow_id_change, data_frames=data_frames,
        cuboid_time_tol_us=cuboid_time_tol_us,
    )  # fmt: skip
    for sensor_id, e in report["sensors"].items():
        data = {k: v for k, v in e["data"].items() if k != "frames" and v}
        click.echo(
            f"{sensor_id:36s} frames {e['frames_old']}/{e['frames_new']} matched {e['matched']}  world_global "
            f"{e.get('world_global_dt_m', float('nan')):.2e} m {e.get('world_global_dr_deg', float('nan')):.2e} deg"
            + (
                f"  windows {e['window_dt_m']:.3f} m {e['window_dr_deg']:.3f} deg ({e['window_frames']} frames)"
                if "window_dt_m" in e
                else ""
            )
            + (f"  implied offset {np.round(e['implied_offset_m'], 4).tolist()}" if "implied_offset_m" in e else "")
            + (f"  data {data}" if data else "")
        )
    c = report["cuboids"]
    click.echo(
        f"cuboids old {c['old']} new {c['new']} matched {c['matched']} unmatched old {c['unmatched_old']} new "
        f"{c['unmatched_new']}"
        + (
            f"  world_global {c['world_global_dt_m']:.2e} m {c['world_global_dr_deg']:.2e} deg"
            if "world_global_dt_m" in c
            else ""
        )
        + (f"  time shift <= {c['time_shift_us_max']} us" if c.get("time_shift_us_max") else "")
    )
    click.echo(f"intervals old {report['interval_old']} new {report['interval_new']}; ids {report['sequence_ids']}")
    click.echo(f"expected offset {report['expected_offset_m']}; intended {report['intended']}")
    if report["removed_sensors"]:
        click.echo(f"sensors of OLD not in NEW: {report['removed_sensors']}")
    for p in report["problems"]:
        click.echo(f"PROBLEM: {p}")
    click.echo("OK" if report["ok"] else "DIFFERENT")
    if json_out:
        UPath(json_out).write_text(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
