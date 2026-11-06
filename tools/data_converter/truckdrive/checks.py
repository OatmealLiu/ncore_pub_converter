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

"""``truckdrive-timing-check``: Aeva snapshot timing and label time of converted TruckDrive clips (old or new root).

Per traffic-sign observation whose Aeva frame (box time + lag) exists, at >= 10 m/s, 8-80 m away, plate facing the
track: the Aeva returns on the plate (box-local |y| <= w/2 + 0.2, |z| <= h/2 + 0.2, |x| <= 3) give
- eps: median along-track offset of the plate returns from the box centre / speed (label time error);
- within-plate slope of the along-track position over ``aeva_time_offset_us`` (raw scans: ~ -speed; compensated: ~0);
- plate thickness (p95 - p5 of the along-track offsets);
- the across-frame spread of each sign's plate position.
Clip medians and batch medians, PASS / FAIL against TD-R12 (|slope| <= 3 m/s, thickness <= 0.6 m; secondary: spread
<= 0.25 m) and TD-R13 (|eps| <= 5 ms).

``--mode ouster`` checks the Ouster per-point time base instead, per clip and fail closed (round-2 review R2-M3).
At up to ``--ouster-frames`` instants per clip (Aeva frames at >= 5 m/s) each Ouster unit's returns on vertical
surfaces facing along track are placed in the world with their per-point times shifted by delta (-200 ... +200 ms)
and scored point-to-plane against the vertical planes of the Aeva snapshot cloud of the instant (the Aeva clouds are
snapshots at the file timestamp, TD-R12):

- the returns are selected by the unit's own sweep geometry (planar patches, normal horizontal and facing along
  track), outside the truck and outside padded vehicle boxes, so the selection is the same at every delta; returns
  that meet no vertical plane at any delta are dropped. The truck is ``EGO_RIG_BOX_VELODYNE`` (the old clips hold no
  ego tracks) and, with ``--raw-root``, also the labelled ego cab / trailer boxes of the raw annotation file nearest
  the instant (within 250 ms, padded by 0.5 m), which follow a trailer swung out in a turn (user decision
  2026-11-06, R2-M3 option 3);
- the residual of a return is its distance to the plane of the nearest vertical-plane Aeva point within 1 m, capped
  at 0.5 m; an instant counts with >= 30 such returns, a clip-unit is measured with >= 3 instants;
- clip-unit: FAIL if r(-100 ms) < r(0), or if the best delta (-150 ... +150 ms) lies outside +-20 ms with a contrast
  (r(best) / min r(best +- 50 ms)) <= 0.8; otherwise PASS. Too few instants: NOT_MEASURED;
- unit x batch (instant-weighted mean curve of the measured clips): PASS if the best delta lies within +-10 ms, the
  contrast is <= 0.8 and r(0) < r(-100 ms); a cell without a measured clip is NOT_MEASURED, which FAILs the cell
  unless ``OUSTER_BATCH_WAIVERS`` names it; a clip whose unit is NOT_MEASURED FAILs closed the same way
  (``OUSTER_CLIP_WAIVERS``);
- ``--inject-shift-ms UNIT=MS`` adds MS to the unit's per-point times first (positive control: the check must report
  a best delta of -MS and FAIL).

Outputs (``--out-tsv OUT``): ``OUT`` per clip and unit (status, instants, best delta, contrast, the curve),
``OUT.clips.tsv`` per clip (verdict; with ``--raw-root`` the instants with ego labels), ``OUT.summary.tsv`` per unit
and batch, ``OUT.instants.tsv`` the per-instant curves (with the ego boxes used and the selected returns they
dropped). The command exits 1 when anything FAILs or is not measured without a waiver.

    bazel run //tools/data_converter/truckdrive -- --output-dir CHK truckdrive-timing-check OLD_ROOT \\
        --sequence-list $PWD/tools/data_converter/truckdrive/ego_labelled_scenes.txt --out-tsv CHK/timing.tsv
    bazel run //tools/data_converter/truckdrive -- --output-dir CHK truckdrive-timing-check OLD_ROOT --mode ouster \\
        --raw-root RAW_ROOT --sequence-list SELECTED_SCENES.txt --out-tsv CHK/ouster.tsv --workers 16
"""

from __future__ import annotations

import logging
import zlib

from collections import defaultdict
from multiprocessing import Pool
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import click
import numpy as np

from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation, Slerp
from upath import UPath

from ncore.impl.common.transformations import is_within_3d_bboxes, se3_inverse, transform_bbox
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import LidarSensorComponent, PosesComponent, SequenceComponentGroupsReader
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import read_sequence_list
from tools.data_converter.truckdrive.converter import plan_scene
from tools.data_converter.truckdrive.utils import (
    BOX_TIME_LAG_US,
    EGO_CLASSES,
    EGO_RIG_BOX_VELODYNE,
    OUSTER3,
    OUSTER_BATCH_WAIVERS,
    OUSTER_CLIP_WAIVERS,
    SceneArchive,
    dedupe_ego_boxes,
)


MIN_SPEED_M_S = 10.0
RANGE_M = (8.0, 80.0)
MIN_FACING = 0.8
MIN_PLATE_POINTS = 15
MIN_CORE_POINTS = 10
MIN_SLOPE_POINTS = 30
MIN_SLOPE_SPAN_US = 20_000
SLOPE_MAX_M_S = 3.0
THICKNESS_MAX_M = 0.6
SPREAD_MAX_M = 0.25
EPS_MAX_MS = 5.0

# Ouster time-base check (round-1 review M3 c; per clip and fail closed: round-2 review R2-M3)
OUSTER_DELTAS_MS = tuple(range(-200, 201, 10))  # scanned shifts of the Ouster per-point times
OUSTER_SEARCH_MS = (-150, 150)  # the best shift is searched in this range (one sweep either way and more)
OUSTER_SWEEP_MS = 100  # one sweep: the time-base error the check must exclude
OUSTER_CONTRAST_MS = 50  # contrast: r(best) / min r(best +- 50 ms)
OUSTER_PASS_DELTA_MS = 10.0  # unit x batch PASS: best shift within +-10 ms ...
OUSTER_PASS_CONTRAST = 0.8  # ... with a contrast <= 0.8 (and r(0) < r(-100 ms))
OUSTER_CLIP_DELTA_MS = 20.0  # clip-unit FAIL: r(-100 ms) < r(0), or best outside +-20 ms with contrast <= 0.8
OUSTER_FRAMES = 40  # instants per clip, evenly spaced over the moving Aeva frames (0: all of them)
OUSTER_MIN_SPEED_M_S = 5.0  # instants at this rig speed or more (a one-sweep error then moves points >= 0.5 m)
OUSTER_EDGE_US = 350_000  # instants this far inside the trajectory (sweep +-120 ms plus shifts of +-200 ms)
OUSTER_MIN_INSTANTS = 3  # a clip-unit is measured with at least this many usable instants
OUSTER_MIN_POINTS = 30  # usable instant: selected returns that meet a vertical plane at some shift
OUSTER_RANGE_M = (5.0, 60.0)
OUSTER_AEVA_RANGE_M = (3.0, 80.0)
OUSTER_MAX_POINTS = 4000  # selected returns per unit and instant
OUSTER_NEIGHBOURS = 8
OUSTER_MATCH_M = 1.0  # patch: all neighbours within this; residual: nearest vertical-plane point within this
OUSTER_RESIDUAL_CAP_M = 0.5  # unmatched / larger residuals count as this
OUSTER_PLANAR_RATIO = 0.15  # planar patch: smallest singular value < 0.15 x the largest ...
OUSTER_PATCH_SPREAD = 0.25  # ... and the middle one >= 0.25 x the largest (a surface, not a line of returns)
OUSTER_VERTICAL_MAX_UP = 0.3  # vertical surface: |normal . up| < 0.3
OUSTER_FACING_MIN = 0.5  # facing along track: |normal . travel direction| > 0.5
OUSTER_VEHICLE_PAD_M = (3.0, 1.0, 1.0)  # vehicle boxes (moving objects) padded by this (l, w, h)
OUSTER_EGO_PAD_M = (1.0, 1.0, 1.0)  # labelled ego cab / trailer boxes (--raw-root) padded by this (l, w, h)
OUSTER_EGO_LABEL_TOL_US = 250_000  # an instant takes the ego boxes of the nearest annotation file within this
OUSTER_FRAME_SLACK_US = 20_000  # the instant lies within the sweep window +- this
STATIC_BOX_CLASSES = ("traffic_sign", "road_obstruction")


def check_clip(meta_path: str) -> Dict[str, Any]:
    reader = SequenceComponentGroupsReader([UPath(meta_path)])
    loader = SequenceLoaderV4(reader, "default")
    meta = dict(loader.generic_meta_data)
    lag = int(cast(Any, meta.get("box_time_lag_us", BOX_TIME_LAG_US)))
    lidar_readers = reader.open_component_readers(LidarSensorComponent.Reader)
    aeva = [lid for lid in loader.lidar_ids if lid.startswith("lidar_aeva_")]
    frame_index: Dict[int, List[tuple]] = defaultdict(list)
    for lid in aeva:
        ends = loader.get_lidar_sensor(lid).frames_timestamps_us[:, 1].astype(np.int64)
        for i, t in enumerate(ends.tolist()):
            frame_index[int(t)].append((lid, i, int(t)))

    def frame_points(t: int):
        xyz, tau = [], []
        for lid, i, end in frame_index[t]:
            sensor = loader.get_lidar_sensor(lid)
            d = np.asarray(sensor.get_frame_ray_bundle_direction(i), dtype=np.float64)
            r = np.asarray(sensor.get_frame_ray_bundle_return_distance_m(i, 0), dtype=np.float64)
            T = np.asarray(
                loader.pose_graph.evaluate_poses(lid, "world", np.array(end, dtype=np.uint64)), dtype=np.float64
            )
            T = T.reshape(4, 4)
            xyz.append((d * r[:, None]) @ T[:3, :3].T + T[:3, 3])
            try:
                tau.append(
                    np.asarray(lidar_readers[lid].get_frame_generic_data(end, "aeva_time_offset_us"), np.float64)
                )
            except (KeyError, ValueError):
                tau.append(np.full(len(r), np.nan))
        return (np.concatenate(xyz), np.concatenate(tau)) if xyz else (np.zeros((0, 3)), np.zeros(0))

    eps_ms: List[float] = []
    slopes: List[float] = []
    thickness: List[float] = []
    speeds: List[float] = []
    plate_pos: Dict[str, List[float]] = defaultdict(list)
    interval = loader.sequence_timestamp_interval_us
    for o in loader.get_cuboid_track_observations():
        if o.class_id != "traffic_sign" or int(o.timestamp_us) + lag not in frame_index:
            continue
        t = int(o.timestamp_us)
        # rig velocity over +-50 ms, clamped to the pose timeline (the sequence interval)
        t0, t1 = max(t - 50_000, int(interval.start)), min(t + 50_000, int(interval.end) - 1)
        if t1 - t0 < 20_000:
            continue
        T_pair = np.asarray(
            loader.pose_graph.evaluate_poses("rig", "world", np.array([t0, t1], dtype=np.uint64)),
            dtype=np.float64,
        ).reshape(-1, 4, 4)
        v = (T_pair[1, :3, 3] - T_pair[0, :3, 3]) / ((t1 - t0) / 1e6)
        speed = float(np.linalg.norm(v))
        if speed < MIN_SPEED_M_S:
            continue
        vhat = v / speed
        T_ref = np.asarray(
            loader.pose_graph.evaluate_poses(
                o.reference_frame_id, "world", np.array(o.reference_frame_timestamp_us, dtype=np.uint64)
            ),
            dtype=np.float64,
        ).reshape(4, 4)
        T_box = np.eye(4)
        T_box[:3, :3] = Rotation.from_euler("xyz", o.bbox3.rot).as_matrix()
        T_box[:3, 3] = o.bbox3.centroid
        T_wb = T_ref @ T_box
        T_rig = np.asarray(loader.pose_graph.evaluate_poses("rig", "world", np.array(t, dtype=np.uint64))).reshape(4, 4)
        rng = float(np.linalg.norm(T_wb[:3, 3] - T_rig[:3, 3]))
        if not RANGE_M[0] <= rng <= RANGE_M[1] or abs(float(T_wb[:3, 0] @ vhat)) < MIN_FACING:
            continue
        P, tau = frame_points(t + lag)
        local = (P - T_wb[:3, 3]) @ T_wb[:3, :3]
        w, h = float(o.bbox3.dim[1]), float(o.bbox3.dim[2])
        sel = (np.abs(local[:, 1]) <= w / 2 + 0.2) & (np.abs(local[:, 2]) <= h / 2 + 0.2) & (np.abs(local[:, 0]) <= 3.0)
        if sel.sum() < MIN_PLATE_POINTS:
            continue
        along = (P[sel] - T_wb[:3, 3]) @ vhat
        core = np.abs(along - np.median(along)) < 0.5
        if core.sum() < MIN_CORE_POINTS:
            continue
        eps_ms.append(float(np.median(along[core])) / speed * 1e3)
        speeds.append(speed)
        ts = tau[sel]
        if np.all(np.isfinite(ts)) and np.ptp(ts) >= MIN_SLOPE_SPAN_US and sel.sum() >= MIN_SLOPE_POINTS:
            slopes.append(float(np.polyfit(ts / 1e6, P[sel] @ vhat, 1)[0]))
            thickness.append(float(np.percentile(along, 95) - np.percentile(along, 5)))
        plate_pos[o.track_id].append(float(np.median((P[sel][core]) @ vhat)))

    def med(values: List[float]) -> Optional[float]:
        return float(np.median(values)) if values else None

    spreads = [float(np.std(p)) for p in plate_pos.values() if len(p) >= 5]
    eps_iqr = float(np.subtract(*np.percentile(eps_ms, [75, 25]))) if len(eps_ms) >= 10 else None
    return {
        "clip": loader.sequence_id,
        "batch": meta.get("truckdrive_batch"),
        "box_time_lag_us": lag,
        "n_signs": len(eps_ms),
        "eps_ms_median": med(eps_ms) if len(eps_ms) >= 10 else None,
        "eps_ms_iqr": eps_iqr,
        "slope_m_s_median": med(slopes),
        "thickness_m_median": med(thickness),
        "plate_spread_m_median": med(spreads),
        "speed_m_s_median": med(speeds),
    }


# --- Ouster time base -------------------------------------------------------------------------------------------------


def _rig_trajectory(reader: SequenceComponentGroupsReader) -> Tuple[np.ndarray, np.ndarray]:
    poses = list(reader.open_component_readers(PosesComponent.Reader).values())[0]
    T, ts = poses.get_dynamic_pose("rig", "world")
    return np.asarray(T, dtype=np.float64), np.asarray(ts, dtype=np.int64)


class RigPoses:
    """rig -> world at any time: translation linear and rotation slerp between the trajectory poses, clamped to the
    trajectory (as the pose graph interpolates)"""

    def __init__(self, T: np.ndarray, ts: np.ndarray) -> None:
        ts = np.asarray(ts, dtype=np.int64)
        keep = np.concatenate([[True], np.diff(ts) > 0])
        self.ts = ts[keep].astype(np.float64)
        T = np.asarray(T, dtype=np.float64)[keep]
        self.xyz = T[:, :3, 3]
        self.slerp = Slerp(self.ts, Rotation.from_matrix(T[:, :3, :3]))

    def at(self, t_us: Any) -> Tuple[np.ndarray, np.ndarray]:
        """``(R [N, 3, 3], p [N, 3])`` at the times ``t_us`` [N]"""
        t = np.clip(np.asarray(t_us, dtype=np.float64).reshape(-1), self.ts[0], self.ts[-1])
        uniq, inverse = np.unique(t, return_inverse=True)
        p = np.stack([np.interp(uniq, self.ts, self.xyz[:, i]) for i in range(3)], axis=1)
        return self.slerp(uniq).as_matrix()[inverse], p[inverse]

    def speed(self, t_us: int, half_window_us: int = 50_000) -> Tuple[float, np.ndarray]:
        """Rig speed [m/s] over +-half_window and the unit travel direction (world)"""
        a = max(float(t_us) - half_window_us, self.ts[0])
        b = min(float(t_us) + half_window_us, self.ts[-1])
        _, p = self.at(np.array([a, b]))
        v = (p[1] - p[0]) / max((b - a) / 1e6, 1e-6)
        s = float(np.linalg.norm(v))
        return s, v / max(s, 1e-9)

    def place(self, T_rig_sensor: np.ndarray, local: np.ndarray, t_us: np.ndarray) -> np.ndarray:
        """World positions of sensor-frame points at their own times"""
        p_rig = local @ T_rig_sensor[:3, :3].T + T_rig_sensor[:3, 3]
        R, p = self.at(t_us)
        return np.einsum("nij,nj->ni", R, p_rig) + p


def clip_speed(meta_path: str) -> float:
    """Median rig speed of a clip over 100 ms baselines [m/s]"""
    T, ts = _rig_trajectory(SequenceComponentGroupsReader([UPath(meta_path)]))
    if len(ts) < 2:
        return 0.0
    grid = np.arange(int(ts[0]), int(ts[-1]), 100_000)
    xyz = np.stack([np.interp(grid, ts, T[:, i, 3]) for i in range(3)], axis=1)
    return float(np.median(np.linalg.norm(np.diff(xyz, axis=0), axis=1) / 0.1)) if len(grid) > 1 else 0.0


def surface_patches(points: np.ndarray, k: int = OUSTER_NEIGHBOURS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point: centroid [N, 3] and unit normal [N, 3] of its ``k`` nearest neighbours (itself included), and
    whether they form a planar surface patch [N]: all within OUSTER_MATCH_M, smallest singular value below
    OUSTER_PLANAR_RATIO x the largest and the middle one at least OUSTER_PATCH_SPREAD x the largest"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(points)
    if n < k:
        return np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, dtype=bool)
    d, idx = KDTree(points).query(points, k=k)
    nb = points[idx]
    c = nb.mean(axis=1)
    x = nb - c[:, None]
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", x, x))  # ascending eigenvalues = squared singular values
    s = np.sqrt(np.maximum(w, 0.0))
    ok = (d[:, -1] < OUSTER_MATCH_M) & (s[:, 0] < OUSTER_PLANAR_RATIO * s[:, 2])
    ok &= s[:, 1] >= OUSTER_PATCH_SPREAD * s[:, 2]
    return c, v[:, :, 0], ok


def vertical_facing(normals: np.ndarray, up: np.ndarray, travel: np.ndarray) -> np.ndarray:
    """Normals of vertical surfaces facing along track (the surfaces a time shift moves points off)"""
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    return (np.abs(normals @ up) < OUSTER_VERTICAL_MAX_UP) & (np.abs(normals @ travel) > OUSTER_FACING_MIN)


class VerticalPlanes:
    """Reference surfaces: the planar patches of a world cloud that are vertical and face along track"""

    def __init__(self, points: np.ndarray, up: np.ndarray, travel: np.ndarray) -> None:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        c, n, ok = surface_patches(points)
        keep = ok & vertical_facing(n, up, travel)
        self.points, self.centroids, self.normals = points[keep], c[keep], n[keep]
        self.tree: Optional[KDTree] = KDTree(self.points) if len(self.points) else None

    def __len__(self) -> int:
        return len(self.points)

    def residuals(self, pts: np.ndarray) -> np.ndarray:
        """Distance of each point to the plane of its nearest reference point within OUSTER_MATCH_M, capped at
        OUSTER_RESIDUAL_CAP_M (also when there is none)"""
        out = np.full(len(pts), OUSTER_RESIDUAL_CAP_M)
        if self.tree is None or not len(pts):
            return out
        d, j = self.tree.query(pts, k=1, distance_upper_bound=OUSTER_MATCH_M)
        ok = np.isfinite(d)
        if ok.any():
            jj = j[ok]
            dist = np.abs(np.einsum("ij,ij->i", pts[ok] - self.centroids[jj], self.normals[jj]))
            out[ok] = np.minimum(dist, OUSTER_RESIDUAL_CAP_M)
        return out


def shift_residuals(
    planes: VerticalPlanes, poses: RigPoses, T_rig_sensor: np.ndarray, local: np.ndarray, t_us: np.ndarray
) -> np.ndarray:
    """Residuals [len(OUSTER_DELTAS_MS), N] of sensor-frame points placed in the world at their times + each delta"""
    t = np.asarray(t_us, dtype=np.int64)
    return np.stack([planes.residuals(poses.place(T_rig_sensor, local, t + int(d) * 1000)) for d in OUSTER_DELTAS_MS])


def judge_ouster_curve(curve: Sequence[float]) -> Dict[str, Any]:
    """Best shift in OUSTER_SEARCH_MS, its residual and contrast (r(best) / min r(best +- 50 ms)), and r at 0 and at
    one sweep either way"""
    deltas = np.asarray(OUSTER_DELTAS_MS)
    c = np.asarray(curve, dtype=np.float64)
    search = (deltas >= OUSTER_SEARCH_MS[0]) & (deltas <= OUSTER_SEARCH_MS[1])
    k = int(np.flatnonzero(search)[np.argmin(c[search])])
    best = int(deltas[k])
    around = [float(c[i]) for i, d in enumerate(deltas) if d in (best - OUSTER_CONTRAST_MS, best + OUSTER_CONTRAST_MS)]
    contrast = float(c[k] / min(around)) if around and min(around) > 0 else None
    r = {int(d): float(v) for d, v in zip(deltas, c)}
    return {
        "best_delta_ms": best,
        "residual_m": float(c[k]),
        "contrast": contrast,
        "r0": r[0],
        "r_m100": r[-OUSTER_SWEEP_MS],
        "r_p100": r[OUSTER_SWEEP_MS],
    }


def batch_cell_passes(j: Mapping[str, Any]) -> bool:
    """unit x batch: best shift within +-10 ms, contrast <= 0.8 and r(0) < r(-100 ms)"""
    contrast = j.get("contrast")
    return (
        abs(int(j["best_delta_ms"])) <= OUSTER_PASS_DELTA_MS
        and contrast is not None
        and contrast <= OUSTER_PASS_CONTRAST
        and float(j["r0"]) < float(j["r_m100"])
    )


def clip_unit_failures(j: Mapping[str, Any]) -> List[str]:
    """Why a measured unit FAILs its clip (round-2 review R2-M3 step 5): r(-100 ms) < r(0), or the best shift outside
    +-20 ms with a contrast <= 0.8; empty: PASS"""
    reasons = []
    if float(j["r_m100"]) < float(j["r0"]):
        reasons.append(f"r(-{OUSTER_SWEEP_MS} ms) {float(j['r_m100']):.4f} < r(0) {float(j['r0']):.4f}")
    contrast = j.get("contrast")
    off = abs(int(j["best_delta_ms"])) > OUSTER_CLIP_DELTA_MS
    if off and contrast is not None and contrast <= OUSTER_PASS_CONTRAST:
        reasons.append(f"best {int(j['best_delta_ms']):+d} ms with contrast {contrast:.3f}")
    return reasons


def _rig_from_velodyne(meta: Mapping[str, Any]) -> np.ndarray:
    """velodyne -> stored rig frame [4, 4]: the inverse of the sequence's ``rig_origin`` ``T_rig_source`` (identity
    without one, as in the old clips)"""
    rig_origin = meta.get("rig_origin")
    T = np.eye(4)
    if isinstance(rig_origin, Mapping) and rig_origin.get("T_rig_source") is not None:
        T = np.asarray(rig_origin["T_rig_source"], dtype=np.float64).reshape(4, 4)  # rig -> velodyne
    return np.asarray(se3_inverse(T), dtype=np.float64).reshape(4, 4)


def _self_box_in_rig(meta: Mapping[str, Any]) -> np.ndarray:
    """EGO_RIG_BOX_VELODYNE as min / max corners [2, 3] in the stored rig frame (the velodyne frame, moved by the
    sequence's ``rig_origin`` where it has one)"""
    lo, hi = (np.asarray(v, dtype=np.float64) for v in EGO_RIG_BOX_VELODYNE)
    T_rig_velodyne = _rig_from_velodyne(meta)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    c = corners @ T_rig_velodyne[:3, :3].T + T_rig_velodyne[:3, 3]
    return np.stack([c.min(axis=0), c.max(axis=0)])


def _inside_box(p: np.ndarray, box: np.ndarray) -> np.ndarray:
    return np.all((p >= box[0]) & (p <= box[1]), axis=1)


class EgoLabels:
    """The labelled ego cab / trailer boxes of a raw scene, per annotation file, padded by OUSTER_EGO_PAD_M and in the
    stored rig frame. Unlike EGO_RIG_BOX_VELODYNE they follow a trailer that swings out in a turn (round-2 review
    R2-M3 option 3, user decision 2026-11-06)."""

    def __init__(self, times_us: Sequence[int], boxes: Sequence[np.ndarray]) -> None:
        order = np.argsort(np.asarray(times_us, dtype=np.int64), kind="stable")
        self.times_us = np.asarray(times_us, dtype=np.int64)[order]
        self.boxes = [np.asarray(boxes[i], dtype=np.float64).reshape(-1, 9) for i in order]

    @classmethod
    def from_raw(cls, scene_dir: UPath, T_rig_velodyne: np.ndarray) -> "EgoLabels":
        """From the scene's annotation files, at the converter's box times (Aeva timestamp minus the box time lag);
        at most one box per ego class and file (``dedupe_ego_boxes``)"""
        archive = SceneArchive(scene_dir)
        try:
            plan = plan_scene(archive, scene_dir.name, keep_ego=True, trim_to_labels=False)
        finally:
            archive.close()
        frames, _ = dedupe_ego_boxes(plan.box_frames)
        times: List[int] = []
        boxes: List[np.ndarray] = []
        for ts, frame in frames:
            ego = [np.asarray(bbox, dtype=np.float64) for _, class_id, bbox in frame if class_id in EGO_CLASSES]
            if ego:
                padded = np.stack(ego)
                padded[:, 3:6] += OUSTER_EGO_PAD_M
                times.append(int(ts))
                boxes.append(np.stack([transform_bbox(b, T_rig_velodyne) for b in padded]))
        return cls(times, boxes)

    def __len__(self) -> int:
        return len(self.times_us)

    def at(self, t_us: int) -> Optional[np.ndarray]:
        """The boxes [k, 9] of the annotation file nearest ``t_us``; None when none lies within
        OUSTER_EGO_LABEL_TOL_US"""
        if not len(self.times_us):
            return None
        i = int(np.argmin(np.abs(self.times_us - int(t_us))))
        return self.boxes[i] if abs(int(self.times_us[i]) - int(t_us)) <= OUSTER_EGO_LABEL_TOL_US else None


def ouster_clip_curves(
    meta_path: str,
    n_frames: int = OUSTER_FRAMES,
    inject_us: Optional[Mapping[str, int]] = None,
    units: Optional[Sequence[str]] = None,
    instants_us: Optional[Sequence[int]] = None,
    min_speed_m_s: float = OUSTER_MIN_SPEED_M_S,
    raw_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Per instant and Ouster unit of a clip: the mean capped residual of the unit's selected returns against the
    vertical planes of the Aeva snapshot cloud for each shift in OUSTER_DELTAS_MS, and per unit the mean curve of its
    usable instants. ``inject_us`` (unit -> us) is added to a unit's per-point times first; ``instants_us`` picks the
    Aeva frames nearest these times instead of the moving ones; with ``raw_root`` the labelled ego boxes of the raw
    scene (``EgoLabels``) are dropped too."""
    reader = SequenceComponentGroupsReader([UPath(meta_path)])
    loader = SequenceLoaderV4(reader, "default")
    meta = dict(loader.generic_meta_data)
    inject = {str(k): int(v) for k, v in (inject_us or {}).items()}
    out: Dict[str, Any] = {
        "clip": loader.sequence_id,
        "batch": meta.get("truckdrive_batch"),
        "candidates": 0,
        "picked": 0,
        "speed_m_s": None,
        "ego_labels": None,  # annotation files with ego boxes (raw_root), None: fixed box only
        "ego_instants": 0,  # instants with ego boxes
        "instants": [],
        "units": {},
    }
    ousters = [lid for lid in loader.lidar_ids if lid.startswith("lidar_ouster_") and (not units or lid in units)]
    aeva = [lid for lid in loader.lidar_ids if lid.startswith("lidar_aeva_")]
    sensors = {lid: loader.get_lidar_sensor(lid) for lid in aeva + ousters}
    ends = {lid: s.frames_timestamps_us[:, 1].astype(np.int64) for lid, s in sensors.items()}
    ousters = [lid for lid in ousters if len(ends[lid])]
    aeva = [lid for lid in aeva if len(ends[lid])]
    if not ousters or not aeva:
        return out
    T_rig, rig_ts = _rig_trajectory(reader)
    poses = RigPoses(T_rig, rig_ts)
    T_rig_sensor = {
        lid: np.asarray(
            loader.pose_graph.evaluate_poses(lid, "rig", np.array(int(ends[lid][0]), dtype=np.uint64)), np.float64
        ).reshape(4, 4)
        for lid in aeva + ousters
    }
    self_box = _self_box_in_rig(meta)
    ego = EgoLabels.from_raw(UPath(raw_root) / str(loader.sequence_id), _rig_from_velodyne(meta)) if raw_root else None
    out["ego_labels"] = None if ego is None else len(ego)
    ref = max(aeva, key=lambda lid: len(ends[lid]))
    out["speed_m_s"] = float(np.median([poses.speed(int(t))[0] for t in ends[ref]]))
    lo, hi = int(poses.ts[0]) + OUSTER_EDGE_US, int(poses.ts[-1]) - OUSTER_EDGE_US
    moving = [int(t) for t in ends[ref] if lo <= t <= hi and poses.speed(int(t))[0] >= min_speed_m_s]
    out["candidates"] = len(moving)
    if instants_us:
        picked = sorted({int(ends[ref][np.argmin(np.abs(ends[ref] - int(t)))]) for t in instants_us})
    elif n_frames and len(moving) > n_frames:
        picked = [moving[i] for i in np.unique(np.linspace(0, len(moving) - 1, n_frames).round().astype(int))]
    else:
        picked = moving
    out["picked"] = len(picked)

    # vehicle boxes (moving objects must not drive the match), padded, in the rig frame at an instant
    observations = [
        o
        for o in loader.get_cuboid_track_observations()
        if o.class_id not in STATIC_BOX_CLASSES and not o.class_id.startswith("ego_")
    ]
    by_ts: Dict[int, List[Any]] = defaultdict(list)
    for o in observations:
        by_ts[int(o.timestamp_us)].append(o)
    box_ts = np.array(sorted(by_ts), dtype=np.int64)

    def vehicle_boxes(t: int, T_rig_world: np.ndarray) -> Optional[np.ndarray]:
        if not len(box_ts):
            return None
        tb = int(box_ts[np.argmin(np.abs(box_ts - t))])
        if abs(tb - t) > 200_000:
            return None
        boxes = []
        for o in by_ts[tb]:
            w = o.transform("world", o.reference_frame_timestamp_us, loader.pose_graph)
            box = w.bbox3.to_array().astype(np.float64)
            box[3:6] += OUSTER_VEHICLE_PAD_M
            boxes.append(transform_bbox(box, T_rig_world))
        return np.stack(boxes) if boxes else None

    curves: Dict[str, List[np.ndarray]] = {u: [] for u in ousters}
    tried: Dict[str, int] = {u: 0 for u in ousters}
    seed = zlib.crc32(str(loader.sequence_id).encode())
    for t_a in picked:
        speed, travel = poses.speed(t_a)
        R, p = poses.at(np.array([t_a]))
        T_world_rig = np.eye(4)
        T_world_rig[:3, :3], T_world_rig[:3, 3] = R[0], p[0]
        up = T_world_rig[:3, 2]
        boxes = vehicle_boxes(t_a, np.asarray(se3_inverse(T_world_rig), dtype=np.float64).reshape(4, 4))
        ego_boxes = ego.at(t_a) if ego is not None else None
        cloud = []
        for lid in aeva:
            i = np.flatnonzero(ends[lid] == t_a)
            if not len(i):
                continue
            s = sensors[lid]
            d = np.asarray(s.get_frame_ray_bundle_direction(int(i[0])), np.float64)
            r = np.asarray(s.get_frame_ray_bundle_return_distance_m(int(i[0]), 0), np.float64)
            keep = (r > OUSTER_AEVA_RANGE_M[0]) & (r < OUSTER_AEVA_RANGE_M[1])
            T = T_rig_sensor[lid]
            p_rig = (d[keep] * r[keep, None]) @ T[:3, :3].T + T[:3, 3]
            drop = _inside_box(p_rig, self_box)
            if ego_boxes is not None and len(p_rig):
                drop |= is_within_3d_bboxes(p_rig, ego_boxes).any(axis=1)
            if boxes is not None and len(p_rig):
                drop |= is_within_3d_bboxes(p_rig, boxes).any(axis=1)
            cloud.append(p_rig[~drop] @ T_world_rig[:3, :3].T + T_world_rig[:3, 3])  # snapshot at the file time
        if not cloud:
            continue
        planes = VerticalPlanes(np.concatenate(cloud), up, travel)
        record: Dict[str, Any] = {
            "t_us": int(t_a),
            "speed_m_s": speed,
            "aeva_planes": len(planes),
            "ego_boxes": 0 if ego_boxes is None else len(ego_boxes),
            "units": {},
        }
        out["ego_instants"] += ego_boxes is not None
        for k_unit, lid in enumerate(ousters):
            s = sensors[lid]
            j = int(np.argmin(np.abs(ends[lid] - t_a)))
            f0, f1 = (int(x) for x in s.frames_timestamps_us[j])
            if not (f0 - OUSTER_FRAME_SLACK_US <= t_a <= f1 + OUSTER_FRAME_SLACK_US):
                record["units"][lid] = {"selected": 0, "points": 0, "note": "no sweep at the instant"}
                continue
            tried[lid] += 1
            d = np.asarray(s.get_frame_ray_bundle_direction(j), np.float64)
            r = np.asarray(s.get_frame_ray_bundle_return_distance_m(j, 0), np.float64)
            t_pt = np.asarray(s.get_frame_ray_bundle_timestamp_us(j), np.int64) + inject.get(lid, 0)
            keep = (r > OUSTER_RANGE_M[0]) & (r < OUSTER_RANGE_M[1])
            local, t_pt = d[keep] * r[keep, None], t_pt[keep]
            T = T_rig_sensor[lid]
            p_rig = local @ T[:3, :3].T + T[:3, 3]
            # the unit's own surfaces (sensor frame: no time shift involved), outside the truck and the vehicles
            _, normals, planar = surface_patches(local)
            sel = planar & vertical_facing(normals @ (T_world_rig[:3, :3] @ T[:3, :3]).T, up, travel)
            sel &= ~_inside_box(p_rig, self_box)
            ego_dropped = 0  # selected returns outside the fixed box that lie on the labelled truck
            if ego_boxes is not None and sel.any():
                on_truck = is_within_3d_bboxes(p_rig[sel], ego_boxes).any(axis=1)
                ego_dropped = int(on_truck.sum())
                sel[sel] = ~on_truck
            if boxes is not None and sel.any():
                sel[sel] = ~is_within_3d_bboxes(p_rig[sel], boxes).any(axis=1)
            idx = np.flatnonzero(sel)
            if len(idx) > OUSTER_MAX_POINTS:
                rng = np.random.default_rng([seed, int(t_a) % (2**31), k_unit])
                idx = np.sort(rng.choice(idx, OUSTER_MAX_POINTS, replace=False))
            entry: Dict[str, Any] = {"selected": int(len(idx)), "points": 0, "ego_dropped": ego_dropped}
            if len(idx) and len(planes):
                res = shift_residuals(planes, poses, T, local[idx], t_pt[idx])
                met = (res < OUSTER_RESIDUAL_CAP_M).any(axis=0)  # meets a vertical plane at some shift
                entry["points"] = int(met.sum())
                if entry["points"] >= OUSTER_MIN_POINTS:
                    curve = res[:, met].mean(axis=1)
                    entry["curve"] = curve.tolist()
                    curves[lid].append(curve)
            record["units"][lid] = entry
        out["instants"].append(record)
    for lid in ousters:
        usable = curves[lid]
        out["units"][lid] = {
            "tried": tried[lid],
            "instants": len(usable),
            "curve": np.mean(np.stack(usable), axis=0).tolist() if usable else None,
        }
    return out


def _safe_clip_curves(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """ouster_clip_curves for a worker: an exception becomes an ``error`` entry (the clip is then not measured)"""
    meta_path = str(args[0])
    try:
        return ouster_clip_curves(*args)
    except Exception as e:  # noqa: BLE001 -- recorded and reported as not measured (fail closed)
        logging.getLogger(__name__).exception("Ouster check of %s failed", meta_path)
        return {"clip": UPath(meta_path).parent.name, "batch": None, "error": f"{type(e).__name__}: {e}", "units": {}}


def _batch_of(clip: str, result: Mapping[str, Any]) -> str:
    batch = result.get("batch")
    if batch is not None:
        return str(batch)
    parts = clip.split("_")
    return parts[1] if len(parts) >= 3 else "?"


def _fmt(v: Any) -> str:
    return "na" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def ouster_check(
    metas: List[str],
    scenes_per_batch: int,
    workers: int,
    n_frames: int = OUSTER_FRAMES,
    inject_ms: Optional[Mapping[str, float]] = None,
    units: Optional[Sequence[str]] = None,
    instants_us: Optional[Sequence[int]] = None,
    min_speed_m_s: float = OUSTER_MIN_SPEED_M_S,
    raw_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Ouster time-base check of every clip (or of the ``scenes_per_batch`` fastest per batch), fail closed: TSV
    lines per clip-unit (``units``), per clip (``clips``), per unit x batch (``summary``) and per instant
    (``instants``), and ``failed`` (anything FAILing or not measured without a waiver). ``raw_root``: drop the
    labelled ego boxes of each clip's raw scene too."""
    chosen = list(metas)
    if scenes_per_batch > 0:
        with Pool(workers) as pool:
            speeds = pool.map(clip_speed, metas)
        by_batch: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
        for m, v in zip(metas, speeds):
            scene = UPath(m).parent.name
            by_batch[scene.split("_")[1] if scene.count("_") >= 2 else "?"].append((v, m))
        chosen = [m for clips in by_batch.values() for _, m in sorted(clips, reverse=True)[:scenes_per_batch]]
    inject_us = {u: int(round(float(v) * 1000)) for u, v in (inject_ms or {}).items()}
    wanted = list(units) if units else list(OUSTER3)
    jobs = [(m, n_frames, inject_us, wanted, instants_us, min_speed_m_s, raw_root) for m in chosen]
    if workers > 1 and len(jobs) > 1:
        with Pool(workers) as pool:
            results = pool.map(_safe_clip_curves, jobs)
    else:
        results = [_safe_clip_curves(j) for j in jobs]
    return ouster_report(results, wanted, inject_us, min_speed_m_s)


def ouster_report(
    results: Sequence[Mapping[str, Any]],
    wanted: Sequence[str],
    inject_us: Optional[Mapping[str, int]] = None,
    min_speed_m_s: float = OUSTER_MIN_SPEED_M_S,
) -> Dict[str, Any]:
    """Statuses and TSV lines of the ``ouster_clip_curves`` results, fail closed: every clip lists every unit of
    ``wanted`` (PASS, FAIL, NOT_MEASURED or WAIVED) and every unit x batch cell is judged; ``failed`` is set by any
    FAIL and by any NOT_MEASURED without a waiver"""
    inject_us = dict(inject_us or {})
    deltas = list(OUSTER_DELTAS_MS)
    unit_lines = [
        "\t".join(
            ["clip", "batch", "unit", "status", "reason", "injected_ms", "expected_best_ms", "speed_m_s", "candidates",
             "picked", "tried", "instants", "best_delta_ms", "residual_m", "contrast", "r0", "r_m100", "r_p100"]
            + [f"r{d:+d}" for d in deltas]
        )
    ]  # fmt: skip
    clip_lines = ["clip\tbatch\tverdict\tfailing_units\tnot_measured_units\tinstants\tnotes"]
    instant_lines = [
        "\t".join(["clip", "batch", "unit", "t_us", "speed_m_s", "aeva_planes", "selected", "points", "usable",
                   "ego_boxes", "ego_dropped"]
                  + [f"r{d:+d}" for d in deltas])
    ]  # fmt: skip
    cells: Dict[Tuple[str, str], List[Tuple[str, List[float], int, str]]] = defaultdict(list)
    failed = False
    verdicts: Dict[str, str] = {}
    for res in results:
        clip = str(res["clip"])
        batch = _batch_of(clip, res)
        statuses: Dict[str, str] = {}
        notes: List[str] = []
        if res.get("error"):
            notes.append(f"error: {res['error']}")
        if res.get("ego_labels") is not None:
            notes.append(
                f"ego labels at {res.get('ego_instants', 0)} of {len(res.get('instants', []))} instants "
                f"({res['ego_labels']} annotation files)"
            )
        for rec in res.get("instants", []):
            for unit, e in rec["units"].items():
                instant_lines.append(
                    "\t".join(
                        [clip, batch, unit, str(rec["t_us"]), f"{rec['speed_m_s']:.2f}", str(rec["aeva_planes"]),
                         str(e.get("selected", 0)), str(e.get("points", 0)), str("curve" in e),
                         str(rec.get("ego_boxes", 0)), str(e.get("ego_dropped", 0))]
                        + [f"{v:.4f}" for v in e.get("curve", [])]
                    )
                )  # fmt: skip
        for unit in wanted:
            u = (res.get("units") or {}).get(unit)
            injected = inject_us.get(unit, 0) / 1000
            j: Optional[Dict[str, Any]] = None
            if res.get("error"):
                status, reason = "NOT_MEASURED", f"error: {res['error']}"
            elif u is None:
                status, reason = "NOT_MEASURED", "no frames of the unit"
            elif u["instants"] < OUSTER_MIN_INSTANTS:
                status = "NOT_MEASURED"
                reason = (
                    f"{u['instants']} usable of {u['tried']} instants tried ({res.get('candidates')} Aeva frames at "
                    f">= {min_speed_m_s:g} m/s)"
                )
            else:
                j = judge_ouster_curve(u["curve"])
                fails = clip_unit_failures(j)
                status, reason = ("FAIL", "; ".join(fails)) if fails else ("PASS", "")
                cells[(unit, batch)].append((clip, u["curve"], int(u["instants"]), status))
            if status == "NOT_MEASURED" and (clip, unit) in OUSTER_CLIP_WAIVERS:
                status, reason = "WAIVED", f"{reason}; waiver: {OUSTER_CLIP_WAIVERS[(clip, unit)]}"
            statuses[unit] = status
            jj = j or {}
            unit_lines.append(
                "\t".join(
                    [clip, batch, unit, status, reason, f"{injected:g}", f"{-injected:g}" if injected else "",
                     _fmt(res.get("speed_m_s")), str(res.get("candidates", 0)), str(res.get("picked", 0)),
                     str((u or {}).get("tried", 0)), str((u or {}).get("instants", 0)), _fmt(jj.get("best_delta_ms")),
                     _fmt(jj.get("residual_m")), _fmt(jj.get("contrast")), _fmt(jj.get("r0")), _fmt(jj.get("r_m100")),
                     _fmt(jj.get("r_p100"))]
                    + ([f"{v:.4f}" for v in u["curve"]] if u and u.get("curve") else [])
                )
            )  # fmt: skip
        failing = [u for u, s in statuses.items() if s == "FAIL"]
        unmeasured = [u for u, s in statuses.items() if s == "NOT_MEASURED"]
        verdict = "FAIL" if failing else ("NOT_MEASURED" if unmeasured else "PASS")
        verdicts[clip] = verdict
        failed |= verdict != "PASS"
        instants = ",".join(
            f"{u[len('lidar_ouster_') :]}={((res.get('units') or {}).get(u) or {}).get('instants', 0)}" for u in wanted
        )
        clip_lines.append(
            f"{clip}\t{batch}\t{verdict}\t{','.join(failing)}\t{','.join(unmeasured)}\t{instants}\t{'; '.join(notes)}"
        )

    summary = ["unit\tbatch\tclips\tclips_measured\tclip_fails\tinstants\tbest_delta_ms\tresidual_m\tcontrast\tr0\t"
               "r_m100\tstatus\tnote"]  # fmt: skip
    clips_per_batch: Dict[str, int] = defaultdict(int)
    for r in results:
        clips_per_batch[_batch_of(str(r["clip"]), r)] += 1
    batches = sorted(clips_per_batch, key=lambda b: (not b.isdigit(), int(b) if b.isdigit() else 0, b))
    for unit in wanted:
        for batch in batches:
            items = cells.get((unit, batch), [])
            n_clips = clips_per_batch[batch]
            if not items:
                waiver = OUSTER_BATCH_WAIVERS.get((unit, int(batch))) if batch.isdigit() else None
                status = "WAIVED" if waiver else "FAIL"
                note = "not measured" + (f"; waiver: {waiver}" if waiver else "")
                failed |= not waiver
                summary.append(f"{unit}\t{batch}\t{n_clips}\t0\t0\t0\tna\tna\tna\tna\tna\t{status}\t{note}")
                continue
            weights = np.asarray([w for _, _, w, _ in items], dtype=np.float64)
            curve = (np.asarray([c for _, c, _, _ in items]) * weights[:, None]).sum(axis=0) / weights.sum()
            j = judge_ouster_curve(curve.tolist())
            ok = batch_cell_passes(j)
            failed |= not ok
            clip_fails = sum(1 for *_, s in items if s == "FAIL")
            summary.append(
                f"{unit}\t{batch}\t{n_clips}\t{len(items)}\t{clip_fails}\t{int(weights.sum())}\t{j['best_delta_ms']}\t"
                f"{_fmt(j['residual_m'])}\t{_fmt(j['contrast'])}\t{_fmt(j['r0'])}\t{_fmt(j['r_m100'])}\t"
                f"{'PASS' if ok else 'FAIL'}\t"
            )
    return {
        "units": unit_lines,
        "clips": clip_lines,
        "summary": summary,
        "instants": instant_lines,
        "verdicts": verdicts,
        "failed": failed,
    }


def _parse_inject(values: Sequence[str]) -> Dict[str, float]:
    """``UNIT=MS`` (UNIT with or without the ``lidar_ouster_`` prefix) -> {lidar id: ms}"""
    out: Dict[str, float] = {}
    for value in values:
        unit, _, ms = value.partition("=")
        if not ms:
            raise click.BadParameter(f"{value!r}: expected UNIT=MS, e.g. sideward_left=-100")
        unit = unit if unit.startswith("lidar_ouster_") else f"lidar_ouster_{unit}"
        if unit not in OUSTER3:
            raise click.BadParameter(f"{value!r}: unknown Ouster unit (one of {', '.join(OUSTER3)})")
        out[unit] = float(ms)
    return out


@cli.command(name="truckdrive-timing-check")
@click.argument("paths", nargs=-1)
@click.option("--sequence-list", type=str, default=None, help="Clip ids to check below each root PATH")
@click.option("--out-tsv", type=str, default=None)
@click.option(
    "--mode",
    type=click.Choice(["aeva", "ouster"]),
    default="aeva",
    show_default=True,
    help="aeva: Aeva snapshot timing and box time (TD-R12/13); ouster: Ouster per-point time base, per clip (R2-M3)",
)
@click.option(
    "--scenes-per-batch",
    type=int,
    default=0,
    show_default=True,
    help="ouster mode: only the N fastest clips per batch (0: every clip)",
)
@click.option("--workers", type=int, default=1, show_default=True, help="ouster mode: clips in parallel")
@click.option(
    "--ouster-frames",
    type=int,
    default=OUSTER_FRAMES,
    show_default=True,
    help="ouster mode: instants per clip, evenly spaced over the Aeva frames at >= --min-speed (0: all)",
)
@click.option(
    "--min-speed",
    type=float,
    default=OUSTER_MIN_SPEED_M_S,
    show_default=True,
    help="ouster mode: rig speed [m/s] of the instants",
)
@click.option(
    "--inject-shift-ms",
    "inject",
    multiple=True,
    help="ouster mode, positive control: UNIT=MS adds MS to the unit's per-point times before the check (repeatable)",
)
@click.option("--unit", "units", multiple=True, help="ouster mode: check only these Ouster units (repeatable)")
@click.option(
    "--instants-us",
    type=str,
    default=None,
    help="ouster mode: comma-separated times [us]; the Aeva frames nearest them are the instants (no speed filter)",
)
@click.option(
    "--raw-root",
    type=str,
    default=None,
    help="ouster mode: raw TruckDrive root (scene folders); also drop the returns inside the labelled ego cab / "
    "trailer boxes of the annotation file nearest each instant, so a trailer swung out in a turn is not scored",
)
def truckdrive_timing_check(
    paths, sequence_list, out_tsv, mode, scenes_per_batch, workers, ouster_frames, min_speed, inject, units,
    instants_us, raw_root,
) -> None:  # fmt: skip
    """Aeva snapshot timing and label time, or the Ouster time base per clip, of converted clips."""
    logging.basicConfig(level=logging.WARNING)
    metas: List[str] = []
    ids = read_sequence_list(sequence_list) if sequence_list else None
    for p in paths:
        path = UPath(p)
        if path.name.endswith(".json"):
            metas.append(str(path))
        elif ids is not None:
            metas += [str(path / s / f"{s}.json") for s in ids if (path / s / f"{s}.json").exists()]
            missing = [s for s in ids if not (path / s / f"{s}.json").exists()]
            if missing:
                click.echo(f"WARNING: {len(missing)} listed clips missing below {path}: {', '.join(missing)}", err=True)
        elif (path / f"{path.name}.json").exists():
            metas.append(str(path / f"{path.name}.json"))
        else:
            metas += [str(c / f"{c.name}.json") for c in sorted(path.iterdir()) if (c / f"{c.name}.json").exists()]
    if mode == "ouster":
        unit_ids = [u if u.startswith("lidar_ouster_") else f"lidar_ouster_{u}" for u in units]
        report = ouster_check(
            metas,
            scenes_per_batch,
            max(workers, 1),
            ouster_frames,
            inject_ms=_parse_inject(inject),
            units=unit_ids or None,
            instants_us=[int(v) for v in instants_us.split(",") if v.strip()] if instants_us else None,
            min_speed_m_s=min_speed,
            raw_root=raw_root,
        )
        click.echo("\n".join(report["summary"]))
        click.echo("\n".join(report["clips"]))
        if out_tsv:
            UPath(out_tsv).write_text("\n".join(report["units"]) + "\n")
            for key in ("clips", "summary", "instants"):
                UPath(f"{out_tsv}.{key}.tsv").write_text("\n".join(report[key]) + "\n")
        counts: Dict[str, int] = defaultdict(int)
        for v in report["verdicts"].values():
            counts[v] += 1
        click.echo(f"clips: {dict(counts)}; {'FAILED (fail closed)' if report['failed'] else 'all PASS'}")
        if report["failed"]:
            raise SystemExit(1)
        return
    rows = [check_clip(m) for m in metas]
    columns = list(rows[0]) if rows else []
    lines = ["\t".join(columns)] + ["\t".join(_fmt(r[c]) for c in columns) for r in rows]
    by_batch: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_batch[r["batch"]].append(r)
    for batch, clips in sorted(by_batch.items(), key=lambda kv: str(kv[0])):

        def m(key: str) -> Optional[float]:
            values = [c[key] for c in clips if c[key] is not None]
            return float(np.median(values)) if values else None

        slope, thick, spread, eps = (
            m("slope_m_s_median"),
            m("thickness_m_median"),
            m("plate_spread_m_median"),
            m("eps_ms_median"),
        )
        r12 = slope is not None and thick is not None and abs(slope) <= SLOPE_MAX_M_S and thick <= THICKNESS_MAX_M
        r13 = eps is not None and abs(eps) <= EPS_MAX_MS
        click.echo(
            f"batch {batch}: {len(clips)} clips, slope {_fmt(slope)} m/s, thickness {_fmt(thick)} m, spread "
            f"{_fmt(spread)} m, eps {_fmt(eps)} ms -> TD-R12 {'PASS' if r12 else 'FAIL'}, TD-R13 "
            f"{'PASS' if r13 else 'FAIL'}"
        )
    if out_tsv:
        UPath(out_tsv).write_text("\n".join(lines) + "\n")
    else:
        click.echo("\n".join(lines))
