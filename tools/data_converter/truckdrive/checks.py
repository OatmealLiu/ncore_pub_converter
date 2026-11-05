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

``--mode ouster`` checks the Ouster per-point time base instead (M3 c): per clip and Ouster unit, Ouster returns on
vertical surfaces facing along track (poles, sign plates; not road, not inside vehicle boxes) are placed in the world
with their per-point time shifted by delta (-200 ... +100 ms) and matched point-to-plane against the Aeva snapshot
cloud of the same instant (the Aeva clouds are snapshots at the file timestamp, TD-R12). Per unit and batch the
``--scenes-per-batch`` fastest clips above 10 m/s are combined: PASS when the best delta in -150 ... +50 ms lies within
+-10 ms of 0 and its residual is at least 20 % below the residual at best +- 50 ms.

    bazel run //tools/data_converter/truckdrive -- --output-dir CHK truckdrive-timing-check OLD_ROOT \\
        --sequence-list $PWD/tools/data_converter/truckdrive/ego_labelled_scenes.txt --out-tsv CHK/timing.tsv
    bazel run //tools/data_converter/truckdrive -- --output-dir CHK truckdrive-timing-check OLD_ROOT --mode ouster \\
        --sequence-list $PWD/tools/data_converter/truckdrive/ego_labelled_scenes.txt --out-tsv CHK/ouster.tsv --workers 8
"""

from __future__ import annotations

import logging

from collections import defaultdict
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import click
import numpy as np

from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import is_within_3d_bboxes, transform_bbox
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import LidarSensorComponent, PosesComponent, SequenceComponentGroupsReader
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import read_sequence_list
from tools.data_converter.truckdrive.utils import BOX_TIME_LAG_US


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

# Ouster time-base check (M3 c)
OUSTER_DELTAS_MS = tuple(range(-200, 101, 10))  # scanned shifts of the Ouster per-point times
OUSTER_SEARCH_MS = (-150, 50)  # the best shift is searched in this range
OUSTER_PASS_DELTA_MS = 10.0
OUSTER_PASS_CONTRAST = 0.8  # residual(best) <= 0.8 x residual(best +- 50 ms)
OUSTER_CONTRAST_MS = 50
OUSTER_FRAMES = 6  # Aeva instants per clip (moving at >= MIN_SPEED_M_S, evenly spaced)
OUSTER_RANGE_M = (5.0, 60.0)
OUSTER_MAX_POINTS = 4000  # vertical-surface points per unit and instant
OUSTER_NEIGHBOURS = 8
OUSTER_MATCH_M = 1.0  # Aeva neighbours farther than this: no plane
OUSTER_RESIDUAL_CAP_M = 0.5  # unmatched / larger residuals count as this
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


def clip_speed(meta_path: str) -> float:
    """Median rig speed of a clip over 100 ms baselines [m/s]"""
    T, ts = _rig_trajectory(SequenceComponentGroupsReader([UPath(meta_path)]))
    if len(ts) < 2:
        return 0.0
    grid = np.arange(int(ts[0]), int(ts[-1]), 100_000)
    xyz = np.stack([np.interp(grid, ts, T[:, i, 3]) for i in range(3)], axis=1)
    return float(np.median(np.linalg.norm(np.diff(xyz, axis=0), axis=1) / 0.1)) if len(grid) > 1 else 0.0


def _plane_residuals(tree: KDTree, ref: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Point-to-plane distance of ``pts`` to the plane of their ``OUSTER_NEIGHBOURS`` nearest ``ref`` points, capped
    at OUSTER_RESIDUAL_CAP_M (also for points without neighbours within OUSTER_MATCH_M)"""
    d, idx = tree.query(pts, k=OUSTER_NEIGHBOURS)
    out = np.full(len(pts), OUSTER_RESIDUAL_CAP_M)
    ok = d[:, -1] < OUSTER_MATCH_M
    if ok.any():
        nb = ref[idx[ok]]
        c = nb.mean(axis=1)
        normal = np.linalg.svd(nb - c[:, None], full_matrices=False)[2][:, -1]
        out[ok] = np.minimum(np.abs(np.einsum("ij,ij->i", pts[ok] - c, normal)), OUSTER_RESIDUAL_CAP_M)
    return out


def ouster_clip_curves(meta_path: str, n_frames: int = OUSTER_FRAMES) -> Dict[str, Any]:
    """Per Ouster unit of a clip: mean capped point-to-plane residual against the Aeva snapshot clouds for each shift
    in OUSTER_DELTAS_MS, over up to ``n_frames`` moving instants"""
    reader = SequenceComponentGroupsReader([UPath(meta_path)])
    loader = SequenceLoaderV4(reader, "default")
    meta = dict(loader.generic_meta_data)
    out: Dict[str, Any] = {"clip": loader.sequence_id, "batch": meta.get("truckdrive_batch"), "units": {}}
    ousters = [lid for lid in loader.lidar_ids if lid.startswith("lidar_ouster_")]
    aeva = [lid for lid in loader.lidar_ids if lid.startswith("lidar_aeva_")]
    if not ousters or not aeva:
        return out
    T_rig, rig_ts = _rig_trajectory(reader)
    lo, hi = int(rig_ts[0]) + 250_000, int(rig_ts[-1]) - 150_000

    def speed_at(t: int) -> Tuple[float, np.ndarray]:
        a, b = max(t - 50_000, int(rig_ts[0])), min(t + 50_000, int(rig_ts[-1]))
        p = np.stack([[np.interp(x, rig_ts, T_rig[:, i, 3]) for i in range(3)] for x in (a, b)])
        v = (p[1] - p[0]) / max((b - a) / 1e6, 1e-6)
        return float(np.linalg.norm(v)), v / max(float(np.linalg.norm(v)), 1e-9)

    sensors = {lid: loader.get_lidar_sensor(lid) for lid in aeva + ousters}
    ends = {lid: s.frames_timestamps_us[:, 1].astype(np.int64) for lid, s in sensors.items()}
    ref = max(aeva, key=lambda lid: len(ends[lid]))
    candidates = [int(t) for t in ends[ref] if lo <= t <= hi and speed_at(int(t))[0] >= MIN_SPEED_M_S]
    if not candidates:
        return out
    picked = [candidates[i] for i in np.unique(np.linspace(0, len(candidates) - 1, n_frames).astype(int))]

    # vehicle boxes in the world at their label times (moving objects must not drive the match)
    observations = [o for o in loader.get_cuboid_track_observations() if o.class_id not in STATIC_BOX_CLASSES]
    box_ts = np.array(sorted({int(o.timestamp_us) for o in observations}), dtype=np.int64)

    def vehicle_boxes(t: int) -> Optional[np.ndarray]:
        if not len(box_ts):
            return None
        tb = int(box_ts[np.argmin(np.abs(box_ts - t))])
        if abs(tb - t) > 200_000:
            return None
        boxes = []
        for o in observations:
            if int(o.timestamp_us) != tb:
                continue
            w = o.transform("world", o.reference_frame_timestamp_us, loader.pose_graph)
            box = w.bbox3.to_array().astype(np.float64)
            box[3:6] += (3.0, 1.0, 1.0)
            boxes.append(transform_bbox(box, np.eye(4)))
        return np.stack(boxes) if boxes else None

    def world(lid: str, local: np.ndarray, t_us: np.ndarray) -> np.ndarray:
        t = np.clip(t_us, int(rig_ts[0]), int(rig_ts[-1]))
        uniq, inverse = np.unique(t, return_inverse=True)
        T = np.asarray(loader.pose_graph.evaluate_poses(lid, "world", uniq.astype(np.uint64)), np.float64)
        T = T.reshape(-1, 4, 4)[inverse]
        return np.einsum("nij,nj->ni", T[:, :3, :3], local) + T[:, :3, 3]

    sums: Dict[str, np.ndarray] = {u: np.zeros(len(OUSTER_DELTAS_MS)) for u in ousters}
    counts: Dict[str, int] = {u: 0 for u in ousters}
    speeds: List[float] = []
    rng = np.random.default_rng(0)
    for t_a in picked:
        speed, vhat = speed_at(t_a)
        clouds = []
        for lid in aeva:
            i = np.flatnonzero(ends[lid] == t_a)
            if not len(i):
                continue
            s = sensors[lid]
            d = np.asarray(s.get_frame_ray_bundle_direction(int(i[0])), np.float64)
            r = np.asarray(s.get_frame_ray_bundle_return_distance_m(int(i[0]), 0), np.float64)
            keep = (r > 3.0) & (r < 80.0)
            T = np.asarray(loader.pose_graph.evaluate_poses(lid, "world", np.array(t_a, dtype=np.uint64)), np.float64)
            clouds.append((d[keep] * r[keep, None]) @ T.reshape(4, 4)[:3, :3].T + T.reshape(4, 4)[:3, 3])
        if not clouds:
            continue
        A = np.concatenate(clouds)
        tree = KDTree(A)
        boxes = vehicle_boxes(t_a)
        speeds.append(speed)
        for lid in ousters:
            j = int(np.argmin(np.abs(ends[lid] - t_a)))
            f0, f1 = (int(x) for x in sensors[lid].frames_timestamps_us[j])
            if not (f0 - 20_000 <= t_a <= f1 + 20_000):
                continue
            s = sensors[lid]
            d = np.asarray(s.get_frame_ray_bundle_direction(j), np.float64)
            r = np.asarray(s.get_frame_ray_bundle_return_distance_m(j, 0), np.float64)
            t_pt = np.asarray(s.get_frame_ray_bundle_timestamp_us(j), np.int64)
            keep = (r > OUSTER_RANGE_M[0]) & (r < OUSTER_RANGE_M[1])
            local, t_pt = d[keep] * r[keep, None], t_pt[keep]
            W0 = world(lid, local, t_pt)
            # vertical surfaces facing along track, by the Aeva neighbourhood at delta 0, outside vehicle boxes
            dist, idx = tree.query(W0, k=OUSTER_NEIGHBOURS)
            ok = dist[:, -1] < OUSTER_MATCH_M
            sel = np.flatnonzero(ok)
            if len(sel):
                nb = A[idx[sel]]
                sv = np.linalg.svd(nb - nb.mean(axis=1)[:, None], full_matrices=False)
                normal = sv[2][:, -1]
                planar = sv[1][:, -1] < 0.15 * np.maximum(sv[1][:, 0], 1e-9)
                facing = (np.abs(normal[:, 2]) < 0.3) & (np.abs(normal @ vhat) > 0.5)
                sel = sel[planar & facing]
            if len(sel) and boxes is not None:
                sel = sel[~is_within_3d_bboxes(W0[sel], boxes).any(axis=1)]
            if len(sel) < 50:
                continue
            if len(sel) > OUSTER_MAX_POINTS:
                sel = np.sort(rng.choice(sel, OUSTER_MAX_POINTS, replace=False))
            for k, delta in enumerate(OUSTER_DELTAS_MS):
                Wd = world(lid, local[sel], t_pt[sel] + delta * 1000)
                sums[lid][k] += float(_plane_residuals(tree, A, Wd).mean())
            counts[lid] += 1
    out["speed_m_s"] = float(np.median(speeds)) if speeds else None
    for lid in ousters:
        if counts[lid]:
            out["units"][lid] = {"frames": counts[lid], "curve": (sums[lid] / counts[lid]).tolist()}
    return out


def judge_ouster_curve(curve: Sequence[float]) -> Dict[str, Any]:
    """Best shift in OUSTER_SEARCH_MS and its contrast against best +- 50 ms"""
    deltas = np.asarray(OUSTER_DELTAS_MS)
    c = np.asarray(curve, dtype=np.float64)
    search = (deltas >= OUSTER_SEARCH_MS[0]) & (deltas <= OUSTER_SEARCH_MS[1])
    k = int(np.flatnonzero(search)[np.argmin(c[search])])
    best = int(deltas[k])
    around = [c[i] for i, d in enumerate(deltas) if d in (best - OUSTER_CONTRAST_MS, best + OUSTER_CONTRAST_MS)]
    contrast = float(c[k] / min(around)) if around else None
    passed = abs(best) <= OUSTER_PASS_DELTA_MS and contrast is not None and contrast <= OUSTER_PASS_CONTRAST
    return {"best_delta_ms": best, "residual_m": float(c[k]), "contrast": contrast, "pass": passed}


def _fmt(v: Any) -> str:
    return "na" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def ouster_check(
    metas: List[str], scenes_per_batch: int, workers: int, n_frames: int = OUSTER_FRAMES
) -> Tuple[List[str], List[str]]:
    """Ouster time-base check of the ``scenes_per_batch`` fastest clips per batch: (per clip-unit TSV lines, per
    unit-batch summary lines)"""
    with Pool(workers) as pool:
        speeds = pool.map(clip_speed, metas)
    by_batch: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    for m, v in zip(metas, speeds):
        scene = UPath(m).parent.name
        batch = scene.split("_")[1] if scene.count("_") >= 2 else "?"
        if v >= MIN_SPEED_M_S:
            by_batch[batch].append((v, m))
    chosen = [m for clips in by_batch.values() for _, m in sorted(clips, reverse=True)[:scenes_per_batch]]
    with Pool(workers) as pool:
        results = pool.starmap(ouster_clip_curves, [(m, n_frames) for m in chosen])
    deltas = list(OUSTER_DELTAS_MS)
    lines = ["clip\tbatch\tunit\tspeed_m_s\tframes\tbest_delta_ms\tresidual_m\tcontrast\tpass\t"
             + "\t".join(f"r{d:+d}" for d in deltas)]  # fmt: skip
    # per unit and batch: the instant-weighted mean curve (a clip with 15 usable instants outweighs one with 1)
    combined: Dict[Tuple[str, str], List[Tuple[List[float], int]]] = defaultdict(list)
    for r in results:
        for unit, u in r["units"].items():
            j = judge_ouster_curve(u["curve"])
            combined[(unit, str(r["batch"]))].append((u["curve"], int(u["frames"])))
            lines.append(
                "\t".join(
                    [r["clip"], str(r["batch"]), unit, _fmt(r.get("speed_m_s")), str(u["frames"]),
                     str(j["best_delta_ms"]), _fmt(j["residual_m"]), _fmt(j["contrast"]), str(j["pass"])]
                    + [f"{v:.4f}" for v in u["curve"]]
                )
            )  # fmt: skip
    summary = ["unit\tbatch\tclips\tinstants\tbest_delta_ms\tresidual_m\tcontrast\tpass"]
    for (unit, batch), items in sorted(
        combined.items(), key=lambda kv: (kv[0][0], int(kv[0][1]) if kv[0][1].isdigit() else 0)
    ):
        weights = np.asarray([w for _, w in items], dtype=np.float64)
        curve = (np.asarray([c for c, _ in items]) * weights[:, None]).sum(axis=0) / weights.sum()
        j = judge_ouster_curve(curve.tolist())
        summary.append(
            f"{unit}\t{batch}\t{len(items)}\t{int(weights.sum())}\t{j['best_delta_ms']}\t{_fmt(j['residual_m'])}\t"
            f"{_fmt(j['contrast'])}\t{'PASS' if j['pass'] else 'FAIL'}"
        )
    batches = sorted({b for b in by_batch})
    for b in sorted({s.split("_")[1] for s in (UPath(m).parent.name for m in metas)} - set(batches)):
        summary.append(f"*\t{b}\t0\tna\tna\tna\tno clip at >= {MIN_SPEED_M_S:.0f} m/s")
    return lines, summary


@cli.command(name="truckdrive-timing-check")
@click.argument("paths", nargs=-1)
@click.option("--sequence-list", type=str, default=None, help="Clip ids to check below each root PATH")
@click.option("--out-tsv", type=str, default=None)
@click.option(
    "--mode",
    type=click.Choice(["aeva", "ouster"]),
    default="aeva",
    show_default=True,
    help="aeva: Aeva snapshot timing and box time (TD-R12/13); ouster: Ouster per-point time base (M3 c)",
)
@click.option("--scenes-per-batch", type=int, default=3, show_default=True, help="ouster mode: fastest clips per batch")
@click.option("--workers", type=int, default=1, show_default=True, help="ouster mode: clips in parallel")
@click.option(
    "--ouster-frames", type=int, default=OUSTER_FRAMES, show_default=True, help="ouster mode: instants per clip"
)
def truckdrive_timing_check(paths, sequence_list, out_tsv, mode, scenes_per_batch, workers, ouster_frames) -> None:
    """Aeva snapshot timing and label time, or the Ouster time base, per clip and per batch (converted clips)."""
    logging.basicConfig(level=logging.WARNING)
    metas: List[str] = []
    ids = read_sequence_list(sequence_list) if sequence_list else None
    for p in paths:
        path = UPath(p)
        if path.name.endswith(".json"):
            metas.append(str(path))
        elif ids is not None:
            metas += [str(path / s / f"{s}.json") for s in ids if (path / s / f"{s}.json").exists()]
        elif (path / f"{path.name}.json").exists():
            metas.append(str(path / f"{path.name}.json"))
        else:
            metas += [str(c / f"{c.name}.json") for c in sorted(path.iterdir()) if (c / f"{c.name}.json").exists()]
    if mode == "ouster":
        lines, summary = ouster_check(metas, scenes_per_batch, max(workers, 1), ouster_frames)
        click.echo("\n".join(summary))
        if out_tsv:
            UPath(out_tsv).write_text("\n".join(lines) + "\n")
            UPath(out_tsv + ".summary.tsv").write_text("\n".join(summary) + "\n")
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
