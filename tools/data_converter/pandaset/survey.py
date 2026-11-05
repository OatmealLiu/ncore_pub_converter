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

"""Read-only survey of raw PandaSet sequences: what the converter's camera, cuboid-time and PandarGT defaults rest on.

Writes into ``--out-dir``:

- ``camera_frames.tsv`` (sequence, camera): repeats, timestamp collisions, out-of-order distinct frames, the trigger
  model, ``sweep - index`` histogram, pose spread inside identical images, grayscale difference of distinct images
  sharing a timestamp; the camera hypothesis (``R`` copies, ``C`` stray copy, ``S`` stale timestamps, ``mixed``,
  ``none`` without repeats).
- ``cuboid_timing.tsv`` (sequence): moving sibling pairs (one object labelled once per LiDAR) with their
  along-velocity displacement GT - Pandar64 against speed x (GT capture - Pandar64 capture) and its slope
  (1 = boxes at capture time, 0 = at one common time); PandarGT-only boxes; uuids switching between the two boxes;
  capture - ``t_L`` distribution.
- ``lidar_front.tsv`` (sequence): frames the converter's window rule skips and whether they are copies of the
  previous sweep; sweep gaps > 150 ms.
- ``road_semseg.tsv`` (sequences with semseg): plane ``z = c + a x + b y`` fitted to Pandar64 road / marking returns
  3-15 m from the source rig origin, every ``--frame-stride``-th frame; with ``--com-road-json`` (a
  ``measure_rig_origin`` JSON of the old, source-frame conversions) the difference to COM's road height.
- ``summary.json``: the decision rules (camera hypotheses, ``--camera-image-compare``, copies found, the
  ``--cuboid-time`` default, PandarGT skips, semseg vs COM road).

    bazel run //tools/data_converter/pandaset:survey -- --root-dir <RAW>/pandaset --out-dir <OUT>/pandaset_survey \\
        [--sequence-list $PWD/tools/data_converter/pandaset/valid_scenes.txt] [--frame-stride 4] [--workers 8] \\
        [--com-road-json <measure_rig_origin JSON>]
"""

from __future__ import annotations

import io
import json
import logging

from collections import Counter
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Sequence, Tuple

import click
import numpy as np
import pandas as pd

from PIL import Image
from upath import UPath

from tools.data_converter.pandaset.utils import (
    CAMERA_MAP,
    T_POSE_RIG,
    cuboid_capture_times_us,
    estimate_trigger_model,
    list_sequences,
    pandargt_rows_fingerprint,
    pose_from_json,
    read_camera_frames,
    read_json,
    read_pickle_gz,
    seconds_to_us,
)


# Sequences named in the summary (054: sparse cameras; the others: camera_back repeats)
LISTED_SEQUENCES = ("054", "052", "058", "062", "139")
MOVING_SIBLING_M_S = 3.0  # sibling pairs used for the cuboid-time slope
MOVING_M_S = 1.0  # "moving" PandarGT-only boxes
NEAR_M = 60.0
REENCODED_MAX_MAD = 0.5  # grayscale mean absolute difference below which two JPEGs are one image
GRAY_PAIRS_MAX = 20  # equal-timestamp pairs compared by pixels per camera
SEMSEG_ROAD_CLASSES = (7, 8, 9, 10)  # road, lane line, stop line, other marking
SEMSEG_RING_M = (3.0, 15.0)
SEQUENCE_INTERVAL_MARGIN_US = 150_000  # as the converter
GAP_US = 150_000
CUBOID_RULE_MIN_PAIRS = 30
CUBOID_RULE_CAPTURE = (0.7, 1.3)
ROAD_RULE_MAX_DIFF_M = 0.05


# ---------------------------------------------------------------------------------------------------------------------
# (a) Cameras
# ---------------------------------------------------------------------------------------------------------------------


def _gray(path: UPath) -> np.ndarray:
    with path.open("rb") as f:
        return np.asarray(Image.open(io.BytesIO(f.read())).convert("L"), dtype=np.float32)


def _rotation_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    c = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def camera_hypothesis(n: int, distinct_md5: int, distinct_ts: int, collisions: int, out_of_order: int, multi: int):
    """R: repeats are copies; C: a stray copy ahead of its own frames; S: distinct images with stale timestamps"""
    if distinct_md5 == n and distinct_ts == n:
        return "none"
    if collisions == 0 and out_of_order == 0 and multi == 0:
        return "R"
    if collisions == 0 and out_of_order > 0 and multi == 0:
        return "C"
    if collisions > 0 and out_of_order == 0 and multi == 0:
        return "S"
    return "mixed"


def survey_camera(seq_dir: UPath, camera_id: str, t_L: np.ndarray) -> Dict[str, Any]:
    cam_dir = seq_dir / "camera" / CAMERA_MAP[camera_id]
    frames = read_camera_frames(seq_dir, CAMERA_MAP[camera_id], len(t_L))
    n = len(frames)
    ts = np.array([f.timestamp_us for f in frames], dtype=np.int64)
    groups: Dict[str, List[int]] = {}
    for f in frames:
        groups.setdefault(f.md5, []).append(f.source_index)
    by_ts: Dict[int, set] = {}
    for f in frames:
        by_ts.setdefault(f.timestamp_us, set()).add(f.md5)

    runs = int(np.sum((np.diff(ts) == 0) & np.r_[True, np.diff(ts)[:-1] != 0])) if n > 1 else 0
    collisions = sum(len(m) > 1 for m in by_ts.values())
    multi_ts = sum(len({frames[i].timestamp_us for i in idx}) > 1 for idx in groups.values())
    distinct_order = sorted(groups.values(), key=lambda idx: idx[0])  # distinct images by first index
    distinct_ts = [frames[idx[0]].timestamp_us for idx in distinct_order]
    out_of_order = int(np.sum(np.diff(np.array(distinct_ts, dtype=np.int64)) <= 0)) if len(distinct_ts) > 1 else 0

    trigger = estimate_trigger_model(ts.tolist(), t_L)
    hist = Counter(trigger.sweep_of(int(t), t_L) - i for i, t in enumerate(ts.tolist())) if trigger.ok else Counter()

    pose_m, pose_deg = 0.0, 0.0
    for idx in groups.values():
        T0 = frames[idx[0]].T_world_camera
        for i in idx[1:]:
            T = frames[i].T_world_camera
            pose_m = max(pose_m, float(np.linalg.norm(T[:3, 3] - T0[:3, 3])))
            pose_deg = max(pose_deg, _rotation_deg(T0[:3, :3], T[:3, :3]))

    mads: List[float] = []
    for t, md5s in by_ts.items():
        if len(md5s) < 2 or len(mads) >= GRAY_PAIRS_MAX:
            continue
        a, b = sorted(md5s)[:2]
        ia, ib = groups[a][0], groups[b][0]
        mads.append(float(np.abs(_gray(cam_dir / f"{ia:02d}.jpg") - _gray(cam_dir / f"{ib:02d}.jpg")).mean()))

    return {
        "camera": camera_id,
        "source_frames": n,
        "distinct_md5": len(groups),
        "distinct_timestamps": len(by_ts),
        "equal_timestamp_runs": runs,
        "collisions": collisions,
        "out_of_order_distinct": out_of_order,
        "md5_groups_with_several_timestamps": multi_ts,
        "trigger_ok": trigger.ok,
        "trigger_offset_us": trigger.offset_us,
        "trigger_on_grid_share": round(trigger.on_grid_share, 4),
        "trigger_residual_max_us": trigger.residual_max_us,
        "sweep_minus_index": json.dumps({str(k): v for k, v in sorted(hist.items())}),
        "md5_group_pose_diff_max_m": round(pose_m, 4),
        "md5_group_pose_diff_max_deg": round(pose_deg, 4),
        "collision_gray_mad_min": round(min(mads), 3) if mads else None,
        "collision_gray_mad_median": round(float(np.median(mads)), 3) if mads else None,
        "reencoded_pairs": sum(m < REENCODED_MAX_MAD for m in mads),
        "copies": n - len(groups),
        "hypothesis": camera_hypothesis(n, len(groups), len(by_ts), collisions, out_of_order, multi_ts),
    }


# ---------------------------------------------------------------------------------------------------------------------
# (b) Cuboid timing, (c) PandarGT windows, (d) semseg road plane
# ---------------------------------------------------------------------------------------------------------------------


def _track_velocities(cuboids: Dict[int, pd.DataFrame], t_L: np.ndarray) -> Dict[Tuple[str, int], np.ndarray]:
    """(uuid, frame) -> world xy velocity from the neighbouring frames' box centres (central difference)"""
    centres: Dict[str, Dict[int, np.ndarray]] = {}
    for k, df in cuboids.items():
        for uuid, x, y in zip(df["uuid"], df["position.x"], df["position.y"]):
            centres.setdefault(str(uuid), {})[k] = np.array([x, y], dtype=np.float64)
    out: Dict[Tuple[str, int], np.ndarray] = {}
    for uuid, track in centres.items():
        for k in track:
            a, b = (k - 1 if k - 1 in track else k), (k + 1 if k + 1 in track else k)
            if a != b:
                out[(uuid, k)] = (track[b] - track[a]) / ((t_L[b] - t_L[a]) * 1e-6)
    return out


def _fit_plane(xyz: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Robust plane z = c + a x + b y (least squares, three rounds of 3-MAD trimming): (c, a, b)"""
    p = xyz
    coef = None
    for _ in range(4):
        if len(p) < 50:
            return None
        A = np.c_[np.ones(len(p)), p[:, 0], p[:, 1]]
        coef, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
        res = p[:, 2] - A @ coef
        mad = float(np.median(np.abs(res - np.median(res)))) + 1e-6
        p = p[np.abs(res) <= 3.0 * 1.4826 * mad]
    return None if coef is None else (float(coef[0]), float(coef[1]), float(coef[2]))


def pair_regression(pairs: Sequence[Tuple[float, float]]) -> Dict[str, Optional[float]]:
    """Slope (with intercept; the rule's value), intercept and through-origin slope of displacement on speed x dt"""
    if len(pairs) < 3:
        return {"slope": None, "intercept_m": None, "slope_through_origin": None, "corr": None}
    x = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs])
    if float(np.var(x)) == 0.0:
        return {"slope": None, "intercept_m": None, "slope_through_origin": None, "corr": None}
    slope, intercept = np.polyfit(x, y, 1)
    return {
        "slope": round(float(slope), 3),
        "intercept_m": round(float(intercept), 3),
        "slope_through_origin": round(float(x @ y / (x @ x)), 3),
        "corr": round(float(np.corrcoef(x, y)[0, 1]), 3),
    }


def survey_sequence(job: Tuple[str, str, int, Optional[float]]) -> Dict[str, Any]:
    root_dir, sequence_id, frame_stride, com_road_z = job
    seq_dir = UPath(root_dir) / sequence_id
    t_L = seconds_to_us(read_json(seq_dir / "lidar" / "timestamps.json")).astype(np.int64)
    T_world_pose = np.stack([pose_from_json(e) for e in read_json(seq_dir / "lidar" / "poses.json")])
    T_world_rig = T_world_pose @ T_POSE_RIG
    n = len(t_L)
    result: Dict[str, Any] = {"sequence": sequence_id, "cameras": [], "error": None}
    try:
        for camera_id in CAMERA_MAP:
            result["cameras"].append({"sequence": sequence_id, **survey_camera(seq_dir, camera_id, t_L)})
    except (ValueError, FileNotFoundError) as e:
        result["error"] = f"cameras: {e}"

    semseg_dir = seq_dir / "annotations" / "semseg"
    has_semseg = (semseg_dir / "classes.json").exists()
    cuboids: Dict[int, pd.DataFrame] = {}
    pairs: List[Tuple[float, float]] = []  # (speed x (t_GT - t_P64), along-velocity displacement GT - P64)
    deltas_ms: List[float] = []
    gt_only = {"all": 0, "moving": 0, "near": 0}
    gt_alone: Dict[str, set] = {}
    gt_paired: Dict[str, set] = {}
    skipped: List[Dict[str, Any]] = []
    gaps: List[float] = []
    road_c: List[float] = []
    prev_window: Optional[Tuple[int, int]] = None
    prev_fp: Optional[Tuple[int, str]] = None
    interval = (int(t_L[0]) - SEQUENCE_INTERVAL_MARGIN_US, int(t_L[-1]) + SEQUENCE_INTERVAL_MARGIN_US)

    for k in range(n):
        path = seq_dir / "annotations" / "cuboids" / f"{k:02d}.pkl.gz"
        if path.exists():
            cuboids[k] = read_pickle_gz(path)
    velocities = _track_velocities(cuboids, t_L)

    for k in range(n):
        lidar = read_pickle_gz(seq_dir / "lidar" / f"{k:02d}.pkl.gz")
        # (c) PandarGT window rule (as the converter, without its minimum-range filter)
        gt = lidar[lidar["d"] == 1]
        if len(gt):
            window = (int(round(gt["t"].min() * 1e6)), int(round(gt["t"].max() * 1e6)))
            fp = pandargt_rows_fingerprint(gt)
            inside = interval[0] <= window[0] and window[1] < interval[1]
            if (prev_window is not None and (window[0] <= prev_window[0] or window[1] <= prev_window[1])) or not inside:
                skipped.append({"frame": k, "copy": fp == prev_fp, "window": list(window)})
            else:
                if prev_window is not None and window[1] - prev_window[1] > GAP_US:
                    gaps.append((window[1] - prev_window[1]) / 1e3)
                prev_window, prev_fp = window, fp

        # (b) cuboid capture times
        df = cuboids.get(k)
        if df is not None and len(df):
            origin = T_world_rig[k][:3, 3]
            times, sources = cuboid_capture_times_us(lidar, df, origin)
            rows = df.to_dict("records")
            index = {str(r["uuid"]): i for i, r in enumerate(rows)}
            for i, r in enumerate(rows):
                if r["cuboids.sensor_id"] in (0, -1) and sources[i] == "points":
                    deltas_ms.append((int(times[i]) - int(t_L[k])) / 1e3)
                if r["cuboids.sensor_id"] != 1:
                    continue
                uuid, sibling = str(r["uuid"]), str(r["cuboids.sibling_id"])
                if sibling in index:
                    gt_paired.setdefault(uuid, set()).add(k)
                    v = velocities.get((sibling, k))
                    j = index[sibling]
                    if v is None or np.linalg.norm(v) < MOVING_SIBLING_M_S or {sources[i], sources[j]} != {"points"}:
                        continue
                    speed = float(np.linalg.norm(v))
                    d = np.array([r["position.x"] - rows[j]["position.x"], r["position.y"] - rows[j]["position.y"]])
                    pairs.append((speed * (int(times[i]) - int(times[j])) * 1e-6, float(d @ (v / speed))))
                else:
                    gt_alone.setdefault(uuid, set()).add(k)
                    gt_only["all"] += 1
                    v = velocities.get((uuid, k))
                    gt_only["moving"] += int(v is not None and float(np.linalg.norm(v)) >= MOVING_M_S)
                    gt_only["near"] += int(np.hypot(r["position.x"] - origin[0], r["position.y"] - origin[1]) <= NEAR_M)

        # (d) semseg road plane in the source rig frame
        if has_semseg and k % frame_stride == 0 and (semseg_dir / f"{k:02d}.pkl.gz").exists():
            classes = read_pickle_gz(semseg_dir / f"{k:02d}.pkl.gz")["class"].to_numpy()
            mask = (lidar["d"].to_numpy() == 0) & np.isin(classes, SEMSEG_ROAD_CLASSES)
            xyz = lidar[["x", "y", "z"]].to_numpy(dtype=np.float64)[mask]
            T_rig_world = np.linalg.inv(T_world_rig[k])
            p = xyz @ T_rig_world[:3, :3].T + T_rig_world[:3, 3]
            r = np.hypot(p[:, 0], p[:, 1])
            plane = _fit_plane(p[(r >= SEMSEG_RING_M[0]) & (r <= SEMSEG_RING_M[1])])
            if plane is not None:
                road_c.append(plane[0])

    d = np.array(deltas_ms)
    result["cuboids"] = {
        "sequence": sequence_id,
        "moving_sibling_pairs": len(pairs),
        **pair_regression(pairs),
        "pandargt_only_boxes": gt_only["all"],
        "pandargt_only_moving": gt_only["moving"],
        "pandargt_only_within_60m": gt_only["near"],
        "switching_uuids": len(set(gt_alone) & set(gt_paired)),
        "capture_minus_tL_ms_median": round(float(np.median(d)), 2) if len(d) else None,
        "capture_minus_tL_ms_p5": round(float(np.percentile(d, 5)), 2) if len(d) else None,
        "capture_minus_tL_ms_p95": round(float(np.percentile(d, 95)), 2) if len(d) else None,
    }
    result["pairs"] = pairs
    result["lidar_front"] = {
        "sequence": sequence_id,
        "skipped_frames": json.dumps([s["frame"] for s in skipped]),
        "skipped_copies": sum(s["copy"] for s in skipped),
        "skipped_not_copies": sum(not s["copy"] for s in skipped),
        "gaps_over_150ms": json.dumps([round(g, 1) for g in gaps]),
    }
    if road_c:
        c = np.array(road_c)
        result["road"] = {
            "sequence": sequence_id,
            "frames": len(c),
            "c_median_m": round(float(np.median(c)), 4),
            "c_p10_m": round(float(np.percentile(c, 10)), 4),
            "c_p90_m": round(float(np.percentile(c, 90)), 4),
            "com_road_z_m": com_road_z,
            "diff_to_com_m": None if com_road_z is None else round(float(np.median(c)) - com_road_z, 4),
        }
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Summary and CLI
# ---------------------------------------------------------------------------------------------------------------------


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    cameras = [c for r in results for c in r["cameras"]]
    hypotheses = Counter(c["hypothesis"] for c in cameras)
    pairs = [p for r in results for p in r.get("pairs", [])]
    regression = pair_regression(pairs)
    slope = regression["slope"]
    if (
        slope is not None
        and len(pairs) >= CUBOID_RULE_MIN_PAIRS
        and CUBOID_RULE_CAPTURE[0] <= slope <= CUBOID_RULE_CAPTURE[1]
    ):
        cuboid_default = "capture"
    else:
        cuboid_default = "lidar-frame"
    lidar_front = [r["lidar_front"] for r in results if "lidar_front" in r]
    roads = [r["road"] for r in results if "road" in r]
    diffs = [r["diff_to_com_m"] for r in roads if r["diff_to_com_m"] is not None]
    median_diff = float(np.median(diffs)) if diffs else None
    return {
        "sequences": len(results),
        "errors": {r["sequence"]: r["error"] for r in results if r.get("error")},
        "cameras": {
            "hypotheses": dict(hypotheses),
            "per_sequence": {
                r["sequence"]: {c["camera"]: c["hypothesis"] for c in r["cameras"] if c["hypothesis"] != "none"}
                for r in results
                if any(c["hypothesis"] != "none" for c in r["cameras"])
            },
            "listed": {
                r["sequence"]: {
                    c["camera"]: {k: c[k] for k in ("hypothesis", "copies", "collisions")} for c in r["cameras"]
                }
                for r in results
                if r["sequence"] in LISTED_SEQUENCES
            },
            "copies_found": sum(c["copies"] for c in cameras),
            "d5_applies": any(c["copies"] for c in cameras),
            "reencoded_pairs": sum(c["reencoded_pairs"] for c in cameras),
            "camera_image_compare": "pixels" if any(c["reencoded_pairs"] for c in cameras) else "md5",
            "trigger_not_ok": [f"{c['sequence']}:{c['camera']}" for c in cameras if not c["trigger_ok"]],
            "recovery_needed": any(c["hypothesis"] in ("C", "S", "mixed") for c in cameras),
        },
        "cuboid_time": {
            "moving_sibling_pairs": len(pairs),
            **regression,
            "rule": f">= {CUBOID_RULE_MIN_PAIRS} pairs and slope in {list(CUBOID_RULE_CAPTURE)} -> capture",
            "default": cuboid_default,
            "pandargt_only_boxes": sum(r["cuboids"]["pandargt_only_boxes"] for r in results if "cuboids" in r),
            "switching_uuids": sum(r["cuboids"]["switching_uuids"] for r in results if "cuboids" in r),
        },
        "pandargt": {
            "skipped_frames": sum(r["skipped_copies"] + r["skipped_not_copies"] for r in lidar_front),
            "skipped_copies": sum(r["skipped_copies"] for r in lidar_front),
            "all_skips_copies": all(r["skipped_not_copies"] == 0 for r in lidar_front),
            "sequences_with_gaps": sum(r["gaps_over_150ms"] != "[]" for r in lidar_front),
        },
        "road_semseg": {
            "sequences": len(roads),
            "c_median_m": float(np.median([r["c_median_m"] for r in roads])) if roads else None,
            "median_diff_to_com_m": median_diff,
            "tell_user": median_diff is not None and abs(median_diff) > ROAD_RULE_MAX_DIFF_M,
        },
    }


def _write_tsv(path: UPath, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0])
    lines = ["\t".join(keys)] + ["\t".join("" if r.get(k) is None else str(r.get(k)) for k in keys) for r in rows]
    path.write_text("\n".join(lines) + "\n")


@click.command()
@click.option("--root-dir", type=str, required=True, help="Raw PandaSet root (sequence folders)")
@click.option("--out-dir", type=str, required=True, help="Where the reports are written")
@click.option("--sequence-list", type=str, default=None, help="Text file with one sequence id per line")
@click.option("sequence_ids", "--sequence-id", multiple=True, type=str, help="Sequence(s) to survey")
@click.option("--frame-stride", type=int, default=4, show_default=True, help="Frame stride of the semseg road fit")
@click.option("--workers", type=int, default=1, show_default=True, help="Sequences surveyed in parallel")
@click.option("--com-road-json", type=str, default=None, help="measure_rig_origin JSON of the source-frame conversions")
def main(root_dir, out_dir, sequence_list, sequence_ids, frame_stride, workers, com_road_json) -> None:
    """Survey raw PandaSet sequences (read-only)."""
    logging.basicConfig(level=logging.WARNING)
    sequences = list(sequence_ids)
    if sequence_list:
        sequences += [s.strip() for s in UPath(sequence_list).read_text().splitlines() if s.strip()]
    if not sequences:
        sequences = list_sequences(UPath(root_dir))
    com: Dict[str, float] = {}
    if com_road_json:
        for record in json.loads(UPath(com_road_json).read_text())["sequences"]:
            if record.get("road_z_m") is not None:
                com[str(record["sequence_id"])] = float(record["road_z_m"])
    jobs = [(root_dir, s, frame_stride, com.get(s)) for s in sequences]
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(survey_sequence, jobs)
    else:
        results = [survey_sequence(job) for job in jobs]

    out = UPath(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_tsv(out / "camera_frames.tsv", [c for r in results for c in r["cameras"]])
    _write_tsv(out / "cuboid_timing.tsv", [r["cuboids"] for r in results if "cuboids" in r])
    _write_tsv(out / "lidar_front.tsv", [r["lidar_front"] for r in results if "lidar_front" in r])
    _write_tsv(out / "road_semseg.tsv", [r["road"] for r in results if "road" in r])
    summary = summarize(results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
