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

"""TruckDrive selection tools: ``truckdrive-inventory`` (raw zips only: which candidate scenes the converter will
convert, with every sensor's coverage, the ``base_link`` anchors for the axle-height survey, ego-label and
template-box statistics, and the label sanity of round-2 review R2-M4: tracks labelled below the road) and
``truckdrive-summary`` (merges the done markers and clips of a conversion root).

    bazel run //tools/data_converter/truckdrive -- --root-dir RAW --output-dir INV truckdrive-inventory \\
        --sequence-list $PWD/tools/data_converter/truckdrive/ego_labelled_scenes.txt --workers 16
    bazel run //tools/data_converter/truckdrive -- --output-dir OUT truckdrive-summary --expected-list INV/selected_scenes.txt
"""

from __future__ import annotations

import json
import logging
import math

from collections import Counter, defaultdict
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Sequence, Tuple

import click
import numpy as np

from upath import UPath

from ncore.impl.common.transformations import is_within_3d_bboxes
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    LidarSensorComponent,
    RadarSensorComponent,
    SequenceComponentGroupsReader,
)
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import read_sequence_list
from tools.data_converter.truckdrive.checks import RigPoses
from tools.data_converter.truckdrive.converter import (
    MIN_LABELLED_SECONDS,
    ScenePlan,
    ego_label_shares,
    plan_scene,
    scene_sensors,
)
from tools.data_converter.truckdrive.utils import (
    AEVA_COL,
    AEVA_DIR,
    AEVA_MIN_RANGE_M,
    AEVA_N_COLUMNS,
    AEVA_REFERENCE_FRAME,
    AEVA_SENSOR_FRAMES,
    DEFAULT_MIN_SENSOR_COVERAGE,
    EGO_CLASSES,
    EXCLUDED_SCENES,
    MIN_EGO_LABEL_SHARE,
    POSE_MAX_RESIDUAL_M,
    RIG_FRAME,
    SENSOR_SETS,
    SKIPPED_TSV_COLUMNS,
    STAGING_DIR,
    SceneArchive,
    SceneSkipped,
    base_link_anchor,
    chassis_hash,
    coverage_text,
    read_done_markers,
    read_points,
    scene_exclusion,
    write_skipped_tsv,
)
from tools.data_converter.validate_sequence import estimate_road_plane


INVENTORY_COLUMNS = (
    "scene",
    "batch",
    "status",
    "reason",
    "min_coverage",
    "failing_sensors",
    "coverage",
    "dropped_sensors",
    "interval_s",
    "label_instants",
    "label_period_ms",
    "camera_period_ms",
    "aeva_period_ms",
    "camera_expected",
    "aeva_expected",
    "base_link_x_m",
    "base_link_y_m",
    "base_link_z_m",
    "base_link_rot_deg",
    "chassis_hash",
    "ego_cab_share",
    "ego_trailer_share",
    "ego_cab_dups",
    "cameras_inside_cab_box",
    "n_template_boxes",
    "near_tracks",
    "low_floor_tracks",
    "sunken_tracks",
    "sunken_track_ids",
)
TEMPLATE_MIN_TRACKS = 20
TEMPLATE_MIN_SCENES = 5
TEMPLATE_MIN_SHARE = 0.10
# Label sanity (round-2 review R2-M4): the tracks within SUNKEN_RANGE_M of the rig whose box floor lies more than
# SUNKEN_DEPTH_M below the road under it and that hold no LiDAR return (scene_41_3: 8 vehicle tracks 6.5-7 m below the
# road, no returns). Reported, not applied: on the 101 selected scenes it flags 18, mostly vehicles on a lower road
# beside or under the elevated road the truck drives on (user decision 2026-11-06); EXCLUDED_SCENES names scene_41_3.
SUNKEN_RANGE_M = 50.0
SUNKEN_DEPTH_M = 1.5


def _fmt(value: Any) -> str:
    if value is None:
        return "na"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _track_id(obj: Dict[str, Any]) -> str:
    """The converter's track id of a raw box: ``<class-id>:<Tracking_ID>``, else the ``id`` field"""
    if obj.get("Tracking_ID") is not None:
        return f"{obj.get('class-id')}:{obj['Tracking_ID']}"
    return str(obj.get("id"))


def label_sanity(plan: ScenePlan, archive: SceneArchive) -> Dict[str, Any]:
    """Tracks labelled below the road (R2-M4), from the raw zips. At every label instant of the interval: the road
    plane of the Aeva snapshot of the box's sync key (``validate_sequence.estimate_road_plane`` in the velodyne frame)
    and the Aeva returns inside each non-ego box within SUNKEN_RANGE_M (xy) of the rig (the returns moved from the Aeva
    time to the box time with the trajectory). Per track over those instants: the median floor (box centre z - h / 2)
    minus the road under the box, and the returns. ``sunken``: the tracks more than SUNKEN_DEPTH_M below the road with
    no return; ``low_floor``: more than SUNKEN_DEPTH_M below, with or without returns."""
    tf = plan.tf
    T_rig_aeva = tf.transform(AEVA_REFERENCE_FRAME, RIG_FRAME)
    sensor_z = [float(tf.transform(f, RIG_FRAME)[2, 3]) for f in AEVA_SENSOR_FRAMES.values() if f in tf]
    member_of = {int(k): member for _, k, member in archive.members("lidar", f"{AEVA_DIR}/", ".bin")}
    sync_of = {int(ts): int(k) for k, ts in plan.aeva_ts_by_sync_key.items()}
    poses = RigPoses(plan.T_world_rig_scene, plan.pose_timestamps_us)
    tracks: Dict[str, Dict[str, Any]] = {}
    frames = planes = 0
    for ts_box, boxes in plan.box_frames:
        if ts_box not in plan.interval:
            continue
        near = [
            b for b in boxes if b[1] not in EGO_CLASSES and math.hypot(float(b[2][0]), float(b[2][1])) <= SUNKEN_RANGE_M
        ]
        ts_aeva = int(ts_box) + int(plan.box_time_lag_us)
        member = member_of.get(sync_of.get(ts_aeva, -1))
        if not near or member is None:
            continue
        cloud = read_points(archive.read("lidar", member), AEVA_N_COLUMNS, np.float64)
        keep = cloud[:, AEVA_COL["sensor_id"]].astype(np.int64) > 0
        pts = cloud[keep, :3] @ T_rig_aeva[:3, :3].T + T_rig_aeva[:3, 3]  # velodyne frame at the Aeva time
        pts = pts[np.linalg.norm(cloud[keep, :3], axis=1) > AEVA_MIN_RANGE_M]
        plane = estimate_road_plane(pts, min(sensor_z), np.random.default_rng(0)) if sensor_z else None
        frames += 1
        planes += int(plane is not None)
        R, p = poses.at(np.array([ts_aeva, ts_box]))
        T_a, T_b = np.eye(4), np.eye(4)
        T_a[:3, :3], T_a[:3, 3], T_b[:3, :3], T_b[:3, 3] = R[0], p[0], R[1], p[1]
        T_ba = np.linalg.inv(T_b) @ T_a  # velodyne at the Aeva time -> velodyne at the box time
        inside = is_within_3d_bboxes(
            pts @ T_ba[:3, :3].T + T_ba[:3, 3], np.stack([np.asarray(b[2], np.float64) for b in near])
        ).sum(axis=0)
        for (obj, cls, bbox), count in zip(near, inside.tolist()):
            t = tracks.setdefault(_track_id(obj), {"class": cls, "instants": 0, "points": 0, "floors": []})
            t["instants"] += 1
            t["points"] += int(count)
            if plane is not None:
                x, y = float(bbox[0]), float(bbox[1])
                road = plane.z_at_origin_m
                if plane.pitch_deg is not None and plane.roll_deg is not None:
                    road += math.tan(math.radians(plane.pitch_deg)) * x + math.tan(math.radians(plane.roll_deg)) * y
                t["floors"].append(float(bbox[2]) - float(bbox[5]) / 2 - road)
    low: Dict[str, Dict[str, Any]] = {}
    for tid, t in tracks.items():
        if t["floors"] and float(np.median(t["floors"])) < -SUNKEN_DEPTH_M:
            low[tid] = {
                "class": t["class"],
                "instants": t["instants"],
                "points": t["points"],
                "floor_median_m": round(float(np.median(t["floors"])), 3),
                "floor_min_m": round(float(np.min(t["floors"])), 3),
            }
    return {
        "frames": frames,
        "road_planes": planes,
        "near_tracks": len(tracks),
        "low_floor": sorted(low),
        "sunken": sorted(tid for tid, t in low.items() if t["points"] == 0),
        "low_floor_tracks": low,
    }


def inventory_scene(job: Tuple[str, str, Dict[str, Any]]) -> Dict[str, Any]:
    """One inventory row (plus anchor, ego, template and label-sanity statistics) of a raw scene. A scene the v2
    sensor sets skip by name (``scene_exclusion``) is still planned for its label sanity, then skipped."""
    root_dir, scene, opts = job
    logger = logging.getLogger(__name__)
    batch = int(scene.split("_")[1])
    sensors_set = SENSOR_SETS[opts["sensor_set"]] or ()
    row: Dict[str, Any] = {"scene": scene, "batch": batch, "status": "skipped"}
    out: Dict[str, Any] = {"row": row, "anchor": None, "ego": None, "template": [], "sanity": None}
    excluded = scene_exclusion(scene) if opts["sensor_set"] != "all" else None
    archive = SceneArchive(UPath(root_dir) / scene)
    try:
        try:
            plan = plan_scene(
                archive,
                scene,
                keep_ego=True,
                max_pose_residual_m=opts.get("max_pose_residual_m", POSE_MAX_RESIDUAL_M),
                trim_to_labels=opts.get("trim_to_labels", True),
                min_labelled_seconds=opts.get("min_labelled_seconds", MIN_LABELLED_SECONDS),
                logger=logger,
            )
        except SceneSkipped as planned:
            # a scene skipped by name keeps that reason (bad_labels / ouster_time) even when planning refuses it too
            skip = SceneSkipped(scene, excluded[0], details=excluded[1]) if excluded is not None else planned
            row.update(reason=skip.reason, details=skip.details)
            out["skip"] = skip.to_meta()
            return out
        if opts.get("label_sanity", True):
            sanity = label_sanity(plan, archive)
            out["sanity"] = sanity
            row.update(
                near_tracks=sanity["near_tracks"],
                low_floor_tracks=len(sanity["low_floor"]),
                sunken_tracks=len(sanity["sunken"]),
                sunken_track_ids=",".join(sanity["sunken"]),
            )
        if excluded is not None:  # by name (bad_labels / ouster_time), with the evidence
            skip = SceneSkipped(scene, excluded[0], details=excluded[1])
            row.update(reason=skip.reason, details=skip.details)
            out["skip"] = skip.to_meta()
            return out
        sensors = scene_sensors(archive, plan, opts["sensor_set"], opts["threshold"], exact_aeva=True, logger=logger)
        sel = sensors.selection
        values = {k: c.value for k, c in sel.coverage.items()}
        measured = [v for k, v in values.items() if k in sensors_set and v is not None]
        lw = plan.label_window or {}
        row.update(
            coverage=coverage_text({k: c.to_meta() for k, c in sel.coverage.items()}, sensors_set),
            min_coverage=min(measured) if measured else None,
            failing_sensors=",".join(sel.failing),
            dropped_sensors=",".join(sel.dropped),
            interval_s=(int(plan.interval.end) - int(plan.interval.start)) / 1e6,
            label_instants=lw.get("label_instants"),
            label_period_ms=(lw.get("label_period_us") or 0) / 1e3,
            camera_period_ms=sensors.camera_period_us / 1e3,
            aeva_period_ms=sensors.aeva_period_us / 1e3,
            camera_expected=next(iter(c.expected for k, c in sel.coverage.items() if k.startswith("camera_")), None),
            aeva_expected=sensors.aeva_expected,
        )
        skip: Optional[SceneSkipped] = None
        shares = ego_label_shares(plan)
        row.update(ego_cab_share=shares.get("ego_cab"), ego_trailer_share=shares.get("ego_trailer"))
        if not sel.complete:
            skip = SceneSkipped(scene, "sensor_coverage", coverage=sel.coverage, threshold=opts["threshold"])
        elif min(shares.values()) < opts["min_ego_label_share"]:
            skip = SceneSkipped(
                scene,
                "ego_labels_incomplete",
                threshold=opts["min_ego_label_share"],
                details={f"{cls}_share": shares[cls] for cls in sorted(shares)},
            )
        else:
            try:
                origin, rotation = base_link_anchor(plan.tf)
                row.update(
                    base_link_x_m=float(origin[0]),
                    base_link_y_m=float(origin[1]),
                    base_link_z_m=float(origin[2]),
                    base_link_rot_deg=",".join(f"{v:.2f}" for v in rotation),
                    chassis_hash=chassis_hash(plan.tf),
                )
                out["anchor"] = {
                    "xy_m": [float(origin[0]), float(origin[1])],
                    "z_m": float(origin[2]),
                    "batch": batch,
                    "chassis_hash": chassis_hash(plan.tf),
                }
            except KeyError as e:
                skip = SceneSkipped(scene, "no_base_link", details=str(e))
        if skip is not None:
            row.update(reason=skip.reason)
            out["skip"] = skip.to_meta()
        else:
            row.update(status="selected", reason="")
        if opts.get("label_stats", True):
            out["ego"], out["template"] = _label_stats(plan, archive)
            ego = out["ego"]
            row.update(
                ego_cab_dups=ego.get("ego_cab", {}).get("duplicates"),
                cameras_inside_cab_box=",".join(ego.get("cameras_inside_cab_box", [])),
                n_template_boxes=len(out["template"]),
            )
        return out
    finally:
        archive.close()


def _label_stats(plan: Any, archive: SceneArchive) -> Tuple[Dict[str, Any], List[Tuple[Any, ...]]]:
    """Ego statistics (share of instants, duplicates, centre / yaw spread, median box, cameras inside the cab box)
    and the raw (class-id, l, w, h) of every box in the interval"""
    frames = [(ts, boxes) for ts, boxes in plan.box_frames if ts in plan.interval]
    instants = {ts for ts, boxes in frames if any(c not in EGO_CLASSES for _, c, _ in boxes)}
    ego: Dict[str, Any] = {}
    for cls in sorted(EGO_CLASSES):
        per_file = [[b for _, c, b in boxes if c == cls] for _, boxes in frames]
        boxes = [b[0] for b in per_file if b]
        covered = {ts for (ts, _), b in zip(frames, per_file) if b}
        if not boxes:
            ego[cls] = {"share": 0.0, "duplicates": 0}
            continue
        arr = np.stack([np.asarray(b, dtype=np.float64) for b in boxes])
        ego[cls] = {
            "share": round(len(covered & instants) / len(instants), 4) if instants else 0.0,
            "duplicates": int(sum(max(0, len(b) - 1) for b in per_file)),
            "centre_std_m": float(np.linalg.norm(arr[:, :3].std(axis=0))),
            "yaw_std_deg": float(np.degrees(arr[:, 8].std())),
            "median_box": [round(float(v), 3) for v in np.median(arr, axis=0)],
        }
        if cls == "ego_trailer":
            front = arr[:, :3] + 0.5 * arr[:, 3:4] * np.stack([np.cos(arr[:, 8]), np.sin(arr[:, 8]), 0 * arr[:, 8]], 1)
            ego[cls]["front_centre_std_m"] = float(np.linalg.norm(front.std(axis=0)))
    cab = ego.get("ego_cab", {}).get("median_box")
    inside: List[str] = []
    if cab is not None:
        for frame in plan.tf.frames:
            if not frame.startswith("camera_leopard_"):
                continue
            p = plan.tf.transform(frame, RIG_FRAME)[:3, 3]
            c, d, yaw = np.asarray(cab[:3]), np.asarray(cab[3:6]), cab[8]
            R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            local = R.T @ (p - c)
            if np.all(np.abs(local) <= d / 2):
                inside.append("camera_" + frame[len("camera_leopard_") :])
    ego["cameras_inside_cab_box"] = inside
    raw: List[Tuple[Any, ...]] = []
    for _, boxes in frames:
        for obj, cls, bbox in boxes:
            if cls not in EGO_CLASSES:
                raw.append(
                    (
                        str(obj.get("class-id")),
                        round(float(bbox[3]), 2),
                        round(float(bbox[4]), 2),
                        round(float(bbox[5]), 2),
                        str(obj.get("hardLabel_3d")),
                        str(obj.get("auto_optimized_box")),
                        str(obj.get("interpolated")),
                        str(obj.get("Tracking_ID", obj.get("id"))),
                    )
                )
    return ego, raw


def _write_lines(path: UPath, lines: Sequence[str]) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_inventory(
    out_dir: UPath,
    results: Sequence[Dict[str, Any]],
    expected: Optional[List[str]],
    sensor_set: str = "cams11_aeva7_ouster3",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r["row"] for r in results]
    _write_lines(
        out_dir / "inventory.tsv",
        ["\t".join(INVENTORY_COLUMNS)] + ["\t".join(_fmt(r.get(c)) for c in INVENTORY_COLUMNS) for r in rows],
    )
    selected = [r["scene"] for r in rows if r["status"] == "selected"]
    _write_lines(out_dir / "selected_scenes.txt", selected)
    skipped_lines: List[str] = ["\t".join(SKIPPED_TSV_COLUMNS)]
    sensors = SENSOR_SETS[sensor_set] or ()
    for r in results:
        skip = r.get("skip")
        if r["row"]["status"] == "selected" or skip is None:
            continue
        skipped_lines.append(
            "\t".join(
                str(v)
                for v in (
                    r["row"]["scene"],
                    r["row"]["batch"],
                    skip["reason"],
                    ",".join(skip.get("missing_cameras") or []),
                    ",".join(skip.get("missing_lidars") or []),
                    coverage_text(skip.get("coverage") or {}, sensors),
                    json.dumps(skip.get("details")) if skip.get("details") is not None else "",
                )
            )
        )
    _write_lines(out_dir / "skipped_scenes.tsv", skipped_lines)
    anchors = {r["row"]["scene"]: r["anchor"] for r in results if r["anchor"] is not None}
    (out_dir / "base_link_anchors.json").write_text(json.dumps(anchors, indent=1))
    ego_lines = ["scene\tbatch\tego_json"] + [
        f"{r['row']['scene']}\t{r['row']['batch']}\t{json.dumps(r['ego'])}" for r in results if r.get("ego")
    ]
    _write_lines(out_dir / "ego_labels.tsv", ego_lines)
    # template candidates: exact (class, l, w, h) in >= 20 tracks across >= 5 scenes covering >= 10 % of the class
    by_dims: Dict[Tuple[str, float, float, float], Dict[str, Any]] = defaultdict(
        lambda: {"tracks": set(), "scenes": set(), "boxes": 0, "flags": Counter()}
    )
    class_boxes: Counter = Counter()
    for r in results:
        for raw_class, length, width, height, hard, auto, interp, track in r.get("template") or []:
            key = (raw_class, length, width, height)
            entry = by_dims[key]
            entry["tracks"].add((r["row"]["scene"], track))
            entry["scenes"].add(r["row"]["scene"])
            entry["boxes"] += 1
            entry["flags"][f"hardLabel_3d={hard},auto_optimized_box={auto},interpolated={interp}"] += 1
            class_boxes[raw_class] += 1
    template_lines: List[str] = ["class_id\tl\tw\th\ttracks\tscenes\tboxes\tshare\tflags"]
    for (raw_class, length, width, height), entry in sorted(by_dims.items()):
        share = entry["boxes"] / max(class_boxes[raw_class], 1)
        if (
            len(entry["tracks"]) >= TEMPLATE_MIN_TRACKS
            and len(entry["scenes"]) >= TEMPLATE_MIN_SCENES
            and share >= TEMPLATE_MIN_SHARE
        ):
            template_lines.append(
                f"{raw_class}\t{length}\t{width}\t{height}\t{len(entry['tracks'])}\t{len(entry['scenes'])}\t"
                f"{entry['boxes']}\t{share:.3f}\t{json.dumps(dict(entry['flags']))}"
            )
    _write_lines(out_dir / "template_dims_candidates.tsv", template_lines)
    # label sanity (R2-M4): every measured scene, with the tracks more than SUNKEN_DEPTH_M below the road
    sanity_lines = [
        "scene\tbatch\tstatus\treason\tframes\troad_planes\tnear_tracks\tlow_floor_tracks\tsunken_tracks\t"
        "sunken_track_ids\tlow_floor_json"
    ]
    for r in results:
        sanity = r.get("sanity")
        if not sanity:
            continue
        row = r["row"]
        sanity_lines.append(
            "\t".join(
                str(v)
                for v in (
                    row["scene"], row["batch"], row["status"], row.get("reason") or "", sanity["frames"],
                    sanity["road_planes"], sanity["near_tracks"], len(sanity["low_floor"]), len(sanity["sunken"]),
                    ",".join(sanity["sunken"]), json.dumps(sanity["low_floor_tracks"]),
                )
            )
        )  # fmt: skip
    _write_lines(out_dir / "label_sanity.tsv", sanity_lines)
    sunken_scenes = sorted(r["row"]["scene"] for r in results if (r.get("sanity") or {}).get("sunken"))
    summary = {
        "candidates": len(rows),
        "selected": len(selected),
        "selected_batches_5_14": sum(1 for r in rows if r["status"] == "selected" and r["batch"] <= 14),
        "selected_batches_21_44": sum(1 for r in rows if r["status"] == "selected" and r["batch"] >= 21),
        "skipped_by_reason": dict(Counter(r.get("reason") for r in rows if r["status"] != "selected")),
        "failing_sensors": dict(Counter(s for r in rows for s in (r.get("failing_sensors") or "").split(",") if s)),
        "label_sanity": {
            "measured": sum(1 for r in results if r.get("sanity")),
            "scenes_with_sunken_tracks": sunken_scenes,
            # flagged scenes that EXCLUDED_SCENES does not name: converted (the rule is reported, not applied)
            "not_excluded": [sc for sc in sunken_scenes if sc not in EXCLUDED_SCENES],
        },
    }
    if expected is not None:
        status = {r["scene"]: r for r in rows}
        diff: List[str] = ["scene\tin_expected\tselected\treason\tmin_coverage"]
        for scene in sorted(set(expected) | set(selected)):
            in_expected, is_selected = scene in expected, scene in selected
            if in_expected != is_selected:
                r = status.get(scene, {})
                diff.append(
                    f"{scene}\t{in_expected}\t{is_selected}\t{r.get('reason', '')}\t{_fmt(r.get('min_coverage'))}"
                )
        _write_lines(out_dir / "expected_diff.tsv", diff)
        summary["expected_diff"] = len(diff) - 1
    (out_dir / "inventory_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


@cli.command(name="truckdrive-inventory")
@click.option("sequence_ids", "--sequence-id", multiple=True, type=str, help="Scene(s) to inventory")
@click.option("--sequence-list", type=str, default=None, help="Text file with one scene id per line")
@click.option(
    "--sensor-set",
    type=click.Choice(["cams11_aeva7", "cams11_aeva7_ouster3"]),
    default="cams11_aeva7_ouster3",
    show_default=True,
)
@click.option("--min-sensor-coverage", type=float, default=DEFAULT_MIN_SENSOR_COVERAGE, show_default=True)
@click.option("--min-ego-label-share", type=float, default=MIN_EGO_LABEL_SHARE, show_default=True)
@click.option("trim_to_labels", "--trim-to-labels/--no-trim-to-labels", default=True, show_default=True)
@click.option("--min-labelled-seconds", type=float, default=MIN_LABELLED_SECONDS, show_default=True)
@click.option("--max-pose-residual-m", type=float, default=POSE_MAX_RESIDUAL_M, show_default=True)
@click.option("label_stats", "--label-stats/--no-label-stats", default=True, show_default=True)
@click.option(
    "sanity",
    "--label-sanity/--no-label-sanity",
    default=True,
    show_default=True,
    help="Tracks within 50 m labelled more than 1.5 m below the road with no LiDAR return (reads every Aeva file "
    "of the label instants)",
)
@click.option("--expected-list", type=str, default=None, help="Compare the selection with this scene list")
@click.option("--workers", type=int, default=1, show_default=True)
@click.pass_context
def truckdrive_inventory(
    ctx, sequence_ids, sequence_list, sensor_set, min_sensor_coverage, min_ego_label_share, trim_to_labels,
    min_labelled_seconds, max_pose_residual_m, label_stats, sanity, expected_list, workers,
) -> None:  # fmt: skip
    """Raw-zip inventory of TruckDrive candidate scenes: selection, coverage, anchors, ego and template statistics."""
    root_dir, out_dir = ctx.obj.root_dir, UPath(ctx.obj.output_dir)
    scenes = list(sequence_ids) or (read_sequence_list(sequence_list) if sequence_list else [])
    opts = dict(
        sensor_set=sensor_set,
        threshold=min_sensor_coverage,
        min_ego_label_share=min_ego_label_share,
        trim_to_labels=trim_to_labels,
        min_labelled_seconds=min_labelled_seconds,
        max_pose_residual_m=max_pose_residual_m,
        label_stats=label_stats,
        label_sanity=sanity,
    )
    jobs = [(root_dir, s, opts) for s in scenes]
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(inventory_scene, jobs)
    else:
        results = [inventory_scene(j) for j in jobs]
    expected = read_sequence_list(expected_list) if expected_list else None
    summary = write_inventory(out_dir, results, expected, sensor_set)
    click.echo(json.dumps(summary, indent=1))


# -----------------------------------------------------------------------------
# truckdrive-summary
# -----------------------------------------------------------------------------

CONVERTED_COLUMNS = (
    "scene",
    "batch",
    "sensors_ok",
    "min_coverage",
    "coverage",
    "dropped_sensors",
    "axle_height_m",
    "rig_offset_m",
    "box_time_lag_us",
    "ego_cab_instants",
    "ego_trailer_instants",
    "mask_shares_out_of_band",
)


def summarize_root(out_dir: UPath, expected: Optional[List[str]] = None) -> Dict[str, Any]:
    """``skipped_scenes.tsv``, ``converted_scenes.tsv`` (and ``expected_diff.tsv``) of a conversion root; a clip is
    ``sensors_ok`` when it holds exactly the sensor set its done marker names (``sensors_not_ok`` counts the others)"""
    write_skipped_tsv(out_dir)
    lines: List[str] = ["\t".join(CONVERTED_COLUMNS)]
    converted, skipped, bad = [], [], 0
    for marker in read_done_markers(out_dir):
        scene = marker["source_id"]
        if not marker.get("produced"):
            skipped.append(scene)
            continue
        meta_path = out_dir / scene / f"{scene}.json"
        if not meta_path.exists():
            continue
        converted.append(scene)
        sensors = SENSOR_SETS.get(str(marker.get("sensor_set")), None) or SENSOR_SETS["cams11_aeva7_ouster3"] or ()
        reader = SequenceComponentGroupsReader([meta_path])
        written = (
            set(reader.open_component_readers(CameraSensorComponent.Reader))
            | set(reader.open_component_readers(LidarSensorComponent.Reader))
            | set(reader.open_component_readers(RadarSensorComponent.Reader))
        )
        ok = written == set(sensors)
        bad += int(not ok)
        meta = json.loads(meta_path.read_text())["generic_meta_data"]
        coverage = marker.get("coverage") or {}
        values = [c.get("value") for c in coverage.values() if c.get("value") is not None]
        rig = meta.get("rig_origin") or {}
        ego = meta.get("ego_tracks") or {}
        lines.append(
            "\t".join(
                _fmt(v)
                for v in (
                    scene,
                    marker.get("batch"),
                    ok,
                    min(values) if values else None,
                    coverage_text(coverage, sensors),
                    ",".join(meta.get("truckdrive_dropped_sensors") or []),
                    (rig.get("extra") or {}).get("axle_height_m"),
                    ",".join(f"{v:.3f}" for v in rig.get("offset_m", [])),
                    meta.get("box_time_lag_us"),
                    (ego.get("ego_cab") or {}).get("instants_covered"),
                    (ego.get("ego_trailer") or {}).get("instants_covered"),
                    ",".join((meta.get("invalid_masks") or {}).get("out_of_band") or []),
                )
            )
        )
    _write_lines(out_dir / "converted_scenes.tsv", lines)
    marked = {m["source_id"] for m in read_done_markers(out_dir)}
    unmarked = sorted(
        c.name for c in out_dir.iterdir() if c.is_dir() and (c / f"{c.name}.json").exists() and c.name not in marked
    )
    staging = sorted(c.name for c in (out_dir / STAGING_DIR).iterdir()) if (out_dir / STAGING_DIR).exists() else []
    summary: Dict[str, Any] = {
        "converted": len(converted),
        "skipped": len(skipped),
        "sensors_not_ok": bad,
        "clips_without_marker": unmarked,
        "leftover_staging": staging,
    }
    if expected is not None:
        diff: List[str] = ["scene\tin_expected\tconverted\treason\tmin_coverage"]
        markers = {m["source_id"]: m for m in read_done_markers(out_dir)}
        for scene in sorted(set(expected) | set(converted)):
            if (scene in expected) != (scene in converted):
                skip = (markers.get(scene) or {}).get("skipped") or {}
                values = [c.get("value") for c in (skip.get("coverage") or {}).values() if c.get("value") is not None]
                diff.append(
                    f"{scene}\t{scene in expected}\t{scene in converted}\t{skip.get('reason', 'not_run')}\t"
                    f"{_fmt(min(values) if values else None)}"
                )
        _write_lines(out_dir / "expected_diff.tsv", diff)
        summary["expected_diff"] = len(diff) - 1
    return summary


@cli.command(name="truckdrive-summary")
@click.option("--expected-list", type=str, default=None, help="Compare the converted set with this scene list")
@click.pass_context
def truckdrive_summary(ctx, expected_list) -> None:
    """Merge the done markers and clips of a TruckDrive conversion root into skipped / converted TSVs."""
    expected = read_sequence_list(expected_list) if expected_list else None
    summary = summarize_root(UPath(ctx.obj.output_dir), expected)
    click.echo(json.dumps(summary, indent=1))
    if summary["sensors_not_ok"]:
        raise SystemExit(f"{summary['sensors_not_ok']} clips do not hold exactly their sensor set")
