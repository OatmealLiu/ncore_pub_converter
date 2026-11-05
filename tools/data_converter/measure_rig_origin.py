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

"""Measure the road height in the stored rig frame of converted NCore V4 sequences (rig origin offsets).

Per sequence: fused capture-time LiDAR returns of ``--road-frames`` frames, the validator's road-plane fit
(``validate_sequence.measure_road_height``), the road height at the rig origin and, with ``--anchor-xy-json``, under an
anchor point (e.g. TruckDrive's ``base_link``) and the anchor's height above it. Per group (a sequence meta key such as
``truckdrive_batch``) and overall: the median of the sequence medians, IQR, p10 / p90, and the dataset-constant rule
(n >= 10, IQR <= 0.04 m, within 0.05 m of ``--nominal-m`` where given).

    bazel run //tools/data_converter:measure_rig_origin -- <metas or folders> --road-frames 20 --json-out out.json \\
        [--group-key truckdrive_batch] [--anchor-xy-json base_link_xy.json] [--nominal-m 0.335]

``--anchor-xy-json``: ``{"<sequence_id>": {"xy_m": [x, y], "z_m": z, ...}}`` in the converted clip's stored rig frame;
``z_m`` is optional (gives ``anchor_height_m = z_m - road_z(x, y)``), other keys are copied to the output unread.
"""

from __future__ import annotations

import json
import logging

from collections import defaultdict
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Sequence, Tuple

import click
import numpy as np

from upath import UPath

from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import SequenceComponentGroupsReader
from tools.data_converter.validate_sequence import ROAD_FRAMES, find_sequence_metas, measure_road_height


# Dataset-constant rule
RULE_MIN_SEQUENCES = 10
RULE_MAX_IQR_M = 0.04
RULE_MAX_NOMINAL_DIFF_M = 0.05


def measure_sequence(
    meta: str,
    frames: int,
    group_key: Optional[str],
    anchors: Dict[str, Dict[str, Any]],
    lidar_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Road height record of one sequence"""
    loader = SequenceLoaderV4(SequenceComponentGroupsReader([UPath(meta)]))
    rh = measure_road_height(loader, frames, lidar_prefix)
    record: Dict[str, Any] = {
        "sequence_id": loader.sequence_id,
        "meta": meta,
        "group": str(loader.generic_meta_data.get(group_key)) if group_key else None,
        "road_z_m": rh.road_z_m,
        "road_z_p10_m": rh.road_z_p10_m,
        "road_z_p90_m": rh.road_z_p90_m,
        "pitch_deg": rh.pitch_deg,
        "roll_deg": rh.roll_deg,
        "sectors_median": rh.sectors_median,
        "frames": rh.frames,
        "frames_with_plane": rh.frames_with_plane,
        "moving_frames": rh.moving_frames,
        "lidars": rh.lidars,
    }
    anchor = anchors.get(loader.sequence_id)
    if anchors and anchor is None:
        record["anchor_missing"] = True
    if anchor is not None:
        x, y = (float(v) for v in anchor["xy_m"])
        road = rh.road_z_at(x, y)
        record.update({k: v for k, v in anchor.items() if k not in ("xy_m", "z_m")})
        record["anchor_xy_m"] = [x, y]
        record["anchor_road_z_m"] = road
        if "z_m" in anchor and road is not None:
            record["anchor_height_m"] = float(anchor["z_m"]) - road
    return record


def summarize(values: Sequence[Optional[float]], nominal_m: Optional[float], round_m: float) -> Dict[str, Any]:
    """Median / IQR / p10 / p90 of sequence values and the dataset-constant rule"""
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if not len(v):
        return {"n": 0}
    q10, q25, q50, q75, q90 = (float(x) for x in np.percentile(v, [10, 25, 50, 75, 90]))
    proposal = round(round(q50 / round_m) * round_m, 6)
    rule = {
        "n": len(v) >= RULE_MIN_SEQUENCES,
        "iqr": (q75 - q25) <= RULE_MAX_IQR_M,
        "nominal": nominal_m is None or abs(abs(q50) - abs(nominal_m)) <= RULE_MAX_NOMINAL_DIFF_M,
    }
    return {
        "n": len(v),
        "median_m": q50,
        "iqr_m": q75 - q25,
        "p10_p90_m": [q10, q90],
        "min_max_m": [float(v.min()), float(v.max())],
        "proposal_m": proposal,
        "rule": rule,
        "rule_met": all(rule.values()),
    }


def _summaries(
    records: List[Dict[str, Any]], field: str, nominal_m: Optional[float], round_m: float
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    groups: Dict[str, List[float]] = defaultdict(list)
    for r in records:
        if r.get(field) is not None and r.get("group") is not None:
            groups[r["group"]].append(r[field])
    overall = summarize([r.get(field) for r in records], nominal_m, round_m)
    return overall, {g: summarize(v, nominal_m, round_m) for g, v in sorted(groups.items())}


@click.command()
@click.argument("paths", nargs=-1, required=True)
@click.option("--road-frames", type=int, default=ROAD_FRAMES, show_default=True, help="Frames fitted per sequence")
@click.option("--group-key", type=str, default=None, help="Sequence meta key to group by (e.g. truckdrive_batch)")
@click.option("--anchor-xy-json", type=str, default=None, help="Per-sequence anchor points (see the module docstring)")
@click.option("--nominal-m", type=float, default=None, help="Nominal road depth / axle height for the rule")
@click.option("--round-m", type=float, default=0.01, show_default=True, help="Rounding step of the proposed constant")
@click.option("--procs", type=int, default=1, show_default=True, help="Sequences measured in parallel")
@click.option(
    "--lidar-prefix", type=str, default=None, help="Fit only LiDARs whose id starts with this (e.g. lidar_aeva_)"
)
@click.option("--json-out", type=str, default=None, help="Write the per-sequence records and summaries here")
def main(paths, road_frames, group_key, anchor_xy_json, nominal_m, round_m, procs, lidar_prefix, json_out) -> None:
    """Measure the road height in the stored rig frame of the sequences under PATHS (meta JSONs or folders)."""
    logging.basicConfig(level=logging.WARNING)
    metas = find_sequence_metas(paths)
    anchors: Dict[str, Dict[str, Any]] = json.loads(UPath(anchor_xy_json).read_text()) if anchor_xy_json else {}
    jobs = [(m, road_frames, group_key, anchors, lidar_prefix) for m in metas]
    if procs > 1:
        with Pool(procs) as pool:
            records = pool.starmap(measure_sequence, jobs)
    else:
        records = [measure_sequence(*job) for job in jobs]

    for r in records:
        z = "   n/a " if r["road_z_m"] is None else f"{r['road_z_m']:+.3f}"
        extra = f"  anchor height {r['anchor_height_m']:.3f}" if r.get("anchor_height_m") is not None else ""
        click.echo(
            f"{r['sequence_id']:44s} road z {z} m  ({r['frames_with_plane']}/{r['frames']} frames, "
            f"{r['sectors_median']:.0f} sectors, moving {r['moving_frames']})"
            + (f"  group {r['group']}" if r["group"] else "")
            + extra
        )
    result: Dict[str, Any] = {
        "sequences": records,
        "road_frames": road_frames,
        "group_key": group_key,
        "lidar_prefix": lidar_prefix,
    }
    result["road_z"], result["road_z_by_group"] = _summaries(records, "road_z_m", nominal_m, round_m)
    if anchors:
        result["anchor_height"], result["anchor_height_by_group"] = _summaries(
            records, "anchor_height_m", nominal_m, round_m
        )
    for name in ("road_z", "anchor_height"):
        if name in result:
            s = result[name]
            if s.get("n"):
                click.echo(
                    f"\n{name}: n {s['n']}, median {s['median_m']:+.3f} m, IQR {s['iqr_m']:.3f} m, p10/p90 "
                    f"{s['p10_p90_m'][0]:+.3f}/{s['p10_p90_m'][1]:+.3f}, proposal {s['proposal_m']:+.3f} m, "
                    f"rule {'met' if s['rule_met'] else 'NOT met'} {s['rule']}"
                )
            for g, gs in result.get(f"{name}_by_group", {}).items():
                if gs.get("n"):
                    click.echo(f"  {group_key}={g}: n {gs['n']}, median {gs['median_m']:+.3f}, IQR {gs['iqr_m']:.3f}")
    if json_out:
        UPath(json_out).write_text(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
