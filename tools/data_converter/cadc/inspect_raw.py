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

"""Inventory of the CADC raw release against the labelled one (read-only): what ``--frames raw10hz`` relies on.

Per drive (JSON): streams present, data-file counts, stream rates, labelled <-> raw timestamp matches, labelled sweeps
byte-equal to the raw corrected sweeps, labelled NovAtel rows vs the RTK records, RTK coverage of the label span,
raw image format, raw LiDAR format; reported: drops / repeats inside the label span, LiDAR stride between labels, the
INSPVAX fields, uncorrected vs corrected point counts. Exit code 1 when a MUST item fails for any drive.

    bazel run //tools/data_converter/cadc:inspect_raw -- --root-dir <raw>/cadc/cadcd \\
        --sequence-list $PWD/tools/data_converter/cadc/valid_scenes.txt --json-out /tmp/cadc_raw_inventory.json
"""

from __future__ import annotations

import json
import logging

from typing import Any, Dict, List, Optional, Tuple, cast

import click
import numpy as np

from PIL import Image
from upath import UPath

from tools.data_converter.cadc.utils import (
    RAW_REQUIRED_STREAMS,
    novatel_records_to_inspvax_layout,
    novatel_to_T_enu_imu,
    read_dataformat,
    read_novatel,
    read_novatel_records,
    read_raw_stream,
    read_timestamps_us,
    select_label_span,
    split_sequence_id,
)


RAW_STREAMS = RAW_REQUIRED_STREAMS + ("lidar_points", "novatel")
POSE_MATCH_TOL_US = 1_000
RTK_COVER_MARGIN_US = 200_000
RTK_MAX_GAP_US = 50_000
POSE_TOL_M = 0.01
POSE_TOL_DEG = 0.01


def _median_spacing_ms(ts_us: np.ndarray) -> Optional[float]:
    t = np.sort(np.asarray(ts_us, dtype=np.int64))
    return float(np.median(np.diff(t)) / 1e3) if len(t) > 1 else None


def _match(labelled: np.ndarray, raw: np.ndarray, tol_us: int) -> Tuple[np.ndarray, int]:
    """Nearest raw index per labelled timestamp and the number of labelled timestamps without a match"""
    raw = np.asarray(raw, dtype=np.int64)
    lab = np.asarray(labelled, dtype=np.int64)
    idx = np.abs(lab[:, None] - raw[None, :]).argmin(axis=1)
    return idx, int((np.abs(raw[idx] - lab) > tol_us).sum())


def inspect_drive(root_dir: UPath, sequence_id: str, raw_subdir: str = "raw") -> Dict[str, Any]:
    date, drive = split_sequence_id(sequence_id)
    drive_dir = root_dir / date / drive
    raw_dir, labeled = drive_dir / raw_subdir, drive_dir / "labeled"
    must: Dict[str, bool] = {}
    report: Dict[str, Any] = {"sequence_id": sequence_id, "must": must, "streams": {}}
    missing = [s for s in RAW_STREAMS if not (raw_dir / s / "timestamps.txt").exists()]
    must["streams_present"] = not [s for s in missing if s in RAW_REQUIRED_STREAMS]
    report["missing_streams"] = missing
    if not must["streams_present"]:
        return report

    streams = {}
    for name in RAW_STREAMS:
        if name in missing or name.startswith("novatel"):
            continue
        try:
            streams[name] = read_raw_stream(raw_dir, name)
            report["streams"][name] = {
                "records": len(streams[name].timestamps_us),
                "median_spacing_ms": _median_spacing_ms(streams[name].timestamps_us),
            }
        except ValueError as e:
            report["streams"][name] = {"error": str(e)}
    must["file_counts"] = all("error" not in v for v in report["streams"].values())
    must["rates_10hz"] = all(
        v.get("median_spacing_ms") is not None and abs(v["median_spacing_ms"] - 100.0) <= 1.0
        for k, v in report["streams"].items()
        if "error" not in v
    )

    # labelled <-> raw timestamps, label-span accounting
    exact = True
    span: Dict[str, Any] = {}
    for name, lab_name in [("lidar_points_corrected", "lidar_points")] + [
        (f"image_{i:02d}", f"image_{i:02d}") for i in range(8)
    ]:
        if name not in streams:
            exact = False
            continue
        lab_ts = read_timestamps_us(labeled / lab_name / "timestamps.txt")
        idx, misses = _match(lab_ts, streams[name].timestamps_us, 1)
        exact &= misses == 0
        kept, accounting = select_label_span(streams[name], idx)
        span[name] = {
            "misses": misses,
            "first_matched_index": int(idx[0]),
            "stride": sorted(set(np.diff(idx).tolist())),
            **accounting.to_meta(),
        }
        if name == "lidar_points_corrected":
            same = 0
            for k in range(len(lab_ts)):
                a = (labeled / "lidar_points" / "data" / f"{k:010d}.bin").read_bytes()
                same += a == streams[name].path(int(idx[k])).read_bytes()
            must["labelled_sweeps_equal_raw"] = same == len(lab_ts)
            report["labelled_sweeps_equal_raw"] = f"{same}/{len(lab_ts)}"
            first = streams[name].path(int(idx[0])).read_bytes()
            must["lidar_float32x4"] = len(first) % 16 == 0
            points = np.frombuffer(first, dtype=np.float32).reshape(-1, 4)
            report["lidar_intensity_max"] = float(points[:, 3].max()) if len(points) else None
            if "lidar_points" in streams:
                j = int(np.abs(streams["lidar_points"].timestamps_us.astype(np.int64) - int(lab_ts[0])).argmin())
                report["uncorrected_vs_corrected_points"] = [
                    len(streams["lidar_points"].path(j).read_bytes()) // 16,
                    len(points),
                ]
    must["labelled_timestamps_match"] = exact
    report["label_span"] = span

    # raw images
    formats = {}
    for i in range(8):
        name = f"image_{i:02d}"
        if name in streams and name in span:
            with Image.open(streams[name].path(span[name]["first_matched_index"])) as image:
                formats[name] = [image.mode, list(image.size)]
    report["image_formats"] = formats
    must["images_rgb_1280x1024"] = bool(formats) and all(f == ["RGB", [1280, 1024]] for f in formats.values())

    # poses: RTK vs labelled NovAtel rows, coverage
    lab_nov_ts = read_timestamps_us(labeled / "novatel" / "timestamps.txt")
    lab_rows = read_novatel(labeled / "novatel" / "data", len(lab_nov_ts))
    try:
        rows, ts, names = read_novatel_records(raw_dir / "novatel_rtk")
        layout = novatel_records_to_inspvax_layout(rows, names)
        report["rtk_fields"] = names
        report["rtk_median_spacing_ms"] = _median_spacing_ms(ts)
        idx, misses = _match(lab_nov_ts, ts, POSE_MATCH_TOL_US)
        T_lab, _ = novatel_to_T_enu_imu(lab_rows)
        T_rtk, _ = novatel_to_T_enu_imu(layout, origin_index=int(idx[0]))
        dp = float(np.linalg.norm(T_lab[:, :3, 3] - T_rtk[idx, :3, 3], axis=1).max())
        R = np.einsum("nji,njk->nik", T_lab[:, :3, :3], T_rtk[idx, :3, :3])
        dr = float(np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))).max())
        report["pose_source_check"] = {"misses": misses, "max_position_m": dp, "max_attitude_deg": dr}
        must["rtk_matches_labelled"] = misses == 0 and dp <= POSE_TOL_M and dr <= POSE_TOL_DEG
        t = np.sort(ts.astype(np.int64))
        lo = int(lab_nov_ts.min()) - RTK_COVER_MARGIN_US
        hi = int(lab_nov_ts.max()) + RTK_COVER_MARGIN_US
        inside = t[(t >= lo) & (t <= hi)]
        must["rtk_covers_label_span"] = (
            bool(len(inside)) and t[0] <= lo and t[-1] >= hi and int(np.diff(inside).max()) <= RTK_MAX_GAP_US
        )
    except (ValueError, FileNotFoundError) as e:
        report["rtk_error"] = str(e)
        must["rtk_matches_labelled"] = must["rtk_covers_label_span"] = False
    if (raw_dir / "novatel" / "dataformat.txt").exists():
        report["inspvax_fields"] = read_dataformat(raw_dir / "novatel" / "dataformat.txt")
    return report


@click.command()
@click.option("--root-dir", type=str, required=True, help="CADC root (<date>/<drive>/{labeled, raw})")
@click.option("sequence_ids", "--sequence-id", multiple=True, type=str)
@click.option("--sequence-list", type=str, default=None)
@click.option("--raw-subdir", type=str, default="raw", show_default=True)
@click.option("--json-out", type=str, default=None)
def main(
    root_dir: str, sequence_ids: Tuple[str, ...], sequence_list: Optional[str], raw_subdir: str, json_out: Optional[str]
) -> None:
    """Check the CADC raw release of the given drives (read-only)."""
    logging.basicConfig(level=logging.WARNING)
    ids: List[str] = list(sequence_ids)
    if sequence_list:
        ids += [s.strip() for s in UPath(sequence_list).read_text().splitlines() if s.strip()]
    reports: List[Dict[str, Any]] = []
    for sequence_id in ids:
        try:
            r = inspect_drive(UPath(root_dir), sequence_id, raw_subdir)
        except Exception as e:  # noqa: BLE001 -- one broken drive must not hide the others
            r = {"sequence_id": sequence_id, "must": {"readable": False}, "error": repr(e)}
        must = cast(Dict[str, bool], r["must"])
        failed = [k for k, v in must.items() if not v]
        error = f" {r['error']}" if "error" in r else ""
        click.echo(f"{sequence_id}: {'OK' if not failed else 'FAIL ' + ', '.join(failed)}{error}")
        reports.append(r)
    bad = [r["sequence_id"] for r in reports if not all(r["must"].values())]
    click.echo(f"{len(reports) - len(bad)} of {len(reports)} drives pass")
    if json_out:
        UPath(json_out).write_text(json.dumps({"drives": reports, "failed": bad}, indent=2, default=str))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
