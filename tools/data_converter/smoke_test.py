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

"""End-to-end smoke test of the dataset converters: convert one known sequence per dataset, then validate it.

The data root follows the raw-dataset layout (``<root>/pandaset/001``, ``<root>/kitti360/KITTI-360``, ...),
which is shared by the full raw copies and by small local sample copies of the same sequences. Datasets whose
input folder does not exist under the root are skipped.

    bazel run //tools/data_converter:smoke_test -- --data-root /path/to/raw --output-dir /tmp/smoke
"""

from __future__ import annotations

import json
import logging
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import click

from upath import UPath

# Importing the converters registers their subcommands on the shared CLI group
from tools.data_converter.aimotive.converter import aimotive_v4  # noqa: F401
from tools.data_converter.argoverse2.converter import argoverse2_v4  # noqa: F401
from tools.data_converter.cadc.converter import cadc_v4  # noqa: F401
from tools.data_converter.cadc_clear.converter import cadc_clear_v4  # noqa: F401
from tools.data_converter.cli import cli
from tools.data_converter.kitti360.converter import kitti360_v4  # noqa: F401
from tools.data_converter.lyft.converter import lyft_v4  # noqa: F401
from tools.data_converter.once.converter import once_v4  # noqa: F401
from tools.data_converter.pandaset.converter import pandaset_v4  # noqa: F401
from tools.data_converter.truckdrive.converter import truckdrive_v4  # noqa: F401
from tools.data_converter.validate_sequence import FAIL, PASS, ValidationReport, validate_sequences


@dataclass(frozen=True)
class SmokeCase:
    """One converter invocation on a known sequence"""

    root_subdir: str  # dataset root relative to the data root (raw-dataset layout)
    command: str  # converter subcommand
    sequence_id: str  # output sequence id (folder / meta name)
    args: Tuple[str, ...]  # subcommand arguments selecting the sequence (and limiting its size)
    # validate with --require-metadata (provenance, rig origin): converters that write the 2.0 metadata
    require_metadata: bool = False
    # skip the case unless this path exists below the dataset root (e.g. a raw release)
    required_subpath: Optional[str] = None
    # file with further subcommand arguments, relative to tools/data_converter (the full-run args)
    args_file: Optional[str] = None
    # the converter deliberately skips the sequence: PASS when its done marker lists nothing produced (with this
    # reason, if given) and no meta exists
    expect_skip: bool = False
    expect_skip_reason: Optional[str] = None
    # number of sensors (cameras + lidars + radars) the sequence must have
    expected_sensors: Optional[int] = None


SMOKE_CASES: Dict[str, SmokeCase] = {
    "pandaset": SmokeCase("pandaset", "pandaset-v4", "001", ("--sequence-id", "001"), require_metadata=True),
    # all six cameras repeat frames (21 distinct images of 80): sparse-source WARN, nothing lost
    "pandaset_054": SmokeCase("pandaset", "pandaset-v4", "054", ("--sequence-id", "054"), require_metadata=True),
    "aimotive": SmokeCase(
        "aimotive",
        "aimotive-v4",
        "20220203-144759-00.34.30-00.34.45@Cali",
        ("--sequence-id", "20220203-144759-00.34.30-00.34.45@Cali"),
    ),
    "lyft": SmokeCase(
        "lyft",
        "lyft-v4",
        "host-a101-lidar0-1241893239199111666-1241893264098084346",
        ("--sequence-id", "host-a101-lidar0-1241893239199111666-1241893264098084346"),
    ),
    "argoverse2": SmokeCase(
        "argoverse/sensor",
        "argoverse2-v4",
        "02678d04-cc9f-3148-9f95-1ba66347dff9",
        ("--split", "val", "--log-id", "02678d04-cc9f-3148-9f95-1ba66347dff9"),
        require_metadata=True,
    ),
    # the production configuration (3.3 Hz labelled release): a moving 2019 drive, a 2018 drive and a 2019 drive
    "cadc": SmokeCase(
        "cadc/cadcd",
        "cadc-v4",
        "2019_02_27_0047",
        ("--sequence-id", "2019_02_27_0047"),
        require_metadata=True,
        args_file="cadc/convert_args_ncorev2.txt",
        expected_sensors=9,
    ),
    "cadc_2018": SmokeCase(
        "cadc/cadcd",
        "cadc-v4",
        "2018_03_07_0007",
        ("--sequence-id", "2018_03_07_0007"),
        require_metadata=True,
        args_file="cadc/convert_args_ncorev2.txt",
        expected_sensors=9,
    ),
    "cadc_0078": SmokeCase(
        "cadc/cadcd",
        "cadc-v4",
        "2019_02_27_0078",
        ("--sequence-id", "2019_02_27_0078"),
        require_metadata=True,
        args_file="cadc/convert_args_ncorev2.txt",
        expected_sensors=9,
    ),
    # CADC-clear (CADC+ release, validation split): a 10 Hz and a 3.3 Hz drive
    "cadc_clear": SmokeCase(
        "cadc_raw/cadc_clear",
        "cadc-clear-v4",
        "2018_02_22_0022",
        ("--sequence-id", "2018_02_22_0022"),
        require_metadata=True,
        expected_sensors=9,
    ),
    "cadc_clear_300ms": SmokeCase(
        "cadc_raw/cadc_clear",
        "cadc-clear-v4",
        "2018_03_21_0062",
        ("--sequence-id", "2018_03_21_0062"),
        require_metadata=True,
        expected_sensors=9,
    ),
    # the 10 Hz raw streams of the same drive (needs <drive>/raw; skipped otherwise)
    "cadc_raw10hz": SmokeCase(
        "cadc/cadcd",
        "cadc-v4",
        "2019_02_27_0047",
        ("--sequence-id", "2019_02_27_0047", "--frames", "raw10hz", "--max-label-frames", "10"),
        require_metadata=True,
        required_subpath="2019_02_27/0047/raw",
    ),
    # a clip of a sequence split at recording holes (000201 has three holes > 5 s)
    "once": SmokeCase("once", "once-v4", "000201_02", ("--sequence-id", "000201_02")),
    "kitti360": SmokeCase(
        "kitti360/KITTI-360",
        "kitti360-v4",
        "2013_05_28_drive_0003_sync_000002",
        ("--sequence-id", "2013_05_28_drive_0003_sync_000002", "--max-frames", "60"),
        require_metadata=True,
    ),
    # the production configuration (21 sensors: 11 cameras, 7 Aeva, 3 Ouster; both ego labels): 10 Hz and 5 Hz labels
    "truckdrive": SmokeCase(
        "TruckDrive/TruckDrive",
        "truckdrive-v4",
        "scene_28_1",
        ("--sequence-id", "scene_28_1"),
        require_metadata=True,
        args_file="truckdrive/convert_args_ncorev2.txt",
        expected_sensors=21,
    ),
    "truckdrive_44_6": SmokeCase(
        "TruckDrive/TruckDrive",
        "truckdrive-v4",
        "scene_44_6",
        ("--sequence-id", "scene_44_6"),
        require_metadata=True,
        args_file="truckdrive/convert_args_ncorev2.txt",
        expected_sensors=21,
    ),
    # a camera without frames: skipped with a done marker
    "truckdrive_skip": SmokeCase(
        "TruckDrive/TruckDrive",
        "truckdrive-v4",
        "scene_35_33",
        ("--sequence-id", "scene_35_33"),
        args_file="truckdrive/convert_args_ncorev2.txt",
        expect_skip=True,
        expect_skip_reason="sensor_coverage",
    ),
    # cab labelled, trailer not: skipped (both ego labels are required)
    "truckdrive_skip_ego": SmokeCase(
        "TruckDrive/TruckDrive",
        "truckdrive-v4",
        "scene_35_6",
        ("--sequence-id", "scene_35_6"),
        args_file="truckdrive/convert_args_ncorev2.txt",
        expect_skip=True,
        expect_skip_reason="ego_labels_incomplete",
    ),
}


def case_args(case: SmokeCase) -> List[str]:
    """The subcommand arguments of a case, followed by those of its args file"""
    extra = (Path(__file__).parent / case.args_file).read_text().split() if case.args_file else []
    return [*case.args, *extra]


def sensor_count(meta: UPath) -> int:
    from ncore.impl.data.v4.compat import SequenceLoaderV4
    from ncore.impl.data.v4.components import SequenceComponentGroupsReader

    loader = SequenceLoaderV4(SequenceComponentGroupsReader([meta]), "default")
    return len(loader.camera_ids) + len(loader.lidar_ids) + len(loader.radar_ids)


def stale_outputs(output_root: UPath, datasets: Sequence[str]) -> List[str]:
    """Datasets whose output folder under ``output_root`` already exists and is not empty"""
    return [d for d in datasets if (output_root / d).exists() and any((output_root / d).iterdir())]


@dataclass
class SmokeResult:
    dataset: str
    status: str
    seconds: float
    message: str
    report: Optional[ValidationReport] = None


def run_case(
    dataset: str,
    case: SmokeCase,
    data_root: UPath,
    output_root: UPath,
    frames_per_sensor: int,
    overlay_dir: Optional[str],
) -> SmokeResult:
    """Convert the case's sequence and validate the result"""
    root = data_root / case.root_subdir
    if not root.exists():
        return SmokeResult(dataset, "SKIP", 0.0, f"no input folder {root}")
    if case.required_subpath is not None and not (root / case.required_subpath).exists():
        return SmokeResult(dataset, "SKIP", 0.0, f"no {root / case.required_subpath}")

    output_dir = output_root / dataset
    start = time.monotonic()
    try:
        cli.main(
            args=["--root-dir", str(root), "--output-dir", str(output_dir), case.command, *case_args(case)],
            standalone_mode=False,
        )
    except Exception as e:  # noqa: BLE001 -- a failing conversion is a smoke-test result
        logging.getLogger(__name__).exception("conversion of %s failed", dataset)
        return SmokeResult(dataset, FAIL, time.monotonic() - start, f"conversion raised {type(e).__name__}: {e}")
    seconds = time.monotonic() - start

    meta = output_dir / case.sequence_id / f"{case.sequence_id}.json"
    if case.expect_skip:
        marker = output_dir / "_done" / f"{case.sequence_id}.json"
        if meta.exists() or not marker.exists():
            return SmokeResult(
                dataset, FAIL, seconds, f"expected a skip: meta {meta.exists()}, marker {marker.exists()}"
            )
        record = json.loads(marker.read_text())
        if record.get("produced"):
            return SmokeResult(dataset, FAIL, seconds, f"expected a skip, marker lists {record['produced']}")
        reason = (record.get("skipped") or {}).get("reason")
        if case.expect_skip_reason is not None and reason != case.expect_skip_reason:
            return SmokeResult(dataset, FAIL, seconds, f"skipped with {reason}, expected {case.expect_skip_reason}")
        return SmokeResult(dataset, PASS, seconds, f"skipped as expected ({reason}) in {seconds:.0f} s")
    if not meta.exists():
        return SmokeResult(dataset, FAIL, seconds, f"no sequence meta at {meta}")
    if case.expected_sensors is not None and (n := sensor_count(meta)) != case.expected_sensors:
        return SmokeResult(dataset, FAIL, seconds, f"{n} sensors, expected {case.expected_sensors}")
    report = validate_sequences(
        [str(meta)],
        frames_per_sensor=frames_per_sensor,
        overlay_dir=overlay_dir,
        require_metadata=case.require_metadata,
    )[0]
    return SmokeResult(dataset, report.status, seconds, f"converted in {seconds:.0f} s", report)


@click.command()
@click.option(
    "--data-root", type=str, required=True, help="Root in raw-dataset layout (full raw copy or local samples)"
)
@click.option("--output-dir", type=str, required=True, help="Where converted smoke-test sequences are written")
@click.option(
    "datasets",
    "--dataset",
    multiple=True,
    type=click.Choice(sorted(SMOKE_CASES)),
    help="Datasets to test (multiple value option; all available if not specified)",
)
@click.option("--frames-per-sensor", type=int, default=5, show_default=True, help="Frames validated per sensor")
@click.option("--overlay-dir", type=str, default=None, help="Write lidar-to-camera overlay JPEGs to this folder")
def main(
    data_root: str, output_dir: str, datasets: Tuple[str, ...], frames_per_sensor: int, overlay_dir: Optional[str]
):
    """Convert one known sequence per dataset and validate the output."""
    selected = list(datasets or sorted(SMOKE_CASES))
    # converters skip sequences already converted, so old output would be validated again (round-1 F5)
    stale = stale_outputs(UPath(output_dir), selected)
    if stale:
        raise click.UsageError(f"--output-dir already holds output of {stale}: use a new, empty folder")
    results: List[SmokeResult] = []
    for dataset in selected:
        click.echo(f"### {dataset}")
        result = run_case(
            dataset, SMOKE_CASES[dataset], UPath(data_root), UPath(output_dir), frames_per_sensor, overlay_dir
        )
        if result.report is not None:
            click.echo(result.report.format())
        results.append(result)

    click.echo("\nSmoke test summary:")
    for r in results:
        click.echo(f"  {r.dataset:16s} {r.status:5s} {r.message}")
    if any(r.status == FAIL for r in results) or all(r.status == "SKIP" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
