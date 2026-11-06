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

"""Data-free tests of the Ouster time-base check (``truckdrive-timing-check --mode ouster``, round-2 review R2-M3):
the surface selection, the verdict rules, the fail-closed report and, on a converted synthetic scene whose plates the
Aeva and Ouster units see consistently with the motion, the measured time base, the positive control (an injected
shift is reported and FAILs) and the labelled ego boxes (a swung trailer's own returns are dropped)."""

import tempfile
import unittest

from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np

from click.testing import CliRunner
from upath import UPath

from tools.data_converter.cli import cli
from tools.data_converter.truckdrive import checks
from tools.data_converter.truckdrive.checks import (
    OUSTER_DELTAS_MS,
    OUSTER_EGO_LABEL_TOL_US,
    OUSTER_EGO_PAD_M,
    OUSTER_RESIDUAL_CAP_M,
    EgoLabels,
    RigPoses,
    VerticalPlanes,
    batch_cell_passes,
    clip_unit_failures,
    judge_ouster_curve,
    ouster_check,
    ouster_clip_curves,
    ouster_report,
    shift_residuals,
    surface_patches,
    vertical_facing,
)
from tools.data_converter.truckdrive.converter import TruckDriveConverter4, TruckDriveConverter4Config
from tools.data_converter.truckdrive.synthetic_scene import SWUNG_TRAILER_LWH, make_scene, plates
from tools.data_converter.truckdrive.utils import OUSTER3


SL = "lidar_ouster_sideward_left"
DELTAS = np.asarray(OUSTER_DELTAS_MS, dtype=np.float64)


def v_curve(best_ms: float, floor: float = 0.05, slope: float = 0.004) -> List[float]:
    """A residual curve with its minimum at ``best_ms``, capped like the check's residuals"""
    return np.minimum(floor + slope * np.abs(DELTAS - best_ms), OUSTER_RESIDUAL_CAP_M).tolist()


class TestCore(unittest.TestCase):
    def test_surface_patches(self):
        gx, gz = np.meshgrid(np.arange(0.0, 2.0, 0.2), np.arange(0.0, 2.0, 0.2))
        wall = np.stack([np.full(gx.size, 5.0), gx.ravel(), gz.ravel()], axis=1)  # plane x = 5
        _, normals, ok = surface_patches(wall)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(np.abs(normals[:, 0]), 1.0, atol=1e-6)
        line = np.stack([np.zeros(20), np.zeros(20), np.arange(20) * 0.1], axis=1)  # a pole: no surface
        self.assertFalse(surface_patches(line)[2].any())
        blob = np.random.default_rng(0).normal(0.0, 0.3, (200, 3))
        self.assertLess(surface_patches(blob)[2].mean(), 0.05)
        up, travel = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        self.assertTrue(vertical_facing(normals, up, travel).all())
        self.assertFalse(vertical_facing(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]), up, travel).any())

    def test_shift_scan_on_moving_plates(self):
        """A sensor moving at 25 m/s through plates: the scan is minimal at the true time base, and at -s after the
        per-point times were shifted by s; the road and a wall along the road are never reference planes"""
        world = plates(-70.0, 400.0)
        gx, gy = np.meshgrid(np.arange(-70.0, 400.0, 0.5), np.arange(-12.0, 12.0, 0.5))
        road = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, -2.6)], axis=1)
        everything = np.concatenate([world, road])
        ts = np.arange(0, 12_000_000, 100_000)
        T = np.tile(np.eye(4), (len(ts), 1, 1))
        T[:, 0, 3] = 25.0 * ts / 1e6
        poses = RigPoses(T, ts)
        T_rig_sensor = np.eye(4)
        T_rig_sensor[:3, 3] = [1.0, 1.2, 0.3]
        t_a = 5_000_000
        aeva = everything[np.linalg.norm(everything - [25.0 * t_a / 1e6, 0, 0], axis=1) < 80.0]
        planes = VerticalPlanes(aeva, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        n_plate = int((np.linalg.norm(world - [25.0 * t_a / 1e6, 0, 0], axis=1) < 80.0).sum())
        self.assertGreater(len(planes), 0.9 * n_plate)
        self.assertFalse(np.isclose(planes.points[:, 2], -2.6).any())  # no road point is a reference plane
        sel = np.linalg.norm(world - [25.0 * t_a / 1e6, 0, 0], axis=1) < 60.0
        t_pt = t_a - 30_000 + (np.arctan2(world[sel, 1], world[sel, 0] - 25.0 * t_a / 1e6) + np.pi) / (2 * np.pi) * 1e5
        t_pt = t_pt.astype(np.int64)
        local = world[sel] - np.stack([25.0 * t_pt / 1e6, 0 * t_pt, 0 * t_pt], axis=1) - T_rig_sensor[:3, 3]
        for shift_ms in (0, 100, -100):
            res = shift_residuals(planes, poses, T_rig_sensor, local, t_pt + shift_ms * 1000)
            j = judge_ouster_curve(res.mean(axis=1).tolist())
            self.assertEqual(j["best_delta_ms"], -shift_ms)
            self.assertLess(j["contrast"], 0.1)

    def test_verdict_rules(self):
        ok = judge_ouster_curve(v_curve(0))
        self.assertTrue(batch_cell_passes(ok))
        self.assertEqual(clip_unit_failures(ok), [])
        late = judge_ouster_curve(v_curve(-100))  # one sweep: r(-100) < r(0)
        self.assertFalse(batch_cell_passes(late))
        self.assertTrue(any("r(-100 ms)" in r for r in clip_unit_failures(late)))
        early = judge_ouster_curve(v_curve(100))  # the other way: best +100 with a clean minimum
        self.assertEqual(early["best_delta_ms"], 100)
        self.assertTrue(any("best +100 ms" in r for r in clip_unit_failures(early)))
        small = judge_ouster_curve(v_curve(20))  # within +-20 ms: the clip passes, the batch cell does not
        self.assertEqual(clip_unit_failures(small), [])
        self.assertFalse(batch_cell_passes(small))
        flat = judge_ouster_curve(v_curve(60, floor=0.2, slope=0.0004))  # off, no contrast: not judged a failure
        self.assertGreater(flat["contrast"], 0.8)
        self.assertEqual(clip_unit_failures(flat), [])


def _result(clip: str, instants: Dict[str, int], curve: List[float]) -> Dict[str, Any]:
    return {
        "clip": clip,
        "batch": int(clip.split("_")[1]),
        "candidates": 50,
        "picked": 10,
        "speed_m_s": 20.0,
        "instants": [],
        "units": {u: {"tried": 10, "instants": n, "curve": curve if n else None} for u, n in instants.items()},
    }


def _without_named_waivers(test: unittest.TestCase) -> None:
    """Run a test with empty waiver tables (the production tables name real clips such as scene_28_2)"""
    for table in (checks.OUSTER_CLIP_WAIVERS, checks.OUSTER_BATCH_WAIVERS):
        patcher = mock.patch.dict(table, {}, clear=True)
        patcher.start()
        test.addCleanup(patcher.stop)


class TestFailClosed(unittest.TestCase):
    def setUp(self) -> None:
        _without_named_waivers(self)

    def test_every_clip_and_cell_has_a_status(self):
        units = list(OUSTER3)
        results = [
            _result("scene_28_1", {u: 10 for u in units}, v_curve(0)),
            _result("scene_28_2", {u: (1 if u == SL else 10) for u in units}, v_curve(0)),  # SL not measured
            _result("scene_41_2", {u: (0 if u == SL else 10) for u in units}, v_curve(0)),  # SL never measured in b41
            {"clip": "scene_41_4", "batch": None, "error": "OSError: no store", "units": {}},
        ]
        report = ouster_report(results, units)
        self.assertTrue(report["failed"])
        self.assertEqual(
            report["verdicts"],
            {"scene_28_1": "PASS", "scene_28_2": "NOT_MEASURED", "scene_41_2": "NOT_MEASURED",
             "scene_41_4": "NOT_MEASURED"},
        )  # fmt: skip
        rows = {(r.split("\t")[0], r.split("\t")[2]): r.split("\t") for r in report["units"][1:]}
        self.assertEqual(len(rows), 4 * 3)  # every clip lists every unit
        self.assertEqual(rows[("scene_28_2", SL)][3], "NOT_MEASURED")
        self.assertIn("1 usable of 10", rows[("scene_28_2", SL)][4])
        self.assertIn("error", rows[("scene_41_4", SL)][4])
        cells = {(r.split("\t")[0], r.split("\t")[1]): r.split("\t") for r in report["summary"][1:]}
        self.assertEqual(len(cells), 3 * 2)  # every unit x batch
        self.assertEqual((cells[(SL, "41")][-2], cells[(SL, "41")][-1]), ("FAIL", "not measured"))
        self.assertEqual(cells[(SL, "28")][-2], "PASS")
        self.assertEqual(cells[(SL, "28")][3], "1")  # one measured clip
        clips = {r.split("\t")[0]: r.split("\t") for r in report["clips"][1:]}
        self.assertEqual(clips["scene_28_2"][4], SL)
        self.assertIn("sideward_left=1", clips["scene_28_2"][5])

    def test_named_waivers(self):
        units = [SL]
        results = [_result("scene_28_1", {SL: 10}, v_curve(0)), _result("scene_41_2", {SL: 0}, v_curve(0))]
        with mock.patch.dict(checks.OUSTER_CLIP_WAIVERS, {("scene_41_2", SL): "test"}):
            with mock.patch.dict(checks.OUSTER_BATCH_WAIVERS, {(SL, 41): "test"}):
                report = ouster_report(results, units)
        self.assertFalse(report["failed"])
        self.assertEqual(report["verdicts"]["scene_41_2"], "PASS")
        self.assertIn("WAIVED", report["units"][2])
        self.assertTrue(any(line.startswith(f"{SL}\t41\t") and "\tWAIVED\t" in line for line in report["summary"]))

    def test_failing_clip_fails_its_cell_count(self):
        units = [SL]
        results = [_result("scene_38_2", {SL: 10}, v_curve(-100)), _result("scene_38_3", {SL: 10}, v_curve(0))]
        report = ouster_report(results, units)
        self.assertEqual(report["verdicts"], {"scene_38_2": "FAIL", "scene_38_3": "PASS"})
        cell = [line.split("\t") for line in report["summary"][1:]][0]
        self.assertEqual((cell[3], cell[4]), ("2", "1"))  # 2 measured clips, 1 fails


class TestSyntheticClip(unittest.TestCase):
    """A converted synthetic scene (old layout: velodyne rig, every sensor) with plates beside the route, and the same
    scene with its trailer swung 40 deg out of the fixed truck box, whose sides the Aeva and the Ousters see"""

    @classmethod
    def _convert(cls, name: str, **scene: Any) -> str:
        root = Path(cls._tmp.name) / f"raw_{name}"
        out = Path(cls._tmp.name) / f"old_{name}"
        make_scene(root, "scene_28_990", n_label_instants=20, structures=True, speed_mps=30.0, **scene)
        config = TruckDriveConverter4Config(
            root_dir=str(root), output_dir=str(out), no_cameras=False, camera_ids=None, no_lidars=False,
            lidar_ids=None, no_radars=True, radar_ids=None, verbose=False, debug=False, debug_port=5678,
            sequence_ids=("scene_28_990",), store_type="itar", zarr_format=2, sensor_set="all",
            min_labelled_seconds=1.0, rig_origin="source", invalid_masks=False,
        )  # fmt: skip
        TruckDriveConverter4.convert(config)
        return str(out / "scene_28_990" / "scene_28_990.json")

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="td_checks_")
        cls.meta = cls._convert("base")
        cls.meta_swung = cls._convert("swung", trailer_swing_deg=40.0, trailer_returns=True)
        cls.raw = str(Path(cls._tmp.name) / "raw_base")
        cls.raw_swung = str(Path(cls._tmp.name) / "raw_swung")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        _without_named_waivers(self)

    def test_time_base_measured_at_zero(self):
        res = ouster_clip_curves(self.meta, n_frames=4)
        self.assertEqual(res["picked"], 4)
        self.assertEqual(sorted(res["units"]), sorted(OUSTER3))
        for unit, u in res["units"].items():
            self.assertEqual(u["instants"], 4, unit)
            j = judge_ouster_curve(u["curve"])
            self.assertEqual(j["best_delta_ms"], 0, unit)
            self.assertLess(j["r0"], 0.02, unit)
            self.assertTrue(batch_cell_passes(j), unit)
        # per-instant curves are kept
        self.assertEqual(len(res["instants"]), 4)
        self.assertEqual(len(res["instants"][0]["units"][SL]["curve"]), len(OUSTER_DELTAS_MS))

    def test_positive_control_reports_the_injected_shift_and_fails(self):
        for injected_ms in (100, -100):
            report = ouster_check([self.meta], 0, 1, 4, inject_ms={SL: injected_ms}, units=[SL])
            self.assertTrue(report["failed"], injected_ms)
            self.assertEqual(report["verdicts"]["scene_28_990"], "FAIL", injected_ms)
            row = report["units"][1].split("\t")
            header = report["units"][0].split("\t")
            values = dict(zip(header, row))
            self.assertEqual(values["status"], "FAIL")
            self.assertEqual(int(values["best_delta_ms"]), -injected_ms)
            self.assertEqual(float(values["injected_ms"]), injected_ms)
            self.assertEqual(float(values["expected_best_ms"]), -injected_ms)

    def test_ego_labels_from_raw(self):
        """The labelled ego boxes per annotation file, padded, in the stored rig frame (here the velodyne frame)"""
        labels = EgoLabels.from_raw(UPath(self.raw_swung) / "scene_28_990", np.eye(4))
        self.assertEqual(len(labels), 3 + 20)  # 3 ego-only files before the labelled run
        boxes = labels.at(int(labels.times_us[5]))
        assert boxes is not None
        self.assertEqual(boxes.shape, (2, 9))  # cab and trailer
        trailer = boxes[int(np.argmax(boxes[:, 3]))]
        np.testing.assert_allclose(trailer[3:6], np.add(SWUNG_TRAILER_LWH, OUSTER_EGO_PAD_M), atol=1e-5)
        self.assertAlmostEqual(float(trailer[8]), float(np.radians(40.0)), places=5)
        first = int(labels.times_us[0])
        self.assertIsNotNone(labels.at(first - OUSTER_EGO_LABEL_TOL_US))
        self.assertIsNone(labels.at(first - OUSTER_EGO_LABEL_TOL_US - 1))  # too far from any label: fixed box only
        self.assertIsNone(EgoLabels([], []).at(first))

    def test_labelled_ego_boxes_drop_a_swung_trailer(self):
        """R2-M3 option 3: a trailer swung 40 deg lies outside the fixed truck box, so with the box alone the check
        scores the trailer's own sides; with the raw ego labels it drops them and measures exactly what it measures
        without them"""
        base = ouster_clip_curves(self.meta, n_frames=4)
        fixed_box = ouster_clip_curves(self.meta_swung, n_frames=4)
        labelled = ouster_clip_curves(self.meta_swung, n_frames=4, raw_root=self.raw_swung)

        def total(res: Dict[str, Any], key: str) -> int:
            return sum(rec["units"][u][key] for rec in res["instants"] for u in OUSTER3)

        self.assertGreater(total(fixed_box, "selected"), total(base, "selected"))
        self.assertTrue(
            any(not np.allclose(fixed_box["units"][u]["curve"], base["units"][u]["curve"]) for u in OUSTER3)
        )
        self.assertEqual(total(labelled, "selected"), total(base, "selected"))
        self.assertEqual(total(labelled, "ego_dropped"), total(fixed_box, "selected") - total(base, "selected"))
        for unit in OUSTER3:
            np.testing.assert_allclose(labelled["units"][unit]["curve"], base["units"][unit]["curve"], rtol=1e-9)
        self.assertEqual((labelled["ego_labels"], labelled["ego_instants"]), (23, 4))
        self.assertTrue(all(rec["ego_boxes"] == 2 for rec in labelled["instants"]))
        # the straight trailer of the base scene lies inside the fixed box: its labels drop nothing more
        base_labelled = ouster_clip_curves(self.meta, n_frames=4, raw_root=self.raw)
        self.assertEqual(total(base_labelled, "ego_dropped"), 0)
        for unit in OUSTER3:
            np.testing.assert_allclose(base_labelled["units"][unit]["curve"], base["units"][unit]["curve"], rtol=1e-12)
        # the report names the instants with ego labels and lists the boxes and dropped returns per instant
        report = ouster_report([labelled], list(OUSTER3))
        self.assertIn("ego labels at 4 of 4 instants (23 annotation files)", report["clips"][1])
        header = report["instants"][0].split("\t")
        rows = [dict(zip(header, line.split("\t"))) for line in report["instants"][1:]]
        self.assertTrue(all(r["ego_boxes"] == "2" for r in rows))
        self.assertEqual(sum(int(r["ego_dropped"]) for r in rows), total(labelled, "ego_dropped"))

    def test_slow_clip_is_not_measured_and_fails_closed(self):
        report = ouster_check([self.meta], 0, 1, 4, min_speed_m_s=100.0)
        self.assertTrue(report["failed"])
        self.assertEqual(report["verdicts"]["scene_28_990"], "NOT_MEASURED")
        self.assertTrue(all("\tFAIL\tnot measured" in line for line in report["summary"][1:]))

    def test_cli_writes_the_tables_and_exits_1_on_failure(self):
        out = Path(self._tmp.name) / "chk"
        out.mkdir(exist_ok=True)
        tsv = str(out / "ouster.tsv")
        args = ["--output-dir", str(out), "truckdrive-timing-check", self.meta, "--mode", "ouster", "--ouster-frames",
                "3", "--out-tsv", tsv]  # fmt: skip
        result = CliRunner().invoke(cli, args)
        self.assertEqual(result.exit_code, 0, result.output)
        for suffix in ("", ".clips.tsv", ".summary.tsv", ".instants.tsv"):
            self.assertTrue(Path(tsv + suffix).exists(), suffix)
        self.assertEqual(len(Path(tsv + ".instants.tsv").read_text().splitlines()), 1 + 3 * 3)
        result = CliRunner().invoke(cli, args + ["--inject-shift-ms", "sideward_left=-100", "--unit", "sideward_left"])
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("FAIL", Path(tsv + ".clips.tsv").read_text())


if __name__ == "__main__":
    unittest.main()
