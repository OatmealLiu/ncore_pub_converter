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

"""Data-free tests of the smoke-test harness: the stale-output guard and the case arguments."""

import tempfile
import unittest

from upath import UPath

from tools.data_converter.smoke_test import SMOKE_CASES, case_args, stale_outputs


class TestSmokeHarness(unittest.TestCase):
    def test_stale_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = UPath(tmp)
            self.assertEqual(stale_outputs(root, ["cadc"]), [])
            (root / "cadc").mkdir()
            self.assertEqual(stale_outputs(root, ["cadc"]), [])  # an empty folder is no stale output
            (root / "cadc" / "2019_02_27_0047").mkdir()
            self.assertEqual(stale_outputs(root, ["cadc", "pandaset"]), ["cadc"])

    def test_case_arguments(self):
        for name, case in SMOKE_CASES.items():
            self.assertTrue(case_args(case), name)  # args files resolve
        # the CADC cases run the production arguments: the 3.3 Hz labelled release
        for name in ("cadc", "cadc_2018", "cadc_0078"):
            self.assertEqual(case_args(SMOKE_CASES[name])[-2:], ["--frames", "labelled"], name)
        self.assertEqual(SMOKE_CASES["cadc_clear"].command, "cadc-clear-v4")


if __name__ == "__main__":
    unittest.main()
