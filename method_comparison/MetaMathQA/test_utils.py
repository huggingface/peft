# Copyright 2026-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import os
import sys
import types
from decimal import Decimal

import pytest

import peft.utils


@pytest.fixture(scope="module")
def metamathqa_utils():
    utils_path = os.path.join(os.path.dirname(__file__), "utils.py")
    mp = pytest.MonkeyPatch()
    if importlib.util.find_spec("bitsandbytes") is None:
        mp.setitem(sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes"))
    mp.setattr(peft.utils, "infer_device", lambda: "cuda")
    try:
        spec = importlib.util.spec_from_file_location("_metamathqa_utils_under_test", utils_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        mp.undo()


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2,125", Decimal(2125)),
        ("2125", Decimal(2125)),
        ("2125.0", Decimal("2125.0")),
        ("1,234,567.89", Decimal("1234567.89")),
        ("-114,200", Decimal(-114200)),
        (" 2,125 ", Decimal(2125)),
        ("1,200/300", Decimal(4)),
    ],
)
def test_convert_to_decimal_valid_thousands_separators(metamathqa_utils, raw, expected):
    assert metamathqa_utils.convert_to_decimal(raw) == expected


@pytest.mark.parametrize("raw", ["1,2", "1234,567", "1,23", ",123", "1,234."])
def test_convert_to_decimal_malformed_commas_return_none(metamathqa_utils, raw):
    assert metamathqa_utils.convert_to_decimal(raw) is None


def test_get_accuracy_matches_across_thousands_separators(metamathqa_utils):
    accuracy = metamathqa_utils.get_accuracy(
        predictions=[
            "Step by step\nThe answer is: 2125",
            "Step by step\nThe answer is: 2,125",
            "Step by step\nThe answer is: 2125.0",
            "Step by step\nThe answer is: 114,200",
        ],
        responses=[
            "Work\n#### 2,125",
            "Work\n#### 2125",
            "Work\n#### 2,125",
            "Work\n#### 114200",
        ],
    )
    assert accuracy == 1.0
