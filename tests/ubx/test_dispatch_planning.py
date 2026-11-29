# Copyright (c) 2026, Lu Lu
# Compile shared UBX planner contracts without CANN; no hardware claims.
# 不依赖 CANN 编译并执行共用规划契约；不验证设备同步或性能。
from pathlib import Path
import shutil
import subprocess

import pytest


def test_dispatch_planning(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("UBX planner contract compilation requires g++")
    root = Path(__file__).resolve().parents[2]
    binary = tmp_path / "dispatch-planning"
    result = subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
         "-I" + str(root / "deep_ep/include"),
         str(root / "tests/ubx/dispatch_planning_test.cpp"), "-o", str(binary)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
