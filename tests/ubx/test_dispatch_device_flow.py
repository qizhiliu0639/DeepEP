# Copyright (c) 2026, Lu Lu
"""Actual UBX device-body control flow against synchronous CPU transport doubles."""
import pathlib
import shutil
import subprocess
import pytest


@pytest.mark.parametrize("vector,hidden,fp8,split,capacity", [(False,128,1,1,3),(True,128,1,1,3),(True,3584,1,1,3),(True,4096,1,1,3),(True,7168,1,1,3),(True,3584,0,1,3),(True,128,1,2,3),(True,128,1,1,64),(True,128,1,1,256)])
def test_actual_device_body_multi_rank_multi_round(tmp_path, vector, hidden, fp8, split, capacity):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ unavailable")
    root = pathlib.Path(__file__).resolve().parents[2]
    binary = tmp_path / "dispatch_device_flow"
    subprocess.run([compiler, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread",
                    *( ["-D__CCE__"] if vector else []),
                    f"-DTEST_HIDDEN={hidden}", f"-DTEST_FP8={fp8}", f"-DTEST_SPLIT={split}", f"-DTEST_CAPACITY={capacity}",
                    "-I", str(root / "tests/ubx/device_double"),
                    "-I", str(root / "deep_ep/include"),
                    str(root / "tests/ubx/dispatch_device_flow_test.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=60)
