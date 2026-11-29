# Copyright (c) 2026, Lu Lu
"""CPU slot-lifetime and delayed-readiness regression for UBX role engines."""
import pathlib
import shutil
import subprocess
import pytest


def test_role_engines(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ unavailable")
    root = pathlib.Path(__file__).resolve().parents[2]
    binary = tmp_path / "engines"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(root / "deep_ep/include"),
                    str(root / "tests/ubx/dispatch_engines_test.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
