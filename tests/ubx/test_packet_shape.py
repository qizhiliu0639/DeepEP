# Copyright (c) 2026, Lu Lu
"""CPU contract for shared register-scan packet shape; not SIMD hardware proof."""
import pathlib
import shutil
import subprocess
import pytest


def test_packet_shape_register_boundaries(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ unavailable")
    root = pathlib.Path(__file__).resolve().parents[2]
    binary = tmp_path / "shape"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(root / "deep_ep/include"),
                    str(root / "tests/ubx/packet_shape_test.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
