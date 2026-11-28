# Copyright (c) 2026, Lu Lu
"""Compile shared UBX admission/layout contracts without CANN or a device."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_ubx_layout_and_admission(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "layout.cpp"
    source.write_text(r'''
#include <deep_ep/layout/ep/ubx/workspace.hpp>
#include <cassert>
#include <cstdlib>
using namespace deep_ep::ubx;
int main() {
    constexpr Shape s;
    constexpr TokenLayout token(s);
    static_assert(token.payloadBytes == 3744);
    static_assert(token.remoteTokenStride == 4096);
    static_assert(token.localTokenStride == 4096);
    constexpr WorkspaceLayout w(s);
    static_assert(w.routeBase >= 2*1024*1024);
    static_assert(w.RelayOffset(31,127)+token.remoteTokenStride==w.recvBase);
    static_assert(w.RecvOffset(11,31,127)+token.localTokenStride==w.planningBase);
    Validate({}, s, 32, 56, 248*1024, 4ULL*1024*1024*1024, 128*1024);
    for (uint32_t m : {32,64,128,256}) {
        Shape shape=s; shape.maxBatchSize=m;
        Validate({},shape,32,56,512*1024,4ULL*1024*1024*1024,128*1024);
        WorkspaceLayout layout(shape);
        assert(layout.RecvOffset(11,31,m-1)+token.localTokenStride==layout.planningBase);
    }
    Shape tooManyRoutes=s;tooManyRoutes.maxBatchSize=256;
    try { Validate({},tooManyRoutes,32,56,248*1024,4ULL*1024*1024*1024,128*1024); assert(false); }
    catch(const std::invalid_argument&) {}
    setenv("DEEPEP_UBX_MAX_TOKENS", "-1", 1);
    try { UBXDispatchConfig::FromEnvironment(); assert(false); } catch (const std::invalid_argument&) {}
    unsetenv("DEEPEP_UBX_MAX_TOKENS");
    Shape big=s;big.maxBatchSize=16384;
    try { Validate({},big,32,56,192*1024,4ULL*1024*1024*1024,128*1024); assert(false); }
    catch(const std::invalid_argument&) {}
}
''')
    binary = tmp_path / "layout"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(root / "deep_ep/include"), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
