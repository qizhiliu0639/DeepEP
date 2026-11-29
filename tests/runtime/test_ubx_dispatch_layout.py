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
#include <deep_ep/layout/ep/ubx/traits.hpp>
#include <cassert>
#include <cstdlib>
using namespace deep_ep::ubx;
int main() {
    using Small=UBXDispatchTraits<32,16,3,32,1,128,2,1,4,1,2,false,false,1,1,1,true>;
    static_assert(Small::PacketCapacity==64 && Small::PlanBytes>=1024);
    static_assert(Small::RoutesBytes==Small::RouteRawStride);
    static_assert(Small::NumPayloadGroups==2 && Small::NumRouteGroups==4);
    static_assert(Small::RemoteSendCoresPerGroup==1);
    using Default=UBXDispatchTraits<32,16,128,384,8,3584,16,8,16,16,2,true,true,8,16,4,true>;
    static_assert(Default::OutputAuxStride==288);
    static_assert(Default::WireTokensBytes==16*4096);
    static_assert(Default::TokensBytes==Default::WireTokensBytes+16*288);
    static_assert(Small::OutputAuxStride==160);
    constexpr Shape s;
    constexpr TokenLayout token(s);
    static_assert(token.payloadBytes == 3744);
    static_assert(token.scalePaddingBytes==16 && token.weightOffset==3712);
    static_assert(token.remoteTokenStride == 4096);
    static_assert(token.localTokenStride == 4096);
    constexpr WorkspaceLayout w(s);
    static_assert(w.routeBase >= 2*1024*1024);
    static_assert(w.RelayOffset(31,127)+token.remoteTokenStride==w.recvBase);
    static_assert(w.recvBase-w.relayBase==2U*128U*4096U);
    static_assert(w.RouteLandingOffset(3)+w.routeStride==w.relayBase);
    static_assert(w.RouteOffset(31)+w.routeStride==w.routeLandingBase);
    static_assert(w.RelayOffset(0,0)==w.RelayOffset(16,0));
    static_assert(w.RelayOffset(0,0)!=w.RelayOffset(8,0));
    static_assert(w.RecvOffset(11,31,127)+token.localTokenStride==w.planningBase);
    static_assert(w.countBase >= w.planningBase + s.numExperts*4);
    static_assert(w.CountOffset(31)+w.countStride==w.countReadyBase);
    static_assert(w.CountReadyOffset(31)+32<=w.requiredBytes);
    static_assert(w.countStride==64);
    Validate({}, s, 32, 56, Default::UbBytes, 4ULL*1024*1024*1024, 128*1024);
    try { Validate({},s,32,56,Default::UbBytes-1,4ULL*1024*1024*1024,128*1024); assert(false); }
    catch(const std::invalid_argument&) {}
    for (uint32_t m : {32,64,128,256}) {
        Shape shape=s; shape.maxBatchSize=m;
        Validate({},shape,32,56,512*1024,4ULL*1024*1024*1024,128*1024);
        WorkspaceLayout layout(shape);
        assert(layout.RecvOffset(11,31,m-1)+token.localTokenStride==layout.planningBase);
    }
    for (unsigned bad : {0U,3U,4U}) {
        UBXDispatchConfig c;c.maxTokens=bad;
        try { Validate(c,s,32,56,248*1024,4ULL*1024*1024*1024,128*1024); assert(false); }
        catch(const std::invalid_argument&) {}
    }
    for (unsigned field : {0U,1U,2U,3U}) {
        UBXDispatchConfig c;
        if(field==0)c.payloadGroupSize=4;
        if(field==1)c.routeGroupSize=8;
        if(field==2){c.remoteSendCores=15;c.recvCores=17;}
        if(field==3){c.relayCores=3;c.recvCores=29;}
        try { Validate(c,s,32,56,248*1024,4ULL*1024*1024*1024,128*1024); assert(false); }
        catch(const std::invalid_argument&) {}
    }
    setenv("DEEPEP_UBX_PAYLOAD_GROUP_SIZE","8",1);
    setenv("DEEPEP_UBX_ROUTE_GROUP_SIZE","4",1);
    assert(UBXDispatchConfig::FromEnvironment().payloadGroupSize==8);
    assert(UBXDispatchConfig::FromEnvironment().routeGroupSize==4);
    unsetenv("DEEPEP_UBX_PAYLOAD_GROUP_SIZE");unsetenv("DEEPEP_UBX_ROUTE_GROUP_SIZE");
    Shape streamed=s;streamed.maxBatchSize=256;
    Validate({},streamed,32,56,248*1024,4ULL*1024*1024*1024,128*1024);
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
