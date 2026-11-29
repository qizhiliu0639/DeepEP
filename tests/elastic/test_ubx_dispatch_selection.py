# Copyright (c) 2026, Lu Lu
"""CPU checks for implementation selection and dispatch-only handle boundary."""

import pathlib
import shutil
import subprocess

import pytest

from deep_ep.backends.mesh_clos import elastic


def test_default_implementation(monkeypatch):
    monkeypatch.delenv("DEEPEP_LL_DISPATCH_IMPL", raising=False)
    elastic._require_low_latency_dispatch_impl()
    monkeypatch.setenv("DEEPEP_LL_DISPATCH_IMPL", "default")
    elastic._require_low_latency_dispatch_impl()


@pytest.mark.parametrize("implementation", ["", "UBX", "typo"])
def test_unknown_implementation(monkeypatch, implementation):
    monkeypatch.setenv("DEEPEP_LL_DISPATCH_IMPL", implementation)
    with pytest.raises(ValueError, match="must be default or ubx"):
        elastic._require_low_latency_dispatch_impl()


def test_ubx_selects_independent_implementation(monkeypatch):
    monkeypatch.setenv("DEEPEP_LL_DISPATCH_IMPL", "ubx")
    assert elastic._require_low_latency_dispatch_impl() == "ubx"


def test_ubx_handle_cannot_combine():
    from types import SimpleNamespace
    with pytest.raises(NotImplementedError, match="do not support Combine"):
        elastic.ElasticBuffer.combine(None, None, SimpleNamespace(dispatch_only=True))


def test_native_admission_matches_python(tmp_path, monkeypatch):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ unavailable")
    root = pathlib.Path(__file__).resolve().parents[2]
    source = tmp_path / "admission.cpp"
    source.write_text('''
#include "csrc/kernels/ep/dispatch_ubx_config.hpp"
int main() {
    try { (void)deep_ep::ubx::DispatchImplementationFromEnvironment(); }
    catch (const std::invalid_argument&) { return 2; }
    catch (const std::runtime_error&) { return 3; }
    return 0;
}
''')
    binary = tmp_path / "admission"
    subprocess.run([compiler, "-std=c++17", "-I", str(root), "-I", str(root / "deep_ep/include"), str(source), "-o", str(binary)], check=True)
    monkeypatch.delenv("DEEPEP_LL_DISPATCH_IMPL", raising=False)
    assert subprocess.run([str(binary)]).returncode == 0
    for name, code in (("default", 0), ("ubx", 0), ("invalid", 2), ("", 2)):
        monkeypatch.setenv("DEEPEP_LL_DISPATCH_IMPL", name)
        assert subprocess.run([str(binary)]).returncode == code


def test_every_static_axis_changes_session_signature(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ unavailable")
    root = pathlib.Path(__file__).resolve().parents[2]
    source = tmp_path / "signature.cpp"
    source.write_text(r'''
#include "csrc/kernels/ep/dispatch_ubx_config.hpp"
#include <cassert>
int main() {
    using namespace deep_ep::ubx;
    UBXDispatchConfig c; Shape s;
    const auto baseline = DispatchSignature(c,s);
#define CHECK_C(field) { auto other=c; ++other.field; assert(DispatchSignature(other,s)!=baseline); }
#define CHECK_S(field) { auto other=s; ++other.field; assert(DispatchSignature(c,other)!=baseline); }
    CHECK_C(remoteSendCores); CHECK_C(localSendCores); CHECK_C(relayCores); CHECK_C(recvCores);
    CHECK_C(payloadGroupSize); CHECK_C(routeGroupSize);
    CHECK_C(maxTokens); CHECK_C(relayBufferSlots); CHECK_C(recvBufferSlots); CHECK_C(recvCopyoutBatch);
    CHECK_S(ep); CHECK_S(ranksPerServer); CHECK_S(maxBatchSize); CHECK_S(numExperts);
    CHECK_S(topK); CHECK_S(hiddenSize);
    { auto o=c; o.localSendReuseRelay=!o.localSendReuseRelay; assert(DispatchSignature(o,s)!=baseline); }
    { auto o=c; o.remoteSendReuseRecv=!o.remoteSendReuseRecv; assert(DispatchSignature(o,s)!=baseline); }
    { auto o=c; o.fullSend=!o.fullSend; assert(DispatchSignature(o,s)!=baseline); }
    { auto o=s; o.prequantized=!o.prequantized; assert(DispatchSignature(c,o)!=baseline); }
}
''')
    binary = tmp_path / "signature"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(root),
                    "-I", str(root / "deep_ep/include"), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
