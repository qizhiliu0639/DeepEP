"""CPU contract, topology symmetry, One-Owner QP exclusivity, and device-header
compile tests for the EP16 URMA vs MTE topology benchmark."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _compile_run(tmp_path, name, code, *flags):
    cc = shutil.which("c++")
    if not cc:
        pytest.skip("requires C++17")
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(code)
    subprocess.run(
        [cc, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", *flags,
         "-I", str(ROOT / "deep_ep/include"), str(src), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_layout_peers_symmetry_bijection_and_one_owner_qps(tmp_path):
    code = r"""
#include <cassert>
#include <set>
#include <utility>
#include <deep_ep/layout/ep/ubx_ep16_urma_bench.hpp>

using namespace deep_ep::ubx_ep16_urma_bench;

int main() {
    // 1. Staggered Clos target/source must form an exact 1-to-1 bijection per wave.
    for (uint32_t step = 0U; step < 12U; ++step) {
        std::set<uint32_t> targets;
        for (uint32_t r = 0U; r < 16U; ++r) {
            const uint32_t dst = ClosStaggerTarget(r, step);
            assert(dst < 16U && !SameGroup(r, dst));
            assert(ClosStaggerSource(dst, step) == r);
            assert(targets.insert(dst).second);
        }
        assert(targets.size() == 16U);
    }

    // 2. Verify active-rank counts, zero FM leakage in Clos modes, symmetry, and One-Owner QPs.
    const uint32_t expected_active[kNumModes] = {16, 16, 4, 8, 8, 12, 16, 16, 16, 16, 16, 16, 4, 8, 12, 16, 4, 7, 10, 13};
    const uint32_t expected_primary[kNumModes] = {1, 3, 3, 6, 4, 8, 6, 6, 12, 12, 3, 3, 3, 7, 11, 15, 3, 6, 9, 12};
    const uint32_t expected_hop2[kNumModes] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 6, 0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t m = 0U; m < kNumModes; ++m) {
        const auto mode = static_cast<BenchMode>(m);
        uint32_t active_cnt = 0U;
        for (uint32_t r = 0U; r < 16U; ++r) {
            if (!RankActive(mode, r)) {
                assert(PrimaryPeers(mode, r).count == 0U);
                continue;
            }
            ++active_cnt;
            const auto p1 = PrimaryPeers(mode, r);
            assert(p1.count == (IsFanout(mode) && r!=0U ? 0U : expected_primary[m]));
            std::set<uint32_t> uniq;
            for (uint32_t i = 0U; i < p1.count; ++i) {
                const uint32_t peer = p1.peers[i];
                assert(peer < 16U && peer != r && RankActive(mode, peer));
                assert(uniq.insert(peer).second);
                if (m >= 2U && m <= 9U) assert(!SameGroup(r, peer));  // Pure Clos: zero FM leakage!
                if (mode == BenchMode::Clos4 || mode == BenchMode::Clos8SamePlane || mode == BenchMode::Clos16SamePlane)
                    assert(SamePlane(r, peer));
                if (mode == BenchMode::Clos16CrossPlane)
                    assert(!SamePlane(r, peer));
                // Symmetry: peer must also list r.
                const auto rev = PrimaryPeers(mode, peer);
                bool found = false;
                for (uint32_t j = 0U; j < rev.count; ++j) if (rev.peers[j] == r) found = true;
                if (IsFanout(mode)) {assert(!found);const auto incoming=IncomingPeers(mode,peer);assert(r==0U && incoming.count==1U && incoming.peers[0]==0U);}
                else assert(found);
            }
            const auto p2 = Hop2Peers(mode, r);
            assert(p2.count == expected_hop2[m]);
            for (uint32_t i = 0U; i < p2.count; ++i) {
                const uint32_t peer = p2.peers[i];
                assert(!SameGroup(r, peer));
                if (mode == BenchMode::Combine8x2) assert(SamePlane(r, peer));
                const auto rev = Hop2Peers(mode, peer);
                bool found = false;
                for (uint32_t j = 0U; j < rev.count; ++j) if (rev.peers[j] == r) found = true;
                assert(found);
            }

            // One-Owner QP exclusivity across all 56 cores for qps_per_peer in {1, 2}.
            for (uint32_t qps : {1U, 2U}) {
                std::set<std::pair<uint32_t, uint32_t>> owned_qps;
                uint32_t primary_assigned = 0U, hop2_assigned = 0U, stag_assigned = 0U;
                for (uint32_t c = 0U; c < kCores; ++c) {
                    const auto a = AssignCore(mode, r, c, qps);
                    if (a.role == CoreRole::PrimarySend) {
                        ++primary_assigned;
                        assert(PhysicalQp(c)==c && c<32);
                        assert(owned_qps.insert({a.peer, PhysicalQp(c)}).second);
                    } else if (a.role == CoreRole::Hop2Send) {
                        ++hop2_assigned;
                        assert(PhysicalQp(c)==c && c<32);
                        assert(owned_qps.insert({a.peer, PhysicalQp(c)}).second);
                    } else if (a.role == CoreRole::StaggeredSend) {
                        ++stag_assigned;
                    }
                }
                if (mode == BenchMode::Clos16AllStaggered) {
                    assert(stag_assigned == qps && primary_assigned == 0U && hop2_assigned == 0U);
                } else {
                    assert(primary_assigned == p1.count * qps);
                    assert(hop2_assigned == p2.count * qps);
                }
            }
        }
        assert(active_cnt == expected_active[m]);
    }

    // 3. Exact 32B-aligned SplitBytes partitioning & workspace bounds across BS=32..512.
    for (uint32_t bs : {32U, 64U, 128U, 256U, 512U}) {
        for (uint32_t m = 0U; m < kNumModes; ++m) {
            const auto mode = static_cast<BenchMode>(m);
            const auto p1 = PrimaryPeers(mode, 0U);
            for (uint32_t i = 0U; i < p1.count; ++i) {
                const uint32_t total = PrimaryLinkBytes(mode, bs, 0U, p1.peers[i]);
                assert(total % 32U == 0U);
                if (m <= 1U || m >= 10U) assert(total <= Workspace::kMaxFmLinkBytes);
                else assert(total <= Workspace::kMaxClosLinkBytes);
                for (uint32_t parts : {1U, 2U, 4U, 8U, 16U}) {
                    uint32_t sum = 0U;
                    for (uint32_t k = 0U; k < parts; ++k) {
                        const auto s = SplitBytes(total, k, parts);
                        assert(s.offset == sum && s.bytes % 32U == 0U);
                        sum += s.bytes;
                    }
                    assert(sum == total);
                }
            }
            if (mode == BenchMode::Combine4x4 || mode == BenchMode::Combine8x2) {
                const uint32_t h2 = Hop2LinkBytes(mode, bs);
                assert(h2 % 32U == 0U && h2 <= Workspace::kMaxClosLinkBytes);
            }
        }
    }
}
"""
    _compile_run(tmp_path, "urma_bench_layout", code)


def test_device_kernel_header_compiles_with_sdk_stubs(tmp_path):
    """Compile the actual device kernel header under -Wall -Wextra -Werror for all modes."""
    (tmp_path / "kernel_operator.h").write_text(r"""
#pragma once
#include <cassert>
#include <cstdint>
#define __aicore__
#define __gm__
#define __ubuf__
#define PIPE_MTE3 1
#define EVENT_ID0 0
#define EVENT_ID2 2
#define EVENT_ID3 3
namespace AscendC {
enum class HardEvent { S_MTE2, MTE2_S, S_MTE3, MTE3_S, MTE2_MTE3 };
enum class CacheMode { CACHE_MODE_DISABLE };
enum class QuePosition { VECCALC };
using TEventID = int32_t;
inline uint32_t GetBlockIdx() { return 0; }
inline int64_t GetSystemCycle() { return 100; }
template <HardEvent E> inline void SetFlag(TEventID) {}
template <HardEvent E> inline void WaitFlag(TEventID) {}
template <class T>
struct LocalTensor {
    uint8_t* p = nullptr;
    LocalTensor operator[](uint32_t i) const { return {p + i * sizeof(T)}; }
    template <class U> LocalTensor<U> ReinterpretCast() const { return {p}; }
    uint64_t GetPhyAddr() const { return reinterpret_cast<uint64_t>(p); }
    void SetValue(uint32_t, T) const {}
    T GetValue(uint32_t) const { return T(1); }
};
template <class T>
struct GlobalTensor {
    void SetGlobalBuffer(T*) {}
    void SetL2CacheHint(CacheMode) {}
};
template <QuePosition Q>
struct TBuf {
    uint8_t data[140 * 1024]{};
    template <class T> LocalTensor<T> Get() { return {data}; }
};
struct TPipe {
    template <QuePosition Q> void InitBuffer(TBuf<Q>&, uint32_t) {}
};
template <class T> inline void DataCopy(LocalTensor<T>, GlobalTensor<T>, uint32_t) {}
template <class T> inline void DataCopy(GlobalTensor<T>, LocalTensor<T>, uint32_t) {}
}
""")
    (tmp_path / "shmem.h").write_text(r"""
#pragma once
#include <cstdint>
#define ACLSHMEMX_UDMA_ODR_RO 0U
#define ACLSHMEMX_UDMA_ODR_SO 1U
struct aclshmemx_udma_op_config_t { uint32_t cqe, pad1, pad2, odr; };
inline void* aclshmem_ptr(void* p, int) { return p; }
struct aclshmemx_submit_state_t{uint32_t pending_count=0,reserved=0;};
struct aclshmemx_defer_t{aclshmemx_submit_state_t& state;};
struct aclshmemx_submit_t{aclshmemx_submit_state_t& state;};
template <class T, int Pipe, const aclshmemx_udma_op_config_t& Cfg>
inline void aclshmemx_udma_qp_put_nbi(T*, T*, T*, uint32_t, uint32_t, uint32_t, int32_t) {static_assert(Cfg.cqe==1,"Immediate NBI requires CQE");}
template <class T, int Pipe, const aclshmemx_udma_op_config_t& Cfg>
inline void aclshmemx_udma_qp_put_nbi(T*, T*, T*, uint32_t, uint32_t, uint32_t, int32_t,aclshmemx_defer_t a) {static_assert(Pipe==PIPE_MTE3&&Cfg.cqe==0,"Defer requires MTE3/noCQE");++a.state.pending_count;}
template <class T, int Pipe, const aclshmemx_udma_op_config_t& Cfg>
inline void aclshmemx_udma_qp_put_nbi(T*, T*, T*, uint32_t, uint32_t, uint32_t, int32_t,aclshmemx_submit_t a) {static_assert(Pipe==PIPE_MTE3&&Cfg.cqe==1,"Submit requires MTE3/CQE");a.state.pending_count=0;}
inline void aclshmemx_udma_qp_quiet(uint32_t, uint32_t) {}
struct aclshmemi_udma_wq_ctx_t{uint64_t state_addr=1,buf_addr=2;};
struct aclshmemi_udma_cq_ctx_t{uint64_t state_addr=3,buf_addr=4;};
struct BenchTable{uint64_t sq_ptr=1,scq_ptr=1;};
struct BenchInfo{uint32_t qp_num=32;};
inline BenchInfo* aclshmemi_udma_qp_info_fetch(){static BenchInfo info;return &info;}
inline BenchTable* aclshmemi_udma_active_table(BenchInfo*){static BenchTable table;return &table;}
inline uint32_t aclshmemi_udma_compute_slot(uint32_t peer,uint32_t){return peer;}
inline aclshmemi_udma_wq_ctx_t* aclshmemi_udma_get_qp_ctx(BenchInfo*,uint32_t,uint32_t){static aclshmemi_udma_wq_ctx_t ctx;return &ctx;}
""")
    code = r"""
#define __CCE_AICORE__ 1
#include <deep_ep/impls/ep/ubx_ep16_urma_bench.hpp>
using namespace deep_ep::ubx_ep16_urma_bench;
int main() {
    uint8_t sym[64]{};
    uint64_t timing[4]{};
    // Instantiate representative 1-hop FM, Clos, Staggered, and 2-hop Combine modes for URMA & MTE.
    RunEp16UrmaBench<BenchMode::AllToAll12, BenchTransport::Urma, 192U * 1024U>(sym, timing, 0U, 128U, 1U, 1U, 0U, 1ULL);
    RunEp16UrmaBench<BenchMode::AllToAll16, BenchTransport::Mte, 192U * 1024U>(sym, timing, 0U, 128U, 1U, 1U, 0U, 1ULL);
    RunEp16UrmaBench<BenchMode::FmAll3, BenchTransport::Urma, 192U * 1024U>(sym, timing, 0U, 128U, 1U, 1U, 0U, 1ULL);
    RunEp16UrmaBench<BenchMode::Clos16AllConcurrent, BenchTransport::Mte, 192U * 1024U>(sym, timing, 0U, 128U, 1U, 1U, 0U, 1ULL);
    RunEp16UrmaBench<BenchMode::Clos16AllStaggered, BenchTransport::Urma, 192U * 1024U>(sym, timing, 0U, 128U, 1U, 2U, 0U, 1ULL);
    RunEp16UrmaBench<BenchMode::Combine4x4, BenchTransport::Urma, 192U * 1024U>(sym, timing, 0U, 512U, 16U, 1U, 0U, 1ULL);
    RunEp16UrmaBench<BenchMode::Combine8x2, BenchTransport::Mte, 192U * 1024U>(sym, timing, 0U, 512U, 16U, 1U, 0U, 1ULL);
}
"""
    _compile_run(tmp_path, "urma_bench_device_compile", code, f"-I{tmp_path}")


def test_python_runner_byte_model_and_stats():
    sys.path.insert(0, str(ROOT / "tests/elastic"))
    import run_ep16_urma_topology_bench as runner

    assert len(runner.MODE_SPECS) == 20
    assert set(runner.SUITES["all"] + runner.SUITES["alltoall"] + runner.SUITES["fanout"]) == set(runner.MODE_SPECS.keys())

    # Check BS512 Combine 4x4 vs 8x2 byte math matches the test plan.
    b4 = runner.mode_bytes_per_rank("combine_4x4", 512)
    b8 = runner.mode_bytes_per_rank("combine_8x2", 512)
    assert b4["clos_bytes"] < b8["clos_bytes"]
    assert b4["bottleneck_fm_bytes"] < b8["bottleneck_fm_bytes"]
    assert runner.choose_chunks("combine_4x4", 32, 32) == 1
    assert runner.choose_chunks("combine_4x4", 512, 32) == 16
    assert runner.choose_chunks("clos_16_concurrent", 512, 32) == 1

    # Check rank summary skips inactive ranks (e.g. Clos4 has only 4 active ranks).
    per_rank = [[10.0, 12.0], [], [], [], [14.0, 16.0], [], [], [], [11.0, 13.0], [], [], [], [12.0, 14.0], [], [], []]
    stats = runner.summarize_ranks(per_rank, runner.mode_bytes_per_rank("clos_4", 128))
    assert stats["active_ranks"] == 4
    assert stats["slowest_mean_us"] == 15.0
    assert stats["fastest_mean_us"] == 11.0
    assert stats["spread_us"] == 4.0
    assert stats["effective_clos_gbps"] > 0.0
