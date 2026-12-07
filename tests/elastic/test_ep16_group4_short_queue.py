"""CPU contract, layout, and delayed-pipe verification for group4_fast short-queue
DirectWire, lazy Partial output flag init, and inline 4B Member weight."""
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _compile_run(tmp_path, name, code, *flags, include_root=True):
    cc = shutil.which("c++")
    if not cc:
        pytest.skip("requires C++17")
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(code)
    cmd = [cc, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", *flags]
    if include_root:
        cmd += ["-I", str(ROOT / "deep_ep/include")]
    cmd += [str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)


def test_host_parsers_flags_and_session_pinning(tmp_path):
    dispatch_text = (ROOT / "csrc/kernels/ep/dispatch.hpp").read_text()
    combine_text = (ROOT / "csrc/kernels/ep/combine_ep16_group4_fast.hpp").read_text()
    session_text = (ROOT / "csrc/runtime/session.hpp").read_text()

    inline_parser_start = dispatch_text.index("inline uint32_t group4_fast_inline_weight()")
    inline_parser = dispatch_text[inline_parser_start:dispatch_text.index("// Host admission.", inline_parser_start)]
    dw_start = combine_text.index("static inline uint32_t combine_ep16_group4_fast_direct_wire()")
    dw_parsers = combine_text[dw_start:combine_text.index("static void launch_combine_ep16_group4_fast(", dw_start)]
    pin_start = session_text.index("    void pin_combine_ep16_path(")
    pin_method = session_text[pin_start:session_text.index("    uint32_t pin_combine_ep16_options(", pin_start)]

    assert "-DDEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT=" in dispatch_text
    assert "-DDEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE=" in combine_text
    assert "-DDEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT=" in combine_text
    assert "-DDEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT=" in combine_text

    code = (
        "#include <cassert>\n#include <cstdint>\n#include <cstdlib>\n"
        "#include <stdexcept>\n#include <string>\n"
        + inline_parser + "\n"
        + dw_parsers + "\n"
        + "struct Session { uint32_t combine_ep16_path_ = UINT32_MAX; void check_context() {}\n"
        + pin_method + "\n};\n"
        + r"""
int main() {
    unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT");
    unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE");
    unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT");
    assert(group4_fast_inline_weight() == 0U);
    assert(combine_ep16_group4_fast_direct_wire() == 0U);
    assert(combine_ep16_group4_fast_lazy_output_init() == 0U);

    for (const char* v : {"0", "1"}) {
        setenv("DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT", v, 1);
        assert(group4_fast_inline_weight() == unsigned(v[0] - '0'));
        setenv("DEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT", v, 1);
        assert(combine_ep16_group4_fast_lazy_output_init() == unsigned(v[0] - '0'));
    }
    for (const char* v : {"0", "1", "2"}) {
        setenv("DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE", v, 1);
        assert(combine_ep16_group4_fast_direct_wire() == unsigned(v[0] - '0'));
    }
    for (const char* bad : {"", "3", "-1", "01", " 1", "1 ", "true"}) {
        setenv("DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE", bad, 1);
        bool threw = false;
        try { combine_ep16_group4_fast_direct_wire(); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }
    for (const char* bad : {"", "2", "-1", "01", "true"}) {
        setenv("DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT", bad, 1);
        bool threw = false;
        try { group4_fast_inline_weight(); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
        setenv("DEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT", bad, 1);
        threw = false;
        try { combine_ep16_group4_fast_lazy_output_init(); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }

    // Session pinning rejects changing inline_weight or applying it to non-group4 paths.
    Session s;
    s.pin_combine_ep16_path(3U, 21U, 0U, 1U);
    s.pin_combine_ep16_path(3U, 21U, 0U, 1U);
    bool mismatch = false;
    try { s.pin_combine_ep16_path(3U, 21U, 0U, 0U); } catch (const std::runtime_error&) { mismatch = true; }
    assert(mismatch);
    Session s2;
    bool bad_path = false;
    try { s2.pin_combine_ep16_path(1U, 28U, 0U, 1U); } catch (const std::invalid_argument&) { bad_path = true; }
    assert(bad_path);
}
"""
    )
    _compile_run(tmp_path, "host_parsers", code, include_root=False)


def test_python_inline_weight_handle_check(monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT))
    from deep_ep.backends.ubx.elastic import _check_group4_inline_weight, _parse_group4_inline_weight

    monkeypatch.delenv("DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT", raising=False)
    assert _parse_group4_inline_weight() == 0
    assert _check_group4_inline_weight(SimpleNamespace(ubx_group4_inline_weight=0)) == 0
    assert _check_group4_inline_weight(SimpleNamespace()) == 0

    monkeypatch.setenv("DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT", "1")
    assert _parse_group4_inline_weight() == 1
    assert _check_group4_inline_weight(SimpleNamespace(ubx_group4_inline_weight=1)) == 1
    with pytest.raises(ValueError, match="inline weight differs"):
        _check_group4_inline_weight(SimpleNamespace(ubx_group4_inline_weight=0))
    monkeypatch.setenv("DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT", "2")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        _parse_group4_inline_weight()


@pytest.mark.parametrize("direct_wire", [0, 1, 2])
@pytest.mark.parametrize("lazy_init", [0, 1])
@pytest.mark.parametrize("inline_weight", [0, 1])
def test_layout_and_ring_sizing(tmp_path, direct_wire, lazy_init, inline_weight):
    code = r"""
#include <cassert>
#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>
namespace g = deep_ep::ubx_combine_ep16::group4_fast;
int main() {
    static_assert(g::kUbBytes <= 192U * 1024U);
    static_assert(g::kInlineWeightWireOffset == 7616U);
    static_assert(g::DirectWireRing(0U) == 0U);
    static_assert(g::DirectWireRing(1U) == 1U);
    static_assert(g::DirectWireRing(2U) == 2U);
    static_assert(g::DirectWireRing(8U) == 2U);
    static_assert(g::DirectWireRing(9U) == 6U);
    static_assert(g::DirectWireRing(128U) == 6U);
    assert(g::kDirectWireMode == DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE);
    assert(g::kLazyOutputInit == (DEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT != 0));
    assert(g::kInlineWeight == (DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT != 0));
}
"""
    _compile_run(
        tmp_path,
        f"layout_{direct_wire}_{lazy_init}_{inline_weight}",
        code,
        "-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16",
        "-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK=3",
        "-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE=1",
        "-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS=6",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE={direct_wire}",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT={lazy_init}",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT={inline_weight}",
    )


@pytest.mark.parametrize("direct_wire", [0, 1, 2])
@pytest.mark.parametrize("inline_weight", [0, 1])
def test_sender_direct_wire_and_inline_weight_delayed_pipes(tmp_path, direct_wire, inline_weight):
    """Run production group4_fast_send + direct_send with delayed pipe queues."""
    stub_dir = tmp_path / "deep_ep/impls/ep"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "ubx_combine_ep16_group4_fast_io.hpp").write_text(r"""
#pragma once
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <vector>
#define __aicore__
#define EP_DEVICE_ASSERT(x) assert(x)
struct Q {
    unsigned issued = 0, done = 0;
    std::deque<std::pair<unsigned, std::function<void()>>> tasks;
    void add(std::function<void()> f) { tasks.push_back({++issued, f}); }
    void drain(unsigned n) {
        while (done < n) {
            assert(!tasks.empty());
            auto t = tasks.front();
            tasks.pop_front();
            assert(t.first == done + 1);
            t.second();
            ++done;
        }
    }
};
inline Q m2, m3, vec;
inline unsigned flagDupCalls = 0;
namespace AscendC {
enum class HardEvent { V_MTE2, MTE2_V, MTE3_V, V_MTE3, V_S, S_V, MTE3_S, S_MTE2, MTE2_S, S_MTE3, MTE3_MTE2, MTE2_MTE3 };
template <class T>
struct LocalTensor {
    uint8_t* p;
    LocalTensor operator[](unsigned i) const { return {p + i * sizeof(T)}; }
    template <class U>
    LocalTensor<U> ReinterpretCast() const { return {p}; }
    T GetValue(unsigned i) const { T x; std::memcpy(&x, p + i * sizeof(T), sizeof(T)); return x; }
    void SetValue(unsigned i, T x) const { std::memcpy(p + i * sizeof(T), &x, sizeof(T)); }
};
struct GlobalTensor { uint8_t* p; };
struct DataCopyParams { uint16_t n, len, src, dst; };
struct CopyParams { unsigned a, b, d, s; };
inline bool allocated[12][8]{}, flags[12][8]{};
inline unsigned fence[12][8]{};
template <HardEvent E>
void SetFlag(int i) {
    assert(i >= 0 && i < 8 && !flags[int(E)][i]);
    flags[int(E)][i] = true;
    if constexpr (E == HardEvent::V_MTE2 || E == HardEvent::V_MTE3 || E == HardEvent::V_S) fence[int(E)][i] = vec.issued;
    else if constexpr (E == HardEvent::MTE2_V || E == HardEvent::MTE2_S || E == HardEvent::MTE2_MTE3) fence[int(E)][i] = m2.issued;
    else if constexpr (E == HardEvent::MTE3_V || E == HardEvent::MTE3_S || E == HardEvent::MTE3_MTE2) fence[int(E)][i] = m3.issued;
    else fence[int(E)][i] = 0;
}
template <HardEvent E>
void WaitFlag(int i) {
    assert(i >= 0 && i < 8 && flags[int(E)][i]);
    flags[int(E)][i] = false;
    if constexpr (E == HardEvent::V_MTE2 || E == HardEvent::V_MTE3 || E == HardEvent::V_S) vec.drain(fence[int(E)][i]);
    else if constexpr (E == HardEvent::MTE2_V || E == HardEvent::MTE2_S || E == HardEvent::MTE2_MTE3) m2.drain(fence[int(E)][i]);
    else if constexpr (E == HardEvent::MTE3_V || E == HardEvent::MTE3_S || E == HardEvent::MTE3_MTE2) m3.drain(fence[int(E)][i]);
}
template <class T>
void Duplicate(LocalTensor<T> d, T v, unsigned n) {
    vec.add([=] { for (unsigned i = 0; i < n; ++i) d.SetValue(i, v); });
}
template <class T>
void Duplicate(LocalTensor<T> d, T v, uint64_t* mask, uint8_t repeat, unsigned, unsigned stride) {
    assert(mask[0] == 255 && mask[1] == 0);
    ++flagDupCalls;
    vec.add([=] { for (unsigned r = 0; r < repeat; ++r) for (unsigned i = 0; i < 8; ++i) d.SetValue(r * stride * 8 + i, v); });
}
inline void Copy(LocalTensor<int32_t> d, LocalTensor<int32_t> s, uint64_t mask, uint8_t repeats, CopyParams p) {
    vec.add([=] { for (unsigned r = 0; r < repeats; ++r) for (unsigned i = 0; i < mask; ++i) d.SetValue(r * p.d * 8 + i, s.GetValue(r * p.s * 8 + i)); });
}
inline void DataCopy(LocalTensor<uint8_t> d, GlobalTensor s, DataCopyParams p) {
    m2.add([=] { for (unsigned i = 0; i < p.n; ++i) std::memcpy(d.p + i * (p.len + p.dst) * 32, s.p + i * (p.len + p.src) * 32, p.len * 32); });
}
}
struct Pipe {
    template <AscendC::HardEvent E>
    int AllocEventID() {
        for (int i = 0; i < 8; ++i) if (!AscendC::allocated[int(E)][i]) { AscendC::allocated[int(E)][i] = true; return i; }
        assert(false);
        return -1;
    }
    template <AscendC::HardEvent E>
    void ReleaseEventID(int i) {
        assert(AscendC::allocated[int(E)][i] && !AscendC::flags[int(E)][i]);
        AscendC::allocated[int(E)][i] = false;
    }
};
inline Pipe* GetTPipePtr() { static Pipe p; return &p; }
namespace deep_ep::ubx_ep16 {
template <AscendC::HardEvent E>
void Sync() {
    int id = GetTPipePtr()->AllocEventID<E>();
    AscendC::SetFlag<E>(id);
    AscendC::WaitFlag<E>(id);
    GetTPipePtr()->ReleaseEventID<E>(id);
}
}
namespace deep_ep::ubx_combine_ep16 {
constexpr unsigned kRawDataBytes = 7168, kHidden = 3584, kTopK = 8, kMaxBs = 128;
struct WorkRange { unsigned begin, count; };
inline WorkRange SplitRange(unsigned n, unsigned c, unsigned p) { return {n * c / p, n * (c + 1) / p - n * c / p}; }
namespace direct {
namespace sync = deep_ep::ubx_ep16;
constexpr unsigned kSendInputs = 2, kSendWires = 16, kWireRetireWidth = 2, kWireRetireGroups = 8, kPackedEvents = 8;
constexpr unsigned kPacketBytes = 7680, kPayloadBytes = 7200, kInputStride = 7424, kMaxLocalRows = 16384, kMaxRowsPerSender = 684, kNoToken = UINT32_MAX;
constexpr bool kBatchEntry = true, kFlatSend = false;
struct Bank { uint64_t Raw(unsigned t, unsigned k) const { return (uint64_t(t) * 8 + k) * 7680; } };
inline unsigned Target(unsigned r, unsigned c, unsigned s) { return (r + c + s) & 15; }
struct SendLayout { static constexpr unsigned metadata = 0, input = 22016, wire = 22016 + 2 * 7424, scratch = wire + 16 * 7680, bytes = scratch + 4096; };
struct Context { const uint64_t* peer_bases; uint8_t *expert_out, *send_counts, *row_meta, *source_plan, *source_weights, *y_out; unsigned rank, bs, capacity_rows, core, send_cores, recv_cores, generation; };
inline bool PrefetchBankCredits(const Context&, const Bank&, AscendC::LocalTensor<uint8_t>) { return false; }
inline void AcquireBankCredits(const Context&, const Bank&, unsigned, AscendC::LocalTensor<uint8_t>, bool) {}
inline AscendC::GlobalTensor Input(uint64_t a) { return {reinterpret_cast<uint8_t*>(a)}; }
inline AscendC::GlobalTensor Output(uint64_t a) { return Input(a); }
inline void Load(uint64_t a, AscendC::LocalTensor<uint8_t> d, unsigned n) { m2.add([=] { std::memcpy(d.p, reinterpret_cast<void*>(a), n); }); }
inline void Read(uint64_t a, AscendC::LocalTensor<uint8_t> d, unsigned n) { m2.add([=] { std::memcpy(d.p, reinterpret_cast<void*>(a), n); }); m2.drain(m2.issued); }
inline void Store(uint64_t a, AscendC::LocalTensor<uint8_t> s, unsigned n) {
    std::vector<uint8_t> snap(s.p, s.p + n);
    m3.add([=] {
        // Verify sender did not clobber UB wire buffer while MTE3 Store was in flight.
        assert(std::memcmp(snap.data(), s.p, n) == 0);
        std::memcpy(reinterpret_cast<void*>(a), s.p, n);
    });
}
}
namespace group4_fast {
namespace d = direct;
namespace sync = deep_ep::ubx_ep16;
using d::Input; using d::Load; using d::Read; using d::Store;
constexpr unsigned kPacketBytes = d::kPacketBytes, kInlineWeightWireOffset = 7616;
inline constexpr unsigned DirectWireRing(unsigned count) { return count == 0 ? 0 : (count <= 8 ? (count < 2 ? count : 2) : 6); }
struct Context { const uint64_t* peer_bases; uint8_t *expert_out, *send_counts, *row_meta, *source_plan, *source_weights, *owner_weights, *y_out; unsigned rank, bs, capacity_rows, core, member_cores, generation, local_rows; };
struct Bank {
    uint64_t Raw(unsigned t, unsigned k) const { return (uint64_t(t) * 8 + k) * 7680; }
    uint64_t Member(unsigned s, unsigned t, unsigned k) const { return (8ULL << 20) + ((uint64_t(s) * 128 + t) * 8 + k) * 7680; }
};
}
}
""")
    (stub_dir / "ubx_combine_ep16_direct_io.hpp").write_text("#pragma once\n")
    code = r"""
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_send.hpp>
using namespace deep_ep::ubx_combine_ep16;
using namespace group4_fast;
int main() {
    // Test short queue (count=5 on core 0) and long queue (count=12 on core 0),
    // covering FM Member + LocalDirect and Clos ClosDirect.
    for (unsigned rowsPerCore : {1U, 2U, 5U, 8U, 12U}) {
        const unsigned rank = 6, bs = 32, totalRows = rowsPerCore * 21U;
        std::vector<uint8_t> gm(160ULL << 20, 0), expert(totalRows * 7168U), ub(d::SendLayout::bytes, 0xA5);
        for (unsigned r = 0; r < totalRows; ++r)
            for (unsigned b = 0; b < 7168U; ++b) expert[r * 7168U + b] = uint8_t((r * 37U + b * 13U) & 255U);
        std::vector<uint32_t> meta(totalRows * 8U, 0);
        for (unsigned r = 0; r < totalRows; ++r) {
            unsigned source = (r % 3U == 0U) ? 0U : ((r % 3U == 1U) ? 7U : 12U);
            unsigned token = (r / 8U) % bs, k = r % 8U;
            float w = 0.125f * float((r % 17U) + 1U);
            uint32_t wbits; std::memcpy(&wbits, &w, 4);
            // r%3==0 -> Member to reducer 7; r%3==1 -> LocalDirect to 7; r%3==2 -> ClosDirect to 12.
            unsigned word = (r % 3U == 0U) ? (3U | (7U << 11U)) : ((r % 3U == 1U) ? 1U : 1U);
            meta[r * 8U + 0U] = source; meta[r * 8U + 1U] = token; meta[r * 8U + 2U] = k;
            meta[r * 8U + 3U] = wbits; meta[r * 8U + 4U] = rank * 24U + (r % 24U); meta[r * 8U + 5U] = word;
        }
        std::array<uint64_t, 16> peers{};
        for (unsigned p = 0; p < 16; ++p) peers[p] = uint64_t(gm.data());
        flagDupCalls = 0;
        Context ctx{peers.data(), expert.data(), nullptr, reinterpret_cast<uint8_t*>(meta.data()),
                    nullptr, nullptr, nullptr, nullptr, rank, bs, totalRows, 0U, 21U, 1U, totalRows};
        RunSend(ctx, Bank{}, {ub.data()});
        assert(m2.done == m2.issued && m3.done == m3.issued && vec.done == vec.issued);
        // Count packets belonging to core 0 (FM): r%3==0 (Member) or r%3==1 (LocalDirect).
        auto rng = SplitRange(totalRows, 0U, 21U);
        unsigned fmCount = 0;
        for (unsigned r = rng.begin; r < rng.begin + rng.count; ++r) {
            if (r % 3U == 2U) continue;
            ++fmCount;
            unsigned source = meta[r * 8U], token = meta[r * 8U + 1U], k = meta[r * 8U + 2U];
            uint64_t off = (r % 3U == 0U) ? Bank{}.Member(source, token, k) : Bank{}.Raw(token, k);
            const uint8_t* pkt = gm.data() + off;
            // Verify all 15 blocks: 14*480B + 448B payload + 1.0f flags.
            for (unsigned blk = 0; blk < 15U; ++blk) {
                unsigned payloadLen = blk < 14U ? 480U : 448U;
                assert(std::memcmp(pkt + blk * 512U, expert.data() + r * 7168U + blk * 480U, payloadLen) == 0);
                for (unsigned f = 0; f < 8U; ++f) {
                    float fv; std::memcpy(&fv, pkt + blk * 512U + 480U + f * 4U, 4);
                    assert(fv == 1.0f);
                }
            }
#if DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT
            uint32_t gotWeight; std::memcpy(&gotWeight, pkt + 7616U, 4);
            assert(gotWeight == meta[r * 8U + 3U]);
#endif
        }
#if DEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE
        assert(flagDupCalls == DirectWireRing(fmCount));
#else
        if (fmCount) assert(flagDupCalls == 16U);
#endif
        // Also exercise Clos core 21.
        flagDupCalls = 0;
        ctx.core = 21U;
        RunSend(ctx, Bank{}, {ub.data()});
        assert(m2.done == m2.issued && m3.done == m3.issued && vec.done == vec.issued);
        for (int e = 0; e < 12; ++e) for (int id = 0; id < 8; ++id) { assert(!AscendC::allocated[e][id] && !AscendC::flags[e][id]); }
    }
}
"""
    _compile_run(
        tmp_path,
        f"sender_{direct_wire}_{inline_weight}",
        code,
        f"-I{tmp_path}",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_DIRECT_WIRE={direct_wire}",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT={inline_weight}",
    )


@pytest.mark.parametrize("lazy_init", [0, 1])
@pytest.mark.parametrize("inline_weight", [0, 1])
def test_receiver_lazy_init_and_inline_weight_exact(tmp_path, lazy_init, inline_weight):
    """Verify PartialStage + FinalStage with lazy output flags and inline Member weights,
    including idle Partial core (left==0) and >kLanes (count=8) wraparound."""
    stub = tmp_path / "deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp"
    stub.parent.mkdir(parents=True, exist_ok=True)
    stub.write_text(r"""
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <vector>
#define __aicore__
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#define EP_DEVICE_ASSERT(x) assert(x)
#define PIPE_V 1
struct bfloat16_t { uint16_t bits; };
inline float fp(bfloat16_t b) { uint32_t x = uint32_t(b.bits) << 16; float f; std::memcpy(&f, &x, 4); return f; }
inline bfloat16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffU + ((u >> 16) & 1U); return {uint16_t(u >> 16)}; }
struct Q {
    unsigned issued = 0, done = 0;
    std::deque<std::pair<unsigned, std::function<void()>>> tasks;
    void add(std::function<void()> f) { tasks.push_back({++issued, f}); }
    void drain(unsigned n) { while (done < n) { assert(!tasks.empty()); auto t = tasks.front(); tasks.pop_front(); assert(t.first == done + 1); t.second(); ++done; } }
};
inline Q m2, m3, vec;
inline unsigned outputFlagDups = 0, ownerWeightLoads = 0;
namespace AscendC {
enum class HardEvent { V_MTE2, MTE2_V, MTE3_V, V_MTE3, V_S, MTE3_S, S_MTE2, MTE2_S, S_MTE3, MTE3_MTE2 };
enum class RoundMode { CAST_NONE, CAST_RINT };
template <class T>
struct LocalTensor {
    uint8_t* p;
    LocalTensor operator[](unsigned i) const { return {p + i * sizeof(T)}; }
    template <class U>
    LocalTensor<U> ReinterpretCast() const { return {p}; }
    T GetValue(unsigned i) const { T x; std::memcpy(&x, p + i * sizeof(T), sizeof(T)); return x; }
    void SetValue(unsigned i, T x) const { std::memcpy(p + i * sizeof(T), &x, sizeof(T)); }
};
struct GlobalTensor { uint8_t* p; };
struct DataCopyParams { uint16_t n, len, src, dst; };
struct CopyParams { unsigned a, b, d, s; };
inline bool allocated[10][8]{}, flags[10][8]{};
inline unsigned fence[10][8]{};
template <HardEvent E>
void SetFlag(int i) {
    assert(i >= 0 && i < 8 && !flags[int(E)][i]);
    flags[int(E)][i] = true;
    if constexpr (E == HardEvent::V_MTE2 || E == HardEvent::V_MTE3 || E == HardEvent::V_S) fence[int(E)][i] = vec.issued;
    else if constexpr (E == HardEvent::MTE2_V || E == HardEvent::MTE2_S) fence[int(E)][i] = m2.issued;
    else if constexpr (E == HardEvent::MTE3_V || E == HardEvent::MTE3_S || E == HardEvent::MTE3_MTE2) fence[int(E)][i] = m3.issued;
    else fence[int(E)][i] = 0;
}
template <HardEvent E>
void WaitFlag(int i) {
    assert(i >= 0 && i < 8 && flags[int(E)][i]);
    flags[int(E)][i] = false;
    if constexpr (E == HardEvent::V_MTE2 || E == HardEvent::V_MTE3 || E == HardEvent::V_S) vec.drain(fence[int(E)][i]);
    else if constexpr (E == HardEvent::MTE2_V || E == HardEvent::MTE2_S) m2.drain(fence[int(E)][i]);
    else if constexpr (E == HardEvent::MTE3_V || E == HardEvent::MTE3_S || E == HardEvent::MTE3_MTE2) m3.drain(fence[int(E)][i]);
}
template <int P> void PipeBarrier() { vec.drain(vec.issued); }
template <class T> void Duplicate(LocalTensor<T> d, T v, unsigned n) { vec.add([=] { for (unsigned i = 0; i < n; ++i) d.SetValue(i, v); }); }
template <class T> void Duplicate(LocalTensor<T> d, T v, uint64_t* mask, uint8_t repeat, unsigned, unsigned stride) {
    assert(mask[0] == 255 && mask[1] == 0);
    ++outputFlagDups;
    vec.add([=] { for (unsigned r = 0; r < repeat; ++r) for (unsigned i = 0; i < 8; ++i) d.SetValue(r * stride * 8 + i, v); });
}
inline void DataCopy(LocalTensor<uint8_t> d, GlobalTensor s, DataCopyParams p) {
    m2.add([=] { for (unsigned i = 0; i < p.n; ++i) std::memcpy(d.p + i * (p.len + p.dst) * 32, s.p + i * (p.len + p.src) * 32, p.len * 32); });
}
inline void DataCopy(GlobalTensor d, LocalTensor<uint8_t> s, DataCopyParams p) {
    m3.add([=] { for (unsigned i = 0; i < p.n; ++i) std::memcpy(d.p + i * (p.len + p.dst) * 32, s.p + i * (p.len + p.src) * 32, p.len * 32); });
}
inline void Copy(LocalTensor<int32_t> d, LocalTensor<int32_t> s, uint64_t mask, uint8_t repeats, CopyParams p) {
    vec.add([=] { for (unsigned r = 0; r < repeats; ++r) for (unsigned i = 0; i < mask; ++i) d.SetValue(r * p.d * 8 + i, s.GetValue(r * p.s * 8 + i)); });
}
inline void ReduceSum(LocalTensor<float> d, LocalTensor<float> s, LocalTensor<float>, unsigned mask, unsigned repeat, unsigned stride) {
    vec.add([=] { float v = 0; for (unsigned r = 0; r < repeat; ++r) for (unsigned i = 0; i < mask; ++i) v += s.GetValue(r * stride * 8 + i); d.SetValue(0, v); });
}
inline void Cast(LocalTensor<float> d, LocalTensor<bfloat16_t> s, RoundMode, unsigned n) { vec.add([=] { for (unsigned i = 0; i < n; ++i) d.SetValue(i, fp(s.GetValue(i))); }); }
inline void Cast(LocalTensor<bfloat16_t> d, LocalTensor<float> s, RoundMode, unsigned n) { vec.add([=] { for (unsigned i = 0; i < n; ++i) d.SetValue(i, bf(s.GetValue(i))); }); }
inline void Muls(LocalTensor<float> d, LocalTensor<float> s, float w, unsigned n) { vec.add([=] { for (unsigned i = 0; i < n; ++i) d.SetValue(i, s.GetValue(i) * w); }); }
inline void Add(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, unsigned n) { vec.add([=] { for (unsigned i = 0; i < n; ++i) d.SetValue(i, a.GetValue(i) + b.GetValue(i)); }); }
}
struct Pipe {
    template <AscendC::HardEvent E> int AllocEventID() { for (int i = 0; i < 7; ++i) if (!AscendC::allocated[int(E)][i]) { AscendC::allocated[int(E)][i] = true; return i; } assert(false); return -1; }
    template <AscendC::HardEvent E> void ReleaseEventID(int i) { assert(AscendC::allocated[int(E)][i] && !AscendC::flags[int(E)][i]); AscendC::allocated[int(E)][i] = false; }
};
inline Pipe* GetTPipePtr() { static Pipe p; return &p; }
namespace deep_ep::ubx_combine_ep16::group4_fast {
constexpr unsigned kPlanMask = 1, kMaxBs = 128, kLanes = 6, kTopK = 8, kHidden = 3584, kRawDataBytes = 7168, kInputStride = 7424, kPacketBytes = 7680, kFlagBlocks = 120, kFlagWords = 960, kNoRow = UINT32_MAX, kTaskSlots = 56, kRecvCores = 28, kMetadataBatch = 1024;
constexpr bool kTightProbe = true;
constexpr unsigned kOutputSlots = 6;
struct FlagSpan { unsigned low, count; };
inline FlagSpan TightSpan(unsigned m) { m &= 255; if (!m) return {0, 0}; unsigned lo = 0, hi = 7; while (!(m & (1U << lo))) ++lo; while (!(m & (1U << hi))) --hi; return {lo, hi - lo + 1}; }
struct RecvLayout { static constexpr unsigned rows = 0, owners = 1792, words = 2048, metadata = 2304, plans = 35072, weights = 35584, ownerWeights = 39680, pending = 41472, flags = 41728, sum = 45824, work = 46080, zero = 48128, acc = 52224, cast = 66560, product = 80896, input = 95232, output = input + 6 * 7424, bf16 = output + kOutputSlots * 7680, scratch = bf16 + 7424, bytes = scratch + 512; };
struct Context { const uint64_t* peer_bases; uint8_t *expert_out, *send_counts, *row_meta, *source_plan, *source_weights, *owner_weights, *y_out; unsigned rank, bs, capacity_rows, core, member_cores, generation, local_rows; };
struct WorkRange { unsigned begin, count; };
inline WorkRange SplitRange(unsigned n, unsigned c, unsigned p) { return {n * c / p, n * (c + 1) / p - n * c / p}; }
namespace direct { constexpr unsigned kMaxLocalRows = 16384; }
namespace plan = deep_ep::ubx_ep16::group4_fast;
inline unsigned SourceRank(unsigned i, unsigned local) { return plan::RemoteSource(i, local); }
inline unsigned Popcount8(unsigned x) { return __builtin_popcount(x & 255); }
struct Bank {
    unsigned rank = 6;
    uint64_t Raw(unsigned t, unsigned k) const { return (uint64_t(t) * 8 + k) * 7680; }
    uint64_t Member(unsigned s, unsigned t, unsigned k) const { return (8ULL << 20) + ((uint64_t(plan::RemoteIndex(s, rank)) * 128 + t) * 8 + k) * 7680; }
};
inline AscendC::GlobalTensor Input(uint64_t a) { return {reinterpret_cast<uint8_t*>(a)}; }
inline AscendC::GlobalTensor Output(uint64_t a) { return Input(a); }
inline void Load(uint64_t a, AscendC::LocalTensor<uint8_t> d, unsigned n) { if (n == 32) ++ownerWeightLoads; m2.add([=] { std::memcpy(d.p, reinterpret_cast<void*>(a), n); }); }
inline void Read(uint64_t a, AscendC::LocalTensor<uint8_t> d, unsigned n) { m2.add([=] { std::memcpy(d.p, reinterpret_cast<void*>(a), n); }); m2.drain(m2.issued); }
inline void Store(uint64_t a, AscendC::LocalTensor<uint8_t> s, unsigned n) { std::vector<uint8_t> b(s.p, s.p + n); m3.add([=] { assert(std::memcmp(b.data(), s.p, n) == 0); std::memcpy(reinterpret_cast<void*>(a), s.p, n); }); }
namespace sync { template <AscendC::HardEvent E> void Sync() { AscendC::SetFlag<E>(7); AscendC::WaitFlag<E>(7); } }
}
""")
    code = r"""
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_recv.hpp>
using namespace deep_ep::ubx_combine_ep16::group4_fast;
static void packMember(uint8_t* dst, const std::vector<bfloat16_t>& vals, float w) {
    std::memset(dst, 0, 7680);
    for (unsigned blk = 0; blk < 15U; ++blk) {
        unsigned elems = blk < 14U ? 240U : 224U;
        std::memcpy(dst + blk * 512U, vals.data() + blk * 240U, elems * 2U);
        for (unsigned f = 0; f < 8U; ++f) { float one = 1.0f; std::memcpy(dst + blk * 512U + 480U + f * 4U, &one, 4); }
    }
    std::memcpy(dst + 7616U, &w, 4);
}
int main() {
    const unsigned rank = 6, bs = 32, source = 0, token = 5;
    // Task has all 8 k bits: k=0 (local owner), k=3 (local), k=1,2,4,5,6,7 (6 remote Members -> 8 total > kLanes=6!).
    std::vector<uint8_t> gm(110ULL << 20, 0), ub(RecvLayout::bytes + 64, 0xA5), out(bs * 7168U, 0);
    std::array<uint64_t, 16> bases{}; bases.fill(uint64_t(gm.data()));
    std::vector<uint32_t> plans(bs, 0U), meta(2 * 8U, 0);
    std::vector<float> sourceWeights(bs * 8U, 0.0f), ownerWeights(2 * 8U, 0.0f);
    std::vector<bfloat16_t> expert(2 * 3584U);
    float weights[8] = {0.5f, -0.25f, 0.75f, 0.125f, -0.5f, 0.375f, 0.25f, -0.125f};
    std::vector<bfloat16_t> vals[8];
    for (unsigned k = 0; k < 8U; ++k) {
        vals[k].resize(3584U);
        for (unsigned h = 0; h < 3584U; ++h) vals[k][h] = bf(float(((k + 1) * 3 + (h % 11)) - 10) * 0.25f);
        ownerWeights[k] = weights[k];
    }
    std::memcpy(expert.data(), vals[0].data(), 7168U);
    std::memcpy(expert.data() + 3584U, vals[3].data(), 7168U);
    Bank bank{rank};
    for (unsigned k : {1U, 2U, 4U, 5U, 6U, 7U}) packMember(gm.data() + bank.Member(source, token, k), vals[k], weights[k]);
    unsigned word = 0xffU | (0U << 8U) | (rank << 11U);
    uint32_t w0, w3; std::memcpy(&w0, &weights[0], 4); std::memcpy(&w3, &weights[3], 4);
    meta[0] = source; meta[1] = token; meta[2] = 0; meta[3] = w0; meta[5] = word | 0x8000U;
    meta[8] = source; meta[9] = token; meta[10] = 3; meta[11] = w3; meta[13] = word;

    const unsigned task = plan::RemoteIndex(source, rank) * bs + token;
    const unsigned ownerOrdinal = task % kRecvCores;
    const unsigned idleOrdinal = (ownerOrdinal + 1U) % kRecvCores;

    // 1. Idle core (left == 0): lazy init must do 0 output flag Duplicates.
    outputFlagDups = 0; ownerWeightLoads = 0;
    Context ctx{bases.data(), reinterpret_cast<uint8_t*>(expert.data()), nullptr, reinterpret_cast<uint8_t*>(meta.data()),
                reinterpret_cast<uint8_t*>(plans.data()), reinterpret_cast<uint8_t*>(sourceWeights.data()),
                DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT ? nullptr : reinterpret_cast<uint8_t*>(ownerWeights.data()),
                out.data(), rank, bs, 2U, 28U + idleOrdinal, 21U, 1U, 2U};
    {
        Receiver r(ctx, bank, {ub.data()});
        r.Init();
        r.PartialStage(idleOrdinal);
        r.Finish();
    }
    assert(m2.done == m2.issued && m3.done == m3.issued && vec.done == vec.issued);
#if DEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT
    assert(outputFlagDups == 0U);
#else
    assert(outputFlagDups == kOutputSlots);
#endif

    // 2. Active core (left == 1): lazy init must do exactly 1 Duplicate; inline_weight must do 0 owner_weight loads.
    outputFlagDups = 0; ownerWeightLoads = 0;
    ctx.core = 28U + ownerOrdinal;
    {
        Receiver r(ctx, bank, {ub.data()});
        r.Init();
        r.PartialStage(ownerOrdinal);
        r.Finish();
    }
    assert(m2.done == m2.issued && m3.done == m3.issued && vec.done == vec.issued);
#if DEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT
    assert(outputFlagDups == 1U);
#else
    assert(outputFlagDups == kOutputSlots);
#endif
#if DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT
    assert(ownerWeightLoads == 0U);
#else
    assert(ownerWeightLoads == 1U);
#endif
    // Check partial packet matches exact ordered FP32->BF16 reduction over all 8 weights.
    const uint8_t* pkt = gm.data() + bank.Raw(token, 0U);
    for (unsigned h = 0; h < 3584U; ++h) {
        float acc = 0.0f;
        for (unsigned k = 0; k < 8U; ++k) acc += fp(vals[k][h]) * weights[k];
        bfloat16_t exp = bf(acc);
        unsigned blk = h / 240U, off = (h % 240U) * 2U;
        bfloat16_t got; std::memcpy(&got, pkt + blk * 512U + off, 2U);
        assert(got.bits == exp.bits);
    }
    for (unsigned blk = 0; blk < 15U; ++blk)
        for (unsigned f = 0; f < 8U; ++f) { float fv; std::memcpy(&fv, pkt + blk * 512U + 480U + f * 4U, 4); assert(fv == 1.0f); }
    for (int e = 0; e < 10; ++e) for (int id = 0; id < 8; ++id) { assert(!AscendC::allocated[e][id] && !AscendC::flags[e][id]); }
}
"""
    _compile_run(
        tmp_path,
        f"recv_{lazy_init}_{inline_weight}",
        code,
        f"-I{tmp_path}",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_LAZY_OUTPUT_INIT={lazy_init}",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT={inline_weight}",
    )


@pytest.mark.parametrize("inline_weight", [0, 1])
@pytest.mark.parametrize("dispatch_mask", [0, 1, 2, 3])
def test_dispatch_zero_recv_inline_weight_skips_owner_writes(tmp_path, inline_weight, dispatch_mask):
    """Verify Dispatch zero_recv omits owner_weights writes and restores immediate
    io.Record(slot) when INLINE_WEIGHT=1, while still writing RowWord in row_meta[5]."""
    stub_dir = tmp_path / "deep_ep/impls/ep"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "ubx_dispatch_ep16_io.hpp").write_text("#pragma once\n")
    (stub_dir / "ubx_dispatch_ep16_zero_control.hpp").write_text("#pragma once\n")
    (tmp_path / "deep_ep/impls/ep/ubx_ep16").mkdir(parents=True, exist_ok=True)
    (tmp_path / "deep_ep/impls/ep/ubx_ep16/zero_receiver_plan.h").write_text(r"""
#pragma once
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#define __aicore__
#define __gm__
#define EP_DEVICE_ASSERT(x) assert(x)
namespace AscendC {
enum class HardEvent { MTE2_S, S_MTE2, S_MTE3, MTE3_S, V_S };
enum class RoundMode { CAST_NONE };
enum class CMPMODE { EQ };
template <class T>
struct LocalTensor {
    uint8_t* p;
    LocalTensor operator[](unsigned i) const { return {p + i * sizeof(T)}; }
    template <class U> LocalTensor<U> ReinterpretCast() const { return {p}; }
    T GetValue(unsigned i) const { T x; std::memcpy(&x, p + i * sizeof(T), sizeof(T)); return x; }
    void SetValue(unsigned i, T x) const { std::memcpy(p + i * sizeof(T), &x, sizeof(T)); }
};
template <class A, class B> void Cast(A, B, RoundMode, unsigned) {}
template <class A, class B> void Compares(A, B, uint32_t, CMPMODE, unsigned) {}
}
inline int* GetTPipePtr() { static int p; return &p; }
inline unsigned ownerWeightCopies = 0, immediateRecords = 0, deferredRecords = 0;
inline bool inDecodeBatch = false;
namespace deep_ep::ubx_ep16 {
constexpr unsigned kReceiverSlots = 8;
struct ZeroBankLayout { unsigned bs = 32; uint64_t recv = 0, countRecv = 0; };
struct VectorEpoch { void ReleaseInput() {} };
struct ZeroReceiverRange { unsigned begin = 0, tasks = 0; ZeroReceiverRange(unsigned, unsigned) {} };
struct ZeroReceiverUbLayout { static constexpr unsigned control = 0, prefix = 4000, totals = 8000, taskSlots = 12000, flags = 16000, mask = 20000, flagWords = 24000, flagMask = 28000, pending = 40000, nextPending = 41000, rowMeta = 42000, ownerSnapshot = 60000, maxTasks = 1024, bytes = 80000; };
namespace profile { constexpr unsigned PlanEnd = 0; }
namespace receiver_plan { inline void Barrier() {} }
namespace zero {
constexpr unsigned kCombineMetaVersion = 1, kExpertsPerRankEp16 = 24, kTopKEp16 = 8, kCountFramePairMaskOffset = 0;
constexpr unsigned kIdentityTrailerUbOffset = 3680, kWeightsUbOffset = 3712;
}
constexpr unsigned kRelayPairedRankBit = 2;
template <AscendC::HardEvent E> void Sync() {}
template <class A, class B> inline void MatchEpoch(A, B, unsigned, unsigned, VectorEpoch*) {}
inline void SmallCountPrefix384(AscendC::LocalTensor<uint8_t>, AscendC::LocalTensor<uint8_t>) {}
inline void SmallReceiveTasks384(AscendC::LocalTensor<uint8_t>, AscendC::LocalTensor<uint8_t>, unsigned, unsigned, unsigned) {}
template <class IO> void CopyZeroReceiverPayloads(IO&, unsigned, unsigned) {}
}
namespace deep_ep::ubx_dispatch_ep16 {
namespace u = deep_ep::ubx_ep16;
struct DispatchContext { struct { unsigned rank; uint64_t local_ptr() const { return 0; } } view; uint8_t *send_counts, *expert_token_nums, *ubx_pair_plan, *ubx_owner_weights, *ubx_group4_owner_weights, *ubx_row_meta; };
struct ReceiverDeviceIo {
    AscendC::LocalTensor<uint8_t> w; int* pipe; DispatchContext* ctx; const void* mem;
    void Init() {}
    void BeginTokens() {}
    void Finish() {}
    void VectorToMte2() {}
    void Sample(uint64_t, unsigned) {}
    void SampleToVector() {}
    void VectorToScalar() {}
    void Acquire(unsigned) {}
    void Load(uint64_t, unsigned, unsigned) {}
    void LoadTask(unsigned, unsigned) {}
    void WaitLoad(unsigned) {}
    void OutputDense(unsigned, unsigned, unsigned, unsigned*) {}
    void Record(unsigned) { if (inDecodeBatch) ++deferredRecords; else ++immediateRecords; }
    void OutputRowMeta(unsigned, unsigned) {}
};
inline void WaitZeroCounts(uint64_t, AscendC::LocalTensor<uint8_t>, AscendC::LocalTensor<uint8_t>, u::VectorEpoch&) {}
inline void WriteGm(uint64_t, AscendC::LocalTensor<uint8_t>, unsigned) {}
inline void CopyOutGm(uint64_t dst, AscendC::LocalTensor<uint8_t> src, unsigned bytes) {
    ++ownerWeightCopies;
    std::memcpy(reinterpret_cast<void*>(dst), src.p, bytes);
}
}
""")
    # Keep real group4_fast_plan.h from repo
    shutil.copy(
        ROOT / "deep_ep/include/deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h",
        tmp_path / "deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h",
    )
    code = r"""
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_recv.hpp>
using namespace deep_ep::ubx_dispatch_ep16;
int main() {
    std::vector<uint8_t> ub(80000, 0), ow(64 * 32, 0xCC);
    ReceiverDeviceIo rio{{ub.data()}, GetTPipePtr(), nullptr, nullptr};
    u::VectorEpoch ep;
    ZeroReceiverPayloadIo<true> io{rio, {ub.data()}, ep, 0, 6U, 32U, 0U};
    io.ownerWeights = ow.data();

    // Prepare 1 owner row (source=0, localRank=6, experts on rank 6 & rank 7 -> merged partial, owner k=0).
    auto trailer = AscendC::LocalTensor<uint8_t>{ub.data() + u::zero::kIdentityTrailerUbOffset}.ReinterpretCast<uint32_t>();
    trailer.SetValue(0U, 5U);                               // tokenId=5
    trailer.SetValue(1U, (6U * 24U) | ((7U * 24U) << 16U)); // k=0 on rank 6, k=1 on rank 7
    trailer.SetValue(2U, 65535U | (65535U << 16U));
    trailer.SetValue(3U, 65535U | (65535U << 16U));
    trailer.SetValue(4U, 65535U | (65535U << 16U));
    trailer.SetValue(5U, 0U);                               // source=0
    trailer.SetValue(6U, u::zero::kCombineMetaVersion);
    trailer.SetValue(7U, 0U);
    auto wsrc = AscendC::LocalTensor<uint8_t>{ub.data() + u::zero::kWeightsUbOffset}.ReinterpretCast<uint32_t>();
    for (unsigned k = 0; k < 8U; ++k) wsrc.SetValue(k, 0x3f800000U + k);

    io.Record(0U);
    uint32_t slots[1] = {0U}, rows[1] = {0U}, tasks[1] = {0U};
    inDecodeBatch = true;
    io.DecodeRowMetaBatch(slots, rows, tasks, 1U);
    inDecodeBatch = false;

    auto meta = AscendC::LocalTensor<uint8_t>{ub.data() + u::ZeroReceiverUbLayout::rowMeta}.ReinterpretCast<uint32_t>();
    assert(meta.GetValue(0U) == 0U && meta.GetValue(1U) == 5U && meta.GetValue(2U) == 0U);
    assert(meta.GetValue(3U) == 0x3f800000U);
    // RowWord must still carry mask=3, owner=0, reducer=6, isOwner bit 15.
    assert(meta.GetValue(5U) == (3U | (0U << 8U) | (6U << 11U) | 0x8000U));
#if DEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT
    assert(ownerWeightCopies == 0U);
    assert(immediateRecords == 1U && deferredRecords == 0U);
#else
    assert(ownerWeightCopies == 1U);
    assert(immediateRecords == 0U && deferredRecords == 1U);
#endif
}
"""
    _compile_run(
        tmp_path,
        f"dispatch_zero_recv_{inline_weight}_{dispatch_mask}",
        code,
        f"-I{tmp_path}",
        "-DDEEPEP_UBX_EP16_GROUP4_FAST_META=1",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK={dispatch_mask}",
        f"-DDEEPEP_UBX_EP16_GROUP4_FAST_INLINE_WEIGHT={inline_weight}",
    )
