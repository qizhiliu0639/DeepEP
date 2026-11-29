// Copyright (c) 2026, Lu Lu

#pragma once
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <functional>
#include <memory>
#ifdef DEEPEP_BUILD_TILEXR_RDMA
namespace TileXR { class TileXRRDMATransport; }
#endif
#include <array>
#include <limits>
#include <stdexcept>
#ifdef DEEPEP_BUILD_EP_GMM_FUSED
#include <vector>
#endif

namespace deepep {
// Generic resource policy passed by an optional backend factory.  The common
// Session remains the owner of SHMEM/LL resources; MegaMoE selects these
// values in experiments/megamoe/csrc/runtime without changing the LL ABI.
struct SessionOptions {
    bool megamoe = false;
    bool udma = false;
    bool dedicated_peer_qp = false;
    uint64_t maximum_bytes = (1ULL << 63) - 1U;
    uint64_t required_peer_transports = 0;
    bool mpi = false;
    bool combine_only = false;
    bool use_1g_huge_pages = false;
};

// The framework owns ACL initialization, device and context. Only this workspace
// and the SHMEM instance are owned here. Destruction is an explicit collective.
class Session {
public:
    Session(int rank, int size, uint64_t bytes, const std::string& endpoint, unsigned timeout, bool udma = false,
            bool megamoe = false, bool mpi = false, bool combine_only = false, bool use_1g_huge_pages = false);
    Session(int rank, int size, uint64_t bytes, const std::string& endpoint, unsigned timeout,
            const SessionOptions& options);
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session();  // Never start collectives from Python GC/interpreter exit.
    void barrier(bool host_coordinated = false);
    void close(bool host_coordinated = false);
    bool closed() const
    {
        return closed_;
    }
    uint64_t capacity() const
    {
        return bytes_;
    }
    bool use_1g_huge_pages() const
    {
        return use_1g_huge_pages_;
    }
    uint64_t workspace_allocation_bytes() const
    {
        return use_1g_huge_pages_ ? huge_page_bytes_ : allocation_bytes_;
    }
    uint32_t pin_low_latency_cores(uint32_t cores) {
        check_context();
        if (low_latency_cores_ && low_latency_cores_ != cores)
            throw std::runtime_error("LL core count changed within a Session; recreate it");
        low_latency_cores_ = cores;
        return cores;
    }
    void pin_ubx_dispatch_signature(const std::string& signature) {
        check_context();
        if (!ubx_dispatch_signature_.empty() && ubx_dispatch_signature_ != signature)
            throw std::runtime_error("Dispatch implementation/configuration changed; recreate Session");
        ubx_dispatch_signature_ = signature;
    }
    bool ubx_dispatch_only() const { return ubx_tilexr_ || ubx_dispatch_signature_.compare(0, 3, "ubx") == 0; }
    static bool busy();
    // 仅借给可选 MegaMoE 扩展；内存仍由本 Session 独占并显式销毁。
    uintptr_t workspace_address() const;
#ifdef DEEPEP_BUILD_EP_GMM_FUSED
    static std::unique_ptr<Session> create_udma(int rank, int size, uint64_t heap_bytes, uint64_t workspace_bytes,
                                                const std::string& endpoint, const std::vector<uint8_t>& uid_bytes);
    static size_t udma_unique_id_size();
    static std::vector<uint8_t> udma_unique_id();
    uintptr_t udma_workspace_address() const;
#endif

    void* workspace() const
    {
        check_context();
        return workspace_;
    }
    int rank() const
    {
        return rank_;
    }
    int world() const
    {
        return world_;
    }
    bool combine_only() const
    {
        return combine_only_;
    }
    bool sparse_qp_enabled() const
    {
        return sparse_qp_enabled_;
    }
    bool peer_table() const
    {
        return peer_table_;
    }
    uint64_t next_generation()
    {
        if (generation_ == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("Dispatch generation exhausted; recreate Session");
        return ++generation_;
    }
    using DispatchControlLayout = std::array<uint64_t, 10>;
    bool dispatch_controls_match(const DispatchControlLayout& layout) const
    {
        return dispatch_controls_valid_ && dispatch_control_layout_ == layout;
    }
    void invalidate_dispatch_controls()
    {
        dispatch_controls_valid_ = false;
    }
    void remember_dispatch_controls(const DispatchControlLayout& layout)
    {
        dispatch_control_layout_ = layout;
        dispatch_controls_valid_ = true;
    }
    bool udma() const
    {
        return udma_;
    }
    using TileXRAllGather = std::function<int(const void*, size_t, void*)>;
    int shmem_peer_rank(int peer) const {
        if (peer < 0 || peer >= world_ || (ubx_tilexr_ && peer / 16 != rank_ / 16))
            throw std::invalid_argument("Peer is outside the Session SHMEM domain");
        return ubx_tilexr_ ? peer % 16 : peer;
    }
    bool ubx_tilexr() const { return ubx_tilexr_; }
    void init_tilexr_rdma(const TileXRAllGather& all_gather, uint32_t qp_count);
    void* ubx_tilexr_views() const { check_context(); return tilexr_views_; }
    uint32_t ubx_tilexr_qps() const { return tilexr_qps_; }
    bool ll_rdma() const { return ll_rdma_; }
    uint32_t ll_rdma_qps() const { return ll_rdma_qps_; }
    void* ll_rdma_stage() const { check_context(); return ll_rdma_stage_; }
    const std::string& peer_access_error() const { return peer_access_error_; }

private:
#ifdef DEEPEP_BUILD_EP_GMM_FUSED
    Session() = default;
#endif
    void check_context() const;
    void allocate_huge_workspace(uint64_t bytes);
    void release_huge_workspace();
    std::string ubx_dispatch_signature_;
    uint32_t low_latency_cores_ = 0;
    bool ubx_tilexr_ = false;
    void* tilexr_source_ = nullptr;
#ifdef DEEPEP_BUILD_TILEXR_RDMA
    std::unique_ptr<TileXR::TileXRRDMATransport> tilexr_transport_;
#endif
    void* tilexr_views_ = nullptr;
    uint32_t tilexr_qps_ = 0;
    bool ll_rdma_ = false;
    uint32_t ll_rdma_qps_ = 0;
    void* ll_rdma_stage_ = nullptr;
    aclrtContext context_ = nullptr;
    void* workspace_ = nullptr;
    void* huge_page_source_ = nullptr;
    aclrtDrvMemHandle huge_page_handle_ = nullptr;
    uint64_t huge_page_bytes_ = 0;
    bool huge_page_mapped_ = false;
    bool use_1g_huge_pages_ = false;
    uint64_t bytes_ = 0;
    uint64_t allocation_bytes_ = 0;
    bool closed_ = true;
    bool poisoned_ = false;
    int rank_ = 0;
    int world_ = 0;
    bool udma_ = false;
    std::string peer_access_error_;
    bool combine_only_ = false;
    bool sparse_qp_enabled_ = false;
    bool peer_table_ = false;
    uint64_t generation_ = 0;
    bool dispatch_controls_valid_ = false;
    DispatchControlLayout dispatch_control_layout_{};
};
}  // namespace deepep
