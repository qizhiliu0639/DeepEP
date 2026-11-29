// Copyright (c) 2026, Lu Lu
// Independent UBX DeepJIT launcher; static axes are embedded in compilation source.
#pragma once
#include "dispatch_ubx_config.hpp"
#include <deep_ep/layout/ep/ubx/workspace.hpp>
#include "dispatch.hpp"
namespace deep_ep {
static void launch_dispatch_ubx(
    void* x, void* expert_ids, void* expert_scales,
    void* expand_x_out, void* dynamic_scales_out,
    void* expert_token_nums_out, void* send_counts_out,
    void* token_type_out, void* destination_index_out,
    void* relay_read_index_out, void* source_mask_out,
    void* source_weights_out, void* input_scales,
    void* peer_ptrs, void* rdma_remote_base, void* rdma_stage_base,
    void* profile_out, void* dispatch_routes, void* row_weights, void* row_experts,
    const int& rank_idx, const int& num_tokens,
    const int& physical_ranks_per_host, const int& backend,
    const int& stage_block_num, const int64_t& peer_mem_bytes,
    const int64_t& ffts_val,
    const int& num_ranks, const int& num_max_tokens_per_rank,
    const int& num_hidden_bytes, const int& num_topk,
    const int& num_experts, const int& num_vec_cores, const int& num_ub_bytes,
    const int& num_ranks_per_group, const bool& prequantized,
    const bool& dedup, const bool& rdma,
    void* stream, const ubx::UBXDispatchConfig& config, void* tilexr_views = nullptr) {
    (void)num_ranks_per_group; (void)dedup; (void)rdma;
    EP_HOST_ASSERT(num_vec_cores > 0 && num_max_tokens_per_rank > 0);
    EP_HOST_ASSERT(num_hidden_bytes > 0 && num_experts > 0 && num_topk > 0);
    EP_HOST_ASSERT(num_ranks > 0 && num_ranks_per_group > 0 && num_ub_bytes > 0);
    EP_HOST_ASSERT(x != nullptr && peer_ptrs != nullptr);

    // Compile. The template list mirrors the device dispatch_impl axes.
    const std::string shape = std::format("{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
        num_ranks, physical_ranks_per_host, num_max_tokens_per_rank, num_experts, num_topk,
        prequantized ? num_hidden_bytes : num_hidden_bytes / 2,
        config.remoteSendCores, config.localSendCores, config.relayCores, config.recvCores,
        config.maxTokens, config.localSendReuseRelay, config.remoteSendReuseRecv,
        config.relayBufferSlots, config.recvBufferSlots, config.recvCopyoutBatch,
        prequantized, config.fullSend, config.payloadGroupSize, config.routeGroupSize);
    const std::string call_args =
        "x, expert_ids, expert_scales, expand_x_out, dynamic_scales_out, expert_token_nums_out, "
        "send_counts_out, token_type_out, destination_index_out, relay_read_index_out, source_mask_out, "
        "source_weights_out, input_scales, peer_ptrs, rdma_remote_base, rdma_stage_base, profile_out, dispatch_routes, row_weights, row_experts, "
        "rank_idx, num_tokens, physical_ranks_per_host, backend, stage_block_num, "
        "peer_mem_bytes, ffts_val, tilexr_views";
    std::string source = std::format(R"(
#include <deep_ep/impls/ep/ubx/dispatch.hpp>
#include <deep_ep/layout/ep/ubx/traits.hpp>

using namespace deep_ep;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void dispatch_ubx_jit(
    __gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
    __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out,
    __gm__ uint8_t* expert_token_nums_out, __gm__ uint8_t* send_counts_out,
    __gm__ uint8_t* token_type_out, __gm__ uint8_t* destination_index_out,
    __gm__ uint8_t* relay_read_index_out, __gm__ uint8_t* source_mask_out,
    __gm__ uint8_t* source_weights_out, __gm__ uint8_t* input_scales,
    __gm__ uint8_t* peer_ptrs, __gm__ uint8_t* rdma_remote_base, __gm__ uint8_t* rdma_stage_base,
    __gm__ uint8_t* profile_out, __gm__ uint8_t* dispatch_routes,
    __gm__ uint8_t* row_weights, __gm__ uint8_t* row_experts,
    int32_t rank_idx, int32_t num_tokens, int32_t physical_ranks_per_host, int32_t backend,
    int32_t stage_block_num, int64_t peer_mem_bytes, int64_t ffts_val, __gm__ uint8_t* tilexr_views)
{{
    ubx::dispatch_body<ubx::UBXDispatchTraits<{}>>({});
}}
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&dispatch_ubx_jit);
    (void)ptr;
}}
)", shape, call_args);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = dispatch_flags();
    if(tilexr_views) source = "#define DEEPEP_UBX_TILEXR_RDMA 1\n" + source;
    const auto kernel = jit->compile("dispatch_ubx", source, options);

    // Launch. One explicit parameter per kernel argument.
    deep_jit::ascend::LaunchOptions launch_options;
    launch_options.stream = static_cast<aclrtStream>(stream);
    launch_options.num_blocks = num_vec_cores;
    launch_options.num_ubuf_bytes = num_ub_bytes;
    jit->launch(kernel, launch_options,
                x, expert_ids, expert_scales,
                expand_x_out, dynamic_scales_out,
                expert_token_nums_out, send_counts_out,
                token_type_out, destination_index_out,
                relay_read_index_out, source_mask_out,
                source_weights_out, input_scales,
                peer_ptrs, rdma_remote_base, rdma_stage_base,
                profile_out, dispatch_routes, row_weights, row_experts,
                rank_idx, num_tokens,
                physical_ranks_per_host, backend,
                stage_block_num, peer_mem_bytes,
                ffts_val, tilexr_views);
}


} // namespace deep_ep
