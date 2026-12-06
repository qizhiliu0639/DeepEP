// Independent Smooth INT8 JIT; ordinary DispatchArgs ABI remains unchanged.
#pragma once
#include "dispatch.hpp"
namespace deep_ep {
static void launch_dispatch_smooth(
    void* x, void* expert_ids, void* expert_scales,
    void* expand_x_out, void* dynamic_scales_out,
    void* expert_token_nums_out, void* send_counts_out,
    void* token_type_out, void* destination_index_out,
    void* relay_read_index_out, void* source_mask_out,
    void* source_weights_out, void* input_scales,
    void* peer_ptrs, void* rdma_remote_base, void* rdma_stage_base,
    void* profile_out,
    const int& rank_idx, const int& num_tokens,
    const int& physical_ranks_per_host, const int& backend,
    const int& stage_block_num, const int64_t& peer_mem_bytes,
    const int64_t& ffts_val,
    const int& num_ranks, const int& num_max_tokens_per_rank,
    const int& num_hidden_bytes, const int& num_topk,
    const int& num_experts, const int& num_vec_cores, const int& num_ub_bytes,
    const int& num_ranks_per_group, const bool& sharedSmooth,
    void* stream) {
    EP_HOST_ASSERT(num_vec_cores > 0 && num_max_tokens_per_rank > 0);
    EP_HOST_ASSERT(num_hidden_bytes > 0 && num_experts > 0 && num_topk > 0);
    EP_HOST_ASSERT(num_ranks > 0 && num_ranks_per_group > 0 && num_ub_bytes > 0);
    EP_HOST_ASSERT(x != nullptr && peer_ptrs != nullptr);

    // Smooth shares the runtime argument ABI, but has its own mode/UB specializations.
    EP_HOST_ASSERT(num_ranks == 16 && num_vec_cores == 56 && num_hidden_bytes == 7168);
    EP_HOST_ASSERT(num_topk == 8 && num_experts == 384 && num_max_tokens_per_rank <= 256);
    const std::string shape = std::format("{}, {}", sharedSmooth, num_ub_bytes);
    const std::string call_args =
        "x, expert_ids, expert_scales, expand_x_out, dynamic_scales_out, expert_token_nums_out, "
        "send_counts_out, token_type_out, destination_index_out, relay_read_index_out, source_mask_out, "
        "source_weights_out, input_scales, peer_ptrs, rdma_remote_base, rdma_stage_base, profile_out, "
        "rank_idx, num_tokens, physical_ranks_per_host, backend, stage_block_num, "
        "peer_mem_bytes, ffts_val, OrdinaryCoreContext()";
    std::string source = std::format(R"(
#include <deep_ep/impls/ep/dispatch.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_smooth.hpp>

using namespace deep_ep;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void dispatch_smooth_jit(
    __gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
    __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out,
    __gm__ uint8_t* expert_token_nums_out, __gm__ uint8_t* send_counts_out,
    __gm__ uint8_t* token_type_out, __gm__ uint8_t* destination_index_out,
    __gm__ uint8_t* relay_read_index_out, __gm__ uint8_t* source_mask_out,
    __gm__ uint8_t* source_weights_out, __gm__ uint8_t* input_scales,
    __gm__ uint8_t* peer_ptrs, __gm__ uint8_t* rdma_remote_base, __gm__ uint8_t* rdma_stage_base,
    __gm__ uint8_t* profile_out,
    int32_t rank_idx, int32_t num_tokens, int32_t physical_ranks_per_host, int32_t backend,
    int32_t stage_block_num, int64_t peer_mem_bytes, int64_t ffts_val)
{{
    dispatch_smooth_body<{}>({});
}}
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&dispatch_smooth_jit);
    (void)ptr;
}}
)", shape, call_args);
    const std::string sk_args =
        "args->x, args->expert_ids, args->expert_scales, args->expand_x_out, args->dynamic_scales_out, "
        "args->expert_token_nums_out, args->send_counts_out, args->token_type_out, args->destination_index_out, "
        "args->relay_read_index_out, args->source_mask_out, args->source_weights_out, args->input_scales, "
        "args->peer_ptrs, args->rdma_remote_base, args->rdma_stage_base, args->profile_out, "
        "args->rank_idx, args->num_tokens, args->physical_ranks_per_host, args->backend, args->stage_block_num, "
        "args->peer_mem_bytes, args->ffts_val, core";
    for (uint32_t slot = 0; slot < 4U; ++slot) {
        source += std::format(
            "extern \"C\" __sk__ __vector__ void dispatch_smooth_jit_sk{}"
            "(const DispatchArgs* args, sk::SkSystemArgs* system_args)\n{{\n"
            "    system_args->SkInit();\n"
            "    const CoreContext core{{uint32_t(system_args->SkGetBlockIdx()), uint32_t(system_args->SkGetNumBlocks())}};\n"
            "    dispatch_smooth_body<{}>({});\n}}\n", slot, shape, sk_args);
    }
    source += "SK_BIND(dispatch_smooth_jit, 0, dispatch_smooth_jit_sk0, dispatch_smooth_jit_sk1, dispatch_smooth_jit_sk2, dispatch_smooth_jit_sk3);\n";
    // Per-expert route has a distinct source, entry, and cache identity. The
    // shared specialization retains the original generated source verbatim.
    if (!sharedSmooth) {
        const auto replace_all = [&](const std::string& from, const std::string& to) {
            size_t pos = 0;
            while ((pos = source.find(from, pos)) != std::string::npos) {
                source.replace(pos, from.size(), to); pos += to.size();
            }
        };
        replace_all("ubx_dispatch_ep16_smooth.hpp", "ubx_dispatch_ep16_smooth_expert_major.hpp");
        replace_all("dispatch_smooth_body", "dispatch_smooth_expert_bucket_body");
        replace_all("dispatch_smooth_jit", "dispatch_smooth_expert_bucket_jit");
    }
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = dispatch_flags();
    const auto kernel = jit->compile(sharedSmooth ? "dispatch_smooth" : "dispatch_smooth_expert_bucket", source, options);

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
                profile_out,
                rank_idx, num_tokens,
                physical_ranks_per_host, backend,
                stage_block_num, peer_mem_bytes,
                ffts_val);
}

} // namespace deep_ep
