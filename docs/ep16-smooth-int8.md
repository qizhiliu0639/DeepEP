# EP16 Smooth INT8 Dispatch

在 BF16 输入上应用共享或逐专家 Smooth 表，并在 Dispatch 内量化为 INT8。返回 `(expanded_int8, dequant_scales)`，分别为 `[R,H]` 和 FP32 `[R,1]`；每行反量化为 `expanded_int8.float() * dequant_scales`。行顺序为 expert/source/token，保持原 `send_counts` 与 `expert_token_nums` 约定。

```python
# x: BF16 [B,3584], topk_idx: [B,8], topk_weights: FP32 [B,8]
# smooth: 连续 FP32 [1,3584] 或 [384,3584]，与 x 位于同一 NPU
(recv, scales), _, _, handle, event = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights,
    num_experts=384, num_max_tokens_per_rank=256,
    do_expand=True, do_cpu_sync=False, smooth=smooth,
)
event.current_stream_wait()
```

支持 EP16、RDMA backend、同机 16 rank、56 AIV、BS32/64/128、H3584、K8、E384、capacity<=256。所有 rank 必须使用同一种模式、shape、相同 Smooth 表和一致的调用轮次。每 token 的有效 expert ID 必须互不重复；范围外 expert 继续作为无效项处理。该接口不支持 Smooth 与 FP8 输入混用、缓存 handle、HT fallback、Combine 或内部 reference profile。未传 `smooth` 的 FP8/EP32 路径不变。

逐专家模式先由 token owner 向配对卡发送每 token 至多一份 BF16 FirstHop，头中携带 global expert IDs。随后按 expert%24 独占分工：Direct 在源卡、两跳目标在配对卡，加载一次对应 Smooth 后按 token 顺序量化为 INT8，再写紧凑接收槽。q 在专家 owner 内递增，不调用 SeedZeroSenderVector。共享模式仍使用原每 token 一次量化路径。

专家聚集会重复读取 BF16 token，并重复做 BF16→FP32；未实现双 Smooth 缓冲预取或调整核配比。集中路由可令单核负担很高，当前仅保证目录容量和输出正确性，不能据此声称性能改善。

数值规则与 PR74 固定版本一致：`y=float32(x)*smooth`，`m=max(abs(y))`，`alpha=float32(127/m)`，`scale=float32(1/alpha)`，`q=RINT(y*alpha)` 后经 INT32→FP16→INT8。`m<=0` 时 q/scale 为零。有限输入也可能使中间乘积或 alpha 溢出；本适配未新增与 PR 不同的非有限转换规则，该范围不属于已验证数值域。

## 实机验证入口

使用原 `tests/elastic/test_ep_low_latency.py` 的环境、分布式启动、graph clock-align 参数，在既有 Dispatch-only 指令中设置：

```text
--dtype bf16 --smooth shared --dispatch-only
--num-tokens 32 --num-max-tokens-per-rank 256
--hidden 3584 --num-topk 8 --num-experts 384
--backend rdma --do-cpu-sync 0
```

将 `--smooth shared` 换为 `--smooth expert` 测逐专家表，逐组测试 BS32/64/128。ST 在 Host 构造具有负值、列变化以及专家间差异的 FP32 表，检查 H2D 内容，逐有效行核对 INT8 与 FP32 scale bits；不会从量化后的 hidden 里还原身份并排序。已有 correctness repeats 会变更 seed 并覆盖连续 Epoch/Bank 复用。PerExpert profiler 入口名为 `dispatch_smooth_expert_bucket_jit`（Shared 仍为 `dispatch_smooth_jit`），与 `dispatch_jit` 混入同一结果时拒绝计时。

`--clock-align --clock-align-mode graph` 沿用原校准和统一 deadline，不新增计时协议。`--skip-perf-test` 时仍是无 profiler 的正确性与 clock 检查，不产生 kernel Mean/P99。

## 当前证据边界

CPU 测试执行实际量化 helper、stable q/header/mirror 规划、完整 Source/Relay 循环、事件与槽复用模型、prefix/task 映射和 4 B scale 写回，并覆盖 Python/native 接线与 ST 参数。这些不代替 CANN 编译或硬件正确性，也不能据此宣称目标 API、DMA 可见性、4 B tail 或性能已在实机通过。

实现与维护规格见 [设计文档](specs/2026-12-06-ep16-smooth-int8.md)。数值参考：[PR74](https://github.com/lueelu/DeepEP/pull/74)，固定 `55f7bf493ad85f19a3a8793b4dfc81d01ea40205`；本分支是 **发送／中继端按专家聚集量化** 试验版，基于 `bb0abb09`，沿用 `468f7ad` 的已保留优化。未移植 PR 的 4×4 transport 或 Combine 协议。

两路线对照与实现边界见 [比较说明](ep16-smooth-route-comparison.md)。

当前分支在 Expert-major 上增加稳定分桶，详见 [实验说明](experiments/2026-12-06-smooth-expert-buckets.md)。旧 R2 性能与 deadline 失败不能当作此候选的结果。
