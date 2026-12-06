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

支持 EP16、RDMA backend、同机 16 rank、56 AIV、BS32/64/128、H3584、K8、E384、capacity<=256。所有 rank 必须使用同一种模式、shape、相同 Smooth 表和一致的调用轮次。每 token 的有效 expert ID 必须互不重复；范围外 expert 继续作为无效项处理。该接口不支持 Smooth 与 FP8 输入混用、缓存 handle、HT fallback 或 Combine。此独立诊断分支仅允许 PerExpert reference profile，Shared 仍拒绝。未传 `smooth` 的 FP8/EP32 路径不变。

逐专家模式在 Sender/Relay 传 BF16，直接写入 `(expert, source, q)` 紧凑槽，不做 Rank 去重；每 token 最多一份 BF16 FirstHop。Receiver 从 count 直接生成本核任务，按专家连续段驻留 Smooth 表，8-task 批量检查完整 16 片 Epoch Flag，不再扫描全部源 Token 头。共享模式仍每 token 量化一次、发送 INT8。

本卡 24 个专家在 32 核分段下可能被切开，Smooth 读取不是固定 24 次，非空连续分段最多 55 行表读取。量化结果与 scale 使用两个独立输出槽及各槽事件保护，轮换提交输出；abs-max scratch 与输出 scale 隔离。源数据读取与量化仍是单 scratch，不声称全部接收流水均已重叠。

数值规则与 PR74 固定版本一致：`y=float32(x)*smooth`，`m=max(abs(y))`，`alpha=float32(127/m)`，`scale=float32(1/alpha)`，`q=RINT(y*alpha)` 后经 INT32→FP16→INT8。`m<=0` 时 q/scale 为零。有限输入也可能使中间乘积或 alpha 溢出；本适配未新增与 PR 不同的非有限转换规则，该范围不属于已验证数值域。

## 实机验证入口

使用原 `tests/elastic/test_ep_low_latency.py` 的环境、分布式启动、graph clock-align 参数，在既有 Dispatch-only 指令中设置：

```text
--dtype bf16 --smooth shared --dispatch-only
--num-tokens 32 --num-max-tokens-per-rank 256
--hidden 3584 --num-topk 8 --num-experts 384
--backend rdma --do-cpu-sync 0
```

将 `--smooth shared` 换为 `--smooth expert` 测逐专家表，逐组测试 BS32/64/128。ST 在 Host 构造具有负值、列变化以及专家间差异的 FP32 表，检查 H2D 内容，逐有效行核对 INT8 与 FP32 scale bits；不会从量化后的 hidden 里还原身份并排序。已有 correctness repeats 会变更 seed 并覆盖连续 Epoch/Bank 复用。PerExpert profiler 入口名为 `dispatch_smooth_compact_jit`（Shared 仍为 `dispatch_smooth_jit`），与 `dispatch_jit` 混入同一结果时拒绝计时。

`--clock-align --clock-align-mode graph` 沿用原校准和统一 deadline，不新增计时协议。`--skip-perf-test` 时仍是无 profiler 的正确性与 clock 检查，不产生 kernel Mean/P99。

## 当前证据边界

CPU 测试执行实际量化 helper、stable q/header/mirror 规划、完整 Source/Relay 循环、事件与槽复用模型、prefix/task 映射和 4 B scale 写回，并覆盖 Python/native 接线与 ST 参数。这些不代替 CANN 编译或硬件正确性，也不能据此宣称目标 API、DMA 可见性、4 B tail 或性能已在实机通过。

实现与维护规格见 [设计文档](specs/2026-12-06-ep16-smooth-int8.md)。数值参考：[PR74](https://github.com/lueelu/DeepEP/pull/74)，固定 `55f7bf493ad85f19a3a8793b4dfc81d01ea40205`；本分支是 **收端专家驻留量化** 试验版，直接父版为旧收端试验 `8c1e35f`，沿用 `468f7ad` 的已保留优化。未移植 PR 的 4×4 transport 或 Combine 协议。

两路线对照与实现边界见 [比较说明](ep16-smooth-route-comparison.md)。

新版本的布局、完整 16 片探测及双输出槽依赖见 [紧凑槽规格](specs/2026-12-06-ep16-smooth-compact-receiver.md)。旧 R1/R2/分桶版的硬件结果不作为本版结果；本版必须独立构建、JIT 与实机验收。

当前候选在紧凑槽基础上增加 Sender 两级预取，并仅初始化本核 Source 会使用的包槽。初始化后 BF16 包由 Scalar/MTE2 产生，保留 MTE2→MTE3 与 MTE3→Scalar 复用保护；不再逐 Token 建立 Vector→MTE3 就绪事件。具体依赖与测试顺序见 [Sender 融合规格](specs/2026-12-06-ep16-compact-sender-fusion.md)。这不代表已获得硬件流水收益。

阶段画像使用独立 `DEEPEP_LL_REFERENCE_PROFILE=ON` wheel，ST 设置 `--ll-reference-profile --ll-timer-iters 3 --skip-perf-test`，同时移除 clock-align 参数。它输出同核阶段和累计调用包络，不提供 aligned kernel Mean；沿用原 ST 的 warmup/settle/capture 流程，不引入新的时钟或门控协议。字段与导出命令见 [Smooth 阶段画像](specs/2026-12-06-smooth-stage-profile.md)。
