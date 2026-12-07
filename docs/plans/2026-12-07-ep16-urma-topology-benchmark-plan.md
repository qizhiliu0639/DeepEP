# EP16 URMA (UDMA) vs MTE 拓扑带宽摸底与 Combine 路由测试方案

## 1. 背景与目标

当前在单机 16 卡（Ascend 950PR，4 个 4P Fullmesh 组 `{0..3},{4..7},{8..11},{12..15}`，组间经 Clos 互联，每对 `{0,1}` / `{2,3}` 共享 1 个 Clos 上行口）上，Memory 语义（MTE Direct Load/Store）在小 BS 低延迟场景表现极佳，但在大 BS / 大数据量下受限于 UB/MTE 搬运吞吐、6.25% per-512B flag 损耗以及 Clos 跨平面/多打一拥塞。

本方案在同一套 16 卡 SHMEM Runtime（`ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA`）上，通过 **T0 → T1 → T2 → T3** 四组受控微基准，同口径对比 **URMA（`aclshmemx_udma_qp_put_nbi` RO PUT + SO Done + 末轮 Quiet）** 与 **MTE（`aclshmem_ptr` + `DataCopy`）**，重点回答四个工程问题：

1. **T0（FM 基线）**：URMA 在单条 FM 链（`xor2`）和 3 条 FM 并行（`xor1+2+3`）上能否突破 MTE 的 `~31 GB/s / ~93 GB/s` 带宽上限？
2. **T1（纯 Clos 4/8/12/16 卡梯度）**：URMA 在 4 / 8 / 12 / 16 卡纯 Clos 互打下，是否仍存在 Memory 语义的**共享口对半、跨平面掉速、以及 12-to-1 incast（union）性能悬崖**？错峰 1-to-1 能否消除？
3. **T2（`4×4` Combine 模型） vs T3（`8×2` A/B 平面 Combine 模型）**：在大 BS（BS32 → BS512，BF16 `H=3584`，`7168 B/行`）下，两跳 chunk 流水线的真实端到端吞吐谁更高？
4. **MTE → URMA 切换拐点**：精确测出哪个 BS 开始 URMA 稳定反超 MTE（含 1G 大页与 `qps_per_peer = 1 vs 2` 消融）。

---

## 2. 实验矩阵与精确流量口径（Combine BF16：`7168 B/行`，URMA 免 32B flag）

统一扫 **`BS = 32, 64, 128, 256, 512`**，同口径跑 **`transport = urma, mte`**。

### T0：Fullmesh 单跳基线（16 卡）
| Mode | 链路 | 每卡发送流量（默认按 4×4 FM 负载） | 目的 |
|---|---|---|---|
| `fm_single` | `rank → rank^2`（单链） | `1.60 × BS × 7168 B`（BS128=`1.47 MB`, BS512=`5.87 MB`） | 测单条 FM 链路 URMA vs MTE 线速上限 |
| `fm_all3` | `rank → rank^1,2,3`（3 链并行） | `3 × 1.60 × BS × 7168 B`（BS512=`17.62 MB`） | 测 3 条 FM 聚合带宽（对照 MTE `~93 GB/s`） |

### T1：纯 Clos 4 / 8 / 12 / 16 卡互打梯度（严格剔除组内 FM）
每条 Clos peer 默认流量 `0.50 × BS × 7168 B`（对应未归约 Combine 原始每 peer 负载：BS32=`112 KB`, BS128=`448 KB`, BS512=`1.75 MB`）：

| Mode | 参与卡 | 每卡 Clos peer 数 | 单卡总 Clos (BS512) | 隔离的硬件因子 |
|---|---|---:|---:|---|
| `clos_4` | `{0, 4, 8, 12}` | 3（全同平面） | 5.25 MB | **无共享口竞争**的单卡 Clos 天花板 |
| `clos_8_sameplane` | `{0,1, 4,5, 8,9, 12,13}` | 6（全同平面） | 10.50 MB | 对比 `clos_4`：验证 **`{0,1}` 共享 Clos 口** |
| `clos_8_crossplane` | `{0..7}`（只打对面组） | 4（2 同 + 2 异） | 7.00 MB | 验证**跨平面 `xor6`** 是否有额外掉速 |
| `clos_12` | `{0..11}`（只打另 2 组） | 8（4 同 + 4 异） | 14.00 MB | 观察 **8-to-1 incast** 拐点 |
| `clos_16_sameplane` | `{0..15}` | 6（全同平面） | 10.50 MB | 16 卡全机同平面上限 |
| `clos_16_crossplane` | `{0..15}` | 6（全异平面） | 10.50 MB | 16 卡全机异平面上限 |
| `clos_16_concurrent` | `{0..15}` | 12（全并发） | 21.00 MB | **12-to-1 incast / union 悬崖**压力测试 |
| `clos_16_staggered` | `{0..15}` | 12（1-to-1 错峰波） | 21.00 MB | 对比 `concurrent`：剥离 incast 惩罚 |

### T2 & T3：两跳 Chunk 流水 Combine 模型（`chunk_tokens = 32`）
| Mode | Hop 1（组内 FM） | Hop 2（组间 Clos） | 流水触发依赖 |
|---|---|---|---|
| `combine_4x4` (T2) | 3 链均分：`1.60 × BS × 7168 B`/链（BS512=`5.87 MB`/链） | 12 peer 错峰：`2.70 × BS × 7168 B` 总计（BS512=`9.91 MB`） | 每 chunk 等 3 条 FM `SO` 齐立刻发 Clos |
| `combine_8x2` (T3) | `xor2`：`3.50 × BS × 7168 B`（BS512=`12.85 MB`）；`xor1/3`：`0.50 × BS` | 6 同平面 peer：`3.94 × BS × 7168 B` 总计（BS512=`14.46 MB`） | 每 chunk 等 `xor2` `SO` 齐立刻发同平面 Clos |

---

## 3. 代码框架结构

- **Host/Device 布局与调度契约**：`deep_ep/include/deep_ep/layout/ep/ubx_ep16_urma_bench.hpp`
  - 定义 `BenchMode`（12 种模式）、`PrimaryPeers` / `Hop2Peers`、32B 对齐字节切分 `SplitBytes`、`Workspace`（总计 `132 MiB`，适配 `256 MiB` SHMEM Runtime）与严格 **One-Owner `AssignCore`**（确保任意 `(peer, qp)` 仅由唯一 AIV 核提交和 `Quiet`）。
- **AscendC 设备内核**：`deep_ep/include/deep_ep/impls/ep/ubx_ep16_urma_bench.hpp`
  - URMA 路径走 `aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUrmaRo>` + `kUrmaSo` 完成信号 + 末轮 `aclshmemx_udma_qp_quiet`；MTE 路径走 `aclshmem_ptr` + 128 KiB UB `DataCopy` + 32B 信号；使用 `GetSystemCycle` 记录核 0 端到端周期。
- **C++ DeepJIT 启动器与绑定**：`csrc/kernels/ep/urma_bench_ep16.hpp`、`csrc/ops/low_latency.cpp`（`native.run_ep16_urma_bench`、`native.reset_ep16_urma_bench_signals`）。
- **16 卡测试脚本**：`tests/elastic/run_ep16_urma_topology_bench.py`
- **CPU 契约单测**：`tests/elastic/test_ep16_urma_bench_host.py`

---

## 4. 在 `.81`（16 卡 Ascend 950PR）上的执行步骤

> **上机纪律**：测试前先只读检查 16 卡空闲与健康状态，**禁止 kill 或发信号给他人占用进程**。

### Step 1：编译并安装本分支 wheel（在目标 NPU 机上）
拉取分支 `codex/ubx-ep16-urma-topology-bench` 并按常规 CANN 9.3.0 方式构建安装 wheel（确认 `DEEPEP_SHMEM_DENSE_QPS=1` 生效）。

### Step 2：运行主矩阵（`qps_per_peer = 1`，全 4 组 T0–T3，BS32 → BS512）
```bash
DEEPEP_SHMEM_DENSE_QPS=1 \
torchrun --standalone --nproc-per-node=16 \
  tests/elastic/run_ep16_urma_topology_bench.py \
  --suite all \
  --bs 32,64,128,256,512 \
  --transports urma,mte \
  --qps 1 \
  --chunk-tokens 32 \
  --warmup 10 --iters 50 \
  --workspace-mib 256 \
  --output results/ep16-urma-t0-t3-qp1.json
```

### Step 3：补充消融（仅针对大 BS 瓶颈项）
1. **双 QP 消融（确认单 QP 是否喂满链路）**：
   ```bash
   DEEPEP_SHMEM_DENSE_QPS=1 \
   torchrun --standalone --nproc-per-node=16 \
     tests/elastic/run_ep16_urma_topology_bench.py \
     --modes fm_single,fm_all3,clos_16_sameplane,clos_16_concurrent,clos_16_staggered,combine_4x4,combine_8x2 \
     --bs 128,256,512 --transports urma --qps 1,2 --warmup 10 --iters 50 \
     --output results/ep16-urma-qp1-vs-qp2.json
   ```
2. **1G 大页消融（排除大 BS 页表抖动）**：在上述命令追加 `--use-1g-huge-pages`。
3. **固定块大小扫频（可选，看纯消息尺寸拐点）**：对 `fm_all3,clos_16_sameplane,clos_16_concurrent` 分别传 `--bytes-override 65536 / 262144 / 1048576 / 4194304`。

---

## 5. 验收与决策标准

每组均统计 **最慢卡 Mean（µs）、全卡中位数（µs）、最慢卡 P99（µs）、最慢/最快卡极差、有效带宽（GB/s）**，重点看 4 条判据：
1. **Clos Union / Incast 判定**：比较 `clos_16_concurrent` 与 `clos_16_staggered`（及 `clos_4 → 8 → 12 → 16` 有效带宽曲线）。若 URMA 在 `clos_16_concurrent` 不掉速或明显优于 MTE，说明 URMA 流控可缓解 incast；若仍掉速且 `staggered` 明显恢复，则大 BS URMA 同样需保留 1-to-1 错峰调度。
2. **共享口与跨平面判定**：比较 `clos_4` vs `clos_8_sameplane`（共享 `{0,1}` 口折损比），以及 `clos_16_sameplane` vs `clos_16_crossplane`（跨平面折损比）。
3. **Combine 路由胜负**：同 BS 下对比 `combine_4x4` vs `combine_8x2` 最慢卡 Mean 与 P99（预期 BS128–512 下 `4×4` 仍大幅领先，除非 URMA 把单条 FM `xor2` 带宽拉高 2× 以上）。
4. **MTE → URMA 切换阈值**：找 `URMA Mean < MTE Mean` 且 P99 不回退的最小 BS，作为后续生产 Combine 双路径（小 BS MTE / 大 BS URMA）的切换门限。
