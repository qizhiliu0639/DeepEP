# 独立设计方案 4（`Direct 1-hop` 架构）：`codex/ubx-ep16-largebs-combine-direct`

> **父分支**：`codex/ubx-ep16-largebs-urma-base`
> **核心思想**：利用 `.79` 实测中 **URMA 几乎免疫跨平面掉崖（12-peer 全平面增量仍高达 `152.6 GB/s`，汇总 `2006.8 GB/s`，仅比 6-peer 同平面低 13.6%）** 的硬件特性，彻底砍掉二跳中转与中转归约！所有 15 个远端 peer 均 **1 跳直达源卡**——实现最简单、**零中间 BF16 舍入误差（与单次 FP32 累加几乎完全等价）**，同时是衡量二跳方案（`4×4 / reduce8 / pair-fold`）真实净收益的黄金基准线！

---

## 1. 拓扑路由与流量特征（`H=3584, K=8, 7168 B/token`）

- **单跳极简路由**（所有非本地展开行均为 `type = 1` 直达，**无 `type 2/3/4`、无中转、无 `hop2Stage`、无二次路由规划！**）：
  1. `source == r`：本地保留（`1/16`）；
  2. `SameGroup(source, r)`（同 4P 组 3 张卡）：**1 跳 FM 直达 `source`**（`3/16`）；
  3. `!SameGroup(source, r)`（跨 4P 组全部 12 张卡，含同平面 6 + 异平面 6）：**1 跳 Clos 直达 `source`**（`12/16`）。
- **精确流量与通信下界**：

| BS | FM 流量（3 链均摊） | Clos 流量（12 全平面 peer 均摊） | 理论通信下界（**`全URMA`** / `全MEM`） | 精度特性 |
|---|---:|---:|---|---|
| **BS128** | `1.38 MB`（`0.46 × 3`） | `5.51 MB`（`0.46 × 12`） | `54.0 µs` / `87.3 µs` | **单次 FP32 累加（零中间 BF16 舍入！）** |
| **BS256** | `2.76 MB`（`0.92 × 3`） | **`11.01 MB`**（`0.92 × 12`） | **`90.1 µs`** / `174.6 µs` | 同上 |
| **BS512** | `5.51 MB`（`1.84 × 3`） | **`22.02 MB`**（`1.84 × 12`） | **`162.2 µs`** / `349.2 µs` | 同上（**居然还略快于两跳 `4×4` URMA 的 `169 µs`！**） |

> **关键设计价值**：
> 1. 在 MEM 下 `Direct 1-hop` 因 12-peer 跨平面掉崖（`63.1 GB/s`）彻底崩盘（BS512 `349 µs`）；但切到 **URMA** 后，单跳直发直接跑进 **`~162 µs`**，不但免去了全部两跳流水气泡、中转元数据与 Dispatch 改动，还天然提供 **最高模型精度（单次 FP32 归约，无两跳 BF16 截断误差）**！
> 2. 同时，它是 **RDMA 分流减压最容易落地的拓扑**：12 个 Clos peer 中可以直接划出 `4` 个（或 `6` 个）异平面 peer 走 RoCE 分流，剩下 `6~8` 个走 URMA，零中转协调复杂度！

---

## 2. URMA Jetty 预算与 56 AIV 核精确分工（核心技巧：共享 Jetty 轮发多 peer！）

为了严格守住 **`Clos ≤ 8 Jetty + FM 3 Jetty ≤ 11 Jetty`**（绝不给 12 个 Clos peer 开 12~24 个 Jetty！），本分支直接利用 `aclshmem` 的 **共享 Jetty（`udma_shared_jetty = ENABLED`）**，让每个 Clos 发送核独占 1 条物理 Jetty 串行服务 1~2 个 Clos peer（与仓内 [udma_shared_sender.h](file:///tmp/lueelu-DeepEP/csrc/direct/kernels/common/udma_shared_sender.h#L150-L214) 机制完全一致）：

| 模式开关 | FM 发送核（Core `0..2`） | Clos 发送核（Core `3..10`） | Final-Only 归约核 | 物理 Jetty（已分配 / **活跃**） |
|---|---|---|---|---:|
| **主推 A：`Clos=URMA(6 活跃) + FM=URMA(3 活跃)`** | **3 核**（Core `0..2`，3 FM 口各独占 1 个 `QP0`） | **6 核**（Core `3..8`，`qp 0..5`）：每核独占 1 个 Clos Jetty 负责 2 个 Clos peer（1 `owner_lane`/peer） | **47 核**（Core `9..55`）：仅做 Final 归约 | 11 / **活跃 9** |
| **主推 B：`Clos=URMA(8 活跃) + FM=URMA(3 活跃)`** | **3 核**（Core `0..2`，3 个 FM `QP0`） | **8 核**（Core `3..10`，`qp 0..7`）：4 核各管 2 peer + 4 核各管 1 peer（覆盖 12 peer） | **45 核**（Core `11..55`） | 11 / **活跃 11** |
| **对照：`Clos=URMA(6/8 活跃) + FM=MEM`** | **3 核**（`MemStream`） | **6 或 8 核**（`qp 0..5/7`） | **45~47 核** | 11 / **活跃 6 或 8** |
| **预留：`Clos=URMA(6 同平面) + RDMA(6 异平面)`** | **3 核**（FM `QP0` 或 MEM） | **6 URMA 核**（`qp 0..5` 专打同平面 6 peer）+ **6 RDMA 核**（异平面 6 peer 走 RoCE 分流） | **41 核** | 6~9 URMA + 6 RoCE |

> **单 Jetty 管 2 peer 的安全与性能细节**：
> - 在 `FlushBatch` 内部，因为两个 peer 映射到该核独占的**同一条物理 SQ**（`active_state_ == peers_[p].state`，初始化 `InspectJettys` 显式核验），每个 WQE 内部自带目标 EID/segment，所以**两个 peer 的 `RO` WQE 甚至可以混装在同一个 32-WQE batch 里一次 Doorbell 发出**！
> - Wave 末尾对该核负责的 2 个 peer 分别发 1 条 8 B `SO|CQE` 写各自的 `wave_epoch[bank][sender][w] = epoch`。

---

## 3. 零中间舍入精度契约与对称显存布局（最坏容量：仅 `58 MiB` 双 Bank！）

### 3.1 独立 TopK 槽契约（彻底消除多 TopK 同卡命中冲突与中间舍入）
- **铁律**：**禁止在发送端做任何本地合并！** 同一专家卡即使对同一 `(source, token)` 命中全部 `K = 8` 个 TopK 槽，也必须将全部 8 条原始 `7168 B` BF16 行分别零拷贝发往源卡的 8 个独立槽位 `directInbox[bank][token * 8 + topk_slot]`（`topk_slot ∈ 0..7`）；
- **单写者唯一性**：对任意 `(source, token, topk_slot)`，全 16 卡中**严格只有唯一一张专家卡**拥有该专家行，因此 `512 × 8 = 4096` 个槽位**天然 100% 覆盖全部 15 个远端 peer（3 FM + 12 Clos）且零冲突**；
- **逐位确定性精度**：源卡 Final 核对每个 token 严格按 **`k = 0..7` 升序**读入本地行或 `directInbox[bank][token * 8 + k]`，在 FP32 中执行 **独立乘法 `Muls` → 独立加法 `Add`**（禁止 FMA），末尾做**唯一一次 `CAST_RINT` 转 BF16**——与单次顺序 FP32 参考 **100% `torch.equal` 逐位一致**，零中间 BF16 舍入误差！

### 3.2 对称显存布局（默认 `capacity=512, stride=7168` 最坏双 Bank：`58 MiB`）

从 `1024 MiB` 起步，物理 stride 固定按 `capacity`（512）计算；启用 `stride=8192` 时须由布局函数重新推导全部偏移：

| 区域 | 偏移 | 大小（双 Bank） | 最坏容量与定址规则（`capacity=512`, `stride=7168 B`, `K=8`） |
|---|---:|---:|---|
| **`directInbox[2]`** | `0 MiB` | **`56 MiB`**（`28 MiB × 2`） | 每 Bank：`512` token × `8` 独立 TopK 槽 × `7168 B` = `28.00 MiB`；**统一接收全部 12 Clos + 3 FM 远端原始行**，按 `(token * 8 + topk_slot)` 全网唯一写者静态定址！ |
| **`waveEpochSig[2]`** | `56 MiB` | `1 MiB` | 仅单阶段：**`[bank:2][peer:16][owner_lane:2][wave:32] × 128 B`** |
| **`bankCredit + scratch`** | `57 MiB` | `1 MiB` | `consumer_done` + `[peer:16][bank:2] × 128 B` + `epochSrc[56]` + `creditSink[16]` |
| **总计** | `0 .. 58 MiB` | **`58 MiB`** | 最坏全 8-to-1 热点零溢出、零中间舍入！ |

### UB 预算（全部 ≤ 102 KiB，安全线 192 KiB）
- **Clos / FM URMA 发送核**：`~21 KiB`（每核只扫描 `row_meta` 里目标落在自己 1~2 个 peer 的行，零复杂表项）。
- **Final 归约核（45~47 核）**：`~100 KiB`（4 槽输入 `28 KiB` + FP32 `42 KiB` + 2 槽 BF16 输出 `14 KiB` + `topk_idx/weights` `14 KiB` + 信号 `2 KiB`）。

---

## 4. 单跳 Wave 流水执行流程

```mermaid
sequenceDiagram
    participant FM as FM 发送核 (Core 0..2, 3 Jetty 或 MEM)
    participant CL as Clos 发送核 (Core 3..10, 6~8 共享 Jetty 轮发 12 peer)
    participant FN as Final 归约核 (Core 11..55, 源卡)

    Note over FM,FN: 前置检查: bank_credit[peer][bank] >= (epoch > 2 ? epoch - 2 : 0)
    loop w = 0 .. NumWaves-1 (W = 32/64 tokens)
        par 全 15 peer 单跳并发直发
            FM->>FN: 3 FM peer 零拷贝读 GEMM GM → 批量 RO → 尾 SO wave_epoch[owner_lane][w]
        and
            CL->>FN: 12 Clos peer 零拷贝读 GEMM GM → 32-WQE 混合 RO 批提交 → 尾 SO wave_epoch[owner_lane][w]
        end
        FN->>FN: Poll 15 个 peer 全部 owner_lane[w] 齐 → 单次独立 Muls→Add FP32 累加 (K=8) → BF16 输出
    end
    Note over FM,FN: 发送核 QuietAll 释放本地发送源；全部 Final 消费者完成 join 后写回 bank_credit[my_rank][bank] = epoch
```

- **Dispatch 零额外改造**：`Direct 1-hop` 只读取 Dispatch 接收端本来就有的 `row_meta = (sourceRank, sourceToken, topkIdx)` 和源卡本地已有的 `topk_idx / topk_weights`，**完全不需要跨卡路由表或中转元数据**！

---

## 5. 分支代码清单与 CPU / NPU 验收清单

### 5.1 本分支新增文件
- `deep_ep/include/deep_ep/layout/ep/ubx_combine_ep16_direct_wave.hpp`（`58 MiB` 布局、`(token * 8 + topk_slot)` 独立 TopK 槽、6/8 共享 Jetty 覆盖 12 peer 映射表）
- `deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_direct_wave_kernel.hpp`（单跳 FM/Clos 发送 + Final-Only 归约内核）
- `csrc/kernels/ep/combine_ep16_direct_wave.hpp` & Host 绑定（`DEEPEP_UBX_EP16_DIRECT_WAVE=1`, `CLOS_JETTYS=6|8`, `FM_TRANS=urma|mem`, `WAVE_TOKENS=32|64`）
- `tests/elastic/test_ep16_direct_wave_cpu.py`（专属 CPU 仿真门控）

### 5.2 上卡前 CPU 门控（必须 100% PASS）
1. `6/8 Clos + 3 FM ≤ 11 Jetty` 独占性（特别校验 1 个 Clos 核管 2 个 peer 时的共享 SQ 串行安全与双 peer `SO` 信号完备性）、显存 `58 MiB` 零重叠、UB `≤ 192 KiB`；
2. 覆盖**单卡命中 2~8 个 TopK 槽（零发送端合并、独立 TopK 槽直发）**、空 wave、全本地、单热点、BS128/256/512、连续 10 轮双 bank；
3. **精度门控**：与单次升序 `k=0..7` FP32 golden 参考 **100% `torch.equal` 逐位一致**（零中间 BF16 舍入误差！）。

### 5.3 上卡测试项（BS128 / BS256 / BS512，时钟对齐 50 轮）
1. `Direct 1-hop` `Clos=URMA(6 Jetty) + FM=URMA(3 Jetty)`（9 Jetty）
2. `Direct 1-hop` `Clos=URMA(8 Jetty) + FM=URMA(3 Jetty)`（11 Jetty）
3. `Direct 1-hop` `Clos=URMA(6 Jetty) + FM=MEM`（6 Jetty）
4. Wave 粒度扫测：`W = 32` vs `W = 64`
