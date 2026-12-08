# 独立设计方案 2（`2×8 reduce8` 架构）：`codex/ubx-ep16-largebs-combine-reduce8`

> **父分支**：`codex/ubx-ep16-largebs-urma-base`
> **核心思想**：严格遵守 **`2×8` 同平面 Clos 约束**（Zone A = `{0,1,4,5,8,9,12,13}`，Zone B = `{2,3,6,7,10,11,14,15}`，**绝不跨平面发 Clos**）。采用静态直发策略（`reduce8`）：同平面远程卡 1 跳 Clos 直达 `source`，异平面远程卡先 1 跳同平面 Clos 汇到 `source^2` 做 6 合 1 归约，再 1 跳 `xor2` FM 回传 `source`。**路由完全静态、无需远程组内折叠、充分利用 `.79` 实测 `2168 GB/s` 的 6-peer 同平面 Clos 带宽红利！**

---

## 1. 拓扑路由与流量特征（`H=3584, K=8, 7168 B/token`）

- **平面定义**：`Plane(r) = (r >> 1) & 1`（Zone A = `Plane 0`，Zone B = `Plane 1`）；每张卡在异平面本组内的配对中转卡为 **`r ^ 2`**（如 `0 ↔ 2`、`1 ↔ 3`）。
- **静态两跳路由规则**（专家卡 `r` 仅看本地展开行的 `sourceRank` 即可唯一静态决定目标，**无需感知其他卡是否命中**）：
  1. `source == r`：**本地保留**（0 网络流量）；
  2. `SameGroup(source, r)`（本 4P 组内其余 3 卡）：**1 跳 FM 直达 `source`**（`type = 1`）；
  3. `!SameGroup(source, r) && SamePlane(source, r)`（同平面 6 张异组卡）：**1 跳同平面 Clos 直达 `source`**（`type = 1`）；
  4. `!SameGroup(source, r) && !SamePlane(source, r)`（异平面 6 张异组卡）：
     - **Hop 1（同平面 Clos）**：发往 **`source ^ 2`**（`source^2` 与 `r` 同平面！`type = 3`）；
     - **Relay（`source ^ 2` 归约）**：`source^2` **严格且仅聚合**来自异平面 6 张异组卡（`relayInbox`）的贡献（本 4P 组内全部行含 `source^2` 自身行均走本组 FM 直达，不再混入 Relay），在 UB 做独立 `Muls→Add` FP32 累加 → 转 BF16；
     - **Hop 2（FM `xor2`）**：`source^2` 发 **1 份**结果经 `xor2` FM 给 `source`（单贡献原样直传 BF16 并带唯一原始 `k`，≥2 贡献传归约 BF16；无本地行时通过准备阶段显式提供的 `type = 4` 任务触发）。

- **精确流量与通信下界**：

| BS | Hop 1 Clos（6 同平面 peer 均摊） | Hop 1 本组直达 FM | Hop 2 `xor2` FM 回传 | BS512 理想通信下界（`Clos=URMA+FM=MEM` / `全URMA` / `全MEM`） |
|---|---:|---:|---:|---|
| **BS128** | `5.51 MB`（`0.92 × 6`） | `0.46 × 3` | `0.92 MB` | `39.9 µs` / `39.9 µs` / `47.1 µs` |
| **BS256** | **`11.01 MB`**（`1.84 × 6`） | `0.92 × 3` | `1.83 MB` | **`70.9 µs`** / **`70.9 µs`** / `90.0 µs` |
| **BS512** | **`22.02 MB`**（`3.67 × 6`） | `1.84 × 3` | **`3.67 MB`** | **`135.4 µs`** / **`135.4 µs`** / `174.4 µs` |

> **关键设计判断**：
> 1. 在 `reduce8` 下，**Clos 6-peer（`22.02 MB`）是绝对瓶颈且源数据在 GM** → **Clos 必须走 URMA**（`.79` 实测 `176.7 GB/s/卡`，BS512 仅 `~135 µs`）；
> 2. **Hop 2 `xor2` 只有 `3.67 MB` 且归约完就在 UB 里** → 走 **`MemFromUb`（`3.67 / 33 = 111 µs`）** 已经完全藏在 Clos `135 µs` 下面，既免本地 GM staging 又彻底避免与 Clos 争抢 UBNIC！全卡仅需 **6 个 Clos Jetty**！
> 3. **附带高精度扩展点（可选编译开关 `kRelayFp32=true`）**：因为 `reduce8` 中转流量只有极小的 `xor2`（`3.67 MB`），如果业务对 BF16 两次舍入敏感，把异平面归约按 `token % 2` 分流到 `source^2 (xor2)` 和 `source^3 (xor3)` 并改为 **FP32 中转（`14336 B`）**，每链仍仅 `3.67 MB`（URMA `~88 µs` / MEM `~111 µs`），**零性能损失拿到近乎无损的 FP32 中转精度！**

---

## 2. URMA Jetty 预算与 56 AIV 核精确分工

本分支严格只用 **6 ~ 9 个 Jetty**（远低于 32 上限）：

| 模式开关 | Clos 发送核（Core `3..8`） | FM 发送核（Core `0..2`） | Relay + Final 归约核（Core `9..55`） | 物理 Jetty（已分配 / **活跃**） |
|---|---|---|---|---:|
| **主推：`Clos=URMA + FM=MEM(UB)`** | **6 核**（Core `3..8`）：6 个同平面 peer 各独占 1 个 Clos Jetty（`qp 0..5`，1 `owner_lane`/peer） | **3 核**（Core `0..2`）：`MemStream` 发本组直达 FM；Hop 2 `xor2` 由 Relay 核 `MemFromUb` 写出，各写核 `MTE3_S` 后本地汇总再由唯一发布核写远端 Wave | **47 核**（Core `9..55`）：非阻塞优先推进 Relay 再推进 Final（绝不阻塞在未就绪 Final 上） | 11（或仅同平面 6） / **活跃 6** |
| **对照 A：`Clos=URMA + FM=URMA`** | **6 核**（Core `3..8`，`qp 0..5`） | **3 核**（Core `0..2`，3 个 FM `QP0`）：发本组直达 + 从 `hop2Stage` 发 `xor2` partial | **47 核**（Core `9..55`）：Relay 算完写本地 `hop2Stage` 唤醒 `xor2` FM 核 | 11 / **活跃 9** |
| **对照 B：`Clos=MEM + FM=MEM`** | **6~12 核**（`MemStream` 按目标分核；若 2 核/peer 则按 `owner_lane` 分槽发布） | **3 核** + Relay `MemFromUb` 汇总发布 | **41~47 核** | 0 / **活跃 0** |
| **可选 RDMA 分流预留** | `4` URMA 核（`qp 0..3`）+ `2` RDMA 核（2 个同平面 peer 分流走 RoCE） | 同主推 | **47 核** | 4 URMA + 2 RoCE |

> **异平面 Clos 掩码收窄优化**：在 `reduce8` 分支中，每个 rank 的 `aclshmemx_set_udma_peer_qp_masks` 可以只对 **同平面 6 个 Clos peer 置 `0x3F`（仅开 `qp 0..5`）**，对异平面 6 个 Clos peer 置 `0x0`，进一步精简建链内存与门铃映射。

---

## 3. 显式归约树契约与对称显存布局（最坏容量：`128 MiB` 双 Bank）

### 3.1 显式两级归约树契约（零发送端本地预合并）
通过将直达接收区与中转接收区统一按 **`(token * 8 + topk_slot)`** 静态定址，同一专家卡命中多个 TopK 槽时**无需任何发送端本地 BF16 预合并**，全部原始行零拷贝直发，归约树完全确定：
1. **所有同平面直达行 + 本 4P 组直达行（含 `source^2` 自身本地行）**：直接以原始 BF16 写入 `source` 的 `directInbox[bank][token * 8 + topk_slot]`（**零中间舍入！**）。
2. **Level 1（异平面远程中转归约，在 `source ^ 2` 上执行）**：
   - `relayInbox[bank][token * 8 + topk_slot]` **严格且仅包含**来自异平面 6 张远程 Clos 卡的原始 BF16 行；
   - `source^2` 按 **`topk_slot` 升序（`k = 0..7`）** 处理全部命中的 `relayInbox` 槽：
     - 若贡献数 `== 1`：**原样转发该原始 BF16 行并携带其唯一原始 `k`**（Final 阶段只乘一次原始 `weight_k`）；
     - 若贡献数 `>= 2`：在 FP32 中按 `k` 升序执行 **独立乘法 `Muls` → 独立加法 `Add`**（禁止 FMA），做 **唯一一次 `CAST_RINT` 转 BF16** 写往 `source` 的 `xor2ReturnInbox[bank][token]`（Final 权重置 `1.0f`）。
3. **Level 2（Final 归约，在 `source` 卡上执行）**：
   - 在 FP32 中按独立 `Muls` → `Add` 顺序先按 `k = 0..7` 升序累加全部原始 BF16 槽（本地行 + `directInbox[token * 8 + k]`，乘原始 `weight_k`），最后累加 `xor2ReturnInbox[token]`（若非空，已归约乘 `1.0f`，单命中直传乘原始 `weight_k`），做 **唯一一次 `CAST_RINT` 转 BF16** 输出。
4. **验证与元数据口径**：与上述确定性归约树 BF16 参考 **100% `torch.equal`**；准备阶段须按底座 §2.2 提供完整原始 `weights`、成员 `k_mask` 与显式 `type=4` 无本地行任务。

### 3.2 对称显存布局（默认 `capacity=512, stride=7168, BF16 relay` 最坏双 Bank：`128 MiB`）

从 `1024 MiB` 起步，每个 `(token, topk_slot)` 全 16 卡唯一写者；启用 `stride=8192` 或 `kRelayFp32=true` 时须由布局函数按实际参数重推导全部偏移：

| 区域 | 偏移 | 大小（双 Bank） | 最坏容量与定址规则（`capacity=512`, `stride=7168 B`, `K=8`） |
|---|---:|---:|---|
| **`directInbox[2]`** | `0 MiB` | **`56 MiB`**（`28 MiB × 2`） | 每 Bank：`512` token × `8` 独立 TopK 槽 × `7168 B` = `28.00 MiB`；**统一接收同平面 6 Clos 直达 + 本组 3 FM 直达**，按 `(token * 8 + topk_slot)` 全网唯一写者定址！ |
| **`relayInbox[2]`** | `56 MiB` | **`56 MiB`**（`28 MiB × 2`） | 每 Bank：`512` token × `8` 独立 TopK 槽 × `7168 B` = `28.00 MiB`；替 `my_rank ^ 2` 代收异平面 6 Clos 原始行，按 `(token * 8 + topk_slot)` 全网唯一写者定址！ |
| **`xor2ReturnInbox[2]`** | `112 MiB` | `7 MiB`（`3.5 MiB × 2`） | 每 Bank：`r ^ 2` 归约后每 token 至多发 1 包 → `512` token × `7168 B` = `3.50 MiB` |
| **`hop2Stage[2]`** | `119 MiB` | `7 MiB`（`3.5 MiB × 2`） | 仅 `FM=URMA` 时使用：`512` token × `7168 B` = `3.50 MiB`/bank；`FM=MEM(UB)` 时可不分配 |
| **`waveEpochSig[2]`** | `126 MiB` | `1 MiB` | **`[bank:2][stage:3(Clos, FM_Direct, FM_Hop2)][peer_slot:6][owner_lane:2][wave:32] × 128 B`** |
| **`localHop2Ready[2]` + `bankCredit`** | `127 MiB` | `1 MiB` | `localHop2Ready` + `local_writer_done` + `consumer_done` + `[peer:9][bank:2]` credit + `epochSrc[56]` + `creditSink[16]` |
| **总计** | `0 .. 128 MiB` | **`128 MiB`** | 彻底消除同卡多专家冲突；变 BS 时 stride 固定按 `capacity` |

### UB 预算（全部 ≤ 108 KiB，安全线 192 KiB）
- **Clos URMA 核（6 核）**：`~21 KiB`（每核只扫发往 1 个同平面 peer 的直达+代收两类行，顺序按 Wave 塞进 32-WQE 缓冲）。
- **FM 发送核（3 核）**：URMA `~16 KiB` / `MemStream` `~74 KiB`。
- **Relay + Final 归约核（47 核）**：`~104 KiB`（输入 4 槽 `28 KiB` + FP32 `cast/prod/sum` `42 KiB` + BF16 输出 2 槽 `14 KiB` + `type 2/4` 元数据与权重 `18 KiB` + 信号 `2 KiB`）。

---

## 4. Wave 流水执行流程（无死锁 DAG）

```mermaid
sequenceDiagram
    participant CL as Clos 发送核 (Core 3..8, 6 URMA Jetty)
    participant FM as FM 发送核 (Core 0..2, MEM 或 URMA)
    participant RL as Relay 核 (r^2, Core 9..55)
    participant FN as Final 核 (source, Core 9..55)

    Note over CL,FN: 前置检查: bank_credit[peer][bank] >= (epoch > 2 ? epoch - 2 : 0)
    par Hop 1 并发发射 (Wave w = 0..NumWaves-1)
        CL->>FN: 同平面直达行 → directInbox[tok*8 + k] (32-WQE RO 零拷贝)
        CL->>RL: 异平面代收行 → relayInbox[tok*8 + k] (同条 QP 32-WQE RO)
        CL->>RL: 尾 8B SO|CQE 写 wave_epoch[bank][Clos][sender][owner_lane][w] = epoch
    and
        FM->>FN: 本组 3 卡直达行 → directInbox[tok*8 + k] + wave_epoch[FM_Direct][owner_lane][w]
    end
    Note over RL,FN: 共享归约核非阻塞优先轮转：先推进已就绪 Relay，再推进已就绪 Final
    RL->>RL: Poll 6 Clos 全部 owner_lane[w] 齐 → 独立 Muls→Add (仅 relayInbox) → BF16
    alt FM Hop2 = MemFromUb (主推)
        RL->>FN: MTE3 写 xor2ReturnInbox[tok] + 私有 local_writer_done[w] → 唯一发布核写 wave_epoch[FM_Hop2][w]
    else FM Hop2 = UrmaBatch (对照)
        RL->>FM: 写本地 hop2Stage + 汇总置 local_hop2_ready[w]
        FM->>FN: xor2 QP0 批量 RO 发回 + 尾 SO 写 wave_epoch[FM_Hop2][w]
    end
    FN->>FN: Poll 6 Clos + 3 FM_Direct + xor2 FM_Hop2 全部 owner_lane[w] 齐 → Final Muls→Add → BF16 输出
    Note over CL,FN: 发送核 QuietAll 释放本地发送源；全部消费者(Relay+Final)完成 join 后写回 bank_credit[my_rank][bank] = epoch
```

- **DAG 无死锁证明**：严格单向 `Stage 0 (6-Clos + Local FM Direct) → Relay (r^2) → Stage 1 (xor2 FM) → Final`。`FM_Direct` 与 `FM_Hop2` 使用独立的 `stage` 信号槽；全 URMA 时 `xor2` 发送核先发完当前 wave 的 `FM_Direct`（极小，1.84 MB/8 = 230 KiB）立即发已就绪的 `FM_Hop2` wave，绝不循环等待。

---

## 5. 分支代码清单与 CPU / NPU 验收清单

### 5.1 本分支新增文件
- `deep_ep/include/deep_ep/layout/ep/ubx_combine_ep16_reduce8_wave.hpp`（`128 MiB` 布局、`(token, topk_slot)` 独立槽静态定址、`type=4` 无本地行中转元数据）
- `deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_reduce8_wave_kernel.hpp`（Clos/FM 发送、Relay、Final 归约内核）
- `csrc/kernels/ep/combine_ep16_reduce8_wave.hpp` & Host 绑定（`DEEPEP_UBX_EP16_REDUCE8_WAVE=1`, `CLOS_TRANS=urma|mem`, `FM_TRANS=mem_ub|urma|mem`, `WAVE_TOKENS=32|64`）
- `tests/elastic/test_ep16_reduce8_wave_cpu.py`（专属 CPU 仿真门控 + 真实 Dispatch 展开行到 `reduce8` `PUT1` 适配器）

### 5.2 上卡前 CPU 门控（必须 100% PASS）
1. `6 Clos + 0/3 FM ≤ 9 Jetty` 独占性、异平面 Clos mask=0 验证、显存 `128 MiB` 零重叠、UB `≤ 192 KiB`；
2. 专项覆盖 **`type = 4`（`source^2` 无本地专家行）**、单贡献直达（不重复乘权重）、**同卡多 TopK 及单卡全 8-to-1 热点（零发送端预合并）**、空 wave、连续 10 轮双 bank；
3. 对照 `reduce8` 归约树 BF16 参考 `torch.equal` 100% 一致 + 打印 FP32 golden 误差。

### 5.3 上卡测试项（BS128 / BS256 / BS512，时钟对齐 50 轮）
1. `reduce8` `Clos=URMA + FM=MemFromUb`（主推，仅 6 Jetty）
2. `reduce8` `Clos=URMA + FM=URMA`（全 URMA，9 Jetty）
3. `reduce8` `Clos=MEM + FM=MEM`（纯内存基线，直接对齐 `PORT_ZONE_COMBINE`）
4. 可选：`Clos=URMA` 6 Jetty（1 核/peer）vs 8 Jetty，以及 `W = 32 / 64` 扫测
