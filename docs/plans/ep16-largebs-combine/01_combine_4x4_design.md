# 独立设计方案 1（`4×4` 架构）：`codex/ubx-ep16-largebs-combine-4x4`

> **父分支**：`codex/ubx-ep16-largebs-urma-base`
> **核心思想**：保留完全静态对称的 **`4×4` 归约树**（先 4P 组内 3-FM 全折叠 → 再跨组同号 3-peer Clos 直发），**直接原生消费 PR #89 Dispatch 产出的 `PUT1` 句柄（零路由改造）**；重点用 URMA 解决 `4×4` 在 BS256/512 下 **FM `22.02 MB` 绝对瓶颈**，同时验证 `FM=URMA + Clos=MEM(UB)` 引擎错峰混合 vs `全URMA`。

---

## 1. 拓扑路由与流量特征（`H=3584, K=8, 7168 B/token`）

- **分组定义**：4 个物理 4P 组 `{0..3}`、`{4..7}`、`{8..11}`、`{12..15}`。
- **两跳路径（100% 静态对称，原生对齐 PR #89 `PUT1`）**：
  1. **Hop 1（4P 组内 FM，3 链均摊）**：
     - 本组内某专家行目标为 `source` 时，归约 owner 为 `4 * my_group + (source % 4)`（或 PR #89 的 `plan.reducer`，即组内最低 TopK 槽所在卡；两者在组内 3 条 FM 链上对称均摊）；
     - 本地命中 `type=1`（同组目标或组内唯一命中）与 `type=3`（组内成员发给同组 `plan.reducer`）均在 Hop 1 走 FM 发出。
  2. **Partial 归约（4P 组内聚合）**：
     - `type=2` owner 卡收到同组最多 3 个 `type=3` 成员后，在 UB 做 `BF16 → FP32` 加权累加，再 `CAST_RINT` 转回 `BF16`。
  3. **Hop 2（跨 4P 同平面 Clos，仅 3 个同号 peer）**：
     - 归约完的 `type=2` partial（以及组内仅单命中的远程 `type=1` 行）发往源卡 `source`。
     - *说明*：若沿用 PR #89 的 `plan.reducer = 组内最低 TopK 槽`，则每张卡向跨组发出时可能覆盖同平面/异平面多张目标卡（需注意此时 Clos 目标为 12 peer，**若 Clos 走 MEM 会触发跨平面 -51% 掉崖**！）；**强烈建议本分支的 `4×4` 采用固定 lane 归属 `owner = 4 * my_group + (source % 4)`**，严格保证 **每卡 Clos 永远只发 3 个同号同平面 peer（`r^4, r^8, r^12`）**，完美锁定 `.79` 的同平面高速通道（MEM `128 GB/s` / URMA `169.5 GB/s`）！

- **精确流量与通信下界（固定 lane 归属，3 FM + 3 同号 Clos）**：

| BS | Hop 1 FM（3 链均摊） | Hop 2 Clos（3 同号 peer） | 理论通信下界（`FM=URMA+Clos=MEM` / `全URMA` / `全MEM`） |
|---|---:|---:|---|
| **BS128** | `5.51 MB`（`1.84 × 3`） | `2.65 MB`（`0.88 × 3`） | `47.5 µs` / `47.5 µs` / `56.8 µs` |
| **BS256** | **`11.01 MB`**（`3.67 × 3`） | `5.29 MB`（`1.76 × 3`） | **`88.0 µs`** / **`88.0 µs`** / `112.4 µs` |
| **BS512** | **`22.02 MB`**（`7.34 × 3`） | `10.59 MB`（`3.53 × 3`） | **`169.0 µs`** / **`169.0 µs`** / `223.7 µs` |

> **关键设计判断**：在 `4×4` 下，FM 流量是 Clos 的 **2.08×**，因此 **FM 必须优先走 URMA**（`135.9 GB/s` vs `GM→UB→GM` MEM `~72 GB/s`，单这一项就省 `~130 µs`！）；而 Hop 2 Clos 只有 `10.59 MB` 且刚算完就在 UB 里，走 **`MemFromUb`（UB 直写）** 约 `~87 µs` 已完全藏在 FM `169 µs` 下面，既免本地 GM staging 又彻底避免了与 FM 争抢 UBNIC！

---

## 2. URMA Jetty 预算与 56 AIV 核精确分工

严格遵守底座 `≤ 11` Jetty 红线（本分支实际仅用 **3 ~ 9 个 Jetty**）：

| 模式开关 | FM 发送核（Core `0..2`） | Clos 发送核（Core `3..8`） | 归约核（Partial + Final） | 物理 Jetty（已分配 / **活跃**） |
|---|---|---|---|---:|
| **主推：`FM=URMA + Clos=MEM(UB)`** | **3 核**：各独占 1 个 FM peer 的 `QP0`（`r^1, r^2, r^3`） | **0 核**（由 Partial 归约核在 UB 算完直接 `MemFromUb` 写出，各写核 `MTE3_S` 后本地汇总再发布 Wave） | **53 核**（Core `3..55`）：按 `(target_group, token)` 静态切分，非阻塞优先推进 Partial 再推进 Final | 11（或仅开 FM 时 3） / **活跃 3** |
| **对照 A：`FM=URMA + Clos=URMA`** | **3 核**（Core `0..2`，3 个 FM `QP0`） | **3 核**（`qp 0..2`，1 `owner_lane`/peer）或 **6 核**（`qp 0..5`，**2 `owner_lane`/peer**，双核各写独立 `owner_lane` 信号槽！） | **47~50 核**（Core `6/9..55`）：算完 Partial 写本地 `hop2Stage` 唤醒 Clos URMA 核 | 11 / **活跃 6 或 9** |
| **对照 B：`FM=MEM + Clos=MEM`** | **3 核**（或 6 核，`MemStream` 双缓冲，按 `owner_lane` 发布） | 归约核 `MemFromUb` 汇总发布 | **50~53 核** | 0 / **活跃 0** |

---

## 3. 显式归约树契约与对称显存布局（最坏容量：`268 MiB` 双 Bank）

### 3.1 显式两级归约树契约（多 TopK 同卡命中无歧义）
针对同一张专家卡对同一 `(source, token)` 命中多个 TopK 槽的情况，**Hop 1 发送端不做本地 BF16 预合并**，所有原始行直接零拷贝发往 `fmInbox` 的独立 TopK 槽，由 `owner` 一次性按确定性顺序归约：
1. **Level 1（4P 组内 Partial 归约，在 `owner = 4*g + source%4` 上执行）**：
   - 收集本 4P 组 4 张卡对该 `(source, token)` 命中的全部原始 BF16 行（`owner` 本地行 + 来自其余 3 张 FM peer 的 `fmInbox` 行），严格按 **`topk_slot` 升序（`k = 0..7`）** 排列；
   - 若组内总命中数 `== 1`：**原样转发该原始 BF16 行并保留其唯一原始 `k`**（不做乘法也不做舍入，Final 阶段只乘一次原始 `weight_k`）；
   - 若组内总命中数 `>= 2`：在 FP32 中按 `k` 升序执行 **独立乘法 `prod = fp32(x_k) * weight_k` 后独立加法 `sum = sum + prod`**（禁止 FMA），累加完做 **唯一一次 `CAST_RINT` 转 BF16** 发往 `closInbox`（Final 阶段权重置 `1.0f`）。
2. **Level 2（Final 归约，在 `source` 卡上执行）**：
   - 在 FP32 中按固定顺序执行独立 `Muls` → `Add`：先按 `k` 升序累加本 4P 组 `G(source)` 的全部原始 BF16 行（本地行 + `fmInbox` 直达行，乘原始 `weight_k`），再按远程组号 `g` 升序累加最多 3 份来自 `closInbox` 的远程组结果（已归约 partial 乘 `1.0f`，单命中直传乘原始 `weight_k`）；
   - 最终执行 **唯一一次 `CAST_RINT` 转 BF16** 写出。
3. **验证口径**：与上述两级确定性归约树 BF16 参考做到 **100% `torch.equal`**，并同步汇报对单次 FP32 golden 的 `max_abs / rel_l2 / cosine`。
   - *元数据准备要求*：由于固定 lane owner 可能本地无专家行，且 PR #89 `BuildSourceTables` 已压缩 mask 并将 owner 权重置 `1.0f`，准备阶段必须按底座 §2.2 提供原始未压缩 `weights`、完整成员 `k_mask` 及 `type=4` 无本地行 Partial 任务。

### 3.2 对称显存布局（默认固定 lane 模式 BS512 最坏双 Bank：`268 MiB`）

基址位于 `1024 MiB`（错开 BS512 Dispatch 尾址 `~770 MiB`）；物理 stride 固定按 `capacity`（512）计算，启用 `stride=8192` 或任意 reducer 模式时须由布局函数重新推导全部偏移：

| 区域 | 偏移 | 大小（双 Bank） | 最坏容量与定址规则（`capacity=512`, `stride=7168 B`, `K=8`） |
|---|---:|---:|---|
| **`fmInbox[2]`** | `0 MiB` | **`224 MiB`**（`112 MiB × 2`） | 每 Bank：`owner` 固定代理 `4` 个 `source_group`（`s % 4 == my_lane`）× `512` token × **`8` 独立 TopK 槽** × `7168 B` = `112.00 MiB`；定址 `((source_group * capacity + token) * 8 + topk_slot)`，**即使单张 FM peer 独占全部 8 个 TopK 也零冲突！** |
| **`closInbox[2]`** | `224 MiB` | `21 MiB`（`10.5 MiB × 2`） | 每 Bank：组内已归约为每 `(source, token)` 至多 1 包 → `3` 远程同号 Clos peer × `512` token × `7168 B` = `10.50 MiB`，按 `(sender_group_0..2, token)` 1:1 静态定址 |
| **`hop2Stage[2]`** | `245 MiB` | `21 MiB`（`10.5 MiB × 2`） | 仅 `Clos=URMA` 模式使用：`3` 目标 peer × `512` token × `7168 B` = `10.50 MiB`/bank；`Clos=MEM(UB)` 时可不分配 |
| **`waveEpochSig[2]`** | `266 MiB` | `512 KiB` | **`[bank:2][stage:2(FM/Clos)][peer_slot:3][owner_lane:2][wave:32] × 128 B`**（双 Clos Jetty/peer 时各写独立 `owner_lane` 槽，收端等齐全部活跃 `owner_lane`！） |
| **`localHop2Ready[2]`** | `266.5 MiB` | `512 KiB` | `[bank:2][peer_slot:3][wave:32] × 128 B` + `local_writer_done[writer_core][wave]` + `consumer_done[core]` |
| **`bankCredit + scratch`** | `267 MiB` | `1 MiB` | `[peer:6(3 FM + 3 Clos)][bank:2] × 128 B` + `epochSrc[56]` + `creditSink[16]` |
| **总计（固定 lane）** | `0 .. 268 MiB` | **`268 MiB`** | 远小于 4 GiB 单 bank / 8 GiB window 限制 |

> **⚠️ 备选模式 B（`kFixedLaneOwner=false`，兼容 PR #89 任意 reducer）的完整重算**：
> 若允许组内任意卡充当任意 `16` 个 source 的 reducer，**不能只扩 `fmInbox`**：
> - `fmInbox[2]` 扩至 `16 × 512 × 8 × 7168 × 2 =` **`896 MiB`**；
> - `hop2Stage[2]` 必须同步扩至 `12 远端目标 × 512 × 7168 × 2 =` **`84 MiB`**（或显式限量 wave 复用并增加发送源回收协议）；
> - `closInbox[2]` 仍按远程发送组定址（`21 MiB`），但 Clos 发送表与 `waveEpochSig`、`bankCredit` 必须扩展至覆盖 **12 个远端 Clos peer**（总计最坏双 Bank 约 **`1004 MiB`**）；
> - 且该模式不再满足“仅 3 peer / 同平面 Clos”保证，Clos 若走 MEM 会触发跨平面 -51% 掉崖。因此本分支默认采用**固定 lane（268 MiB）**，模式 B 仅作为显式独立布局配置保留。

### UB 预算（全部 ≤ 110 KiB，安全线 192 KiB）
- **FM URMA 核（3 核）**：`~21 KiB`（32-WQE 缓冲 `2 KiB` + descriptors `1 KiB` + Wave 路由切片 `16 KiB` + 信号 `2 KiB`）。
- **Clos URMA 核（0/3/6 核）**：`~12 KiB`（每 wave 最多 64 token 连续/索引发完，零复杂路由扫描）。
- **归约核（47~53 核）**：`~102 KiB`（4 槽输入 `28 KiB` + FP32 `cast/prod/sum` `42 KiB` + 2 槽 BF16 输出 `14 KiB` + 路由/权重 `16 KiB` + 信号 `2 KiB`）。

---

## 4. Wave 流水执行流程（无死锁 DAG）

```mermaid
sequenceDiagram
    participant FM as FM 发送核 (Core 0..2, URMA QP0)
    participant RD as 归约核 (Partial & Final, Core 9..55)
    participant CL as Clos 发送核 (MemFromUb 或 URMA qp 0..5)

    Note over FM,CL: 前置检查: bank_credit[peer][bank] >= (epoch > 2 ? epoch - 2 : 0)
    loop 归约核非阻塞优先轮转 (Partial 优先于 Final) + Wave 推进
        FM->>RD: 3 条 FM 链并发批量 32-WQE RO 裸 7168B (零拷贝读 GEMM GM)
        FM->>RD: 尾 8B SO|CQE 写 wave_epoch[bank][FM][src_fm][owner_lane][w] = epoch
        RD->>RD: Poll 3 个 FM peer 全部 owner_lane[w] 齐 → 独立 Muls→Add FP32 累加 → BF16
        alt Clos = MemFromUb (主推)
            RD->>RD: 归约核直接 MTE3 写远端 closInbox + MTE3_S 后写私有 local_writer_done[w]
            RD->>RD: 唯一发布核收齐全部写核 local_writer_done[w] → 写远端 wave_epoch[Clos][w]
        else Clos = UrmaBatch (对照)
            RD->>CL: 写本地 hop2Stage + 汇总置 local_hop2_ready[w]
            CL->>RD: 每 owner_lane 批量 RO 发远端 + 尾 SO 写各自 wave_epoch[Clos][owner_lane][w]
        end
        RD->>RD: Poll 3 个入站 Clos 全部 owner_lane[w] + 本组直达 FM 齐 → Final Muls→Add → BF16 输出
    end
    Note over FM,CL: 发送核 QuietAll 释放本地发送源；全部消费者(Partial+Final)完成 join 后写回 bank_credit[my_rank][bank] = epoch
```

- **DAG 无死锁证明**：严格单向 `Stage 0 (FM) → Partial → Stage 1 (Clos) → Final`；同时强制共享归约核**优先推进已就绪 Partial，再推进已就绪 Final（绝不阻塞在未就绪 Final 上）**；空任务 owner 必发 `wave_epoch = epoch`。

---

## 5. 分支代码清单与 CPU / NPU 验收清单

### 5.1 本分支新增文件（均隔离在 `4×4` 命名空间下）
- `deep_ep/include/deep_ep/layout/ep/ubx_combine_ep16_4x4_wave.hpp`（`268 MiB` 布局、`(source_group, token, topk_slot)` FM 独立 TopK 槽 + 3-Clos 槽定址、核角色表）
- `deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_4x4_wave_kernel.hpp`（FM 发送、Partial/Clos、Final 归约内核）
- `csrc/kernels/ep/combine_ep16_4x4_wave.hpp` & Host 绑定（`DEEPEP_UBX_EP16_4X4_WAVE=1`, `FM_TRANS=urma|mem`, `CLOS_TRANS=mem_ub|urma|mem`, `WAVE_TOKENS=32|64`）
- `tests/elastic/test_ep16_4x4_wave_cpu.py`（专属 CPU 仿真门控）

### 5.2 上卡前 CPU 门控（必须 100% PASS）
1. `3 FM + 0/3/6 Clos ≤ 9 Jetty` 独占性、显存 `268 MiB` 零重叠、UB `≤ 192 KiB`；
2. BS128 / BS256 / BS512（正常路由、**同卡多 TopK 及单卡全 8-to-1 热点**、空 token、全本地、连续 10 轮双 bank）全量单写者/单消费者校验；
3. 与 `4×4` 归约树 BF16 参考 `torch.equal` 100% 一致，同时打印对 FP32 golden 的 `max_abs / rel_l2`。

### 5.3 上卡测试项（BS128 / BS256 / BS512，时钟对齐 50 轮）
1. `4×4` `FM=URMA + Clos=MemFromUb`（主推，3 Jetty）
2. `4×4` `FM=URMA + Clos=URMA`（3 Clos Jetty vs 6 Clos Jetty，共 6/9 Jetty）
3. `4×4` `FM=MEM + Clos=MEM`（纯内存基线，对照 `b6d6e58`）
4. Wave 粒度扫测：`W = 32` vs `W = 64`
