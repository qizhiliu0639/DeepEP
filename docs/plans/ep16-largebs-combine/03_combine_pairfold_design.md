# 独立设计方案 3（`2×8 pair-fold` 架构）：`codex/ubx-ep16-largebs-combine-pairfold`

> **父分支**：`codex/ubx-ep16-largebs-urma-base`
> **核心思想**：在 `2×8` 同平面 Clos 框架下，对每个远程 4P 组增加一条轻量动态折叠规则——**当该组内与 `source` 同平面的两张卡（pair）同时命中同一个 `(source, token)` 时，先在远程组内走 FM 折叠成 1 份 partial，再只发 1 份同平面 Clos 直达 `source`**；否则退回 `reduce8`。它用少量组内 FM 流量换取 **-22% 的 Clos 流量削减（`22.02 → 17.25 MB`）**，在 BS256/512 下实现 **Clos（`108 µs`）与 FM（`104~111 µs`）的 1:1 极限平衡，是目前理论通信下界最快的方案！**

---

## 1. 拓扑路由与流量特征（`H=3584, K=8, 7168 B/token`）

- **平面与配对定义**：
  - Zone A = `{0,1,4,5,8,9,12,13}`，Zone B = `{2,3,6,7,10,11,14,15}`；
  - 对任意目标 `source` 和任意远程 4P 组 `g`（`g != source >> 2`），定义组 `g` 中与 `source` 同平面的那一对卡为 **`same_zone_pair(g, source)`**（如 `source=0`、组 `g=1` `{4,5,6,7}` 时，同平面 pair 为 `{4, 5}`），折叠归约 owner 固定为 **`fold_owner(g, source) = 4 * g + (source % 4)`**（例如卡 `4`）。
- **两类互斥的两跳路径（绝不出现 3 跳！）**：
  - **路径 P1（远程组内同平面双命中：`both(same_zone_pair(g, source)) == true`，概率 ~23.3%）**：
    - **Stage 0（远程组内 FM 折叠）**：组 `g` 内除 `fold_owner` 外的所有命中卡（包括同平面配对卡 `xor1` 以及可能命中的异平面两张卡 `xor2/xor3`！）全部发 FM 给 `fold_owner`；
    - **Fold 归约**：`fold_owner` 做组内 FP32 加权累加 → 转 BF16；
    - **Stage 1（同平面 Clos 直达 `source`）**：因为 `fold_owner` 本身就在 `source` 的同平面内，直接发 **1 份同平面 Clos** 到 `source`（原来最多发 4 份 Clos，直接压成 1 份，连异平面卡也不用绕道 `source^2`！）。
  - **路径 P2（非双命中：`both == false`，概率 ~76.7%，完全同 `reduce8`）**：
    - **Stage 0（同平面 Clos）**：组 `g` 内命中的同平面卡直接 Clos 发给 `source`；命中的异平面卡直接 Clos 发给 `source ^ 2`；
    - **Relay 归约（`source ^ 2`）**：汇总未折叠的异平面远端贡献（支持 `type=4` 无本地专家行）→ FP32 累加转 BF16；
    - **Stage 1（`xor2` FM 回传）**：`source ^ 2` 发 1 份 partial 经 `xor2` FM 给 `source`。
  - **本 4P 组内直达**：本组其余 3 卡在 Stage 0 走 FM 直达 `source`。

- **精确流量与非均匀性特征（已通过 `N=16, K=8` 组合精确计算验证）**：

| BS | Clos 流量（6 同平面 peer：3 同号 `0.90×BS` + 3 配对 `0.67×BS`） | FM 流量（`xor1 / xor2 / xor3` 分链明细） | 理论通信下界（**`全URMA`** / `Clos=URMA+FM=MEM` / `全MEM`） |
|---|---:|---:|---|
| **BS128** | `4.31 MB`（`0.82×3 + 0.61×3`） | `1.10 / 1.18 / 0.74 MB`（合计 `3.02 MB`） | **`33.1 µs`** / `36.9 µs` / `37.8 µs` |
| **BS256** | **`8.62 MB`**（`1.65×3 + 1.22×3`） | `2.20 / 2.37 / 1.47 MB`（合计 `6.04 MB`） | **`59.6 µs`** / `72.8 µs` / `72.8 µs` |
| **BS512** | **`17.25 MB`**（`3.30×3 + 2.45×3`） | **`4.40 / 4.73 / 2.94 MB`**（合计 `12.07 MB`） | **`111.4 µs`** / `144.4 µs` / `144.4 µs` |

> **关键设计判断**：
> 1. 在 `pair-fold` 下，**Clos（`108.4 µs` URMA）和 FM `xor2`（`111.4 µs` URMA）几乎 1:1 完美平衡**；如果 FM 走 MEM，`xor2` 会掉到 `144.4 µs` 反向拖慢整体 ~33 µs，因此 **`pair-fold` 主推 `Clos=URMA + FM=URMA`（全 URMA）**，同时保留 `Clos=URMA + FM=MEM` 作为防并发冲突对照！
> 2. **Clos 6-peer 轻微偏斜优化（用满 8 个 Clos Jetty！）**：3 个同号 peer（如 rank 0 → `{4,8,12}`）比 3 个配对 peer（`{5,9,13}`）流量重 **35%**（`3.30 MB` vs `2.45 MB`）。借助底座允许的 **`8` 个 Clos Jetty**，除了对称的 `6 核 / 6 Jetty`（1 核/peer），本分支还可开启 **`8 核 / 8 Jetty`**（给 2 个重同号 peer 或按轮转给重 peer 拆双 Jetty，总 Jetty 仍为 `8 + 3 = 11 ≤ 32`）！

---

## 2. URMA Jetty 预算与 56 AIV 核精确分工

严格遵守底座 `≤ 11` Jetty 红线（本分支用 **9 ~ 11 个 Jetty**）：

| 模式开关 | FM 发送核（Core `0..2`） | Clos 发送核（Core `3..10`） | Fold + Relay + Final 归约核 | 物理 Jetty（已分配 / **活跃**） |
|---|---|---|---|---:|
| **主推：`Clos=URMA + FM=URMA`（对称 9 活跃）** | **3 核**（Core `0..2`，3 条 FM 链各独占 1 个 `QP0`）：非阻塞交错发 Stage 0 与 Stage 1 | **6 核**（Core `3..8`，6 同平面 peer 各 1 `owner_lane`，`qp 0..5`）：非阻塞交错发 Stage 0 与 Stage 1 | **47 核**（Core `9..55`）：非阻塞优先轮转 Fold/Relay → Final | 11 / **活跃 9** |
| **进阶：`Clos=URMA(8 活跃) + FM=URMA`** | **3 核**（Core `0..2`，3 个 FM `QP0`） | **8 核**（Core `3..10`，`qp 0..7`：2 个重同号 peer 各 **2 `owner_lane`**，双核各写独立 `owner_lane` 信号槽！） | **45 核**（Core `11..55`）：同上 | 11 / **活跃 11** |
| **对照 A：`Clos=URMA + FM=MEM`** | **3 核**（`MemStream` 发 Stage 0；Stage 1 `xor2` 由 Relay 核 `MemFromUb` 汇总发布） | **6 核**（Core `3..8`，`qp 0..5`） | **47 核**（Core `9..55`） | 11（或 6） / **活跃 6** |
| **对照 B：`Clos=MEM + FM=MEM`** | **3~6 核**（按 `owner_lane` 发布） | **6~12 核**（按目标分核，按 `owner_lane` 发布） | **38~47 核** | 0 / **活跃 0** |

---

## 3. 关键难点破解：双向 Stage-0 / Stage-1 无死锁 DAG 调度！

与 `4×4`（FM→Clos）和 `reduce8`（Clos→FM）不同，**`pair-fold` 的 FM 和 Clos 同时承载着 Hop-1（Stage 0）与 Hop-2（Stage 1）两类流量**！如果调度不当，极易发生“FM 核等 Clos 归约完、Clos 核同时等 FM 折叠完”的死锁！

**本设计的零死锁铁律（DAG 严格无环）：**
1. **严格区分 `stage = 0`（Hop-1）和 `stage = 1`（Hop-2）两套独立信号槽与发送队列**：
   - `Stage 0 FM`（组内折叠成员 + 本地直达）只依赖本地 GEMM 输出，**零外部依赖**；
   - `Stage 0 Clos`（未折叠直达 + 未折叠异平面发往 `source^2`）只依赖本地 GEMM 输出，**零外部依赖**；
   - `Stage 1 Clos`（折叠完成的 `fold_owner` partial）仅依赖 `Stage 0 FM`；
   - `Stage 1 FM (xor2)`（`source^2` 归约完成的异平面 partial）仅依赖 `Stage 0 Clos`；
   - **因为同一个 `(source, token, remote_group)` 要么走 P1（折叠）、要么走 P2（未折叠），两者完全互斥，所以 `Stage 0 FM → Stage 1 Clos` 与 `Stage 0 Clos → Stage 1 FM` 是两条互不交叉的无环 DAG！**
2. **发送核非阻塞推进规则（防队头阻塞死锁）**：
   - **FM 发送核（Core `0..2`）与 Clos 发送核（Core `3..10`）绝不在发完所有 Stage-0 Wave 之前阻塞等待 Stage-1！**
   - 具体循环逻辑（以 `xor2` FM 发送核和 Clos 发送核为例）：
     ```cpp
     uint32_t s0_w = 0, s1_w = 0;
     while (s0_w < num_waves || s1_w < num_waves) {
         // 优先非阻塞检查：若 Stage 1 的 wave s1_w 本地归约已就绪，立刻优先发出（缩短关键路径尾延迟！）
         if (s1_w < num_waves && TryCheckLocalReady(bank, stage1_peer, s1_w, epoch)) {
             SendStage1Wave(s1_w++);   // 从 hop2Stage 批量 RO 发出 + SO 写 wave_epoch[Stage1][s1_w]
             continue;
         }
         // 否则毫不阻塞地发射下一个 Stage 0 wave（源在本地 GEMM GM，永远立即可发！）
         if (s0_w < num_waves) {
             SendStage0Wave(s0_w++);   // 零拷贝读 GEMM GM 批量 RO + SO 写 wave_epoch[Stage0][s0_w]
             continue;
         }
         // 仅当全部 Stage 0 wave 都已发完后，才阻塞等待剩余的 Stage 1 wave 就绪
         WaitLocalReady(bank, stage1_peer, s1_w, epoch);
         SendStage1Wave(s1_w++);
     }
     ```
   - **效果**：① 数学上 100% 不可能死锁（所有卡的 Stage 0 永不互等）；② 一旦早期 Wave 的 Stage 1 归约完成，立刻插队发走，实现两跳极限重叠！
3. **归约核非阻塞优先轮转规则（与发送核共同构成全图无死锁保证！）**：
   - 仅靠发送核非阻塞不够——因为归约核（Core `9..55`）同时负责 **Fold**、**Relay** 与 **Final**，如果归约核阻塞在某个尚未就绪的 Final wave 上，就会饿死本核尚未处理的 Fold/Relay，进而卡住其他卡的 Stage 1！
   - **硬约束**：归约核主循环必须采用**非阻塞优先轮转**：每次循环先扫并执行本核全部已就绪的 **Fold** 与 **Relay** 任务（推进 Stage 1 输出），再扫并执行已就绪的 **Final** 任务；全无就绪项时再轮询下一批 `wave_epoch`。
   - **消费者 join 后释放 bank**：全部 Fold、Relay、Final 归约核完成本轮对当前 `bank` 入站区的全部读取后，做本地 consumer join 汇总，再向各发送源写回 `bank_credit[my_rank][bank] = epoch`；发送端首两轮 credit 阈值饱和为 `0`。

```mermaid
flowchart LR
    S0F["Stage 0 FM\n(组内双命中折叠成员 + 直达)\n零依赖"] --> FLD["Fold 归约核\n(4*g + s%4)"]
    FLD --> S1C["Stage 1 Clos\n(折叠 Partial 直达 source)"]
    S0C["Stage 0 Clos\n(未折叠直达 + 异平面→s^2)\n零依赖"] --> RLY["Relay 归约核\n(source^2, 含 type=4)"]
    RLY --> S1F["Stage 1 FM (xor2)\n(异平面 Partial 回传 source)"]
    S0F --> FIN["Final 归约核\n(source)"]
    S0C --> FIN
    S1C --> FIN
    S1F --> FIN
```

---

## 4. 显式归约树契约与对称显存布局（最坏容量：`317 MiB` 双 Bank）

### 4.1 显式两级归约树契约（零发送端本地预合并，全 8-to-1 热点零冲突）
通过将全部原始行接收槽按 **`(token, topk_slot)`**（远程折叠槽按 `(remote_source_idx_0..2, token, topk_slot)`）静态定址，**任何卡对同一 `(source, token)` 命中多个 TopK 时都绝不做发送端本地 BF16 预合并**，全部原始行零拷贝直发，归约树完全确定：
1. **分支 P1（远程组 `g` 内 `same_zone_pair(g, s)` 双命中，记该组命中的 TopK 集合为 `S_g ⊆ {0..7}`，`|S_g| ≥ 2`）**：
   - 组内其余 3 卡的全部原始 BF16 行写入 `fold_owner = 4*g + s%4` 的 `fmFoldInbox[bank][(src_idx * BS + token) * 8 + topk_slot]`；
   - `fold_owner` 收集组 `g` 全部原始 BF16 行（本地行 + `fmFoldInbox`），严格按 **`k ∈ S_g` 升序**在 FP32 中执行 **独立乘法 `Muls` → 独立加法 `Add`**（禁止 FMA），执行 **唯一一次 `CAST_RINT` 转 BF16**；
   - 该 1 份折叠 partial 经 Stage 1 Clos 写入 `source` 的 **`directAndFoldInbox[bank][token * 8 + min(S_g)]`**（因为不同组的 `S_g` 两两互不相交，主槽 `min(S_g)` 全网唯一写者，绝不与任何直达行或其他折叠组冲突；Final 权重置 `1.0f`）。
2. **分支 P2（远程组 `g` 非双命中，退回 `reduce8`）**：
   - 同平面命中行与本 4P 组内全部行（含 `source^2` 本地行）以原始 BF16 零拷贝直写 `source` 的 `directAndFoldInbox[bank][token * 8 + topk_slot]`（**零中间舍入**，Final 用原始 `weight_k`）；
   - 异平面远程命中行以原始 BF16 零拷贝写往 `source ^ 2` 的 `closRelayInbox[bank][token * 8 + topk_slot]`；`source ^ 2` **仅对 `closRelayInbox` 中的未折叠异平面远程行**按 `k` 升序归约（支持 `type=4` 无本地行）：单贡献原样直传 BF16 并携带唯一原始 `k`（Final 只乘一次原始 `weight_k`），≥2 贡献做独立 `Muls → Add` FP32 累加后 `CAST_RINT` 转 BF16（权重 `1.0f`）写入 `source` 的 `xor2ReturnInbox[bank][token]`。
3. **Final 归约（`source` 卡）**：
   - 在 FP32 中按独立 `Muls → Add` 顺序按 `k = 0..7` 升序遍历本地行与 `directAndFoldInbox[token * 8 + k]`：**必须显式跳过已折叠组 `S_g` 中除 `min(S_g)` 外的所有从槽**；未折叠原始行乘原始 `weight_k`，已折叠主槽 `min(S_g)` 乘 `1.0f`；最后累加 `xor2ReturnInbox[token]`（若非空），做 **唯一一次 `CAST_RINT` 转 BF16** 输出。
4. **验证口径**：与上述确定性 `pair-fold` 归约树 BF16 参考 **100% `torch.equal`**，并同步汇报对单次 FP32 golden 的误差。

### 4.2 对称显存布局（按最坏全 8-to-1 热点重算，BS512 双 Bank 合计 `317 MiB`）

从 `1024 MiB` 起步，Stage 0 与 Stage 1 槽位物理隔离，零覆写风险：

| 区域 | 偏移 | 大小（双 Bank） | 最坏容量与定址规则（`kRowBytes = 7168 B`, `K = 8`） |
|---|---:|---:|---|
| **`directAndFoldInbox[2]`** | `0 MiB` | **`56 MiB`**（`28 MiB × 2`） | 每 Bank：`512` token × `8` 独立 TopK 槽 × `7168 B` = `28.00 MiB`；接收未折叠同平面 Clos 直达、本组 FM 直达（写 `k`）及已折叠组 Stage 1 partial（写 `min(S_g)`），全网单写者零冲突！ |
| **`closRelayInbox[2]`** | `56 MiB` | **`56 MiB`**（`28 MiB × 2`） | 每 Bank：`512` token × `8` 独立 TopK 槽 × `7168 B` = `28.00 MiB`；替 `r ^ 2` 代收未折叠异平面 Clos 原始行，按 `(token * 8 + k)` 唯一定址 |
| **`fmFoldInbox[2]`** | `112 MiB` | **`168 MiB`**（`84 MiB × 2`） | 每 Bank：`fold_owner` 仅代理 `3` 个远程 `source`（`s % 4 == my_lane && s_grp != my_grp`）× `512` token × **`8` 独立 TopK 槽** × `7168 B` = `84.00 MiB`；即使单张 FM peer 独占 7/8 个 TopK 也零冲突！ |
| **`xor2ReturnInbox[2]`** | `280 MiB` | `7 MiB`（`3.5 MiB × 2`） | 每 Bank：`r ^ 2` 回传 partial，`512` token × `7168 B` = `3.50 MiB` |
| **`hop2Stage[2]`** | `287 MiB` | **`28 MiB`**（`14 MiB × 2`） | 本地 Stage 1 URMA staging 区：最多 `3` 个远程折叠目标 × `512` token（`10.50 MiB`）+ `1` 个 `xor2` 目标 × `512` token（`3.50 MiB`）= `14.00 MiB`/bank |
| **`waveEpochSig[2]`** | `315 MiB` | `1 MiB` | **`[bank:2][stage:4(FM_S0, Clos_S0, Clos_S1, FM_S1)][peer_slot:6][owner_lane:2][wave:32] × 128 B`**（重 peer 拆双 Jetty 时各写独立 `owner_lane`，收端等齐全部活跃 `owner_lane`！） |
| **`localHop2Ready[2]` + `bankCredit`** | `316 MiB` | `1 MiB` | 本地 Stage 1 就绪通知 + `local_writer_done` + `consumer_done` + `[peer:9][bank:2]` credit + `epochSrc[56]` + `creditSink[16]` |
| **总计** | `0 .. 317 MiB` | **`317 MiB`** | 默认 `(capacity=512, stride=7168)`；改 `stride=8192` 须重推导全部偏移 |

### UB 预算（全部 ≤ 112 KiB，安全线 192 KiB）
- **Clos / FM URMA 发送核**：`~24 KiB`（32-WQE 缓冲 + Stage 0/Stage 1 路由切片 + 本地就绪轮询槽）。
- **Fold + Relay + Final 归约核**：`~108 KiB`（4 槽输入 `28 KiB` + FP32 `42 KiB` + 2 槽 BF16 输出 `14 KiB` + `PUT1` 折叠/中转表与权重 `22 KiB` + 信号 `2 KiB`）。

---

## 5. 完备元数据扩展（`pair-fold` 路由与 Graph 生命周期）

- 相比 `reduce8`，`pair-fold` 需要远程组 `g` 的每张卡知道 **`both(same_zone_pair(g, source))`**：
  - 精确摘要大小：`512 tokens × 3 remote groups × 4 bit =` **`768 B/源`**，16 源合计 **`12 KiB`**；
  - 按底座 §2.2 契约，准备阶段必须提供原始未压缩 `weights`、完整成员 `k_mask`（含已折叠组的 `S_g` 与主槽 `min(S_g)`）、全部展开行 `(source, token, k, row_idx)` 及显式 `type=4` 无本地行任务，并绑定固定地址缓冲以支持 ACL Graph 连续重放。

---

## 6. 分支代码清单与 CPU / NPU 验收清单

### 6.1 本分支新增文件
- `deep_ep/include/deep_ep/layout/ep/ubx_combine_ep16_pairfold_wave.hpp`（`317 MiB` 最坏容量布局、`(token, topk_slot)` 与 `(src_idx, token, topk_slot)` 独立 TopK 槽、Stage 0/1 隔离、`6/8 Clos + 3 FM` 核表）
- `deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_pairfold_wave_kernel.hpp`（非阻塞交错 Stage 0/1 发送循环 + Fold/Relay/Final 归约内核）
- `csrc/kernels/ep/combine_ep16_pairfold_wave.hpp` & Host 绑定（`DEEPEP_UBX_EP16_PAIRFOLD_WAVE=1`, `CLOS_JETTYS=6|8`, `FM_TRANS=urma|mem`, `CLOS_TRANS=urma|mem`, `WAVE_TOKENS=32|64`）
- `tests/elastic/test_ep16_pairfold_wave_cpu.py`（专属 CPU 仿真门控 + 双向 Stage 0/1 乱序压力死锁测试）

### 6.2 上卡前 CPU 门控（必须 100% PASS）
1. `6/8 Clos + 3 FM ≤ 11 Jetty` 独占性、显存 `317 MiB` 零重叠、UB `≤ 192 KiB`；
2. **核心联合死锁压力测试**：在 CPU 模拟器里**联合调度发送核、归约核与消费者 bank 释放**，刻意制造极端非对称延迟、空 wave、全双命中、全单命中及 `epoch=1,2` 边界，验证“非阻塞发送 + 归约核优先 Fold/Relay 轮转” **100% 无死锁**；
3. 覆盖 `fold_owner` 组内 2/3/4 卡折叠、**同卡多 TopK 与单卡全 8-to-1 热点（零发送端本地预合并）**、单贡献直达、`type=4` 无本地行 `source^2` 中转、连续 10 轮双 bank；
4. 与 `pair-fold` 归约树 BF16 参考 `torch.equal` 100% 一致 + 打印 FP32 golden 误差。

### 6.3 上卡测试项（BS128 / BS256 / BS512，时钟对齐 50 轮）
1. `pair-fold` `Clos=URMA(6 Jetty) + FM=URMA(3 Jetty)`（主推，9 Jetty）
2. `pair-fold` `Clos=URMA(8 Jetty) + FM=URMA(3 Jetty)`（验证偏斜拆双 Jetty 收益，11 Jetty）
3. `pair-fold` `Clos=URMA(6 Jetty) + FM=MemFromUb`（防并发冲突保底对照，6 Jetty）
4. `pair-fold` `Clos=MEM + FM=MEM`（纯内存对照 `PORT_ZONE_COMBINE`）
