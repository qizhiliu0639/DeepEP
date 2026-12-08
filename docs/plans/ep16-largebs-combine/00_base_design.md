# 公共底座分支设计方案：`codex/ubx-ep16-largebs-urma-base`

> **分支基座**：`lueelu/DeepEP@feat/roce-support`（`f9afab1`，含 PR #85）+ **PR #89（`6de3341`，原生 `PUT1` 句柄契约）**
> **定位**：与具体拓扑解耦的底层基础设施层；4 条独立拓扑分支（`4×4`、`reduce8`、`pair-fold`、`direct`）均从此分支并行拉出，复用同一套 Jetty 建链、BS512 Dispatch 容量扩展、三引擎传输后端、Wave 同步原语与 CPU/NPU 验证基座。
> **兼容红线**：默认 `capacity ≤ 128` 的既有 Dispatch/Combine 路径与性能**零改动**；所有大 BS 能力通过显式配置开关启用。

---

## 1. 硬件约束与实测基线（所有拓扑共用标尺）

- **硬件平台**：单机 16×Ascend 950PR（56 AIV / 卡），`H=3584, K=8, E=384`，BF16 净荷 **`7168 B/token`**，支持 ACL Graph（`do_cpu_sync=0`）。
- **URMA Jetty 硬预算**：每 UDIE 远低于 32 Jetty —— 本底座严格限制每卡**已分配（allocated）**物理 Jetty 总数 **`≤ 11` 个**：
  - **Clos 域**：`≤ 8` 个共享 Jetty（`qp_idx = 0..7`）；
  - **FullMesh 域**：3 个直连口各 `1` 个 MESH Jetty（每 FM peer 仅开 `QP0`，物理隔离于 Clos 共享 Jetty）。
  - *注：各拓扑分支需严格区分 **已分配 Jetty 数（Session 建链口径）** 与 **实际活跃 Jetty 数（kernel 使用口径）**，实际物理 SQ/CQ 独占与共享语义须由设备端 `InspectJettys` 实证。*
- **已验证单卡增量带宽参考（十进制 `GB/s = 10^9 B/s`）**：
  - 4P FM（3 链）：URMA `135.9 GB/s`（~45.3/链），MEM `98.9 GB/s`（UB 写上限，带 GM→UB ~72 GB/s）；
  - 同号 3-peer Clos：URMA `169.5 GB/s`，MEM `91.0~128.1 GB/s`；
  - 同平面 6-peer Clos：URMA `176.7 GB/s`（16 卡汇总 `2168.6 GB/s`），MEM `129.4 GB/s`（`1907.4 GB/s`）；
  - 全平面 12-peer Clos：URMA `152.6 GB/s`，MEM `63.1 GB/s`（跨平面 -51% 掉崖）。
- **统计口径声明**：各分支文档中估算的每卡流量与通信下界均基于“16 卡均匀无放回抽取 `K=8` 不同卡”的理想近似模型，用于横向对比拓扑趋势，并非 `E=384` 真实专家分布的精确流量；实机端到端耗时还包含并发竞争、核内调度与流水尾部，最终结论以设备时钟对齐实测为准。

---

## 2. 底座包含的 5 个核心模块

```mermaid
flowchart LR
    M1["1. Compact11 Jetty Session\n(8 Clos + 3 FM ≤ 11 Jetty\n+ InspectJettys)"] --> M3
    M2["2. BS512 Dispatch 容量扩展\n(64B bitmap + 512B sideband\n+ PR #89 PUT1 兼容)"] --> M4
    M3["3. 可插拔传输后端\nUrmaBatch / MemStream\nMemFromUb / RdmaOffload(预留)"] --> M4
    M4["4. Wave SO 同步与双 Bank\nwave_epoch + bank_credit\n(裸 7168B, 零每轮清零)"] --> M5["5. CPU 仿真与时钟对齐测试基座\n4 条独立拓扑分支直接继承"]
```

### 2.1 模块一：Compact11 Jetty Runtime 建链（`csrc/runtime/session.cpp` & `udma_peer_masks.hpp`）

新增环境变量开关 `DEEPEP_UBX_EP16_URMA_JETTY_MODE=compact11`（默认关闭，不影响既有模式）：

1. **引擎启用**：`data_op_engine_type = ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA`（预留 `| ACLSHMEM_DATA_OP_ROCE` 扩展位）。
2. **共享 Jetty 与 QP 数量**：
   - `attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED`；
   - `aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 8U)`（Clos 共享池严格 8 条，不申请 32 条）。
3. **精准 Peer QP 掩码（`aclshmemx_set_udma_peer_qp_masks`）**：
   - `peer == rank`：`0x0ULL`；
   - **同 4P 组 FM peer**（`(peer >> 2) == (rank >> 2)`）：`0x1ULL`（仅 `QP0`，3 个 FM 口 → **3 个 MESH Jetty**）；
   - **跨 4P 组 Clos peer**：`0xFFULL`（`qp 0..7` → **8 个共享 Clos Jetty**；若分支只需同平面 Clos，可将异平面 peer 进一步收窄为 `0x0ULL`）。
4. **已分配 vs 实际活跃 Jetty 口径、入口隔离与 `InspectJettys` 自检**：
   - **区分口径**：`qp_num=8` + Clos peer mask `0xFF`（或同平面 `0x3F`）决定**已分配（allocated）**的物理 Jetty 池大小；即使某分支仅启用其中 3 条或 6 条，也不能把已分配 Jetty 数误报为 3 或 6。
   - **旧入口准入隔离（硬门控）**：`compact11` Session 在 Host/Native 层必须**显式拒绝所有仍假设 32-QP 调度的旧 HT Dispatch/Combine 入口**（防越界访问 `qp >= 8`）；默认 32-QP Session 保持原样不变。
   - **全量 `InspectJettys` 自检**：Session 建立后运行一次 untimed `InspectJettys` kernel，扫描**全部已创建的 `(peer, qp)` 上下文**，分别输出 `allocated_jettys / active_jettys / owner_cores` 统计，并硬断言：
     - 3 个 FM 发送核（`QP0`）之间互不别名；
     - 活跃 Clos 发送核之间互不别名（允许同一 Clos 核串行服务的多个 peer 共享该核唯一物理 SQ）；
     - 任意 FM 核与任意 Clos 核之间互不别名。
   - *注：不要把逻辑 `owner_lane` 数等同于物理 Jetty 数；物理 SQ/CQ 隔离与共享语义须由实机 `InspectJettys` 证据确认。*

### 2.2 模块二：BS256 / BS512 Dispatch 容量扩展与完备元数据契约

基于 `feat/roce-support + PR #89` 仅做最小必要的容量解锁（复用已验证的 `b6d6e58` 约束），**不修改 Dispatch 通信引擎（保持 `2×8` 同平面 MTE）**：
- `DEEPEP_UBX_EP16_LARGEBS_MAX_BS=512`（默认 `128`）：
  - `bitmap` 16 B → **64 B**（覆盖 512 tokens）；
  - `pair-mask` 扩展 512 B sideband（先落 sideband 再发布 count frame epoch）；
  - Dispatch Receiver **单核（per-core）**最大任务数扩至 `2048`（64 KiB `row_meta`），而**全卡原始展开行索引域必须覆盖极端专家热点最坏容量 `16 × 512 × 8 = 65536` 行**（绝不以 2048 截断全卡展开行）；对称内存 Dispatch 尾址控制在 `≤ 780 MiB`；
  - Combine 大 BS 对称内存基址统一放在 **`1024 MiB`** 起（与 Dispatch 及既有 Combine 区域完全错开）。
- **完备元数据与 ACL Graph 生命周期契约**（不能从 PR #89 `BuildSourceTables` 已压缩的 mask/置 `1.0f` 权重中恢复原始权重，也不能仅凭本卡展开行发现无本地行的 `type=4` 中转任务）：
  - 准备阶段必须向 Combine 提供固定地址的完备任务计划缓冲（支持 ACL Graph 捕获与连续重放，重放间只更新数据与路由缓冲内容、不改变已绑定的设备地址与 stride）：
    1. 源卡原始有效 `k` mask 与**原始未压缩 FP32 `weights[bs][K]`**；
    2. 本卡每条真实展开行的 `(source, token, k, row_idx)`（`row_idx ∈ [0, 65536)`）；
    3. 每个归约/中转任务（含显式 `type=4` 无本地行任务）的成员 `k_mask`、输出种类（`direct / single_forward(orig_k) / reduced_partial`）与目标槽坐标。

### 2.3 模块三：统一可插拔三引擎传输后端（`ubx_combine_ep16_wave_transport.hpp`）

所有拓扑分支共享同一套 4 原语发送接口，通过编译期模板 `<kFmTransport, kClosTransport>` 自由组合：

```cpp
// 统一发送后端概念 (Concept)
struct WaveTransport {
    void Init(GM_ADDR sym_base, uint32_t rank, uint32_t physical_qp, __ubuf__ uint8_t* scratch);
    void EnqueuePut(uint32_t peer, uint64_t dst_off, GM_ADDR src_gm, uint32_t bytes); // 批量入队，不阻塞
    void FlushBatch();                                                                 // 批量下发 + 单 Doorbell
    void PublishWave(uint32_t peer, uint64_t sig_off, uint64_t epoch);                 // 保序写 wave_epoch
    void QuietAll();                                                                   // 内核退出前排空
};
```

4 个具体后端实现：
1. **`UrmaBatch`**（复用仓内 `csrc/kernels/combine/combine.cpp` `BuildCombinePutWqes` + `FlushLane` 与 `udma_shared_sender.h`）：
   - UB 仅占 **`4 KiB`**（32 条 64 B WQE 缓冲 `2048 B` + 32 条 descriptor `1024 B` + 信号/credit 暂存 `1024 B`）；
   - `EnqueuePut` 填 4-word descriptor `(remote_va, src_va, bytes, peer_slot)`；满 32 条或跨物理 SQ 切换时触发 `FlushBatch`；
   - `FlushBatch` 向量化生成 32 条 **`RO` 无 CQE** WQE → 检查 SQ credit（仅在 `head - tail + count + guard >= depth` 时发 1 条写私有 `creditSink` 的 Credit SO + Quiet 回收，绝不污染有效信号）→ `aclshmemi_udma_copy_wqe_from_ub_async`（处理环回两段）→ `aclshmemi_udma_post_send_update_info(head + count)` **单次 Doorbell，不增 `cqe_cnt`**；
   - `PublishWave` 先 `FlushBatch()`，再调 1 次 `aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kSoCqe>` 发 8 B `epoch`（`SO|CQE`）；
   - `QuietAll` 在全部 wave 结束后对本核独占物理 SQ 调 `aclshmemx_udma_qp_quiet` 回收。
2. **`MemStream`**（供 Hop 1 源在 GM 时走 MEM 对照）：
   - UB 占 **`56 KiB`**（8 槽 × `7168 B`，4 读 + 4 写双缓冲 `MTE2 ↔ MTE3` 流水，目标 GM 设 `CACHE_MODE_DISABLE`）；
   - `PublishWave` 等 `MTE3_S` 排空后写 32 B `wave_epoch`（首 8 B 为 `epoch`）再 `MTE3_S`。
3. **`MemFromUb`**（专供轻 Hop 2 归约核直接从 UB 写出）：
   - 归约核 `FP32 → BF16` 后直接 `DataCopy` 写对端 GM，**零本地 GM staging 写**；
   - **多核写入严格汇总**：每个参与该 wave 写出的归约核在自身 `MTE3_S` 排空后，写私有本地 `local_writer_done[bank][stage][writer_core][w] = epoch`（空任务核同样发布）；由**唯一指定的发布核**收齐全部参与写核的 `local_writer_done >= epoch` 后，再向对端发布 `wave_epoch`（绝不用单核 `MTE3_S` 代表其他核完成！）。
4. **`RdmaOffload`（预留分流后端）**：
   - 对接 `feat/roce-support` 已有的 `aclshmemx_roce_qp_put_nbi` + `aclshmemx_roce_qp_quiet`（[ll_transport.h](file:///tmp/lueelu-DeepEP/csrc/ubx/kernels/ll_transport.h#L55-L63)），支持按 peer 集合或 Wave 奇偶把部分 Clos 流量切到 RoCE 通道给 URMA 减压；
   - 上卡启用前必须通过底座自带的 1 分钟 `RdmaPreflight`（验证 `MTE|UDMA|ROCE` 三引擎共存 + 同机 RoCE 建链 + RoCE 独立物理网口无带宽争抢）。

### 2.4 模块四：统一 Wave `SO` 同步、消费端 Bank 生命周期与无死锁归约调度

- **裸 `7168 B` Payload 与独立 TopK 槽契约（正确性优先，零发送端预合并）**：
  - 去除旧版每 480 B 嵌 32 B `1.0f` 的 DataAsFlag（省 6.7% 带宽、支持 URMA 直读 GEMM GM 零拷贝、避免 BS512 下 4096×15 个 flag 的轮询与清零）；
  - **动态布局参数化**：默认表按 `(capacity=512, stride=7168 B, relay_dtype=BF16, fixed_lane)` 核算；**凡启用 `stride=8192 B`、FP32 relay 或 4×4 任意 reducer 时，必须由统一布局函数按实际 `(capacity, stride, dtype, reducer_mode)` 重新推导全部区段偏移与总字节数**，禁止硬套默认表。
  - **多 TopK 同卡命中硬契约**：同一专家卡对同一 `(source, token)` 命中多个 TopK 槽（最坏 `K=8` 行）时，**禁止发送端做任何未声明的本地 BF16 预合并**；所有 Hop 1 原始行接收区按 **`(token, topk_slot)`**（或 `(source_idx, token, topk_slot)`）静态定址，实现真零拷贝直发与全 8-to-1 热点零冲突。
- **精确数值运算顺序（消除 FMA 与重排歧义）**：
  - 所有加权累加统一固定为 **独立 FP32 乘法（`Muls`）→ 独立 FP32 加法（`Add`）**，禁止融合 FMA，严格对齐现有 `combine_server_dedup_partial.h` 的算术顺序；
  - 单贡献原样直传 BF16 时携带其**唯一原始 `k`**，Final 阶段只乘一次原始 `weight_k`；多贡献归约 partial 在 Final 阶段乘 `1.0f`。
- **多发送 owner 的 Token Wave 同步（杜绝快队列提前宣布完成）**：
  - 将 `bs` 切分为 `NumWaves = ceil(bs / W)`（默认 `W = 32` 或 `64`）；
  - 当多个独立发送核/SQ 服务同一个 `(stage, peer)` 时（例如 `4×4` 双 Clos Jetty/peer、`pair-fold` 重 peer 拆分、或多 MEM 核/peer），一条 SQ 上的 `SO` 不代表另一条 SQ 完成。因此信号表固定按 **`wave_epoch[bank][stage][sender][owner_lane][wave]`**（128 B cache-line 隔离）分槽：
    - 每个活跃 `owner_lane` 独立发布自己的 `wave_epoch = epoch`（**空任务 owner 也必须发布**），接收方必须等齐该 `(stage, sender)` 下的**全部活跃 `owner_lane`**；
    - 或采用“多写核先汇总到本地 `local_writer_done`，再由唯一发布核写单个远端 `wave_epoch`”（如 `MemFromUb` 路径）。
- **消费者驱动的双 Bank 生命周期与防下溢（ACL Graph 零 CPU sync）**：
  - `bank = (epoch - 1) & 1`；
  - **首两轮防无符号下溢**：发送核发本轮第 0 个 wave 前等待的 credit 阈值定义为 **`required_credit = (epoch > 2U) ? (epoch - 2U) : 0U`**（`epoch = 1, 2` 时饱和为 `0`，不等待历史 credit）；
  - **消费者全员完成 join 后才释放 bank**：`bank_credit[my_rank][bank] = epoch` 必须由本卡**所有读取该 bank 入站区的消费者**（涵盖 **Fold、Relay、Final** 全部归约核）完成读取、执行本地 consumer join 汇总后，才由唯一发布核写回各发送源；**发送端 `Quiet` 只释放本地发送源（`hop2Stage / epochSrc / creditSink`），绝不代表对端消费完成！**
  - **发送源局部生命周期**：本卡 `hop2Stage[bank]`、`epochSrc`、`creditSink` 在发完并完成本地发送核 `Quiet` 后才允许复用。
  - **串行 epoch 与变 BS 步长守恒**：同一 Session/workspace 的多次执行必须按单一严格递增序列维护 `epoch`（并发 stream/graph 不得共享同一状态）；同一 `capacity` Session 内运行不同 BS（如 BS128/256/512）时，物理槽步长与偏移严格固定按 **`capacity`** 计算，改变 `capacity` 必须重建布局并重新初始化信号区。
- **共享归约核无死锁轮转调度（与非阻塞发送协同）**：
  - 所有同时承担 Fold/Relay 与 Final 的归约核，**严禁阻塞等待某个尚未就绪的 Final wave 而耽误本核尚未完成的 Fold/Relay 任务！**
  - 统一采用非阻塞优先轮转循环：每轮优先推进全部已就绪的 **Fold / Relay** 任务，其次推进全部已就绪的 **Final** 任务；全无就绪项时再轮询下一批 `wave_epoch`。

### 2.5 模块五：底座级通用验证与测试基座

- **公共 CPU C++17 模拟器**（`tests/elastic/ep16_largebs_sim_common.py`）：
  - 模拟 16 卡对称内存、乱序 `RO` 投递 + `SO` 屏障、`SQ` 深度环回与 Credit SO 回收、**联合调度发送核 / 归约核 / 消费者 bank 释放**、双 bank 10 轮连续重放（含 `epoch=1,2` 首两轮边界与同 `capacity` 下变 BS 混跑）；
  - 提供统一的 **单写者 / 单消费者校验**、**`≤ 11` Jetty One-Owner 检查**、**同归约树 BF16 `torch.equal` 参考** 与 **单次 FP32 golden 误差统计（`max_abs / rel_l2 / cosine`）**。
- **公共 NPU 实测框架**：复用 `b2fe7de` 专用非默认 NPU stream + 仓内时钟拟合与 wait-table 对齐（warmup 10 + measured 50），统一输出最慢卡 Mean / 16 卡中位数 / P99 / tail10 与 16 卡健康检查。

---

## 3. 底座文件清单

| 文件 | 变更内容 |
|---|---|
| `csrc/runtime/udma_peer_masks.hpp` / `csrc/runtime/session.cpp` | `compact11` Jetty 配置（`qp_num=8` + FM `0x1` / Clos `0xFF`）与 `InspectJettys` |
| `deep_ep/include/deep_ep/impls/ep/ep16_dispatch/*`（最小扩容） | 合入 `b6d6e58` BS512 Dispatch 容量扩展，保持默认 `cap≤128` 不变 |
| `deep_ep/include/deep_ep/layout/ep/ubx_combine_ep16_wave_common.hpp` | 公共 Wave/Bank/Credit 信号布局、Jetty 编号工具、公共 `PUT1` 扩展结构 |
| `deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_wave_transport.hpp` | `UrmaBatch`、`MemStream`、`MemFromUb`、`RdmaOffload` 预留接口 |
| `tests/elastic/ep16_largebs_sim_common.py` | 公共 CPU 16 卡模拟器、乱序 RO/SO 校验器与数值参考 |
| `tests/elastic/test_ep16_largebs_base_cpu.py` | 底座专项 CPU 门控（Jetty mask、SQ wrap/credit、Wave/Bank credit 10 轮复用） |
