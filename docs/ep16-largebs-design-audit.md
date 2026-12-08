# EP16 Large-BS Combine 实现前契约检查

日期：2026-12-08。基座：`6de3341`（包含 `f9afab1`）。
输入：`/users/lzq/workspace/docs/plans/ep16-largebs-combine/00_base_design.md` 至 `04_combine_direct_design.md`。

状态：两轮设计修订已接受。公共底座、四拓扑共享设备引擎及 CPU 契约实现正在集成；当前能力及未验证边界见 [实现说明](ep16-wave/README.md)。以下保留原始审计证据，不再代表文档仍有这些未修订缺口。未启动设备测试。

## 必须决定的契约

Direct 同时要求每 `(sender, token)` 只存一个 BF16 包、支持同卡多专家、与原 TopK 顺序 FP32 累加逐位一致。这三个条件不能同时成立。

反例：权重全为 1，三行 BF16 输入为 `1, 1/256, -1`。前两行位于同一远端卡。直接顺序 FP32 累加后转 BF16 得 `1/256`；先把前两行合并成 BF16 包，再与第三行相加得 `0`。

已接受：保留 Direct 原始 TopK 贡献及确定性顺序，按 `(token, k)` 分配最终槽位。其他三条路径显式定义局部、Fold/Relay、Final 的顺序与每次 BF16 转换，针对各自归约树验证。内存按索引域的最坏容量推导，不强守设计中的固定 MiB 总数。

备选是保留单 BF16 槽并修改 Direct 数值验收为有中间舍入的归约树参考；这会失去设计中指定的无中间舍入基准。

## 已确认的问题与修订方式

| 项目 | 证据与影响 | 建议修订 |
|---|---|---|
| 4×4 FM 容量 | 设计 §3 每 peer 1024 槽，但 `(source_group, token)` 为 `4×512=2048`；仅一贡献/卡时三 peer 已需 42 MiB/bank，超过24 MiB | 对完整源身份及贡献维度定址，重新计算两个 bank 的布局 |
| pairfold FM 别名 | rank4 可同时替 source0、8、12 折叠；rank5 对三个 source 的相同 token 都会写同一个 `(peer, token)` 槽 | Fold 收件槽必须保留源组/源卡身份；Stage 信号隔离不能代替 payload 地址隔离 |
| 固定 lane 与 PUT1 | `metadata.hpp::IncludeRow` 选择最低 k 的实际专家卡；固定 lane 可能没有行。`BuildSourceTables` 又会压缩 mask 并把 owner 权重置1 | adapter 使用原始 TopK/权重及真实展开行，创建无本地行任务；不能只改 reducer 地址后消费原表 |
| Wave 发布 | 某核 MTE3_S 不能证明其他归约核的写入完成 | 每参与核 drain 后发布私有 done epoch，发布核汇总；空任务也须有完成语义 |
| bank credit | sender Quiet 只释放发送资源，不证明接收方已消费；`epoch=1` 时无符号 `epoch-2` 下溢 | 消费端全部读完并完成 join 后发 credit；前两轮跳过历史 credit 等待 |
| compact11 兼容 | 原 Session 的 HT Dispatch/Combine 仍使用32 QP调度 | 新 Session 模式限制不兼容入口，保留默认路径；实际物理 SQ/CQ 独占必须由设备 Inspect 验证 |
| pairfold 调度 | 非阻塞发送只消除发送核之间的一种等待环 | 归约核也须轮转可执行 Fold/Relay/Final，不能阻塞在 Final 而饿死尚未处理的 Partial |

pairfold 命中摘要另有算术错误：`512×3×4 bit=768 B/源`，16源是12 KiB，不是256 B/源、4 KiB总计。

## 复现

```bash
python3 tests/elastic/test_ep16_largebs_design_contract.py
```

结果：6项通过；其中 PUT1 测试实际包含 PR #89 的 `metadata.hpp`，以 C++17、`-Wall -Wextra -Werror` 编译后执行。其余为独立的布局/数值/时序反例。

这些检查证明文档契约需要修订，不代表 NPU 内核、Jetty 隔离、硬件乱序或性能通过。当前环境没有 CANN，也未安装 PyTorch；数值反例用 Python 标准库实现 FP32 与 BF16 RNE。

## 修订确认后的顺序

1. 完成公共契约：原始路由输入、确定性归约树、槽地址、Wave/消费者完成 join、bank 生命周期。
2. 在公共底座实现 compact11 admission 与 Inspect、BS512 Dispatch opt-in、传输接口和 CPU 协议模拟。
3. 从已验证底座分别建立 Direct、4×4、reduce8、pairfold 分支，保持各自 host 入口与布局独立。
4. CPU 通过后进行版本匹配的设备编译及正确性验证；性能必须使用真实 Dispatch→Combine 和时钟对齐证据。只读等待设备空闲，不杀进程。

## 第二轮检查：独立 TopK 槽修订后

默认 `BS=512, stride=7168` 的 payload 分区和预留信号区加总分别为 Direct 58 MiB、reduce8 128 MiB、固定 lane 4×4 268 MiB、pairfold 317 MiB。以上是默认布局算术检查，不是所有可选模式的完整内存证明。

第二轮提出、现已写入修订设计的契约：

1. **多发送 owner 的 Wave 完成。** 底座仍按 `[bank][stage][sender][wave]` 描述信号。4×4 的两个 Jetty/peer、pairfold 的重 peer 拆分以及多 MEM 核/peer 都有多个独立发送 owner。一个 SQ 上的 SO 不代表其他 SQ 完成。改为 `[bank][stage][sender][owner_lane][wave]`，接收方等待本配置的所有 owner；或先完成本地汇总，再由唯一发布者发通知。空任务 owner 也必须发布。不要把所有者逻辑 lane 数等同于物理 Jetty 数。

2. **MEM 完成汇总及 bank 生命周期。** 各写核 MTE3 drain 后发布自己的完成 epoch，唯一发布者收齐后发 Wave。bank credit 由入站数据消费者完成汇总后发布，必须包括 Fold/Relay/Final 对相关区域的读取；发送 Quiet 不是消费完成。URMA 读取的本地 hop2Stage、epoch 源和 creditSink 也有独立发送源生命周期，必须 Quiet 后才能复用。首两轮 credit 阈值饱和为0。相同 Session/workspace 的执行按单一序列递增 epoch；并发 stream/graph 不得共享同一状态。变 BS 时物理 stride 固定为 capacity，改变 capacity 要重新建立布局并初始化状态。

3. **归约核调度。** 非阻塞发送循环不能单独证明全图无死锁。共享归约核须优先推进可执行的 Fold/Relay，再处理已齐的 Final，不能在某个 Final 上阻塞并拖住本核后续的 Partial。CPU 压力测试应同时调度发送、归约和消费释放。

4. **4×4 任意 reducer 模式。** 扩大 fmInbox 到896 MiB只是其中一步。每个 reducer 可服务12个远端 source，当前 hop2Stage 仅有3个目标槽，最坏应为 `12×512×7168×2=84 MiB`（或采用明确的限量复用协议）；Clos 发送表及信号表也要覆盖12 peer。远端 closInbox 可以继续按发送组定址。该模式不能沿用固定 lane 的268 MiB、3 peer和同平面保证。

5. **数值和元数据输入。** 将 `sum += x*w` 明确为单独 FP32 multiply 后 FP32 add，避免参考与内核发生 FMA/求和重排差异；对齐现有 Muls/Add 顺序。reduce8 默认 relay 集合仅含异组异平面行，本组行保留直达，去掉“按需合并本地行”的未定义选择。元数据至少包含原始有效 k mask、原始 FP32 weights、每个展开行的 `(source, token, k, row)`、每个归约任务的成员 mask 和输出种类。单贡献原样转发要带唯一原始 k，Final 只乘一次原始权重；多贡献 partial 乘1。pairfold 的 Final 遍历必须跳过折叠组 `S_g` 中除 `min(S_g)` 外的槽。原始权重不能从 PR #89 已压缩的 source table 恢复，type4 空本地行中转任务也不能仅由本卡展开行发现；应明确准备阶段提供完整任务计划及其 graph 生命周期。

6. **compact11 分配与准入。** `qp_num=8` 加全 Clos `0xff` 是建链配置，不能据此把只使用3/6条的模式报告为只分配3/6个物理 Jetty。Inspect 需要覆盖所有已创建的上下文，分别报告 allocated/active/owner，核验单核跨 peer 的预期共享和跨核不别名。旧 HT 入口仍使用32-QP调度，compact11 Session 必须拒绝不兼容入口。物理 Jetty/SQ/CQ 的共享语义仍需实际 SDK/device 证据。

7. **可选布局和统计。** `stride=8192`、FP32 relay 和任意 reducer 都必须由容量参数重新推导全部偏移，不能沿用7168步长表。Dispatch 的2048任务上限要说明是每核任务还是全卡展开行；全卡极端专家热点可有 `16×512×8=65536` 行，不能以2048限制原始展开行容量。pairfold 路由摘要按当前表述为768 B/源、12 KiB/16源。概率和通信下界必须注明采样模型，不能用8张不同卡的抽样结果称384专家 TopK场景的精确流量；实测还要包含实际竞争和流水尾部。

这些条目收紧既定正确性目标；没有启动可选 RoCE/FP32 relay 设备路径，也没有性能结果。
