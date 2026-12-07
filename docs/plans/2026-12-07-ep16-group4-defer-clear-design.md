# Group4 C2：延迟清理 flags 的最小设计

2026-12-07。只读审查基于本工作树的 `Receiver::{PartialStage,FinalStage,Reduce,Finish}`、`RecvLayout`、独立 bank credit 协议。C1 全 56 核 Final 由另一项改动负责；本文不实施 C2，不改变 ABI、精度、任务 owner、输出顺序或通信布局，也不预估性能。

## 结论与边界

可将每次 Reduce 后立即发出的 flag clear 改为阶段尾批量发出：M4 在本核所有 partial Store 已提交后发出 member clear；Final 在本核所有 y_out Store 已提交后发出 raw clear。两个阶段尾都不新增 `Sync<MTE3_S>`，保留 `Receiver::Finish()` 末尾现有的 MTE3→Scalar drain。这样只改变 MTE3 命令提交顺序，不把 Store issue 解释为 DMA completion。

这是局部队列调整。全部 56 核并发 Final 不引入全核同步，也不意味着本核 M4 结束时其他核 M4 或任何 rank 已完成。不能用本地阶段完成提前发布 bank release。

## M4 清理记录必须保留什么

现有 pending 会在每个完成任务后稳定压缩；循环退出时 `left=0`，因此不能在尾部遍历 pending 重建完成集合。必须在删除 pending 元素之前，记录本次已完成任务的清理信息。

建议记录两个 uint32：`task = ordinal + slot*28` 和 `clearMask`。`task/BS` 是 reducer 视角的 remote-source index；`task%BS` 是 token。通过原有 `SourceRank(task/BS, rank)` 和 `bank.Member(source,token,0)+480` 重建地址。`clearMask` 是本次实际从 member inbox 读取的 k 集合，必须在处理该任务时由 `opposite` 和本地 rows 表计算；不能记录整个 group mask 后在尾部误清本地读取的贡献。

每核 M4 候选任务上界是 `ceil(12*128/28)=55`，代码保留 `kTaskSlots=56` 容量，故清理队列必须至少容纳 **56 条**；不能沿用 Pair2Strict 的 28 条上界。没有 remote 输入的 partial 不产生 clear 记录。每个任务只成功处理一次；完成队列条目数不超过其初始 pending 数。写入前仍断言 `clearCount<kTaskSlots`。

64 位裸地址本身不够：tight probe 下还需要长度/有效范围；只保存地址会丢失 span，除非另加长度或证明固定全 8-slot clear 合同。本设计使用 8B 的 `(task,clearMask)`，不存 GM 指针、不增加 GM 资源。

M4 尾对每条记录：

1. 恢复 source/token 和 member flags 起始地址。
2. tight 模式计算 `TightSpan(clearMask)`；跨度里的 gap slot 没有本轮 producer，维持原方案允许的零 flags。
3. 从固定零 UB 发出 `DataCopy`，参数仍是 `span.count*15` 个 32B block，目标 stride=15 个 block；非 tight 模式仍按原合同清完整 120 个 flag block。
4. 只重置 Scalar 队列计数；不清理或重写零源，不等待这批 clear 完成。

## UB：不占用新的尾部空间

A6 tight-probe 的现有 Combine UB 占用是 193,824B，192KiB=196,608B，余量只有 2,784B。Dispatch B1 的 65,536B UB 与此无关，不能借用其 snapshot 偏移，也不能声称有额外 240KiB 空间。

推荐复用 **已结束 metadata 扫描的 `[RecvLayout::metadata, RecvLayout::metadata+448)`**，即 `[2304,2752)`，存 56×8B 完成清理记录。不增加 `RecvLayout::bytes`、`kBankStamp`、事件或 kernel 参数。

该复用需要严格限制生命周期：完成队列只能在 M4 的全部 RowMeta batch 扫描及 `BuildGroup4ReceiverRows` 的最终 Vector→Scalar 同步结束后初始化/写入。之后本次 M4 不再读取 metadata buffer。保留的 rows `[0,1792)`、owners `[1792,2048)`、words `[2048,2272)` 均不重叠；source plan、owner weights、pending、probe、accumulator、输入和输出槽也不重叠。metadata 原分配 `[2304,35072)` 足够容纳 448B。

如将来把 metadata 扫描与 partial 执行交错，该复用即不再成立，必须另行分配。建议添加静态断言 `metadata+56*8<=plans`，并在命名上明确为 metadata/clearRecords 生命周期复用，避免后续重构误用。

## Final 不需要清理队列

Final 的任务集合在入口已固定为 `SplitRange(BS,ordinal,cores)`；每个 token 必须完成一次才退出。即使 pending 通过尾交换删除，到阶段尾仍可遍历原始 `range` 重建全部 raw clear 地址，无需保存完成顺序。

遍历 range 时从仍有效的 source plan 读取 expected mask：tight 模式对非零 expected 取 `TightSpan`；全 invalid token 没有生产者、已输出零，不发 clear。非 tight 模式可保持原先对全 invalid token 也清全 slot 的行为；不要将其意外变成新协议。全 56 核 Final 时 BS128 的最大 range 是 `ceil(128/56)=3`；旧的 34..36 核 Final 也只有最多 4 个 token。因此此方案同时适用于 C1 开关的两种分核，不依赖破坏后的 pending 内容。

## 顺序、事件与零源寿命

所有被清理的 payload 都已被 Issue 对应的 `MTE2_V` wait acquire，并经 Cast 消费完毕。延迟到阶段尾不会让 clear 提前覆盖尚未完成的本核读取。一个 member 任务、一个 raw token 各有唯一 consumer；不存在合法的第二 consumer 要求 flags 保留到另一核完成。

`RecvLayout::zero` 在 `Receiver::Init()` 由 Vector 写为全零，后续整个 Receiver 生命周期只读。此前每次 partial/y_out Store 前已有 `V_MTE3` 同步；若阶段没有产生任何 Store，便没有有效 clear 任务；因此复用原路径零源的 Vector→MTE3 发布依赖。实现时不要在队列初始化中改写零源，也不要将完成记录放进零源区域。多个未完成 clear 共享不可变零源是允许的。

延迟 clear 仍进入同一 MTE3 pipe。M4 尾在最后一条 partial Store issue 之后提交 clear，随后进入 Final；输出槽的 `MTE3_V` 事件仍只管理对应 output buffer，clear 只读取独立零源，不借用这些 output events。Final 继续按原事件协议复用 output slots。clear 命令可能在 MTE3 队列上推迟后续 y_out Store，这是否抵消收益需要实测。

Final 尾同理在最后 y_out Store issue 后发 clear。`Finish()` 等待并释放输入、probe、输出事件，然后保留原有一次 `Sync<MTE3_S>`；该同步覆盖此前所有 partial、y_out 和两个阶段的 flag clear。不能因 outputFree 已 retire 就删除这个末尾 drain：outputFree 的 Set 位于 clear 提交之前，单靠它不能证明最后一批 clear 已完成。

现有资源上界不变：V_MTE2 为 6 input+1 probe 的显式事件及 1 个隐式 Sync 事件；MTE2_V 为 6 input+1 隐式事件；MTE3_V 为 6 output。新增清理记录只用 Scalar 写读，不申请事件。

## 双 bank 复用证明

每个 kernel 的本地所有角色在退出前保留现有 Store/clear drain 和 state 写回。下一次同一通信流的 kernel 入口才发布上一轮 release；其他 rank 的 g+2 写者在写 member/raw 前仍检查完整 16-peer whole-bank credit `>=g`。因此 g 的延迟 clear 完成后，g+2 才能覆盖同 bank；提前发起 g+2 也不能跨过旧 reader/clear 的 release。

该证明依赖完整现有 credit 协议、同 stream 调用顺序、generation 不回绕。不能改成“本核已经提交 clear 就发布 release”，也不能省去 Final 为空或本地行数为零时的退出 drain/state 逻辑。不同 handle、旧 handle 重复 Combine、mixed BS、route 改变均不改变该顺序。

## 后续最小实现与验证门控

只在独立 C2 开关下移动当前 clear block：M4 记录 `(task,remoteMask)`，M4 尾提交；Final 从原 range/source plan 恢复地址，Final 尾提交。保持 Reduce 数学、pack、output events 和末尾 drain 原样；不开启时完全保留旧路径。

CPU 模型必须执行实际生产 Receiver，延迟 MTE2/Vector/MTE3；覆盖 56 条容量边界、非顺序完成和 pending 删除、M4→Final 未 drain 的重叠、最后 clear 晚于最后 outputFree、空任务/全 invalid、tight gap、6 output 槽回绕、连续多 generation mixed BS 与 bank credit。额外断言元数据扫描结束后才写完成队列、队列和零源不重叠、kernel release 前所有 clear 完成。

随后独立 CANN 9.3.0 编译及 `.81` 完整 ordered BF16/FP32 error/graph 回放。性能仅比较同一 C1 配置的 C2 off/on，seed1，Dispatch 与 Combine 分开报告。本文是可实施的协议设计，不是 API 编译、硬件同步或收益证明。

## C2 实现与蓝区验证记录

实现开关为 `DEEPEP_UBX_EP16_GROUP4_FAST_DEFER_CLEAR=0|1`，默认 `0`；Host 拒绝其他字符串并将严格解析结果传入 JIT。默认关闭时保留原 Reduce 尾 clear 分支。开启时，M4 在 metadata/owner-weight 读取完成后复用 metadata 起始 448B，记录成功处理任务的 `(task,actualRemoteMask)`；所有 partial Store 提交后发 clear。Final 从原始 SplitRange 或 FINAL56 cyclic 分布重新遍历 token，从 source plan 恢复 mask，在本核全部输出 Store 后发 clear。两个阶段均不增加 drain；`Finish` 的末尾 MTE3→Scalar 同步保持原样。

实际布局的 `RecvLayout::bytes=193792`，加现有 32B bank stamp 后 `kUbBytes=193824`，不增加 UB 或事件。合法 BS128/28 核分配单核最多 55 个 M4 任务，记录容量保留 56；静态断言覆盖完整 448B 区间。

新增 `test_ep16_group4_defer_clear.py` 执行实际生产 Receiver，并用独立延迟 MTE2/Vector/MTE3 队列检查：tight probe 开关、FINAL56 开关、defer 开关、4/6 output 槽的全部 16 组组合；55 个 M4 任务、末片晚到与非顺序完成、M4→Final 不排空、reducer-local-only 与零行 M4、BS32→128→64、空 token、UB 复用与事件释放。另编译真实 layout 和 Host parser，检查 footprint 与非法配置拒绝。CPU 模型不能证明 CANN 编译、硬件可见性或实机性能；多 rank whole-bank credit 安全仍依赖既有协议，未在本测试中重新模拟。
