# Group4 C4：将 bank credit acquire 移到本地规划之后

2026-12-07。只读设计；基于本工作树的 Group4 entry、RunSend、Receiver、AcquireBank、PublishPreviousBank 和布局。只准备下一阶段，不实施开关或 kernel 改动，不运行远端测试。C2/C1 的验收结果不能当作 C4 的硬件证据。

## 目标与安全边界

入口仍读取本核 state 和有效行数，获得 generation；仍在任何本轮等待之前发布上一 bank 的 release。把 AcquireBank 的轮询延后到本地 RowMeta 分类、Receiver source plan/weights 和 local row planner 之后，允许这部分本地工作与 credit 的在途更新重叠。

任何本轮 raw/member 远端 Store、raw/member Ready 探测、payload 读取或 flag clear 都必须在本核 AcquireBank 成功后发生。不能把“只读 inbox”当作无需 credit：消费者也必须等旧 bank 的生产者释放完毕，防止将旧 flags 当作本轮 ready。纯 owned RowMeta、source plan、source weights、owner weights 和 expert_out 的本地读取不消费本轮 inbox，允许提前。

## 当前 scratch 为什么不能原样沿用

当前入口将 512B credit 预取到 `direct::SendLayout::creditFrame`，之后立即 Acquire，因此没有跨越后续阶段的寿命。C4 若延后 Acquire，这个寿命发生变化。

固定 16 wire 的 SendLayout 数值：metadata=0，input=22016，两个 input slot 后 wire=36864，wire end/creditFrame=159744，creditMask=163840，scratch=163968，SendLayout bytes=164480。Sender 的 pre-init metadata staging 只使用 `[36864,53248)`，compact records 位于 `[0,22016)`；因此当前 creditFrame 不被 Sender 本地分类覆盖。

A6 tight-probe Receiver 的 output arena 是 `[139776,185856)`，6 个 7680B 槽。原 creditFrame `[159744,160256)` 和 creditMask `[163840,163968)` 均在 output arena 内；`Receiver::Init()` 的 wire flag 初始化会覆盖 creditFrame 内部分字节。不能把 entry 的原位置预取跨过 Receiver Init，也不能在 Receiver pipe 活跃时沿用这些别名后继续声称快照完整。

## 建议布局：独立 512B frame 加 128B compare mask

最小清晰方案是新增编译期私有 scratch，在原 kBankStamp 的 32B release stamp **之后**：

| 区域 | A6 tight/6-slot 范围 | 用途 |
|---|---|---|
| 原 release stamp | `[193792,193824)` | PublishPreviousBank 的不可变 MTE3 源 |
| privateCreditFrame | `[193824,194336)` | 16 peer ×8 release word 快照，512B |
| privateCreditMask | `[194336,194464)` | Compares 的 128B byte mask |

两个新区域均 32B 对齐，满足现有 DataCopy/Compares 的局部布局要求；不需要因为 frame 长 512B 就声称 API 强制 512B 起始对齐。如实现选择额外 512B 对齐，frame 会移至194048，mask194560，总 UB194688B，也仍需显式记录这一填充成本。

推荐不额外对齐时 C4 总 UB 从193824增加640至 **194464B**，距192KiB=196608余 **2144B**。若未来叠加512B profiling frame，总计194976B，仍须按实际组合重新静态/Host SDK容量检查，不能直接引用旧宏的上界。C2 的 completedClearRecords 复用 metadata 已死区，不增加尾部占用；Dispatch B1 的65536B UB与这里无关。

布局应按实际 `max(SendLayout::bytes,RecvLayout::bytes)` 计算，不硬编码 A6 常数；保留 release stamp 偏移/容量，C4 开启才增加640B。给出 frame/mask/stamp 互不重叠及总容量 static_assert，继续使用 SDK 返回的每核实际 UB 容量。

## Caller 顺序：Sender

入口先向 privateCreditFrame 发起本地 credit Load，再 PublishPreviousBank，然后进入本地规划；不是先轮询 credit 再发布 release。generation<=2 时不读取 credit，保留首次空 bank 语义。

建议 RunSend 拆成连续的局部步骤而非重新设计调度：

1. 计算有效 rows/range。
2. 在现有 metadata/wire staging 内扫描本核范围，分类并建立 compact records、heads、tails，计算 selected count。
3. **无条件**执行本核 AcquireBank(private frame/mask)，设本核 `acquired=true`。
4. count>0 才 Init SendPipeline、发包、Finish；count=0 或 range为空也先经过第3步，再走空任务分支。
5. 若本核随后加入 Final，Receiver 初始化可以进行，但跳过已经完成的第二次 Acquire；首次 Ready 仍受第3步控制。

不能把 Acquire 插到原 `if(!count)return` 之后，也不能忘记更早的 `if(!range.count)return`。C4 不应把空 rank、FM全部Skip、Clos没有singleton变成不同的 credit 生命周期。原发送 drain、release stamp 源寿命和 state write 仍保留。

## Caller 顺序：原 Recv 核

1. Receiver Init：读 owned source plan/weights，初始化本地零源、输出 flags 和输入/输出事件。
2. Partial planner：扫描本地 RowMeta，建立 rows/owners/words，构造 pending；预取并 acquire owned owner_weights。这里不许 Ready 或 inbox payload Load。
3. **无条件**AcquireBank，设本核 acquired=true；left=0 也必须执行，不依赖 owner、local_rows 或任何有效 route。
4. 进入原 Partial pending/Ready/Reduce/clear 阶段。
5. Final 延续原静态 owner，无需第二次 Acquire；Finish 完整 drain 后才写 state。

为最少改动，可以在 PartialStage 现有 owner-weight 预取结束、`scan=0`/`while(left)` 之前放 gate。若以后 planner/执行交错，此位置必须重新审查。

## Caller 顺序：Final-only Sender helper

C1 打开后所有 Sender 核都加入 Final；它们在 RunSend 内已 Acquire。InitFinalOnly 读 source plan/weights及本地事件后不重复Acquire。保留单个本核 `bool acquired` 即可，放 Scalar 局部/设备 Context，不需要 GM、Tensor 或全核 barrier。

若某未来角色没有 RunSend/PartialStage、只执行 Final，则在 InitFinalOnly 完成后、第一次 Final Ready 之前无条件补 Acquire。退出前断言本核 acquired，可帮助发现新的空路径。不能用“没有输出任务所以不用 acquire”的推理放松本设计合同。

## 预取与 compare 的事件顺序

entry credit Load 必须在对应 Acquire 使用前有 MTE2→Vector acquire；现有 Compares→V_S、8-word-per-peer全比较、失败时 V_MTE2 后重新Load的循环保持不变。全部16个peer的128个word都必须 `>=generation-2`。不能改成只读一个word或只等当前route peers。

private frame 在整个credit循环内只能由该循环的MTE2重读覆盖；private mask只能由同循环Vector写。mask经V_S读完后，失败分支的V_MTE2保护下一次frame覆盖；Acquire返回后这两个私有区域本轮不再读写，且不与 Send/Receiver arena别名。

Receiver 已分配6 input V_MTE2加1 probe V_MTE2，共7个；Acquire的 Sync<V_MTE2>需要剩余1个隐式 FetchEventID。MTE2_V为6 inputReady加1隐式，尚有1个余量。MTE3_V为6 outputFree；credit并不新增该方向事件。Sender将Acquire放在SendPipeline Init之前，避免与Sender pipeline分配同时占用事件；混用已分配pipeline后再Acquire必须重新计数。

未来 C3 若分配8个MTE3_MTE2事件或8个ready事件，不能再在同一HardEvent方向调用依赖TPipe FetchEventID的 Sync。私有UB并不能解决事件耗尽；需要保留一个事件、替换为显式复用协议，或把Acquire放到对应事件分配之前。C4只证明当前6-input/1-probe配置，不能自动批准C3的8-event组合。

## PublishPreviousBank 与双 bank 证明

PublishPreviousBank 的32B stamp仍位于独立 kBankStamp，8个word等于g-1，Scalar→MTE3发布后直到其Store完成前不可修改。新的私有frame/mask不能放在这个32B区域上。仅移动Acquire不能改变现有stamp的写后寿命：Sender Finish或Receiver Finish的MTE3_S覆盖发布Store；空Sender也保留入口之后最终Write(state)的MTE3_S drain，不能因空任务提前跳过kernel退出路径。

rank本地同一通信流的前一kernel所有角色结束后，下一kernel入口才能发布它的release；每个本轮写者/消费者完整Acquire后才接触raw/member。旧handle重复Combine仍使用新的Combine generation；ownedplan/weights不随bank改变。空rank、全invalid、mixed BS128→32→64、热点变化、快rank g+2抢先进入、慢rank仍读g，都保持完整16peer wholebank gate。generation不回绕与failed Session禁止继续的既有合同不变。

没有新增跨rank等待环：所有release在本轮Acquire之前发布；所有需要的generation-2 credit对应已退出的旧kernel，不依赖本轮payload先完成。本地metadata提前只消耗ownedTensor和私有UB，不等待当前peer。

## Host 开关与验证

建议唯一私有 `DEEPEP_UBX_EP16_GROUP4_FAST_CREDIT_STAGE=0|1`，严格解析，默认0。仅 Group4 launcher 添加编译宏；不开启时保留原入口Acquire和原布局。开关只调整本地调度及UB，不改变wire/bank/generation语义，无需新增Tensor、公开参数或Session语义配置；必须保证所有rank选定同一实验配置，并记录到报告。plain/diag及C1/C2组合分别检查UB。

CPU门控需实际运行修改后的caller：让预取credit在本地metadata/Receiver Init期间延迟完成，检查privateframe不被输出flags/metadata覆盖；阻止credit到达时不得出现首个raw/member Store、Ready或clear；range=0/count=0/left=0全部仍Acquire；完整8-word torn GE不得通过；profile/frame/stamp地址guard；事件allocator包含隐式Fetch；releaseStore被延迟时stamp仍不可变；最后drain之前禁止state/release推进。再验证oldhandle、空rank、mixedBS和g+2超前模型。

最后独立CANN9.3构建、`.81`功能/graph及同口径credit-stage off/on采样；只在C2测试后串行执行。预取和规划重叠只是设计意图，不能将省略入口轮询时间视作已实现的吞吐收益。
