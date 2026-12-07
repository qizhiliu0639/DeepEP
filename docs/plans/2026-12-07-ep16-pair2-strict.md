# EP16 `pair2_strict` 最小实现说明

日期：2026-12-07。依据 `EP16_COMBINE_HANDOFF_2026-12-07.md`、plane8 `fa1e022`、group4_fast `6113ddc` 的实际实现。本文只定义独立 C 路径；不改变 A/B、原 Pair、Direct 或 Dispatch 的 2×8 路由，不包含性能预测。硬件验证仅 `.81`、CANN 9.3.0、frozen-A，seed=1。

## 1. 先固定唯一的路由语义

定义 `group(r)=r>>2`、`plane(r)=r&2`。源 rank 为 `s`，一个有效 slot 的专家 rank 为 `d=expert[k]/24`，invalid expert 不参与任何任务。

- `group(d)==group(s)`：直接返回源卡；不做配对归约。此路径在同 4P 组内，不能算作跨组 Clos。
- 跨组且 `plane(d)!=plane(s)`：必须通过组内 FM 写往 `r=d^2`。`r` 与源卡同平面，后续只由 `r` 向源卡跨组返回。
- 跨组且 `plane(d)==plane(s)`：令 `r=d`，`q=r^2`。若该 token 在 `q` 没有任何有效 slot，所有本卡行分别 Direct 返回，不进行本卡预归约。若 `q` 有行，则本卡行作为配对归约的本地输入，由 `r` 直接读取自己的 `expert_out`，不再次发送。

对每个源 token 和跨组同平面出口 `r` 定义：

```text
L = {k | expert[k]/24 == r}
F = {k | expert[k]/24 == (r^2)}
M = L | F
merge = (F != 0) && popcount(M) >= 2
anchor = lowest_set_bit_index(M), 仅 M!=0 时有效
```

`F=0` 时即使 `|L|>=2` 也保持逐行 Direct，遵守“没有配对行则直发”。`L=0, |F|>=2` 必须在没有任何本地行的 `r` 上归约；`L=0, |F|=1` 仅无权重、无额外 BF16 cast 地转发该 raw。`M=0` 不产生数据输出。

这里将“有配对行合并”明确解释为上述 `F!=0` 条件。如果希望把 `F=0, |L|>=2` 的同卡预合并也纳入 C，必须另设实验开关和 reference，不能悄悄合入。

每个 token 有 6 个候选出口，最多有 **4 个 partial**（8 个 slot 分成 4 对），不是 group4 的最多 3 个。所有跨组数据 Store 都必须断言 `SamePlane(writer,source)`；所有跨组跨平面的原始贡献只能先走 `d→d^2` 组内 FM。

## 2. SourcePlan 与 6×BS 索引

SourcePlan 使用新的独立 Tensor，不重解释旧 `ubx_source_plan`：

```text
expected = valid_mask
partial = 0
for each of six r:
    if merge(r):
        expected = (expected & ~M(r)) | bit(anchor(r))
        partial |= bit(anchor(r))
source_word = expected | (partial << 8)
```

FM singleton 转发仍写入原来的 `k`；partial 写入 `anchor`。Source 对 `partial` 中的 slot 直接加 FP32(BF16 partial)，权重固定为 1；其他 slot 用源 Handle 的原始权重。不能根据数值是否为零判断有效性。

一个出口 `r` 只负责与自己同 plane、且不在自己 4P 组的源 rank，共 `8-2=6` 个。建议纯 helper：

```cpp
SourceIndex(s,r) = ((group(s)<group(r) ? group(s) : group(s)-1)<<1) | (s&1);
TaskSource(i,r)  = ((i/2<group(r) ? i/2 : i/2+1)<<2) | plane(r) | (i&1);
EgressRank(j,s)  = ((j/2<group(s) ? j/2 : j/2+1)<<2) | plane(s) | (j&1);
```

`SourceIndex` 仅在同 plane、异 group 的输入上调用。源端输出列 `j` 与接收端 `SourceIndex(s,r)` **不是同一个索引**；发布控制帧时必须先算出目标 `r=EgressRank(j,s)`，再按目标视角计算 inbox 下标；控制帧还需要把token转换成8-token block。

Reducer 静态任务 `task=SourceIndex(s,r)*BS+t`，`ordinal=task%28`，`slot=task/28`。BS128 最多 `ceil(768/28)=28` 个任务/核。构造任务不依赖本地 RowMeta 或 owner row 是否存在。

## 3. 不能直接复用现有 owner 发现法

`ubx_combine_ep16_group4_fast_recv.hpp::PartialStage` 只把 `owners[slot]!=NoRow` 的任务放入 pending；`owner_weights[row]` 也只由 Dispatch 的实际 owner row 初始化。plane8 `fa1e022` 同样要求 reducer 是有行卡。这两点在 `L=0` 的 C 路径下都不成立。

C 必须改为：

1. 控制帧给出 `M/F/anchor/merge` 和全部 8 个源权重，负责完整任务发现。
2. RowMeta 扫描只建立 `local_rows[slot][k]` 映射；没有本地行是合法状态。
3. `F!=0` 的控制任务进入 FM pending；不能用 `owners` 或本地行数作为存在条件。
4. 归约读取 `L` 的本地行和 `F` 的 FM inbox；没有 local row 时仍能正常完成。

不要为无 owner 的任务读取 `owner_weights[NoRow]`，也不能从未经填充的 LL `source_weights`、旧 source_mask 等字段补权重。

## 4. 最小 Dispatch / Handle 元数据改造

新增专用 `pair2_strict_plan.h`，同时用于纯 helper 测试和设备元数据路径。保持 Sender IdentityTrailer 和现有包长不变；Receiver 已有 trailer 专家数组足够计算固定二卡配对。

建议新增：

| 资源 | 大小/含义 | 生命周期 |
|---|---|---|
| `ubx_pair2_source_plan` | `[BS] int32`，expected/partial | Handle 持有 |
| `ubx_pair2_masks` | `[BS,6] int32`；低8位 M、8..15位 F，anchor/merge 可由它们推导 | Handle 持有 |
| `ubx_direct_weights` | `[BS,8] FP32` owned clone，沿用已有可靠权重快照 | Handle 持有 |
| `ubx_pair2_meta_version` | 新 path-specific 标记，例如 1 | 仅专用输出成功生成时设置 |

`RowMeta[5]` 的 C 解释为低8位 M、8..15位 F；对应的出口为当前 expert rank 与 source 同 plane 时自身，否则 `expert_rank^2`。源同 group 的行可写 0 并由 group 判断直接发送。不要改全局 `ubx_combine_meta_version=1`，因为现 Python admission 正是靠这个字段选择 EP16 路径；新增独立标记并要求上述 Tensor 全部存在。

- `zero_control.hpp`：旧 Pair Count/SourcePlan 发布并 drain 后，沿用 16 个 producer 各处理 8 个 token 的分工，生成 8 个 C SourceWord 和 `[8,6]` masks；masks 连续 192B、32B 对齐。单独输出，不覆盖旧 Pair Tensor。核查现有 scratch 容量与同步，不能复用仍在被 MTE3 读取的旧 sourcePlan scratch。
- `zero_recv.hpp`：仅 C opt-in 分支计算上述两张 8-bit mask，写 `RowMeta[5]`。不再做 C owner-weight 快照，因 reducer 不保证有本地 owner。
- `dispatch.hpp` / DispatchContext / Native launch：以 Tensor bundle 的实际存在决定 metadata mode，不重复解析环境变量。
- Python Handle：新增 C Tensor、权重 clone、事件/通信流保活；传入 C Combine 的 Tensor 全部 `record_stream`。重复 handle、后续 Dispatch 不能覆盖这些 owned 数据。

本方案需要重新测 Dispatch 的独立增量，不能宣称“元数据零成本”或复用历史通过结论。

## 5. 每次 Combine 发布带 generation 的控制表

Handle 中的 masks/weights 是静态输入；控制 inbox 是 **每次 Combine** 的通信状态。不能把 Dispatch epoch 当 Combine generation，重复 handle 的第二次 Combine 也必须重新发布。

为减少首次实现的发布协议变体，建议使用与现有 Count frame 一致的 **512B control frame，每帧8个token**，而非每token一帧或未经证明的 body+ready 分离写：

```text
[0,32):   version/source/BS/tokenBlock/mode/reserved 等 u32 头
[32,64):  8个 packed mask word：低8位 M、8..15位 F
[64,320): 这8个token的原始 FP32 weights[8][8]
[320,480): 零 padding
[480,512): 8个完全一致的本轮 generation u32
```

逻辑表仍为6×BS个mask及weights；物理控制地址为 `Control(SourceIndex(s,r), t/8)`，帧内记录为`t&7`。源向6个出口各发布 `BS/8` 个frame；全零mask的block也必须发布，允许receiver确定本轮为空。BS32/64/128均整除8。每rank BS128共96帧、48KiB；这是格式字节预算，**不是时延估计或实测传输计数**。8-token原始weights连续256B可直接MTE2载入frame[64:320]，mask列从源owned `[BS,6]` 表取得。

初版可由 Send cores 0..5 各负责一个出口，在各自 RowMeta 发包之前先发布本出口的 BS/8 个 frame；其余 Send core 可同时发数据。这6个publisher必须在 `local_rows=0`、Send range为空或没有选中数据包时仍执行；不能放在现有 `RunSend` 的早退之后。所有控制 publisher 必须在等待任何本轮入站控制/数据前发布自己的控制，避免“先等别人再发自己”的环。控制与数据均允许先到，receiver 必须分别 acquire 后才能处理。

每个 UB 控制槽在其 MTE3 完成前不能重新写 header、weights、generation；采用独立小 ring 或逐帧 drain 的 correctness 基线，后续再测批量。帧的 body/flag 可见性必须复用并核查当前 Count frame 的目标 CANN 发布约束，不能仅以“Host 已 launch”或“Scalar 已 enqueue”代替设备发布完成。若拆成 body+ready 两次写，必须另行证明 body completion→ready 可见性，不能把它当默认成立。

接收规则：采样完整末尾32B，全部8个 word等于当前 generation 后，建立 MTE2→S/V acquire，再读头、mask、weights；不接受只看单 word、求和 generation 或 `>=generation`。检查 source/tokenBlock/BS/version、每个任务的`F⊆M`并从mask推导anchor/merge。ready是按8-token block共享的；每个task只能取自己帧内记录，多个core只读同一frame是允许的。控制 generation 是 readiness；不能用“mask 非零”作为 readiness。

## 6. Bank / generation / 清理的完整顺序

建议独立 state/data 区候选为每 4GiB window 的 `State=960MiB`、`Data=1024MiB`。必须与所有已有布局静态及运行时比对后才固定，不能只检查总大小。

每 bank：FinalRaw `128*8*7680=7.5MiB`；FM inbox `6*128*8*7680=45MiB`；Control `6*(128/8)*512=0.046875MiB`；BankReady `16*32=512B`。data 总计 52.546875MiB 加512B。地址均使用64-bit，逻辑 BS 不改变 admitted capacity128。

沿用已验证架构的 whole-bank GE credit，而非新增全核/跨 rank 退出 barrier：

1. Session workspace 初始清零。每 core 的专用 state 保存上次 generation；禁止 wrap，所有 rank 必须同序调用并固定 C mode/split。
2. 入口 g 在任何等待前，由 core0..15 向16个 producer 发布上一轮 `(g-1, bank(g-1))` 的 release stamp；8个word必须一致，且 stamp UB 独立保活至发送 drain。
3. 写本轮 FinalRaw、FM、Control **之前**，每个会写这些区域的 core 在本地信用表检查所有16个 peer的完整8-word release `>=g-2`；g<=2 使用初始空 bank。控制 publisher 同样不能绕过这个 credit。
4. 本轮 raw 使用现有0/1完整 flag协议：每个需要的packet全部15×8 flags就绪后读取；payload MTE2读完才能清相应 flags。无效slot必须维持0，不能让未读残留参与计数。
5. Receiver 读完 control payload后不必清 generation flags：下一轮同 bank 使用不同 generation 精确匹配，并受第3步保护。若实现选择清理，则必须纳入退出 drain，不能在 payload acquire 前清。
6. 所有 local roles 退出前 drain 本轮 control/data Store、flag clear、输出 Store、payload/控制 Read，并写 state。下次同 rank stream 的 kernel entry 才可以发布这轮 release。

第2步安全依据是 **同一 stream 的前一 kernel 所有 local cores 已完成**，不是当前 kernel 的局部 SyncAll。第3步覆盖控制帧和数据帧，因此即便路线、旧 reader、BS、handle、local row数改变，g+2 也不能覆盖未消费的 g。原子性不依赖单32B写整体原子：torn release 的任何旧 word都会阻止 GE 判定；不 wrap 才能保证单调比较有效。

初版保留全16 peer credit；不要未经重新证明就把它缩成当前 route peers。空 rank、空任务、BS128→32 时都必须发布 release；release 不依赖 active token 或 local row 数。完整固定容量不存在接收 credit 依赖，控制发布不能等待本轮 receiver消费才推进。

## 7. Kernel 的最小改造边界

独立 `ubx_combine_ep16_pair2_strict{,_io,_send,_recv}.hpp` 与 layout/JIT launcher；不要用 C 宏改变 A/B 代码。可从 group4_fast mask3 的六输入、配对16-wire Sender、vector RowMeta 建表、静态 Clos helper、输出事件复用实现出发，但做以下替换：

- 初版固定28 Send +28 Recv，控制publisher是其中6个Send核的额外前缀任务，不额外占核；不混入未测 Burst4。核配比后续单项消融。
- Sender：同 group→直接；跨组跨 plane→组内 `rank^2` FM；跨组同 plane且 `F=0`→直接；跨组同 plane且 `F!=0`→本地 row由Reducer读，Sender跳过。FM target只有一个，因此无需group4的三peer bucket。
- LocalRow planner：只为同 plane、跨group source 建立 `[28][8]` 行索引，不需要 owner row。local row可缺失；`M & ~F` 的每个slot应在表中找到一行，`F` 的每个slot只能来自FM。mask与本地表不一致必须报错，不能静默漏归约。
- Reducer pending：完整扫描分配给该核的 `6*BS` 控制任务；control未到则轮转，不能因为没有local rows而退出。到达 `M=0` 或 `F=0` 的任务标记完成但不输出；F singleton且M singleton走 raw转发；其余按k递增加权归约一次BF16。
- FinalReduce：仅按持久sourcePlan等待并消费；raw权重取owned source weights，partial权重1。收到的covered-mask可用于debug oracle；无WireHeader的生产包仍由静态地址与独立plan保证唯一写者。
- Static FM task 和 Final token 分配保持唯一owner；数据Store不能再由原expert Sender与Reducer同时写相同FinalRaw slot。

如果需要Clos Send核发完加入Final，必须保留任务静态分区或完整helper唯一owner协议；不能在这个原型中临时加无协议抢任务。M4结束后到M5仍需正确复用输出槽event，但不要求中间全drain。

## 8. Host / Python / Session 的精确落点

- `deep_ep/backends/ubx/elastic.py`：path解析增加 `pair2_strict`，要求专用metadata bundle、owned weights与BF16 partial mode v2；保持公开签名不变，沿用事件/保活/失败Session处理。
- `deep_ep/backends/mesh_clos/elastic.py`：只为C分配/保留 masks和SourcePlan及新标记；META=0不伪造可用C handle。
- `csrc/ops/low_latency.cpp`：增加专用Native binding，复制EP16 BF16/shape/Session/admission检查，validate两个新Tensor；新launcher使用独立state/data。不要解除其他Native RDMA guard。
- `csrc/kernels/ep/dispatch.hpp` 与device DispatchContext：贯通专用输出指针和metadata mode；旧Tensor语义不变。
- `csrc/runtime/session.hpp::pin_combine_ep16_path` 目前明确拒绝 `path>3`：需新增独立path4及不冲突的config编码（如 `0x300|split`），固定Session path/split；原0..3保持原验证。不能只加Python字符串而遗漏该guard。
- 新JIT `combine_ep16_pair2_strict.hpp` 注册真实include/args与Ascend950 flags，query实际UB，不默认申请240KiB。控制/输出/信用stamp scratch分别计算并检查别名寿命。

## 9. 独立 CPU reference 与验收顺序

新增 `pair2_strict_reference.py`，路由与sourcePlan独立按原route计算，不能从RowMeta、生产helper或收到的control帧反推期望值。可复用已有 FP32/BF16 数值转换小函数，但不能复用生产路由函数。

- 所有有效输入先视作BF16，原始权重为FP32。
- 每个merge任务按原k升序：每次乘法单独FP32舍入，再按顺序FP32累加；首项直接赋值，归约完成后一次BF16 RNE。
- 非merge raw没有额外舍入。FM singleton是原BF16 raw的逐字节转发。
- Source按expected的k升序，partial作FP32(BF16 partial)直接加，raw作FP32(BF16 x)*FP32 weight，再按顺序加，最后一次BF16 RNE。全invalid写零且不读取无效行。
- 另算原始valid k升序的完整FP32 golden，报告max_abs、非零golden相对误差、cosine/norm误差及NaN/Inf；有序BF16 `torch.equal`仅是实现契约。`model_accuracy_status=UNASSESSED`，不推导业务精度门限。

CPU 必测：16×16所有source/expert rank关系；6索引正反映射；同group不归约；F0多L直发；L0/F1转发；L0/F2..8无本地行归约；同rank不同expert；0..4partials；非均匀正/负/零权重与抵消；所有writer唯一、covered mask无重复/遗漏。控制模型覆盖零mask、控制先到/数据先到、torn8-wordgeneration、错误source/token、重复handle、不同handle、空rank、mixedBS128→32→64、g+2早到而旧reader未完成、无wrap与failed Session禁止继续。

然后独立`.81`构建，先CPU/Native import、Dispatch D1匹配control独立时延与M1 oracle，再4 smoke+24 full orderedBF16 exact（必须含L0任务）及graph连续回放，最后Combine-only三BS seed1 clock-align graph50。返回 C 与同轮 A/B/Direct 四方表；Dispatch单独列出。保留全部原始samples/逐rank数据。硬件未通过前不能把上述协议说明当作设备同步证明；不能把预期压缩率当实际Clos字节或性能收益。

本文已用独立 Python 枚举核对所有16 rank的6-source/6-egress索引双射，并核对48KiB控制帧和52.546875MiB/bank字节算式；只证明这些静态算式，不是生产CPU协议测试、CANN编译或实机证据。

## 实现与验证快照

本路径初版固定FM16/Clos12、28Recv、40Final，4输出槽（布局亦支持6槽），紧致probe与向量local-row planner。Sender单遍压紧元数据并按Member→同组Direct及Clos拉丁方排序，Partial pending同序稳定移除；顺序不证明物理≤4打1。
控制发布为6个publisher各自逐8token写512B帧，每帧排空后复用；Receiver通过control而非owner行发现任务，保证L0/F1原样转发、L0/F>=2加权归约。逐帧排空和逐task control读取是当前实现开销，性能报告须包含它们，不把差距全部解释为路由。
CPU集成40passed（跳过既有POD adapter用例）；实际Publisher延迟MTE3、Receiver延迟pipeline、GM/UB布局及vector planner另有4项检查。CANN编译、16rank metadata/orderedBF16、graph和性能尚待`.81`实机；本文件不声称模型精度通过。
