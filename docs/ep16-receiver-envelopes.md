# EP16 receiver诊断档2

独立候选基于已验证计数诊断5893845，生产父仍为P2a481dfd1；不含P3-2/P4。
保留档1全部计数、32阶段点、traffic和业务IO/DMA/事件/同步顺序。
本候选仅供CPU验证和只读review，不自动授权设备调度。

## 两种独立JIT身份

私有wheel仍使用 `DEEPEP_LL_REFERENCE_PROFILE=ON`，正式包不改。运行前显式设置：

- `DEEPEP_EP16_RECEIVER_DIAGNOSTIC=counts`：counter-only；新增调用计数/前后flag量，不增加Clock读取。
- `DEEPEP_EP16_RECEIVER_DIAGNOSTIC=timed`：每个受测调用用两次Scalar Clock记录累计包络。

默认counts。其他值明确报错，不静默回退。reference dispatch_flags将模式转换为
`-DDEEPEP_EP16_RECEIVER_TIMED=0/1`，该编译flag属于DeepJIT缓存身份；执行仍应使用独立cache/run_root。
非reference构建不读取该变量、不传此flag。两模式来自同一固定源码，可复用同一个私有ON包，
但产生不同JIT产物。不能将counter-only也称为完全无扰动：仍有Scalar累加、分支和寄存器压力。

## 包络定义

- flag：紧包 `CheckReceiverTasks` 调用，不含之后的ready分类循环。调用返回后才汇总count/ticks。
  根据该调用开始前是否已观察过FirstDataReady分成pre/post。**首次找到ready的那次scan属于pre**；
  不是物理数据到达时刻，也不因本次返回ready而追溯归post。实际ready_hits与scan_batches仍由档1
  在ready分类完成后计数。无额外逐token阶段点。
- Acquire：包住原pending分支/WaitFlag和该分支的原loadOwner处理。pending命中与空调用分别累计
  calls/ticks；pending只表示原WaitFlag分支执行，不能证明硬件真的stall。空Acquire包络不是等待耗时。
- WaitLoad：紧包原MTE2_V WaitFlag。没有替换事件，也不包含payload Load提交。
- OutputDense：包住原BeginOutput的V_MTE3通知和原hidden/scales双CopyOutGm循环。
  不含之后Record、不含Finish drain、不包含原PrepareReceiverTail。原档1Output计数在包络前，
  新包络汇总在调用后；没有合并输出或改变count粒度。

### Scalar包络与事件消费流水

`WaitFlag` 的消费/阻塞发生在对应目标流水，不能将Scalar调用返回等同于该流水完成等待：

|受测调用|原事件|消费Wait的流水|Scalar包络不能直接给出的量|
|---|---|---|---|
|WaitLoad|MTE2_V|Vector|Vector实际stall、payload DMA完成时间|
|Acquire pending分支|MTE3_MTE2|MTE2|MTE2实际复用等待、MTE3输出完成时间|
|OutputDense内BeginOutput|V_MTE3|MTE3|MTE3实际等待Vector的时间、输出DMA完成时间|

因此小Scalar ticks不能排除下游流水长等待，大ticks也不能自动解释为该事件的纯stall。
pending命中只确认原WaitFlag分支执行；空Acquire的Scalar成本不能记成等待。
flag的CheckReceiverTasks包含原SampleToVector及VectorToScalar等依赖，包络涵盖其
整体Scalar可观察过程，仍不能拆出网络到达、MTE2 busy或Vector纯等待。
若后续执行，先counts再timed，独立cache，并比较计数/重扫/阶段分布的插桩扰动；
不能仅依据包络大小选定根因或排除某条依赖链。未经另行授权不启动这两次设备实验。

原业务分支前后会执行诊断Scalar操作，timed每调用两次Clock也可能改变到达/重扫/事件调度。
所有ticks都是插桩后的Scalar包络，不是DMA busy；不能相加/相减推导未插桩成本，
也不能把此P2a画像写成28d037d的profile。计数、次数归一化和原始ticks优先保留；µs若给出仍假定1GHz。

## 字段/tag和发布范围

原word4..7 traffic、8..23档1计数、96..127阶段不变。新增word24..39：

|word|字段|
|---|---|
|24..27|pre_flag_batches / pre_flag_sampled / post_flag_batches / post_flag_sampled|
|28..29|pre_flag_ticks / post_flag_ticks|
|30..32|acquire_calls / acquire_pending_calls / acquire_empty_calls|
|33..35|acquire_ticks / acquire_pending_ticks / acquire_empty_ticks|
|36..37|wait_load_calls / wait_load_ticks|
|38..39|output_submit_calls / output_submit_ticks|

word63独立mode tag：counts=`0x45503136524332`（EP16RC2），timed=`0x45503136525432`（EP16RT2）。
输出format `ep16-receiver-envelopes-v2`，schema2，明确envelope_mode。
原native header schema4及[56,80,8]不变。EP16专用路径不调用通用Marks24..39。
只在原StageTrace::Export中一次写新字段，仍在原DeviceProfile::Finish发布的word0..127内；
flush最后字节1023，不扩大、不覆盖word128后的packet区，也不逐token写GM。

独立parser先校验所有56core同一mode tag，再复用严格档1/阶段校验；公开v1 parser拒v2。
ReferenceTrace先分流v2，再v1/P0，再generic reference。保留旧记录解析。
新增校验包括pre/post批次数/采样量之和等于档1；acquire=WaitLoad=output_submit=tasks；
当前P2a8槽pending命中=max(tasks-8,0)、空=min(tasks,8)；Acquire ticks分区之和一致。
counts的全部新ticks必须为0，sender/空receiver的新字段必须为0；空输出不做per-task除法。

## 验证与未验证项

CPU编译实际receiver loop和实际Acquire、WaitLoad、BeginOutput、OutputDense、Record方法，
用确定性通知/延迟端点覆盖0/1/7/8/9/17任务、partial ready、pending重扫和8槽wrap。
检查两模式输出相同、调用/事件顺序不改，counts Clock数量等于旧固定阶段，
timed仅增加2×(flag+Acquire+WaitLoad+OutputDense)；无live-loop GM export。
编译实际DeviceProfile::Finish确认24..39字段发布和0..127范围。
另测独立tag、计数不变量、模式变量拒错、reference分流及旧parser兼容。

目标CCE/JIT与实机均未运行。完成review后如需调度，先counts后timed，各自独立目录/cache，
BS32正确性+16rank×3captures，首个编译/正确性/计数不变量异常即停。
当前不执行此设备计划，IPC暂停、guard后置、旧复测不恢复。

### 本地回归边界

额外执行的 `tests/ubx/test_v2_layout.py::test_shared_metadata_workspace_and_tiling`
在 `dispatch()==combine()` 断言失败；未修改父版5893845复跑同样失败。
`tests/ubx/test_v2.py::test_pod_path_does_not_enter_rdma_adapter` 的POD event为None断言
也在本候选和未修改父版同样失败。两项未纳入本次修复，不将完整套件称为全绿；
本候选范围的receiver/stage/parser和reference capture绑定检查单列结果。
