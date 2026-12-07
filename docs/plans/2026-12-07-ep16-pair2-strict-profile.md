# pair2_strict 内部 profiling

从已验11f02495027c860b7e285f0a5dc67717044dad48隔离创建，保持C路由、控制帧、bank信用和核分工不变。仅用私有可选profile Tensor开启GetSystemCycle打点；默认plain不启用宏、不读时钟、不导出记录。

## 采集

`.81`、CANN9.3.0、frozen-A，seed1，BS32/64/128，clock-align graph50轮。分别测plain/diag并检查有序BF16 exact、44800条clock records；role数据取回放最后10轮。遇占卡只读等待，不发信号。

保留原C已保存Level1 PipeUtilization，读取原结果最慢rank；本次plain/diag另各采集Vec/Scalar/MTE2/MTE3比例。所有比例可能重叠，不能相加作总利用率。

## Schema 与计时口径

每rank Tensor[64,56,64]int64，512B对齐；generation&63索引，所有56core每轮各导出512B到独立GM。额外512B UB在业务范围之后。End在state写回完成后、Export之前；kernel总时长包含导出和其他prologue开销，配对plain/diag量化观察扰动。

字段0..53沿用group4 trace schema；54ControlBegin、55ControlEnd、56ControlFrames、57ControlPollTicks、58ControlEmptyTicks、59ControlPollCalls、60ControlBodyTicks、61ControlBodyReads、62ForwardTicks、63ForwardTasks。

- publisher核0..5单列整批控制发布耗时和每核frame数，防止其开销被16FM核中位数隐藏。
- Send总时长从控制发布之后开始，另拆metadata、Member/local/Clos发射区间和Finish drain；发射区间含Queue内等待，不等于纯DMA时长。
- C Partial总时长包括本地RowMeta规划、所有控制/包轮询和归约。metadata另列，不能重复相加。
- ControlPoll包含flags探测、成功时body Read及校验；ControlBody是嵌套区间。ControlEmpty是未ready调用的累计时间，不等价于所有纯空等。
- PartialReduce含local表校验、权重Read、归约/转发；OwnerPrefetch和Forward是它的子区间。
- Final probe、空probe、归约、Finish、state分别记录；同一时间不同核可并发。

分析先对每core取最后10轮均值，再按role取min/median/max；逐rank、全16rank数据及原始stage-cube.pt留在远端。汇总标明diag最慢rank及cycle envelope，以Level1最后10轮kernel时长交叉校验。不得把不同core的中位数拼成严格关键路径，也不得把所有嵌套计时相加。

## 状态

打点实现及CPU检查中；真实CANN编译和设备结果待`.81`执行。不根据代码预估控制耗时占比。
