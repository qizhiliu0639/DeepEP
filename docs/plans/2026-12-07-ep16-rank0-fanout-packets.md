# rank0 向三个远端4P组逐步增加目标卡（历史口径，已被更正）

2026-12-08用户明确更正：每个token应占4/8/16KiB。本文原先把token固定7168B、仅改变分块大小，不符合最新需求。保留历史测试可复现性，当前方案见 `2026-12-08-ep16-rank0-token-size.md`。

用户已确认仅rank0发送，同时与另外三个4P组通信；每组目标数从1增加到4。4/8/16KiB表示分块大小，token仍为7168B。

| 模式 | 目标集合 | rank0发送核/活跃队列 |
|---|---|---:|
| fanout_1 | 4,8,12 | 3 |
| fanout_2 | 4,5,8,9,12,13 | 6 |
| fanout_3 | 4,5,6,8,9,10,12,13,14 | 9 |
| fanout_4 | 4..15 | 12 |

token数8/16/32/64/128/256/512，每个目标各收token*7168B。每档包长4096/8192/16384B，最后一包不足时按实际32B对齐长度发送，不补齐payload字节数。8token/16KiB为16+16+16+8KiB；512token/4KiB为896包。总168项（4种目标集合×7档token×3档分块×2种传输）。

## 提交与完成

沿用每个peer一个AIV所有者、physicalQP=core编号、QP1。只有rank0发送；目标卡只接收，不回传payload。其他rank只参加Runtime和校时。每个包采用既有URMA RO payload defer+SO signal submit，8B信号，每包一个CQE，末尾Quiet；MTE按同样包边界执行GM→UB→远端GM和32B信号，不使用UDMA队列。MTE每包仍执行原有同步，不能将结果泛化为所有MTE流水实现。

必须处理有向peer关系，不能沿用all-to-all对称接收假设。IncomingPeers仅在选中的目标卡返回sender0；rank0无入站数据，数据校验不要求它收到payload。payload落在各卡按sender索引的独立4MiB槽；最大每peer3.5MiB，适配现有布局。

原每sender16槽信号区不足以承载896包；fanout专用信号区位于wave区+128KiB，仅sender0，1024包×2lane×128B共256KiB，位于132MiB工作区内，和wave、CoreDone及132MiB后校时区均不重叠。每包独立signal避免早到首包误判整段就绪；接收端等最后包SO，发送端末尾Quiet。flags在每case准备时清零，每次graph节点epoch递增。

## 计时与验证

沿用已通过`.81`测试的专用非默认stream、四时间戳校时、3窗口拟合/holdout及56核graph wait；pair error<=5µs、卡内56核release skew及活跃卡core0实际start skew<=10µs，无迟到/提前释放。每轮间隔5ms，lead2s。保留逐卡原始周期与校时记录。

分别输出：rank0 sender Mean/P99及发送总带宽；目标卡本地接收时长；统一参考时钟下从rank0开始到所有参与卡最晚完成的end-to-end时长。最后一项含模型误差，不能把小于误差界的差别解释为硬件收益。所有目标数据和未触碰区guard都要验证，rank0无接收数据但guard保持检查。

先18项CPU检查，再`.81`新独立wheel pilot：fanout_1/4、8token、4KiB、URMA/MTE共4项，warmup2/iters10。通过后按包长分三批，各56项，warmup10/iters50；每批独立输出、逐case保存，错误先读回执和首错，不重放完成批次。只等待空闲，不杀进程。完整数据和报告追加归档到用户D盘UBX攻关目录，保留此前两组结果。
