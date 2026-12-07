# 真正 all-to-all 与仓内 clock align 复用

用户明确要求补齐4/8/12/16卡all-to-all，URMA/MTE均测，复用仓内clock align。此前clos_12仅8个异组peer，不等价于12卡11-peer互打。原120项数据仍保留为Host-barrier计时，不能与本轮合并。

## 拓扑和流量

新增独立mode12..15：rank0..N-1每卡向其余N-1卡发送，含同组FM。其余rank只参加Runtime和校时，不发送数据。Runtime保持16rank，避免12rank不满足peer-table约束。每peer字节数为Align32(BS*7168/2)，BS32/64/128/256/512；每卡总量(N-1)*peerBytes，其中3个FM peer、N-4个Clos peer。目的区统一按sender分配独立4MiB槽，不因同组/跨组改变数据校验方式。QP1，每peer由唯一AIV提交并Quiet，URMA/MTE同一映射和字节数。

4卡rank0..3全部FM；8/12/16卡覆盖2/3/4个4P组。因此卡数扫描也改变物理路径构成，不能将4→8的全部时延变化称为拥塞。每peer固定量会随N增长增加每卡总量，结果必须同时报告总字节与带宽。

## 复用与边界

基准专用Native适配复用原AOT四时间戳`deepep_clock_sync_kernel_do`、`deep_ep.utils.ll_clock_model`和JIT `launch_clock_wait_table`。生产LL API的8GiB/ll_rdma限制保持原样；不启用或借用生产RDMA队列。校时走MTE映射，所有peerMems基地址偏移132MiB，原48KiB控制区落在payload/flags之后，256MiB Runtime足够。原包初始化和检查不会覆盖校时区。

在预编译、预热、graph capture完成后校时：64样本+8预热，3窗口间隔5秒；前两窗口拟合、第三窗口独立holdout。所有模型必须通过仓内准入。每轮graph节点为56核wait-table→原benchmark，deadline间隔2ms、lead2s。记录每轮56核enter/release/tag/core（128B槽）以及benchmark core0实际start/end。拒绝任何迟到、提前释放、错owner/tag、模型pair error>5µs、卡内56核release skew>10µs、活跃卡core0实际start skew>10µs。阈值随结果一起报告，不宣称物理零偏差；时钟模型含未消除的路径不对称风险。

只重放一次capture；每个节点epoch递增且timing tensor独立，避免重复epoch导致陈旧signal通过。计时采用benchmark自身cycle，wait和Host准备不入时长。graph路径不伪造Event envelope，event_metrics留空。每项仍执行QP独占、前后完整payload和guard验证。

## 执行门控

先CPU布局、SDK stub、实际模型/迟到拒绝、字节和buffer检查，再构建`.81/CANN9.3.0/frozen-A`新独立wheel。先alltoall_4与alltoall_12、BS32、URMA/MTE（warmup2、iters10）验证四项；通过再执行4mode×5BS×2transport=40项，warmup10/iters50。任何失败保存首错、校时和完成项，不盲重放；仅等空闲，绝不杀进程。后续归档到用户D盘UBX攻关目录。
