# rank0 单源、每token4/8/16KiB的时延与带宽测试

用户更正此前语义：不是固定7168B/token再切块，而是每个token分别占4096/8192/16384B。每token一笔payload PUT/DataCopy和原有完成信号，包数严格等于token数；8/16/32/64/128/256/512token对应8..512包。512token时每个目标分别收到2/4/8MiB。

发送方仍仅rank0；目标按三个远端4P组每组前1/2/3/4卡，总目标3/6/9/12。每个目标独占一个rank0 AIV和physicalQP索引，分别使用3/6/9/12个核。URMA/MTE对照、QP1、每token完成信号及末尾Quiet/同步策略沿用原实现。全套168项。

新增明确CLI `--token-bytes`，自动令packet_bytes=token_bytes、case payload=tokens*token_bytes；拒绝同时设置独立bytes_override或不同packet_bytes，防止再次混淆。每条结果记录token_bytes、payload_semantics=one_packet_per_token、实际peer_payload_bytes及num_chunks。旧分块实验保留，标记为不符合最新需求，不混入本次表格。

## 内存和正确性

旧Clos每sender4MiB槽容不下512*16KiB=8MiB。Fanout只存在sender0，因此独立使用原先空闲的16MiB FM slot0（地址16..32MiB）存入站数据，和0..16MiB源池、其他接收槽、signal及校时区不重叠。此处“FM slot”只是内存区名，不改变三个跨组目标的物理路由。Host admission、设备目的地址和完整数据/guard校验同步适配，非fanout旧模式保持4MiB边界。

CPU契约验证token包数、每peer/总字节、8MiB目的区和后继guard，以及旧模式回归。先`.81` pilot：fanout1/4，8及512token，16KiB/token，URMA/MTE，共8项；覆盖最大8MiB/peer与512包。通过后按token大小分三批各56项，warmup10/iters50，clock align lead1s/interval20ms，原5µs模型pair误差界和10µs实际启动偏差门限不放宽。

## 报告

分别给出sender及统一模型时钟下从rank0开始到全部参与卡最晚完成的Mean/P50/P99。以实际发送总字节除对应时延报告每源aggregate GB/s，明确每peer有效载荷及目标数。该带宽合并三个远端组，并不是单peer/单物理端口带宽。报告所有原始样本和异常，不自动剔除。

`.81/CANN9.3.0/frozen-A`，只读等16卡空闲，不杀进程。测试与旧数据分别归档到绿区D盘UBX攻关，旧目录只追加口径更正说明，不修改原始数据、CSV或已校验ZIP。
