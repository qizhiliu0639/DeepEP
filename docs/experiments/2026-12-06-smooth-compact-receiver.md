# 紧凑 BF16 收端驻留量化候选

本候选直接基于旧 R1 `8c1e35f`，不叠加 R2/239 分桶。旧 R1 的全源 Token 头扫描改为 `(expert, source, q)` 紧凑槽；恢复原 Zero count 控制，每个 Receiver 只探测自己的任务。量化沿专家连续段复用 Smooth，两个独立 q/scale 输出槽用各槽 MTE3_S receipt 保护，reduceScalar 不与输出 scale 共用。

代价是取消目标 Rank 去重：同一目标卡有多个专家时会复制多份 BF16；FirstHop 仍每 Token 最多一次。8-task probe 检查完整 16 片、每片 8 个 Epoch word，不缩减可见性条件。没有修改 clock 参数、核配比、量化数学、Shared 或 FP8 路径。

CPU 验证执行实际 Sender/Relay、compact flag 检查、Receiver 调度和延期 DMA 模型；覆盖 16 rank、BS32/64/128、空/无效/集中路由、partial-ready、512 行、8 槽回绕、连续 Epoch/双 Bank、每个 flag word 的负例和 q/scale 保护。Host JIT ordinary/SK 与 profiler alias 独立。局部 CPU 模型不能证明目标 CANN API、跨核 GM 可见性、事件硬件实现或性能。

本地完整回归 116 PASS；另实际 Torch CPU oracle 5 PASS。独立跨模块 review 未发现确定阻断。目标 CANN 构建/JIT、设备正确性、clock 与 profiler 性能均尚未验收。

硬件排队要求：只在 .79 使用原 A SDK 和独立 wheel/JIT/root；先 Expert32 noprof，严格 INT8/FP32 bits、repeats3、原 200us graph/100 outputs；通过后逐组接 Expert64/128，再 Shared32、FP8 BS32 回归。正确性完整通过后再测性能。失败保留首错和原件，不改阈值、不扩 EP32、不恢复旧失败任务。

239 的 Expert32/64 noprof 已通过；128 deadline 失败停止。旧 R1/R2 saved-wait 的间隔含 graph 调度，不能当作 kernel Mean，更不能套用到本候选。
