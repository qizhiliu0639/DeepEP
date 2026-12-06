# Compact Sender 融合

本候选直接基于 `1663d73082891629e4c65ee512f0b83561ebab27`。父版 PerExpert BS32 有效 Mean/P99/最慢 Rank Mean 为 32.59481625/35.90823/35.06934us，三 shape noprof 正确性通过。Shared32 自然完成 PASS 与 Bridge CANCELLED 分别保留，不能说取消阻止其执行。

本次只改 Compact Sender 的槽初始化和两级预取事件；Receiver、量化公式和对外 ABI 保持父版。初始化槽数为 min(本核Source token段长度,8)；初始化完成后 BF16 包仅由 Scalar/MTE2 写入，取消逐 Token Vector-ready 事件；MTE2 ready Set/Wait 拆开，下一包可在当前包发送时继续装载。8 槽 MTE3_S 复用保护保留，Relay仍按本段bitmap等当前完整镜像，不提前等下一mirror。

目标 CANN9.3/dav3510 的事件机制沿用此前已编译路径，但新的事件排列及预取没有硬件证明。CPU事件模型仅验证次序/所有权，不保证硬件重叠程度或性能收益。不能把当前改动等同于消除了Sender瓶颈。

验证采用 .79 原 A SDK、独立 wheel/JIT/root，先 Expert32 noprof，再原 profiler BS32，严格oracle/100outputs/800tails/原clock200us/阈值不变。以MXFP8 18.362us为参照，PerExpert目标21us；超过23us仍不达标，不能用旧base39.957us代替产品目标。BS32结果先回报再决定扩展BS64/128，任何首错保留原件并停止，不恢复旧队列/EP32。

本候选本地完整 CPU 回归116 PASS，实际 Torch 参考5 PASS。专项 Sender 模型执行当前生产 IO/Stage/Run：MTE2 event只完成Set时的提交前缀、当前输出时下一输入保持未完成、原16rank×3BS×4路由×3Epoch/Bank完整写集、invalid间隙、初始化槽数、8槽回绕均通过。独立只读 review 无确定阻断；目标 CANN/设备正确性和性能尚未验证。
