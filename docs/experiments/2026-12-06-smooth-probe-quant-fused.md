# Probe + Quant 纯融合验证

本候选直接父版 Probe `2b5499497f761d3100d1f9f0c5eeb1298e591635`，引入独立已测 Quant `a7289bacddb5ce9acd1056c1ba04a9a5b79e07dd`。不是直接切换到 Quant 旧专家分段 Probe：新入口调用整核 Probe→stable ReadyQueue→同专家连续段→raw1-ahead/Consume，且新 wrapper 明确保留 Probe 的 Core24 异步 metadata。Check/Resident 来自未修改的 Probe 基类，scale 仍 Vector Duplicate，不回补 Scalar 输出同步。

数学 helper SHA256 `941056cc68a6b0538cbcf00eae5bb3e1b9e0707b58fcbde8f32ab6ffbd9cebee`，与 a728 逐字节一致。Probe compact_recv 与 compact_receiver_engine 也逐字节保持父版。三乘、Sparse half归一、前后PIPE_V、24/32核配比、2×8P对称堆/Count/Epoch/Bank、Tensor ABI、Shared/FP8路径均不微调。

新 engine 只在同专家 Ready 段内预取，Resident wrapper 要求loading==0。原rawConsumed/outputConsumed可在途，只有未消费load不得跨专家。两个raw各7680B占24576/32768，ReadyQueue22400..24448与raw/coeff/work/q/scale不重叠。

本地完整CPU118 PASS，实际Torch参考5 PASS；实际融合IO/engine模型126组合覆盖3BS/双bank/0..512任务、段长1与多行、partial/空轮恢复、先整轮Probe、跨专家loading0且输出仍在途、真实Base ReadyQueue读写、raw前缀/输出receipt与严格输出内容。数学 helper 保留6954组实际VF独立oracle。Check/Resident/pending在流水模型中是明确值/事件模型；Probe实际Run模型另覆盖完整flag/coeff/metadata，空Core24新wrapper的完成链由原模型及源码/entry尾生命周期审查支撑，不冒称新wrapper完整硬件执行。独立review未发现确定生产阻断，目标JIT/strict/性能尚未验收。

已有同机BS32单批 Mean/P99/slow(us)：00c 29.3289725/32.17776/31.44906，Probe25.0577225/26.85346/25.97970，Quant28.1608225/30.81610/30.01504。新融合先与Probe比，不相加收益或承诺23.0–23.8。目标Mean21us、23us明显回退界限不变。

.79 新OFF wheel/root/JIT，原A SDK与strictoracle/seed0normal/repeats3/clock200us100outputs，先BS32noprof再BS32profiler800tails；未通过不扩shape。JIT名仍dispatch_smooth_compact_jit/cache dispatch_smooth_compact，禁止复用单包或ONcache。不得自动跑Shared/FP8回归、EP32、其它主机或旧队列。16/40是用户授权的后续条件项，仅在本融合结果落位后另立项；须重新核本地CoreRole/Count producer/Relay/TokenSegment/ReceiverRange，不能凭同核duration推断Sender闲置或直接改共享全局常量。
