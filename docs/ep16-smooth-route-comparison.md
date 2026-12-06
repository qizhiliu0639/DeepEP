# Per-Expert Smooth 两版对照

当前代码为独立 R2 稳定分桶候选 `codex/ep16-smooth-expert-buckets`，基于 eac9827；下表描述其两条架构来源。新版机制和验证边界见 [实验说明](experiments/2026-12-06-smooth-expert-buckets.md)。

两版使用相同公开接口 `buffer.dispatch(..., smooth=table)`、相同 INT8/FP32 row-scale 输出、相同稳定行序。仅 `table=[384,3584]` 的数据流不同；`[1,3584]` 共享表继续原 Sender 量化路径。对照基于 bb0abb09，两版均不从另一版叠改。

| 项目 | Receiver-resident | Expert-major |
|---|---|---|
| 分支 | `codex/ep16-smooth-receiver-resident` | `codex/ep16-smooth-expert-major` |
| PerExpert 量化位置 | 目的 Rank 接收核 | Direct 源卡；Relay 配对卡 |
| Direct wire | BF16，按目标 Rank 去重 | INT8，每有效专家一份 |
| FirstHop | 每 token 至多一份 8 KiB BF16 | 每 token 至多一份 8 KiB BF16 |
| Relay wire | BF16，按目标 Rank 去重 | 按专家聚集量化后的 INT8 |
| Smooth 复用 | 接收连续行内专家驻留，最多55个表行加载/卡 | 每核独占专家，Direct/Relay 各专家按 token 聚集 |
| q 与输出行 | packet descriptor + prefix 映射 | 每 expert owner 按 token 顺序递增 |
| 核分工 | 24 SEND +32 RECV | 24 SEND +32 RECV |
| Receiver UB | 120 KiB+epoch | 64 KiB+epoch |
| Sender UB | 96 KiB+epoch | 120 KiB+epoch |
| JIT | `dispatch_smooth_resident_jit` | `dispatch_smooth_expert_major_jit` |

两版都保留512B Count、16源参与、6 Count Relay、各Receiver本地8KiB快照和384项prefix，以及双Bank/Epoch。没有加入GlobalReady或核间Barrier，也没有普通Tensor IPC。所有rank的Smooth表必须逐值相同；目的卡量化不能在各source表不同的情况下等价于源卡量化。

现有 `normal` 路由为每token选择8个不同Rank，因而没有“8份降到6.45份”的Rank去重收益。两版会使用这一原输入做后续设备对照；同Rank多专家是额外CPU正确性场景，不代替原输入。专家分布、表缓存、BF16链路流量与局部同步都影响性能，本轮不预测哪个BS必胜，不按未经测量的BS阈值自动切换。

接口与测试命令见 [Smooth使用说明](ep16-smooth-int8.md)。设备时分别安装两个分支的独立wheel与JIT目录，使用原 `test_ep_low_latency.py --dtype bf16 --smooth expert --dispatch-only`，BS32/64/128及原clock-align graph参数。首编译/正确性失败停止该候选；不能混用不同版本的packet、count或bank布局。

本轮绿区不可用，完成的是生产代码、CPU模型和独立代码审查。CPU模型覆盖真实调度函数、延迟DMA、8槽复用、全部16片epoch、stable q/descriptor、prefix映射、集中/空/无效路由和输出guard；数值helper另与PR74规则核对。尚无目标CANN编译、实际NPU同步/可见性或性能结论。
