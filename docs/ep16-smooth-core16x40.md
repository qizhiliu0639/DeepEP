# Per-Expert Smooth INT8：16 SEND / 40 RECV 对照

本候选直接基于融合父版 `c93976d418b96ab41a710fe754ca38509233dd95`，只调整
Per-Expert compact 入口的核分工。量化数值指令、整核 readyQueue、同专家段内
双 raw 预取、8 槽 Sender、对称堆及 packet/count/epoch 协议沿用父版。

| 物理 AIV | 职责 | 原 count helper 的逻辑参数 |
|---|---|---|
| 0–15 | Source + Relay payload | 不调用 count helper |
| 16–31 | 发布目标 0–15 的 count，然后接收 | 24–39 |
| 32–37 | 转发两跳 count 槽 0–5，然后接收 | 40–45 |
| 38–55 | 接收 | 不调用 count helper |

Core 16 独占发布 `send_counts` / `expert_token_nums`。所有 56 核的 magic、
epoch 地址和 `ctx.core` 保持物理核编号；仅 count helper 的角色参数映射为
`physicalCore + 8`。这两个 helper 分别只用参数计算 `target=core-24` 和
`index=core-40`，各目标/中转槽仍只有一个发布者。

16 个 Sender 均分原 token 序列，BS32/64/128 分别为每核 2/4/8 token，
配对卡 Relay 使用相同分段。40 个 Receiver 按
`[floor(total*r/40), floor(total*(r+1)/40))` 均分原输出行；前缀、紧凑槽和
行序不变。极端总任务数 16384 时每核最多 410 行，低于 512 项 UB 容量。
Shared Smooth、MXFP8、EP32 使用各自原入口及全局 24/32 策略，本候选不修改它们。

## 验证与采纳

CPU 验证执行实际 Sender/Relay 编排和完整 8192 B 输出对照，覆盖 BS32/64/128、
16 rank、稀疏/无效路由、连续 epoch、双 bank 及槽回绕。策略测试穷举总任务数
0–16384 的 40 核覆盖；实际入口/Receiver wrapper 模型检查控制角色、唯一
metadata owner、最终 epoch 写回接线、空任务和物理 epoch 地址。异步 metadata
的延迟 DMA / UB 存活期由既有 Probe 接收测试覆盖。已有量化、
readyQueue、双 raw / output 事件模型继续运行。CPU 模型不证明 CCE 或设备性能。

本候选本地 21 个文件共 120 项测试通过，独立 Torch CPU 量化参考 5 项通过；
独立审查未发现生产阻断。`smooth_quant_fused.h` SHA256 仍为
`941056cc68a6b0538cbcf00eae5bb3e1b9e0707b58fcbde8f32ab6ffbd9cebee`。

设备范围仅 `.79`、Per-Expert BS32 和 BS64。先复用 c939 正式 OFF wheel 补齐
BS64 父版对照；候选独立 OFF build 后逐组 strict correctness → 完整 profiler
性能测试，串行执行，采样期间不并行构建。保留原 A SDK、输入/表/路由审计、
INT8 与 FP32 scale 位级 oracle、repeats=3、clock-align 200 µs graph、
100 outputs / rank 和 800 tails；首编译、正确性、时钟或采集失败即停。

父版 BS32 Mean / P99 / 最慢 Rank Mean 为
`24.96161875 / 26.2861 / 25.43146 µs`；BS64 尚待同机测量。
只计算同 shape、同机、同父版差值。BS32 目标 Mean ≤21 µs；BS64 不套用
BS32 的 21/23 µs 门槛。单批改善不能称稳定收益，核配比是否采用由实测决定。
