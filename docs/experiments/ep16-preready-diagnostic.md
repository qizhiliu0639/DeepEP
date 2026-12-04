# EP16 Payload 预 ready 诊断

这不是产品性能版本。基线为 `586caf8`，未合入 source prefetch。构建时设置
`DEEPEP_EP16_PREREADY_DIAGNOSTIC=ON`；默认 OFF。请使用独立 wheel、安装目录和
JIT cache。选项记录在 `_build_info.json`，原生模块导出
`ep16_preready_diagnostic=True`。同一 wheel 支持 `normal` 与 `pre-ready`：Session admission 保存本轮 mode，
原生 dispatch 将其传给 JIT 的 `DEEPEP_EP16_PREREADY_SKIP_SEND=0/1`，分别生成缓存身份。
普通 wheel 不存在该 mode 参数或状态。

仅支持 Ascend950、56 AIV、EP16、BS32、hidden3584、topk8、384 experts、FP8/int32 scales、
8GiB RDMA Session。原生诊断入口只接受 Session 与有固定形状的 CPU tensors，不能写任意地址。
非诊断 wheel 不导出预填和状态读取接口。

## 每轮流程

1. 完成上一轮并进行全 rank host gate。
2. 通过 `peer_buffer_base(session, session.rank())` 取得真正 biased local base。
   同步读取 56 个 core 的 magic/epoch，检查 magic 首 word 和全部 epoch 广播 word 一致。
3. 推导下一个 bank 和非零 epoch。`UINT32_MAX` 的下一个 epoch 为 1，遵循生产规则。
   不修改任何控制状态。
4. `pre-ready` 根据全局实际 native routes，仅写本 rank 需要的专家/source/token槽。
   `normal` 只校验输入与控制状态并计算覆盖位图，不写或回读 recv payload；实际 H2D/D2H payload字节为零。
   同一槽的重复 route 共用同一 source/token packet，记入 duplicate_routes。
   每次写入后完整 D2H 回读 packet，逐字节相等才通过 admission。
5. 返回 bank、epoch、槽数、字节数和 coverage bitmap。runner 用 routes 独立核对位图，
   全 rank 同意 bank、epoch 与 logical SHA 后才 dispatch。
6. 只启动一次诊断 Dispatch：`normal` 保留全部 sender 工作；`pre-ready` 的24 个 sender core 不准备或发送 payload，仍执行 epoch
   Begin/Join/发布/ReleaseInput。32 个 receiver core 的路由发布、计划、poll、load、output 不变。
7. 等待完成，用原 `verify_dispatch` 验证，再读取全部 core 状态，要求 bank/epoch 等于本轮 admission。
   每轮重新预填；一个 prefill 只允许一次 dispatch。

物理 packet 是 8×(480 B payload + 32 B 当轮 epoch)。连续 payload 为：
`hidden[0:3584]`、`scales[3584:3696]`、16 B 零、`weights[3712:3744]`、96 B 零。
不得以 `UINT32_MAX` 代替当轮 epoch，也不得复用同一预填运行多次 kernel。

## 专用入口

```bash
python -B tests/elastic/test_ep16_preready_diagnostic.py \
  --clock-align --clock-align-mode stream \
  --clock-align-calibration-windows 4 --clock-align-calibration-gap-secs 20 \
  --clock-align-samples 64 --clock-align-lead-us 2000000 \
  --mode pre-ready --preready-manifest /absolute/path/to/native-input-manifest \
  --num-processes 16 --num-nodes 1 --node-rank 0 \
  --master-addr HOST --master-port PORT --shmem-port SHMEM_PORT \
  --backend rdma --group-backend tcpstore \
  --num-tokens 32 --num-max-tokens-per-rank 256 \
  --hidden 3584 --num-topk 8 --num-experts 384 \
  --dtype fp8 --fp8-scale-dtype int32 --route normal --seed 0 \
  --do-cpu-sync 0 --dispatch-only --output-dir OUTPUT --run-name preready
```

将 `--mode pre-ready` 改为 `--mode normal`，使用同一 wheel 和相同其余参数运行正常控制。
两种模式均执行相同的逐轮准备、原 ST measure/stream clock alignment、正确性与 post-state 检查。

复用原 `test_ep_low_latency.py` 的 worker/bootstrap/Buffer/验证；仅替换测试 handler，
固定执行两轮同模式、不采样的预热，再采集三轮；不调用原 graph 或 perf loops。必须启用原脚本的 stream clock alignment；graph 模式和 skip-check 被拒绝。
输入 schema 为 `ep16-deepep-native-inputs/v1`，固定 logical SHA：
`53c4d760eeed2dcb56bbc94748707b0907dd353539cf262bc428dabc82460de9`。
`tests/elastic/preready/logical_inputs.py` 的 framing/verify 摘自 TileXR 输入研究的同名模块，
保留 rank、tensor name、dtype/shape、小端字节长度 framing；运行时不依赖另一个 checkout。

每轮输出 admission 摘要、全 rank kernel 时长、post-state 与 profile 原始记录。
顶层报告标记 `diagnostic=ep16-payload-preready/v3` 和 `product_performance=false`。

## 解释限制与验证

Host 预填和全 packet D2H admission 均在 kernel 计时外，但会改变缓存热度。
所有 56 core 仍启动，sender 并非完全不存在；路由与 epoch 工作仍计时。
这是带逐轮 host gate 的 receiver 路径诊断，不能与 graph perf 直接视为等价。
正常控制实验若要比较，必须采用相同的逐轮 gate；即使如此也不能宣称缓存状态一致。
case JSON 与顶层 summary 均通过诊断专用 comparison metadata 标明两轮预热、三轮采样、零 Exp、逐轮 host collective、非产品性能。

CPU 测试执行真实 fixture helper，覆盖布局、零 padding、slot offset、coverage、重复 route、
bank/epoch切换及回绕、core 状态不一致拒绝、stale flag 和单 word 损坏反例。
这些测试不证明 ACL 拷贝或 NPU 流水行为。坏 flag 仅在 CPU/host admission 测试，
不向实机发送会无限等待的错误 fixture。原生编译、三轮设备正确性、profile身份均待目标环境验证。

## 一次性许可与 JIT 缓存证据

诊断许可保存在 Session 自己的 `PrereadyState`（`optional<bool>`）中。
一次 arm 只允许一次 consume，`close` 显式 reset，析构后不会有全局指针表残留。
全部 Session host TU 属于 `_C`，共享 target 级诊断宏；普通构建不增加该成员或接口。
CPU 测试包括 normal(false) 许可、重复 arm/consume 拒绝、reset 和同地址重建。

固定 DeepJIT 子模块提交 `65f513952b8771408a19202f65e36398522db6db` 的只读源码核查：

- [Ascend options.hpp](https://github.com/deepseek-ai/DeepJIT/blob/65f513952b8771408a19202f65e36398522db6db/include/deep_jit/backend/ascend/options.hpp#L95)：`extra_bisheng_flags` 加入最终编译参数，`update_hash`（L107）将参数串写入 hash。
- [runtime.hpp](https://github.com/deepseek-ai/DeepJIT/blob/65f513952b8771408a19202f65e36398522db6db/include/deep_jit/runtime/runtime.hpp#L92)：`cache_key` 调用 `options.update_hash`；同一 key 用于内存缓存（L58）及磁盘缓存（L80）。

因此 `SKIP_SEND=0/1` 的参数差异进入缓存身份。目标机仍应记录真实编译参数和产物 hash；
也可为两个 mode 使用独立 JIT cache 目录，不能把源码核查当作目标 binary 已验证。

## v2 计时协议修正

v1 normal 三轮正确性通过，但 task duration 严重离散，不能用于稳态差距或 SEND 成本。
源码确认 v1 没有同模式预热，且 admission gate 位于每 rank profiler 初始化之前；
这两项属于协议缺口，不足以单独解释既有 trace 中的长耗时。旧数据保留为 v1，不与 v2 混算。

v2 仅修改 Python runner，复用 e7ce3df 的原诊断 wheel，无需重编 native/kernel。
先执行两轮同模式未采样 dispatch，每轮仍做 admission、输出及 epoch 校验，
以完成实际 mode 的 JIT 和 kernel 首次执行。其记录保存在 `warmup_rounds`，时长为 null。
随后三轮每次进入 profiler、同步本地设备后，再执行全 rank host ready gate，
全部通过才提交 dispatch。`rounds` 只包含这三轮采样；每个 rank 保存本地 monotonic
的 gate 进入/返回时刻和 profiler 是否激活。这些 Host 时刻不能跨进程当作统一设备时间轴。

该 gate 证明各 rank 已完成 profiler 初始化，不等价于设备 clock alignment；
CPU 调度和后续 launch 偏斜仍未定量排除。如果时长仍明显离散，应停止数值归因，
先只读检查现存 trace，不以最小值挑选样本。两模式必须使用同一 v2 协议和 wheel。
DeepEP 的物理 recv prefix/suffix guard 尚未布置，packet D2H admission 不能替代该检测。

## v3：接回原 ST 的 clock alignment

v2 正确性与 Host gate 检查通过，但时长仍明显离散，不能给出 SEND 成本或稳态结论。
问题是本诊断 runner 绕过原采样路径并拒绝了已有的 `--clock-align`。
v3 不新增 clock 模型、native 包装或设备等待实现，而直接调用 `test_ep_low_latency.py` 的
`measure`，复用其 `prepare_clock_alignment`、`enqueue_clock_alignment`、`finish_clock_alignment`。
原 test/native/kernel 均不改，仍复用 e7ce3df wheel。

外层两轮预热保持逐轮独立 prefill/arm/dispatch/verify；之后三轮各自预填一次。
每轮将参数复制为 `warmup=0, num_iters=1, perf_tail=1` 交原 `measure`，
避免其内部预热或多次调用消耗同一个预填 epoch。适配器检查恰好一次 invoke，
若重复调用，会在第二次 dispatch 前报错。clock 模型和释放记录由原函数保存，
其误差界、reported_only/threshold_met 状态原样保留，不额外声称通过精度阈值。

必须显式传 `--clock-align --clock-align-mode stream`。graph 路径有 capture/probe/replay，
与当前一次预填/一次原生许可不兼容，因此显式拒绝，不静默换模式。
stream 对齐仍有 Host 入队间隙，不能等同正式586 graph计时；若 duration 继续离散，
停止归因，不能因 clock 已启用就认定时序问题已排除。两模式须同一 v3 协议。
CPU 回归直接执行原 measure，核对 prepare→enqueue→单次dispatch→finish 路径及原参数未变；
这不证明实机精度或性能，先只提交 normal 验证，再决定 pre-ready。
