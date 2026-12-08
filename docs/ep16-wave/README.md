# EP16 大 BS Wave Combine

这是独立 opt-in 的实验实现，支持 Direct、4×4、reduce8 和 pairfold 四种确定性归约树。默认 Dispatch/Combine 不切换到新路径。CPU 契约验证已通过；`b638b01` 在 `.81/.79/.188` 的真实 native 与三份 JIT Device 单元编译均通过，详见 [CANN编译记录](cann-compile-validation.md)。尚无 NPU 执行、正确性或性能结果。

## 准备与调用

在创建 Runtime 前设置 `DEEPEP_UBX_EP16_URMA_JETTY_MODE=compact11` 和 `DEEPEP_UBX_EP16_LARGEBS_MAX_BS=512`。端到端 Wave Dispatch→Combine 当前要求 **8 GiB Session workspace / rank**（公开 LL 入口要求精确8 GiB，Dispatch的第二bank从4 GiB起）；创建Runtime时传 `bytes=8 << 30`。不能按Combine自身58–1003 MiB的区域大小配置整份Session。使用 EP16、H3584、K8、E384、容量128/256/512和同一条非默认 NPU stream。Dispatch 的输入契约沿用专用 FP8 路径，Combine 的 expert output 为连续 BF16 `[rows,3584]`。

```python
from deep_ep.ep16_wave import WaveCombine

# Dispatch 完成后、Graph capture 外调用。gather 返回按 rank 排序的16份快照。
wave = WaveCombine.from_dispatch(
    native, session, stream, "direct", handle, gather,
    capacity=512, wave_tokens=32, fm="urma", clos="urma", clos_owners=6,
)
# 准备阶段创建已注册的 BF16 视图，expert_rows为本卡GEMM输出行数。
expert_out = wave.allocate_registered_expert_view(expert_rows)
# 上游GEMM将结果写到expert_out；本接口不自动复制或计算专家结果。
# output 为外部分配的连续 BF16 [BS,3584]。可在该 stream 的 Graph 中捕获。
wave(expert_out, output)
```

准备是16卡 collective；reset 后执行跨卡 barrier，避免快卡发送的 Wave 被慢卡初始化覆盖。准备阶段读取原始 TopK/权重和有效展开行，上传不可变任务表，检查实际 SQ/CQ 身份，然后初始化控制区。不要从旧 PUT1 压缩表恢复原始权重。`from_metadata` 支持直接传入16卡原始路由、权重和展开行。空本地行的中转任务由完整路由生成。

`WaveCombine`、Prepared对象和Session必须存活到最后一次异步执行或Graph回放完成；Graph不会自动持有Python wrapper。传入的stream须为完成Dispatch的通信stream，`from_dispatch`在准备阶段同步它。

同一 Session 的布局、Wave大小、传输配置和 stream 固定；同 capacity 变 BS 可另建计划，不能重置已在用的 epoch。Graph 内的计划地址不变。改变路由须在捕获外重新准备并重新捕获，当前不支持在旧 Graph 中原位更新路由表。

## 支持范围

| 项目 | 当前实现 |
|---|---|
| 路由 | Direct / 4×4固定lane及任意reducer / reduce8 / pairfold |
| 通信 | FM URMA/MEM；Clos URMA/MEM；4×4 Clos MEM_FROM_UB |
| 核分配 | 3 FM + 3/6/8 Clos发送核；其余核进行Partial/Final非阻塞轮转 |
| Wave | 32或64 token，每发送owner独立完成信号，空wave仍发布 |
| 布局 | 固定capacity，stride7168或8192；BF16 relay |
| 内存 | Combine从workspace的1GiB偏移开始；两bank容量由参数计算 |
| Jetty | 请求compact11；allocated/active数以准备阶段Inspect结果为准 |
| 算术 | 独立FP32 Muls和Add，规定顺序，BF16 RNE；单贡献partial原样转发 |

**URMA输入限制：** 本地 SDK 明确注册的是 SHMEM workspace，尚无证据证明普通 Torch allocation 可以被同一 WQE 读取。因此 native 入口仅接受位于已注册 workspace、且在 `[required_bytes, min(workspace容量, 4GiB))` 区域的 URMA expert output。`allocate_registered_expert_view(rows)` 使用仓内 NPU `from_blob` 包装该区域，返回不拥有SHMEM内存的BF16 Tensor；所有同Session计划共用这一区域，只能串行执行。上游 GEMM 必须写入该视图；没有自动复制或外部注册功能。视图及所有alias的storage释放前，Session.close会拒绝释放底层workspace；所有rank应先释放WaveCombine/Prepared、视图与alias，再collective close。纯 MEM 输入可以是普通 NPU tensor。不能把这项准入限制称为“普通 expert_out 零拷贝已验证”。

FP32 relay 和 RoCE 分流不在当前可执行配置中；显式拒绝不支持的配置。归约计算当前采用逐行读取和逐任务输出排空，尚未实现设计中的4槽预取与2槽异步输出；不能据此承诺设计性能目标。

## CPU 验证

```bash
PYTHONPATH=tests/elastic python -m pytest -q \
  tests/elastic/test_ep16_largebs_*cpu.py \
  tests/elastic/test_ep16_*wave_cpu.py \
  tests/elastic/test_ep16_wave_*.py \
  tests/runtime/test_ep16_wave_*.py
```

测试包括独立归约树参考、完整65536行、原始Dispatch有效前缀提取、实际packed计划的16卡非阻塞调度、10轮双bank复用、跨语言布局和RO尾部SO完成契约。stub只检查CPU语法/API形状，不证明Ascend编译或硬件次序。

后续设备验证必须先完成版本匹配的编译和注册内存smoke，再检查实际Jetty数量、数值、Graph重放和计时。遇到占用只读等待，不发送信号或杀进程。
