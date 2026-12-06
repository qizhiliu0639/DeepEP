# R2：稳定分桶，减少重复扫描

父版 eac9827，独立候选 `codex/ep16-smooth-expert-buckets`。不覆盖已验证的 R2 产物。本轮继续原 EP16 / BS32,64,128 / H3584 / E384 / K8 / 24 SEND+32 RECV，保留 Shared、FP8 路径。

## 已知证据

旧 R2 的 Expert32 通过目标 JIT、严格 INT8/FP32 位级正确性、3 次变化路由及完整 clock 图验收。Expert64 停在 deadline 检查。保存记录各100×56均完整，模型 validated/resolved/unclamped；BS32 同核 `enter[i+1]-release[i]` 中位数135273..140076 cycles，BS64为265131..266570.5，原间隔中位数200000。BS64从iter1起每轮56核过期。该差值包含 Dispatch 和 graph 调度，不能作为纯 kernel Mean，也不能定量归因各阶段。

源码可以确认：每 Sender 按16个全局专家依次处理，其中10个直连专家各扫描完整 BS×8 路由；Relay 还按16个专家分别扫描同一 flat 目录。本候选减少这两处重复扫描，不据此认定已找到全部耗时根因。

## 唯一机制：稳定分桶

1. Direct 只读一次本核完整路由表，收集匹配 owner 且可直连的 `(token,expert)`。按16个目标 Rank 计数并稳定分桶。
2. Relay 保持原 FirstHop/头读取与目录收集；随后对该目录用相同稳定分桶。
3. 按目标桶顺序处理，`expert=target*24+core`，`q=i-begin`。同一桶内保持原 token/k 顺序，等价原 `q++`，每专家仍只读一次 Smooth 后连续量化。

Direct 全路由读取从10×BS×8降为BS×8（另有本核有效任务的计数/写回）。Relay 从16次全目录筛选改为计数、稳定scatter与逐任务消费。不改 expert%24 的核归属，不混入负载重分配、双buffer、量化或事件优化。

新 metadata：flat[10240,14336)、grouped[14336,18432)、offsets[18432,18500)、cursors[18528,18592)。全部在 BF16 FirstHop 完整 drain 后复用其旧 UB；与 poll、header、bitmap、后续packet及量化区不交叠。容量仍1024项，不假设均匀路由。

BF16 FirstHop、INT8 recv、512B Count、Epoch/双Bank、8槽和量化数值保持。Host ABI 不改；新 entry/cache 为 `dispatch_smooth_expert_bucket_jit` / `dispatch_smooth_expert_bucket`，避免旧 kernel cache 混入。Shared 的生成 source 保持原样。

## 验证及剩余边界

CPU 验证执行实际 sender/relay、槽位延迟DMA、稳定q、整包内容与输出顺序；新helper单测覆盖全部rank/owner、三个BS、1024项、空/无效路由、guard及路由GetValue恰BS×8。数值helper与严格CPU oracle不改。

后续仍用原 SDK、独立 wheel/JIT 和 `test_ep_low_latency.py --dtype bf16 --smooth expert --dispatch-only` 的原 clock 图参数。先Expert32→64→128正确性，首错停；不通过增加lead/interval或降低校准阈值让旧失败改为PASS。Shared/FP8回归与性能逐组接续。本候选尚无目标CANN编译、设备正确性或性能证明。
