# pairfold 独立分支入口

父提交为公共底座 `48d955c`。当前分支通过 `deep_ep.ep16_topology_wave` 固定选择 `pairfold`，共用父分支的设备传输、Wave 调度和 Host 校验；没有复制四份并发协议代码。

创建 Runtime 前设置 compact11；再设置 `DEEPEP_UBX_EP16_PAIRFOLD_WAVE=1`。调用 `prepare_dispatch(native, session, stream, handle, gather)` 或 `prepare_metadata(...)`，返回可捕获的 `WaveCombine`。

可配置 `FM_TRANS`、`CLOS_TRANS`、`CLOS_JETTYS`、`WAVE_TOKENS`、`WAVE_STRIDE`。Python关键字选项覆盖这些参数；`fixed_owner=False`仅对4×4改变归约卡选择。reduce8的 `FM_TRANS=mem_ub` 使用MEM原始FM发送和UB直写relay输出。默认容量512。所有rank配置必须相同。

完整用法和限制见 [公共说明](README.md) 与 [验证记录](validation.md)。这不是设备已验证或性能达标的分支。
