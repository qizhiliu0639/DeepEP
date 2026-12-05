# EP16 3bcc counts 诊断

本诊断基于生产提交 `3bcc45d9a1601d7e46a472120f4a5128f084d2b8`，保持 Direct-first 融合发送、提前 relay 规划、事件与输出协议。仅用于解释阶段分布，不能将诊断 wheel 的时延视为正式性能。

构建完整 wheel 时启用 `DEEPEP_LL_REFERENCE_PROFILE=ON`，运行时设置 `DEEPEP_EP16_RECEIVER_DIAGNOSTIC=counts`（默认同 counts）。`timed` 被拒绝；正常 wheel 不读取这个模式变量。不得启用 graph/stream clock alignment：现有测试脚本明确禁止其与 reference profiling 共用。本诊断不修改该限制，不提供跨核时钟对齐。

记录保持 `[56,80,8]` uint64 ABI，DeviceProfile::Finish 仍仅发布 words 0..127。独立 tag 为 `0x45503136524334`，解析 format 为 `ep16-fused-early-counts-v4`。words 8..23 为接收计数，24..39 为首 ready 前后扫描和槽调用计数（时间字段恒零），40..45 为融合 source、relay compute、一次 probe 的边界，46 为 probe 结果（0=无 source 回退，1=未命中回退，2=提前命中），96..127 为原32个阶段点。无逐 token Clock 或循环内 GM 日志；probe 最多每核一次。计数和边界 Clock 本身仍有扰动。

接收核的 `ReadLocalRoute`（含 route flag wait）发生在 `ReceiveDenseSource::PlanBegin` **之前**。`cores[].receiver_partition` 以本核 `run_end-run_begin` 为分母，报告互不重叠的 route wait、route read 除 wait、planning、首 ready 前/后 poll-load-output、drain、epoch join 和剩余时间。空任务首 ready 缺失，前/后值为 null，由 `empty_receive` 记录空循环包络。LL counts 位于 planning 内，不可重复相加。self-source 两个 wait 点为0合法。

`cores[].business_elapsed_ticks` 是本核 run begin 到 sender/receiver drain end（epoch join 前）的差值。`longest_local_business_duration` 仅按角色找最长本核 duration；它不是全局最后完成时间。`global_last_finish=null` 并附 missing reason，因为没有可信跨核共享计数域或校准证据。既有 records 中的嵌套阶段不能相加；probe 和 early-hit 路由/规划包含在 source 包络内。Scalar issue 边界不等于 DMA 完成，事件计数不证明实际 stall。

设备 runner 应在同步后先落 raw，再解析，使用不同的 raw 和 report 文件：

```python
trace.complete(raw_path=absolute_raw_path, metadata=run_metadata)
trace.save(absolute_report_path, metadata=run_metadata)
```

若使用自动 complete 的 `capture(...)`，传 `raw_path=...` 和 `metadata=...`；若 prepared/defer_complete，则同步后显式调用上例。原有无参数 complete/save 保持兼容，但诊断 runner 必须传 raw_path，以保证异常时仍保存原始数据。文件以独占创建方式写入，不覆盖历史捕获。解析缺点错误包含 rank/core/point，early-hit 与 fallback 使用独立顺序校验；v1/v2/v3 保留原严格解析。

CPU 回归执行实际 StageTrace、Finish、receiver 循环/IO 事件及 attach→native 方法；它们不能证明 CANN 编译、设备事件语义、实际时钟频率或运行时性能。必须由目标环境完成编译、正确性和诊断捕获验证。
