# S2b Owner 独立候选

直接父版：`3bcc45d9a1601d7e46a472120f4a5128f084d2b8`。本分支实现旧 S2b，独立于新的 512 B Count / 32 核均分方案。

- Source 提前生成稳定 q 和 8 项 descriptor，保持 Direct-first、单次 FirstHop 和 8 槽事件。
- 16 个 lower 核发送 96 B count body，完成后发布 32 B epoch；跨 AB 经 pair 转发。独立 32 B bitmap body + 32 B epoch，零 bitmap 也发布。
- 24 个 expert owner 先发布 total，再独立计算 prefix；三个 owner 分块输出 int64 totals，不再经过 Core40 GlobalReady。
- Receiver 保留 source/half 分工，以 12 段隐式任务替代 route/directory；支持重复 Expert，槽容量为 8×BS，BS128 recv 预留 1.5 GiB。对外输出容量不扩大。
- EP32 源码与路径不改，原外部分离 hidden/scales/counts ABI 保持；不宣称新增 combine metadata 支持。

CPU 验证命令：

```
python -m pytest -q tests/elastic/test_ep16_s2b_control.py tests/elastic/test_ep16_s2b_sender.py tests/elastic/test_ep16_s2b_receiver.py tests/elastic/test_ep16_s2b_layout.py tests/elastic/test_ubx_ep16.py tests/elastic/test_ubx_dispatch_layout.py
```

15 PASS。测试执行实际生产 sender、count 调度和 receiver planner/scheduler，覆盖 BS32/64/128、全部 source/24 worker、重复/热点/空/invalid、反序 owner 启动、部分 ready、8 槽延期搬出及回绕、行覆盖和 host guard。Histogram 与 DMA/Event 端点在 CPU 中模拟，不是 CANN 编译或硬件可见性证明。已完成 root 与交叉审查，未发现确定阻断项。

首版新增成本：每 sender 对本段之前的路由作一次 Scalar seed；首次 packet Vector 清零后 V_S，Scalar 头通过 S_MTE3 发布；Relay batch=1，MTE2_S 后读头。它们不被记作原先已有成本，性能收益须实测。每核原 epoch 到 UINT_MAX 后拒绝继续，需结束 session 并初始化新存储，不允许静默 ABA。

实机要求：仅 .79，冻结原 A SDK，独立 wheel/JIT/output。REF OFF，原 test_ep_low_latency.py clock-align graph，BS32→64→128；首次编译或正确性失败先保存首错。采样不并行构建。此文写入时无目标编译或设备结果。
