# URMA/MTE 拓扑基准实机验证

原始分支 `codex/ubx-ep16-urma-topology-bench` / `9ab4f3b` 保留。本验证分支仅改新增基准文件和其 Native 绑定，不修改现有 Dispatch/Combine 内核、Runtime 配置或 RDMA QP 协议。

## 与原框架的差异

- 逻辑 QP lane 仍为1/2路字节切分；实际 UDMA QP index 使用 owner core（最大29，低于Runtime的32 QP）。发包前只读检查 SQ/CQ 的 state/buffer，跨 owner 别名直接拒绝。相同 owner 的错峰 peer 可以共享物理队列。私有地址不进入结果报告。
- core0 先等入站SO，再等所有本地活跃owner完成Quiet/MTE后发布的CoreDone，最后记录周期。周期频率使用仓内Native公布的GetSystemCycle 1GHz频率定义，不用含首次JIT编译的Event反推频率。Event另列为Host launch envelope，不当作纯设备计时。
- 每case计时前后校验带rank/offset信息的完整payload和接收槽guard；未完成数据检查不输出性能成功。该校验在全部stream/Runtime barrier后进行，证明最终数据正确，不声称独立证明仅观察SO即可立即读取payload。
- T2/T3是有两跳依赖的流量模型，第二跳读独立源区且不做归约；不等于真实Combine算子，不据此直接宣布生产切换阈值。
- T2/T3 override也受4MiB Hop2槽限制。报告逐case保存raw rank周期、Event与已完成结果，失败保留先前证据。

## CPU与实机分界

12项本地检查通过（5.72秒），包括真实Host buffer准备/检查、错误字节与越界guard检测、QP ownership、owner completion、runner失败存档。独立审查未发现阻断问题。SDK内部队列映射、UDMA接口编译与设备可见性仍需实机验证，不因CPU stub编译通过而认定设备通过。

只在 `.81 / CANN9.3.0 / frozen-A` 测试。先只读确认16卡健康空闲，禁止kill/发信号，禁止切到.188。

1. 构建独立wheel并CPU import；保留SHA256和精确源码revision。
2. pilot：12模式、BS32、URMA/MTE、QP1、chunk32、warmup1/iters3。每case先metadata/payload检查，失败即停，不自动重跑。
3. pilot全部通过后运行原T0–T3主矩阵：12模式×BS32/64/128/256/512×两transport，QP1，chunk32，warmup10/iters50。每case单独检查设备空闲并保存结果；剩余case失败不重放完成case。
4. QP2、大页与bytes_override扫频只在主矩阵结果支持时另行安排，不能混入QP1主表。

主表记录cycle全rank slowMean/median/P99/spread和流量字节；不把缺少数值归约的T2/T3称为模型精度或完整Combine验收。源码Runtime保持exclusive SDK UDMA，显式DEEPEP_LL_BACKEND=mte，避免和生产DeepEP-owned RDMA QP混用。
