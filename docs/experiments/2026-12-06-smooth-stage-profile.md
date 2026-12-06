# 当前 Smooth INT8 打点与输出

独立诊断父版 `00c508b0af8eadf915a0bfab2f079c47d905ca83`，不改其正式 OFF wheel。00c BS32 noprof 已实机通过；本包尚无目标 CANN/设备画像，不预判瓶颈。

本包复用 [56,80,8] reference tensor 和原 launch ABI，新增 EP16SM1 私有 tag、27 个同核边界和32个累计统计槽。业务收尾后一次发布0..127；无逐 Token GM 日志、无业务新增同步。补上原 LL public dispatch 缺失的 attach，确保 profile tensor 进入 native 且沿通信 stream 保活。仅 PerExpert ON 允许；Shared 拒绝。失败前先存原始 raw，防止 parser 异常丢现场。

输出关注：Source 路由/seed/初始化/提交、配对 count 等待、Relay 镜像等待/装载/提交；Receiver count等待/prefix/tasks、首 Ready 前后、Smooth 表读取、BF16转FP32调用、量化调用、输出提交及槽复用；另外列控制帧与epoch包络。统计为调用可观察包络，存在嵌套及异步尾部，不是目标流水独占 busytime。

本地相关回归153 PASS；实际 Sender/Receiver ON/OFF4 PASS、汇总工具9 PASS；实际 Torch数值参考5 PASS。独立 review 未发现业务同步/布局阻断。额外扩大测试105 PASS/1 FAIL：`tests/ubx/test_v2.py::test_pod_path_does_not_enter_rdma_adapter` EventHandle断言在干净父00c单独复现，本包未修改combine/POD；不称全仓全绿。完整entry CANN及真实profile可见性待ON构建/实机验证。

预计 .79 BS32 16rank×3 capture；使用原ST reference流程/warm10/settle100/Exp100/strictoracle/repeats3，clock-align按现有互斥关闭，不新增门控/时钟模型。用`summarize_ep16_smooth_profile.py`导出`cores.csv`、`summary.json`、`summary.md`。先确认48sample/2688core真实齐全再分析；部分结果不能称完成。角色之间只比较本核duration分布，最长localduration不是global最后结束核。无正式Mean/P99；正式性能仍使用独立OFF包+原clock-align graph。

字段和命令见[规格](../specs/2026-12-06-smooth-stage-profile.md)。

首轮 b8c 目标 JIT 拒绝 `profile::kWordsPerCore`：真实 include 顺序先声明 `deep_ep::ubx_ep16::profile`，遮蔽全局 `::profile`。本次仅将两处引用限定全局 namespace，并在 Sender/Receiver ON/OFF 实际模型中先包含真实 `sender_profile.h`。修复前四项均复现相同编译错误，修复后相关51项通过（实际ON/OFF4项、parser32项、汇总9项、接线6项）；不修改阶段/统计/同步/布局或生产00c。首轮raw/parsed均0，旧失败保留。
