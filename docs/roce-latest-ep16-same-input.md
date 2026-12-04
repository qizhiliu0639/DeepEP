# roce-support最新版EP16同输入能力预检

原版身份：SilentEmotion/DeepEP `feat/roce-support`，固定
`2cc9e6f9269a38a510eec3a398047d87522ea140`（Record successful BS32 EP32 UBX dispatch validation）。
不要误用fork同名旧pin730b452，也不混入EP16优化分支。
本独立分支只增加tests/docs，不修改kernel、native admission或正式测试入口。

## 结论与实际调用路径

原 `tests/elastic/test_ep_low_latency.py` 接受16rank，Python `_low_latency_plan`
允许world16并调用native `low_latency_layout`。后者只检查通用capacity/shape/core布局，
没有RDMA backend拓扑门槛，因此它返回布局不代表RDMA可执行。

实际 `csrc/ops/low_latency.cpp:346` 的 `dispatch_low_latency` 在
`pin_session_cores(session)` 之后、解析native tensor dict和JIT/dispatch launch之前检查：
`session.ll_rdma() && !deep_ep::ubx::Supported(world,cores,b,h,k,e,fp8)`。
`deep_ep/include/deep_ep/layout/ep/ubx_dispatch.hpp:19` 明确只允许32rank、56AIV、
BS32/64/128、H3584/K8/E384/FP8。本任务16rank会抛出 `std::invalid_argument`：

> UBX RDMA Dispatch requires EP32, 56 AIV, uniform BS32/64/128, hidden=3584, topk=8, experts=384 and FP8 input; other configurations are not yet ported

RDMA设备入口也直接调用EP32的ubx_dispatch::Run，没有2×8P EP16分支。
不尝试16rank初始化/集体调用去重现已证明的Host拒绝，以免初始化/通信副作用。
不切到generic MTE或补kernel支持冒充原最新版对照。

## 可重复的CPU admission证据

`python3 tests/hardware/roce_ep16_admission.py [--dataset /absolute/logical-inputs]`

脚本抽取并编译原Host admission块，链接原生产Supported头，以16rank/BS32/56AIV执行该原块，
捕获上述异常；32rank同shape正对照必须通过。它不是installed-wheel pybind调用，
没有调用Session初始化、Torch/NPU API或设备，不把CPU PASS标为设备正确性。
输出原Host源、Supported头、admission块SHA，明确native_binding_invoked=false、
correctness未运行、performance=null。

可选dataset使用已有native输入manifest，严格复算rank→tensor词典序→shape/dtype→bytes的
framed logical hash。固定期望：
`53c4d760eeed2dcb56bbc94748707b0907dd353539cf262bc428dabc82460de9`。
输入为16rank×BS32、int32 indices、FP8 hidden、int32 scales、float32 weights。
这里不会注入任何kernel，因为Host admission已拒绝请求；hash一致不变成设备运行证明。

因此该原版的EP16 RDMA correctness/clock/Mean/P99/最慢rank均缺失，具体阻塞是
上述Host显式EP32限制。后续如要EP32对照，需另行授权不同shape/topology/input，不在此任务中替代。
