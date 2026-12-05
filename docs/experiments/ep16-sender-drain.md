# P4：删除独立发送端 MTE2 Scalar Drain

直接父版 a747f90，不叠加1e7af44预取。只删除SendEp16Mem末尾FinishTokenLoads调用，保留全部FinishTokenWrites。

每个payload的MTE2读取通过loadReady接到MTE3输出；每个输出通过Record产生槽复用回执。
FinishTokenWrites先在MTE2消费全部pending回执，再Set/Wait复用loadReady[0]接回MTE3，
最后MTE3_S接回Scalar。该完整链仍覆盖此前MTE2指令，包括零任务情况。
source/relay routes和flag polling各自的原同步保留；epoch Begin/Join及事件释放不改。
不更改EP32、对称堆、路由复制或kernel启动ABI。

Host新增延迟双队列模型直接执行实际sender Begin/Acquire/TokenLoaded/WaitLoad/Record/FinishTokenWrites方法，
覆盖0/1/7/8/9/17/256任务，验证两次输出的数据、槽回绕、通知成对消费及无依赖环。
模型不证明设备事件行为或时延收益，也不将结论自动推广到未合入预取路径。

独立构建/JIT后用原test_ep_low_latency.py跑BS32完整正确性及graph clock，对照a747。
P0-4保持取消；结果单批报告，不自动宣称稳定收益。
