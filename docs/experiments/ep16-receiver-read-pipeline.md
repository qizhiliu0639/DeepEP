# P4-R1：ready Packet 读取流水

直接父版a747f90，不叠发送预取或sender-drain。仅DeepEP EP16关闭身份准备且每组单槽的路径改变：
同一ready批先Acquire/Load全部n条Packet（n<=4），再逐条WaitLoad、输出和Record。
每token仍分别输出Hidden3584B和Scales112B，不合并输出行，不改变目录、flags、pending或计数协议。
开启身份准备或多槽分组的通用分支保持原来的Load/Wait时序；EP32源码不改。

每批4条、8个load channels/slots确保批内不重复使用槽。跨批覆盖继续由原Acquire等待该槽
上次输出的MTE3_MTE2回执，所有已发load-ready在本批结束前消费，才继续下一批采样。
未增加事件编号，最终Finish原样。目标是允许多个MTE2请求先提交，不保证硬件一定重叠或产生收益。

Host模型同时执行串行基准及当前真实接收循环，并使用实际ReceiverDeviceIo方法和延迟DMA模型。
覆盖0/1/3/4/7/8/9/17/127/256任务、全部/部分ready、重扫、槽回绕、反向输出行、Hidden/Scales尾guard、
覆盖UB前旧输出完成、事件编号容量和通知单次消费。生产循环中观察到最多4个pending load-ready；
串行对照为1。模型不代替CCE/JIT或实机。

独立wheel/cache、REF OFF；原test_ep_low_latency.py在.79跑BS32完整correctness+graph clock，
沿a747的参数/affinity与100outputs/800tails口径。设备串行，测量无并行构建。
后续R2 cache及R3 pending各自独立pin，未测优化不预先累加；P0-4不恢复。
