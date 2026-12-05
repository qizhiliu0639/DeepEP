# EP16 Sender 单遍提交

直接父版为 A b1d6ceb；不叠Relay准备前移、下一Token预取、Cache Hint或地址表改动。
SourceFused原先先遍历当前Token所有任务提交Direct，再从tokenBegin重新扫描寻找首跳标志。
本候选在第一次遍历遇到标志时设置本地bool needsFirstHop，Direct提交完成后按bool提交一次首跳，删除第二次查找。

保持同Token Direct在前、FirstHop在后；纯首跳Token仍恰好一次首跳，纯直发无首跳，空任务不加载Packet。
不改8槽/Acquire/TokenLoaded/WaitLoad/Record、Packet格式、Relay发送、路由和EP32路径。
BuildAbPositions仍保证每Token首跳标志最多一个；即使输入有多个标志，发送也保持原版最多一次的行为。

复用真实IssueEp16MemTasks的CPU模型：BS32/64/128/256、16source rank、各24segment及人工large segment跨8槽；
Direct-only/Relay-only/mixed/invalid任务，输出字节与次数、Direct-first顺序、每Token单加载/Record、原分阶段路径兼容。
CPU模型不证明目标编译指令减少，也不替代CANN/JIT或硬件正确性。

正式比较用原A SDK和完整test_ep_low_latency.py clock-align graph BS32，报告三指标及身份；不根据源码改动量预设收益。
