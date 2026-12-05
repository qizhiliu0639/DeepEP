# C-1：干净的 Receiver Payload 流水

直接parent 3bcc45d9a1601d7e46a472120f4a5128f084d2b8。不继承Package A/B，不叠Hint、Pending修改或Fragment增量状态。
仅对PrepareIdentity=false且slotsPerGroup=1的LL路径，在已完整Ready的小批内将执行改为：
首项Load→WaitLoad(current)→Acquire/Load(next ready)→OutputDense(current)→Record(current)。
下一轮只消费next已存在的load通知；最后一项不再预取。8槽/通道、原事件、Flag 8-block DMA、Pending两表和同步不改。
预取最多一个下一项，不跨Flag检查小批，不预读尚未Ready的Payload；generic identity/grouped路径保持原顺序。

实际循环CPU模型覆盖BS32/64/128/256、empty/1/2/3/4/7/8/9/17/33任务、部分Ready多轮、两epoch、反序输出行。
模型延迟Load至WaitLoad才完成、Hidden/Scales两次输出延迟至Acquire/Finish才完成，验证覆盖保护、通知一次消费及Flag检查前无未消费预取。
另复用实际IO/事件、sender/route和共享布局检查。CPU不替代CCE/JIT/硬件异步与性能。
设备优先级在3bcc新P0之后；独立wheel/JIT、原A SDK和原ST完整clock-align graph BS32，无并行构建，主对照3bcc45d。
