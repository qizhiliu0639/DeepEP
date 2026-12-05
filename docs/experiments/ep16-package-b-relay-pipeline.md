# Package B: Relay Pipeline

直接父版Package A 585644ad54ddf374e7170cff74f15390d31c33ad（再上层3bcc45d）。
不叠Flag Hint。Package A目标编译/正确性通过后才安排本候选设备验证；父版失败则停止设备链。

Relay任务在本核按Token建立组边界（每segment至多11Token）。每轮仅探测未完成组，完整8片当轮epoch Ready的组优先，最多选8组。
扫描完成后，依次对现有槽Acquire、4096B CopyIn、TokenLoaded；随后按已选顺序WaitLoad、发出该Token全部target、Record。
本批所有load通知均消费后才进入下一批Flag探测，避免Flag的MTE2_V同步排空批中预取。
Token之间可按Ready改变发送顺序；同一Token的目标集合、Packet内容、epoch及唯一输出不改。

8槽数量、原MTE2_MTE3与MTE3_MTE2通知及收尾函数保持，不申请第9个同方向事件，不新增全局同步或GM日志。
分组与ready列表是有限本核Scalar数组，不新增UB allocation或ABI。source发送/relay路线准备沿父版，EP32不改。
首批加载不等待整个segment Ready；未Ready组下轮继续检查。只在完整epoch匹配后读取body，不提前消费部分flag。

这里的批量提交是最多8个独立CopyIn先入队、再输出，未合并为一条跨Token DataCopy，也未宣称减少实际DMA调用次数。
新增逐组Flag probe与Scalar分组成本可能抵消流水收益，CCE资源/寄存器溢出及性能需实测。
BS32每sender仅1或2source Token，Relay预取窗口有限，不预设收益。

## CPU证据

实际调度函数配合延迟DMA、槽复用和一次性load通知模型，覆盖BS32/64/128/256、16rank、24segment；
all-ready、首Token延迟、sparse、empty、8槽回绕、11Token分多批、每目标唯一输出及完整Packet对照。
断言probe时不存在未消费load通知、每批并发不超过8、ready-before-read、前段workspace未变、无漏Set/Wait。
复用A实际地址规划/64位进位、source与earlyRelay准备、route事件和receiver/layout回归。
CPU模型不替代CCE/JIT、硬件流水与资源行为；正式测量沿原A SDK和原ST完整clock-align graph BS32，无并行构建。
主要性能比较父版Package A，并列3bcc45d，不能将两个包单批差值叠加当稳定贡献。
