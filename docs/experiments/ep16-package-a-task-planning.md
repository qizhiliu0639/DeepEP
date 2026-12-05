# Package A: Task Planning

直接父版3bcc45d9a1601d7e46a472120f4a5128f084d2b8，保留Relay准备前移；不叠Sender单遍或Flag Hint。
Relay+Hint组合e9a9b4f单批26.655/28.418/27.402µs，三指标未超过Relay单版，故不纳入本共同基线。

## 任务描述与地址规划

原BuildEp16SegmentTasks完成Direct/FirstHop/Relay分类及任务位置压缩后，将各自routes表原位转为32位目标描述。
低4位为目标rank，高28位为接收槽index：((expert%24)*16+source)*bs+globalToken。
发送消费descriptor，只计算bases[descriptor&15]+recv+(uint64_t(descriptor>>4)<<12)。
不新增GM表或UB区，不复制Peer Base表；地址仍完整64位相加，保留bank recv偏移。
这是描述语义压缩：Expert ID被目标rank/slot替代，原表字节数不变，不宣称存储量进一步减小。
原tasks中的位置和首跳标记保留；无需发送阶段再次读取expert或计算除24/模24/乘bs。

source与relay使用不同routes表。source先分类再原位转换；Relay ready分支在Source发送期间先Build分类再原位转换，planned防止后续二次转换。
未Ready或空Source仍原点读取、Build、转换。转换使用寄存器块，不写source tasks、payload或epoch。
8槽、Packet事件、Direct-first顺序、首跳恰好一次、Relay Payload发送顺序、对称堆和EP32不改。
不同时叠加此前无明显收益的Sender单遍候选。

新增Vector循环与一次V_S依赖会增加规划成本；是否净收益须目标CCE/JIT/BS32证据，不能根据源码操作数作结论。
沿用已有CANN9.3/dav3510 MicroAPI的Muls/Shift/Or/Select/Scatter形式与RelayExpertRank计算。

## 验证

- 实际PackEp16SendTargets与RelayExpertRank的寄存器/Mask模型：BS32..256、16source、24segments、多种专家/无效expert、尾块、空segment、前后保护和高地址低字进位，两bank。
- 实际Issue循环使用独立Scalar生成的目标描述，与原Expert参考逐字节、地址、次数、顺序对比；包含纯直发/纯首跳/混合/无效和人工跨8槽任务。
- 实际Source/Relay准备编排、ready/fallback、route读/事件、Receiver及共享布局回归。

CPU模型仅验证算法/调用关系，不替代目标编译或硬件事件/性能证据。
正式测试沿原A SDK、独立wheel/JIT和完整test_ep_low_latency.py clock-align graph BS32，采样无并行构建。
主要性能比较父版3bcc45d：26.53686750/28.07917/27.09124µs。
