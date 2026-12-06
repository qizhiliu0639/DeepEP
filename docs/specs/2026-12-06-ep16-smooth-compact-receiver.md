# Per-Expert：紧凑 BF16 收端驻留量化

用户已明确要求优先实现“紧凑槽收端量化＋双输出槽”，由8c1e35f独立分叉，不叠239分桶。当前239的Expert32/64原200us图通过，128 deadline失败；3.5us每次header成本和新路线性能目标均不是实测结论。本规格按用户方案落实现有API的布局、所有权和调度细节。

范围：EP16/56AIV/24Sender+32Receiver/BS32,64,128/H3584/E384/K8/M<=256。外部BF16+FP32 Smooth[E,H]、INT8+[R,1] scale、稳定expert/source/token行序不变；Shared、FP8沿原路径。不测EP32，不扩大BS256，不改clock参数。

## 紧凑数据面与原Zero控制

recv=(expert_local,source,q)*8192，容量384*BS*8192；mirror=BS*8192；两个Bank均独立，小于4GiB/Bank。继续16×(480payload+32epoch)，BF16前7168逻辑字节、weights32B、头物理7680。Sender仍按24个token段分工，读一份BF16到UB，Direct对每个expert紧凑槽写8KiB，不再Rank去重；两跳仍每token最多一份FirstHop，头带原stable-q descriptor。Relay只等本核token段的mirror，按descriptor将同包写至各expert紧凑槽。
Count恢复ProduceZeroCounts<false>/RelayZeroCounts，512B帧仅24个uint32 count与原paired bitmap；无目标Rank token mask、无Receiver头扫描。全部16源Count参与，继承n+2 Bank退休约束；Epoch耗尽拒绝，不增GlobalReady/核间Barrier。

## Receiver按expert驻留，8task完整16片探测

每核读8KiB count，SmallCountPrefix384与SmallReceiveTasks384直接生成本核<=512个compact slot。按连续expert段处理，每专家段加载一次Smooth；同expert内保留未ready任务的小表，8task批量采样各16片flags，全128word/task均匹配才读payload。探测返回两个uint64，每task占16bit；第16片任一word不符必须拒绝。不得沿用8片/每task8bit的旧ready判定。
此处不保证一两轮即ready，也不保证全卡恰24次Smooth读取（32核分段最多55个专家段）。输出行由原range.begin+task索引决定，ready顺序不能改变行序。

## 双输出槽与工作区

Receiver workspace96KiB+epoch288B。snapshot0..8192；prefix8192；tasks9728；pending11776/next13824；flags15872(4096B)；epoch mask19968(128B)；matchWords20096(512B)；readyBits20608(32B)；control20640(1536B)；totals22208(192B)；raw24576(7680B)；fp3232768(14336B)；coeff47104；work61440；half75776；q[2]82944/86528(3584B各)；reduceScalar90112(32B)；scale[2]90144/90176(32B各)。静态验证所有区间与epoch边界。
q/scale槽分别由本槽MTE3_S receipt保护。Acquire只在复用该槽时Wait本槽并以S_V连接到新Vector覆盖；另一个槽可继续输出。量化absmax reduceScalar独立于两个输出scale槽，避免下一token reduction覆盖旧DMA的scale。每次发布以V_MTE3+S_MTE3保护q/scale，Record在两次CopyOut后Set本槽receipt，轮末消费两槽并释放事件，再epoch.Join。没有每token的全局Sync<MTE3_S>，不混raw/coeff双缓冲或其它机制。

## 验证与交付

CPU实际sender/relay与96KiB UB/slot事件模型、完整receiver流水、8task×16片partial ready/最后一片坏word/short batch、稳定输出/两槽延期DMA、reduceScalar与scale隔离、empty/invalid/集中>64rows/8槽回绕/多Epoch-Bank、普通/SK JIT独立名字与Shared不变；量化数学和原FP8回归沿已有测试。代码review后固定pin，绿区独立wheel/JIT，先Expert32原图/200us/strict oracle，逐绿接64/128、Shared32/FP8回归，后测perf。CPU模型与旧版结果不能替代新CANN/设备证明。
