# S2a：EP16 启动与规划链瘦身

直接父版3bcc45d9a1601d7e46a472120f4a5128f084d2b8。仅.79，正式测量BS32与BS128，不继承Hint/A/B/Pending/C1/Route。原A SDK、对称堆、独立输入/输出Tensor ABI和EP32原路径不改。

## 同包四项

1. 本地发布由lower core24+rank完成，paired发布由lower core24+(rank^2)完成。各核从自己的input构造独立UB route image，只写一个destination，沿原body+8word epoch flags和自身MTE3_S排空。Sender/upper/core40无新发布职责。两核会各读一次input，不宣称减少总MTE2流量。
2. core40 PublishDenseGroup的prefixes以WritePlanPart异步提交；PublishDenseOutput生成bases后提交，FinishPlanWrites一次MTE3_S。prefix UB在此之前不覆盖；GlobalReady沿原函数在body全部完成后发布并排空，随后才EmitLlCounts。descriptor在本adapter只置llCountsPending，没有实际DMA，不计作省掉一笔写。
3. ReadDensePlan将两个128B表读合为ReadPlanPair：一次S_MTE2、两次CopyInGm、一次MTE2_S，再检查capacity与消费Scalar值。失败容量路径会多读已分配的prefix表，但仍不写rows；两读目标UB不重叠。
4. lower仍执行CollectSourceMatches，保留原完整match编码、稳定Squeeze及目录输入；不执行Histogram。它等待本source upper count-ready，再读取现有128B counts到layout.work，供原BuildDenseDirectory使用。upper原CountSource<true>/count发布保持。Lower增加小表读取与等待，可能抵消去重收益，必须测量。

不删除必要matches/count依赖，不新增count交换ABI/GM表/全局barrier。两route writer均在任何route/count等待前完成本目的地发布；upper count生成不依赖lower directory。

## CPU验证与限制

- 真实PublishLocalRoute + Run发布块：16rank/56core/两bank，验证两lower writer唯一、sender/upper不写、完整route和epoch、独立UB复用。
- 真实CollectSourceMatches的寄存器模型：BS32/64/128、16rank、empty/dense/sparse/invalid，稳定match序列与Histogram计数参考一致，不写count scratch。
- 真实PrepareDenseCount与BuildDenseDirectory：Upper先发布计数，Lower仅读、无Histogram；核全部lower目录行、source/topk、空与非均匀计数、多epoch。
- 真实PublishDenseGroup/Output/ReadDensePlan及实际ReadPlanPair/WritePlanPart/FinishPlanWrites：延迟DMA模型保证统一drain后GlobalReady才可见、LL转换顺序、容量不足不写rows、双读一次同步及UB guard。
- 原sender/route probe/early relay、receiver IO、共享layout及LL count发布回归。

这些CPU模型不替代目标CCE/JIT、真实跨核epoch可见性或性能；不宣称预期1–2.5µs一定实现。

## 设备门控

.79沿原test_ep_low_latency.py REF OFF/clock-align graph，10warm/100iters/50tail、4windows/20s gap/64samples/2s lead/200us interval/Exp100/1replay；100outputs/800tails与全部clock检查，采样不并行build。
先BS32，再BS128。主要对照fresh3bcc：BS32 26.47334625/27.87118/26.96304µs；BS128 64.60077500/67.19112/66.15140µs。
BS32明确改善且BS128不回退才保留B1；指标分化不自动宣称收益。编译/正确性/clock失败停止后续。B1未形成前S2b只设计，不在未测提交上叠改。
