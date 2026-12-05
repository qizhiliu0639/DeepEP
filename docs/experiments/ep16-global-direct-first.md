# 实验B：全部Direct优先

直接父版586caf8，保留8槽Packet cache、完整Acquire/TokenLoaded/WaitLoad/Record及Relay规划后置。
仅交换两个source阶段调用，执行全部Direct→全部FirstHop→Relay。
本实验没有a747的逐Token融合，不把基于不同父版的收益直接相加。

实际issue loop按Direct→FirstHop执行无cache/cache对照，覆盖16rank、BS32/64/128/256、
纯direct/纯relay/混合/invalid、超过8槽淘汰；核对Packet字节、目标写次数和通知消费。
编排模型执行真实SendEp16Mem并检查阶段顺序。11项Host检查及独立审查通过，仍待CCE/设备验证。

.79独立build/wheel/cache，原ST BS32完整graph clock，沿a747/A参数与affinity，
先原clock drift模型校准，再将统一reference target映射为各rank local deadline，由既有graph wait放行。
保留100outputs/800tails、正确性及clock全部验收；不能只以Host gate代替设备clock。
先测B再测C，采样无并行build。比较586的父版收益，同时与a747/A列最终时延；不自动合入。
