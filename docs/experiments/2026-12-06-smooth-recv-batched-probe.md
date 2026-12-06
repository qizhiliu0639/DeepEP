# Compact 跨专家 Probe 候选

直接父版 `00c508b0af8eadf915a0bfab2f079c47d905ca83`，与 Quant/raw 双槽包独立。画像中的每次 Probe 平均2.57task是优化线索，不代表本候选一定减少相同比例的时间。

整核 pending 每轮按8task检测，保留完整16片×8word Epoch匹配，Ready原ID写独立2KiB队列，再按原expert/source/q行序消费；输出row仍range.begin+id。Check入口去掉两个覆盖flag缓冲的全局同步，仍保留末尾V_S；Resident保留旧coeff V_MTE2、新coeff MTE2_V，去Scalar ReadGm等待；core24的prefix/totals只提交两次CopyOut，由既有entry尾MTE3_S确保完成。raw单槽、量化helper及输出Acquire顺序不改。

完整CPU回归116 PASS。实际IO/engine测试包括17行6专家恰3次跨专家Probe、全部128flagword负例、partial/全未就绪后恢复、空/512任务、延期双输出receipt、异步coeff加载与空core24 metadata在entry尾之前仍在途的模型。独立实现后main review未发现确定业务阻断；目标CANN/JIT、硬件可见性和性能尚未验证。

风险：整轮扫描后再消费可能延迟首个输出；跨轮 partial-ready 可能增加coeff重载。只用实际BS32结果决定采用，不把CPU probe次数直接换算性能。新独立wheel/root/JIT，JIT名称仍dispatch_smooth_compact_jit，禁止复用00c/166缓存。设备先strict BS32 noprof，再原alignedgraph profiler BS32；21us目标/23us明显回退界限不变，先回BS32再定扩展。本文不授权恢复任何旧队列或EP32。
