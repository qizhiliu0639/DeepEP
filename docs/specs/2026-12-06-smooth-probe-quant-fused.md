# Probe + Quant 纯融合候选

用户已明确批准先纯融合、后按结果考虑16/40核配比。直接父Probe2b5499497f761d3100d1f9f0c5eeb1298e591635；从独立已测Quant a7289bacddb5ce9acd1056c1ba04a9a5b79e07dd引入同版量化/双raw/Vector输出实现，不继承ON画像，不动数值或barrier微优化，不开16/40。

同口径单批BS32：00c29.3289725/32.17776/31.44906us；Probe25.0577225/26.85346/25.97970；Quant28.1608225/30.81610/30.01504。三版正确性/原clock通过，不代表收益可相加或稳定独立贡献。新包目标21us，23us仍为明显劣化界限。

保留Probe整核pending每轮8task检查完整16片×8word→stable readyQueue22400..24448；保留Check无入口VMTE2/SMTE2但末VS仍在，Resident VMTE2+CopyInGm+MTE2V，Core24 V_MTE3+S_MTE3后两CopyOut且prefix/totals不可复用，空任务仍依赖原entry epochCopy后的MTE3S最终完成。

融合engine在readyQueue内按同专家连续段分组，仅段首在loading==0时Resident并保持resident缓存。段内1-ahead SubmitRaw/Consume：两raw范围24576/32768各7680B，独立MTE2V ready/VMTE2 consumed；不得把下一expert的预取跨coeff切换边界。最后一包必须Consume，使每段/每pass结束loading==0，consumed与outputs可继续在途。FetchEventID与AllocEventID本身不是必然冲突；本方案用明确的无在途raw边界简化coeff生命周期，且allocator应选择未占用ID。

两输出q/scale均Vector写，复用MTE3V等在front VS及Scalar直接两次division后、任何q/scale覆盖前，零值分支同等保护。量化helper与a728逐字节一致：精确SAT s322float trait、2^-17/1/2^17、half sparse归一/PACK_B16、前后PIPE_V全部保留。Finish消费raw通知并MTE2S、output通知并VS后释放；entry尾MTE3S不变。

CPU验证必须覆盖real融合engine+IO、跨expert多ready段/段长1与长段、每段边界loading0、partial/整轮未就绪/empty/512、双Bank/连续调用、raw预取/消费前缀、Vector qscale延期DMA、空core24 metadata在entry尾才完成及outputrow稳定；保留a728实际数学6954组。比对融合helper与a728 hash一致，避免首次融合混入barrier/三乘删除。

review和CPU后推固定pin，.79独立OFF wheel/root/JIT，原A SDK/原ST BF16expert BS32 seed0normal/H3584K8E384M256/repeats3/严格INT8+scale bits，先noprof原200usclock100outputs→perf800tails，单组回报与Probe25.0577同机比，不自动扩shape/回归/EP32/其它主机/旧队列。核配比16/40仅融合结果落位后按用户条件另立项，需BS32/64评估，不在本包中实施。
