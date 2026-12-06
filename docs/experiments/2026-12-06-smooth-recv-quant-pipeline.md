# Compact PerExpert 寄存器量化与接收流水

直接父版 `00c508b0af8eadf915a0bfab2f079c47d905ca83`，不叠 Probe2b、不继承 ON 打点。原 Shared/FP8路径及旧量化 helper 保留。只在 PerExpert compact entry 切换至新Receiver。

前半VF使用目标GenLoadL2一致的BF16 UNPACK_B16和FP32 64lane mask，融合转换/Smooth乘法/absmax，保留FP32 product work；V_S回读max后仍按原顺序Scalar直接算127/max、1/alpha。后半VF依照目标calCount trait做RINT到INT32，使用精确s322floatCastTrait UNKNOWN/SAT/ZEROING/RINT回float，按宏依次乘2^-17、固定half1、2^17，再用ZERO/NO_SAT/ZEROING/RINT转half。Half稀疏布局经过Pack<uint16,uint32>还原原PACK_B32 store+denseHalf load，再TRUNC转INT8并用DIST_PACK_B16按half mask输出；不把近似NO_SAT别名当作同一，也不做默认denseINT8store。

raw双槽使用原FP32缓冲空位；独立MTE2_V与V_MTE2 receipt保护提交/消费/复用。只预取已经ready的小批，保持父版专家/队列划分。q/scale由Vector统一产生，MTE3_V等待后移至front V_S与Scalar除法之后、实际覆盖输出之前；零值分支同样等复用。轮末等raw consumed并MTE2_S、等q consumed并V_S后释放事件；entry尾部MTE3_S保持。Check/Resident/metadata沿父版同步，未混Probe清理。

本地完整CPU回归118 PASS；实际新VF与独立FP32/RINT oracle的6954组合验证INT8/max/product/alpha/dequant位，含全部384专家×3seed、边界长度/tie/zero/negative/subnormal/极有限BF16；故意poison稀疏洞位并验证尾guard，Narrow没有中间UB写回。实际IO/engine另验证18场景的MTE2前缀通知、next load与current消费并行可能、输出等待确在front之后、partial/empty/512任务和全部事件消费释放。独立review无确定阻断；CPU稀疏/API模型不等于目标CCE/硬件舍入/事件/性能证据。

Probe2b已测BS32 Mean25.0577225/P9926.85346/slow25.9797us，当前已测PerExpert最佳开发结果；原166为32.59481625us。Formal00c仅正确性PASS、尚无Mean，所以不能将整个差值归因任何单包。先补唯一00c BS32性能对照，随后本候选新wheel/JIT构建、BS32严格noprof、BS32完整clockgraph profiler。沿原A SDK、seed0/normal/repeats3、200us/100outputs/800tails，不改阈值或输入，不扩shape。目标21us、23us明显回退界限；只有单包收益确认后才考虑与Probe融合，未测提交不叠加。

目标证据：workspace报告`ep16-cann93-dav3510-cast-evidence.md`、固定285行源JSON和green31c73dc5精确symbol；spec记录字段/依赖。新入口JIT名称仍dispatch_smooth_compact_jit/cache dispatch_smooth_compact，必须独立root/cache，源/wheel/installed核对新fused helper/pipelineIO/engine/entry，禁止复用00c/Probe/ON缓存。EP32、旧矩阵和其它主机不启。
