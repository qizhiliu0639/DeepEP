# C P1/P2 控制优化结果与收档

`.81` / CANN9.3.0 / seed1 / clock-align graph50轮。源码6ed95cb1acbf4e342bbfabbd8e02d6ca0095242b，wheel SHA256 13e33015971439156832dc63d54985775d1bc2a02cb82e21551e03624b99a687。默认CONTROL_MASK=0，未推广C路径。

## Combine 最慢卡Mean

单位us，Dispatch不相加。

|CONTROL_MASK|BS32|BS64|BS128|
|---|---:|---:|---:|
|0 旧实现|41.94|68.94|125.04|
|1 P1批量发布|41.91|68.65|124.13|
|2 P2控制缓存|39.20|66.09|123.45|
|3 P1+P2|39.28|66.17|123.78|

P2当前三档最好。P1+P2相对control只减少2.66/2.77/1.26us，未达到31–34/57–61/110–115us预估；仍明显慢于A6的28.57/41.34/67.78us。当前C实现收档为已验证但无竞争力的实验路径；这些数据不构成所有rank^2算法的数学性能上限。

P1+P2的16rank Mean中位数38.44/65.20/120.22，最慢rank P9941.59/68.81/125.80，最后10轮最慢rank Mean38.82/65.96/123.84。

## 优化后profiling

最后10轮、diag最慢卡内对应role核心中位数。控制调用与body读取为次数，其余us。时间为嵌套墙钟区间且跨核并行，不相加。

|指标|BS32|BS64|BS128|
|---|---:|---:|---:|
|Publisher发布|6.430|10.386|17.944|
|每publisher帧数|4|8|16|
|Partial总时长|20.401|46.862|101.733|
|Control调用累计|8.954|17.034|29.326|
|Control调用次数|14.65|27.90|44.70|
|Control body读取次数|7|14|27|
|非空Partial任务数|4|7|14|

BS128发布从旧profile的42.557降到17.944us，但没有达到<5us；body读取从50.95降至27次，符合每个候选任务一次成功读取。总Control调用44.7次包含未ready重试，不能要求无条件等于27。查询累计51.563→29.326us。优化已减少目标工作，但这些跨核开销被移除后，kernel端到端没有兑现同等降幅，说明不能把原42.56与51.56简单相加作为可节约时间。更细的Member等待/role结束数据保存在profile.json，不根据本摘要臆测独占链路占比。

本轮配对plain/diag Mean为39.15/41.00、66.26/68.06、123.78/124.58，cycle envelope为39.468/65.932/123.586us。End不含诊断导出。

## 正确性与一次补测

mask3四项smoke及27项全量场景16rank EXACT_PASS，覆盖无本地行、单包转发、混切BS、图回放。四mask benchmark均通过独立有序BF16参考和44800条clock records。模型精度仍UNASSESSED。

首轮mask3 BS64因clock deadline校验失败（Rank2有2744个core records晚入），停止后未把该次BS64/128当有效性能数据。已完成的mask0/1/2及mask3 BS32保留；确认旧worker退出后，仅补mask3 BS64/128及尚未执行的profiling，lead由1s改2s，interval仍1ms。未重建、未重复完整正确性，未杀占卡进程，前后均16卡健康空闲。

## 产物与后续

根 `/root/deepep-build-validation/ubx-ep16-pair2-control-6ed95cb-host81-v1`。

- 首轮 `pair2-control-gate-1796632271373883243` 保存完整正确性、mask0/1/2与mask3 BS32。
- 补测 `pair2-control-resume-1796632983123090712` 保存BS64/128、聚合receipt、profile.json及profile3-traces里的每rank stage-cube.pt、rank-stages.json、Level1 CSV。

Dispatch源码未修改，因此本轮未重复测Dispatch；历史C元数据增量仍为+.80/+2.21/+4.73us，不能宣称C零回退。按用户顺序结束C投入，进入A6 B1的Dispatch消融，再逐项做B2；默认Pair/Direct及A/B候选保留。
