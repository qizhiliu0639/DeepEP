# EP16 Combine 四路径实测对照

全部在90.90.93.81、CANN9.3.0、frozen-A、seed1，采用clock-align graph50轮和Level1纯Combine kernel时长。Dispatch与Combine分开，不相加。各路径在不同运行批次完成，以下是同机同参数的历史对照，不是一次交错运行消融。

## Combine

单位us，最慢卡Mean。

|路径|BS32|BS64|BS128|数值口径|
|---|---:|---:|---:|---|
|Direct|28.19|52.73|94.29|V1，完整FP32有序累加；BS32为entry-read版，64/128为pipeline已验版|
|A4 group4紧致probe/4输出槽|28.74|40.99|67.84|V2，4P分组BF16 partial|
|A6 group4紧致probe/6输出槽|28.57|41.34|67.78|V2|
|B4 同平面优先/4槽|28.45|41.34|68.94|V2|
|B6 同平面优先/6槽|28.48|40.93|69.33|V2|
|C pair2_strict|41.73|68.99|125.24|V2，严格rank^2配对同平面Clos|

C的16rank Mean中位数为40.73/67.99/122.38，最慢rank P99为47.30/72.77/129.27，最后10轮最慢rank Mean为42.12/69.06/125.63。当前C实现不具备性能优势；它包含逐8token控制帧排空、控制轮询和权重读取开销，未做内部打点，因此不能把慢全部归因于xor2链路或否定所有同平面路由实现。

当前结果支持BS32继续保留Direct候选、大BS保留A候选，不修改默认路径。A4/A6 BS128均达到Mean≤69.6us；A4 P99=71.90、A6 P99=73.67，不能声称同阈值尾延迟达标。BS32≤25.9仍未达成；BS64约41us。

## Dispatch D1

|实验|BS32|BS64|BS128|相对同轮control增量|
|---|---:|---:|---:|---|
|A/B批次control|18.67|25.38|44.34|—|
|A metadata|18.88|26.00|45.90|+.21/+.62/+1.56|
|B metadata|19.12|26.08|46.16|+.45/+.70/+1.82|
|C批次control|18.65|25.29|44.33|—|
|C metadata|19.45|27.50|49.06|+.80/+2.21/+4.73|

所有元数据候选均未达成Dispatch零回退；默认D1保留原配置。C尤其需要减少Dispatch规划开销后才有推广讨论价值。

## 正确性与精度边界

A/B全部配置各4smoke+24full exact；C各4smoke+27full、16rank EXACT_PASS，包含无本地行归约、单行原样转发、四partial、混切BS及图回放。所有EXACT_PASS指独立有序BF16 reference，不等价于模型精度通过。

C相对FP32 golden：

|指标|BS32|BS64|BS128|
|---|---:|---:|---:|
|max_abs|.01171875|.01171875|.01171875|
|max_relative_nonzero|.5|.14285714|1.0|
|min_cosine|.99983346|.99996160|.99982014|
|max_normalized_l2|.01884892|.00974047|.01909821|

zero_golden_nonzero_output全为0。用户尚无模型侧精度门限，所有BF16 partial模式保持model_accuracy_status=UNASSESSED。

## 固定产物

C源码11f02495027c860b7e285f0a5dc67717044dad48；wheel SHA256 558c9fc15ca4ba6fe1f55c9ab5d54d425754ed9f510e2e75572ed95726fcbadb。
远端root `/root/deepep-build-validation/ubx-ep16-pair2-strict-11f0249-host81-v1`，run `pair2-strict-gate-1796628341641812296`。receipt.json、combine.json、correctness_full.json及combine-traces保留完整指标与逐rank数据。测试前后16卡健康空闲，未杀占用进程。

A/B源码284c0a08ff194539f30ce58a98011f73f7af12d1；root `/root/deepep-build-validation/ubx-ep16-group4-ab-284c0a0-host81-v1`，run `group4-ab-gate-1796626085131748396`。此前A/B报告在group4-ab工作树docs/reports/2026-12-07-ep16-group4-ab.md。

## 剩余工作

方案对照已获得全部四路径数据，未做默认推广。尚未达标项为BS32目标、Dispatch零回退、BF16模型精度门限。若继续优化C，应先分解控制发布/控制轮询/向量归约/网络等待，避免根据总时长推断物理原因。若优先收口最快候选，可先优化A的Dispatch元数据，并对Direct/A最终选择做同批回归。
