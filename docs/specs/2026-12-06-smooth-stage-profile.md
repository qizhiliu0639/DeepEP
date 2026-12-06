# Compact Smooth 阶段画像

独立诊断父00c508b，正式生产包不改。复用REFERENCE_PROFILE原[56,80,8]int64缓冲/launch ABI，原路attach→native传指针，独立Smooth format/tag分流，不将旧schema4阶段当Smooth解析。仅PerExpert，Shared参考打点继续拒绝。无新同步/逐Token GM日志；Clock点和累计Scalar计数会扰动，输出同核ticks/assumed1GHz换算，不能拼跨核globalcriticalpath或把内部span当aligned Mean。

字段协议 v1，tag=0x45503136534d31，word127。每core仍stride640words。points0..26，validmask w105，32个统计word32..63，metadata96rank/97core/98world/99cores/100bs/101schema=1/102mode=1/104complete=1/106role(0sender,1receiver-producer24..39,2receiver-relay40..45,3receiver-only46..55)。其它word0，128..639不写。Finish收尾一次写0..127，并沿原dcci_cachelines(lastbyte1023)+DDR DSB发布，无每token GM。

Point顺序0Entry,1EpochReady,2RoleBegin,3RouteLoaded,4SourceSeeded,5SlotsInitialized,6SourceBegin,7SourceEnd,8RelayCountBegin,9RelayCountEnd,10RelayBegin,11RelayEnd,12SenderDrainEnd,13ControlBegin,14ControlEnd,15CountsWaitBegin,16CountsWaitEnd,17PrefixEnd,18TasksEnd,19RecvBegin,20FirstReady,21RecvEnd,22RecvDrainEnd,23RoleEnd,24EpochJoinBegin,25EpochJoinEnd,26BusinessEnd。RoleBegin在epoch后。Entry在RotateMagic前。BusinessEnd在原epochGM发布和MTE3_S/Release之后、profile导出前。FirstReady零任务允许缺失，其它角色规定的点必须有；sender不要求receiver点，onlyreceiver不要求control点。

统计word32+index：0SourceStageTicks,1SourceLoadWaitTicks,2SourceIssueTicks,3SourceReuseTicks,4RelayMirrorWaitTicks,5RelayLoadTicks,6RelayIssueTicks,7SenderDrainTicks,8ProbeTicks,9PrepareTicks,10QuantTicks,11OutputIssueTicks,12ReceiverReuseTicks,13ReceiverLoadTicks,14ResidentTicks,15SourceTokens,16DirectCalls,17FirstHopCalls,18RelayTokens,19RelayCalls,20ProbeCalls,21ProbeTasks,22ReadyTasks,23ResidentLoads,24OutputRows,25SourceInputBytes,26SourceOutputBytes,27RelayOutputBytes,28ReceiverInputBytes,29ReceiverOutputBytes,30InitSlots,31Reserved。Byte口径SourceInput=7168+32/loadedToken，sourceOutput/relayOutput=8192/copy，ReceiverInput=7680/load，ReceiverOutput=3584+4/row；不是全kernel所有MTE流量，不计route/count/flagpoll/epoch/header诊断发布。Calls只统计实际数据面submit，不据issue时钟称DMA busytime。

接线：Profile对象在entry传Sender/Receiver可选pointer，默认nullptr让OFF和现有CPU路径不变；ON但profile_outnullptr无clock/计数。只对轻量阶段与累计block读clock，无每Token事件/参数GM。receiver IO Check返回Ready后首次Mark20；Output拆PrepareToken/Quantize/两次CopyOut累计；Resident/Load/Acquire累计；Sender Stage含规划和submit，loadWait/issue/drain另分，区间可能嵌套不能相加。Reuse计数包括Acquire空检查，含slot实际等的包络，统计名说明不冒称全为等待。

Python new parser严格shape/56cores/16rank/metadata/tag/required/单调（按真实执行链）/角色/row计数与byte关系，空任务保留null首ready；ReferenceTrace.complete/save tag分流，legacy不改。原buffer attach必须真实launch1、retained stream，native仅ON允许Smooth PerExpert profile。ST允许bf16 expert llref但沿用clockalign冲突限制，不改clock模型；输出完整raw、percore阶段/计数、角色汇总，能按localduration列最长核但不能比较跨rank绝对时钟。诊断构建必须独立ONwheel/JIT。先BS32三个captures，严格数值检查，原始错误raw在parse前保存供定位；无额外设备重试。

口径补充：SourceReuseTicks 名称沿字段表，实际为该 Sender 所有 Acquire 调用累计，含 Source/Relay/Finish；与 SourceStageTicks、SenderDrainTicks 嵌套。PrepareTicks/QuantTicks/OutputIssueTicks 是各函数 Scalar 可观察包络，Quantize 尾 Vector Cast 可能在后续 V_MTE3 内等待，不能解释成三段独占硬件忙时。SourceSeeded 是 Seed 规划提交边界，未新增 Scalar 等 Vector 完成；此前后向量依赖保持原代码。ProbeCalls 为 Check 批数，ProbeTasks 为实际 flag DMA 采样任务数，不是 probe 的16片数。


## 导出步骤

在 .79 独立 ON wheel/JIT 使用原 ST 的 BF16 expert/BS32/seed0/normal/strict oracle/repeats3参数，`--ll-reference-profile --ll-timer-iters 3 --skip-perf-test`，移除 clock-align 参数，保留原 warmup10/settle100/Exp100；无额外 Host gate/对齐协议。全部 16rank 正确性与新tag/parser验收后，用：

```sh
python tests/elastic/summarize_ep16_smooth_profile.py --root /absolute/output/case_00000/normal/ll_reference_profile/dispatch --output-dir /absolute/new-summary
```

`cores.csv` 展示各核阶段和计数；`summary.json`/`summary.md` 汇总角色和最长 local-duration 核分布。捕获预期16rank×3=48个完整sample，但工具会报告实际观察数量，不能以部分输出冒称48完成。原raw与捕获配置必须保留，尤其parse前的sample_N.raw.json。正式00c普通OFF包和clock-aligned性能队列不被本诊断修改；画像不能替代原正式Mean。
