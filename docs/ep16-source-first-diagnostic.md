# 586 source-first内部画像

生产父固定为`586caf8b9489ecf016ad2ac47fca6abad120d7a4`。此独立诊断迁移P2a档1/档2，
保留586的source packet cache、source提前发送、payload MTE2_MTE3依赖及无identity计算路径。
不修改正式包；目前只完成CPU验证，未派设备。用于后续比较P2a与586的实际任务、pre/post-ready
采样及pending重扫分布，不能从已有单批生产时延推断因果。

## 固定边界

所有点来自本核Scalar Clock；issue结束表示指令提交，不表示DMA完成。

|阶段|真实调用边界|record word|
|---|---|---|
|source_planning|PrepareEp16Source内ReadGm源route及BuildEp16SegmentTasks<false>|102..103（原点）|
|source_issue|BeginTokens之后，FirstHop→Direct两次IssueEp16MemTasks外层|40..41（新点）|
|first_hop_issue / direct_issue|上述两个实际调用各自外层|122..125（原点）|
|relay_planning_including_route|source_issue后PrepareEp16Relay整个调用|104..105（原点）|
|route_flag_wait|ReadEp16RelaySegment内原WaitLocalRoute外层|120..121（原点）|
|route_read_including_wait|ReadEp16RelaySegment内wait、route复制和原MTE2_S汇合|100..101（原点）|
|relay_plan_compute|route read结束之后BuildEp16SegmentTasks<true>外层|42..43（新点）|
|relay_issue|PrepareEp16Relay之后IssueEp16MemTasks<Relay>外层，含其逐token mirror等待|126..127（原点）|
|sender_drain|原FinishTokenLoads/FinishTokenWrites|106..107（原点）|

source_issue包含Acquire/输入读取或cache命中通知、WaitLoad、目标地址计算、CopyOut和Record，
不包含BeginTokens与relay规划。relay_plan_compute包含原Vector规划及其原同步，未新增drain。
嵌套区间不能相加；source issue和relay planning的先后是586业务顺序，不沿用旧Prepare假设。

## receiver两档

沿用[档1字段](ep16-receiver-counts.md)word8..23与[档2字段](ep16-receiver-envelopes.md)word24..39。
pre/post在CheckReceiverTasks返回后、首次ready Mark之前分类；首次命中仍pre。
Acquire、WaitLoad、OutputDense的次数/ticks与flag采样次数/量保留。
实际生产586的同步解释如下，替代旧P2a文档的相应路径描述：

- flag采样保留独立MTE2_V及V_S；CheckReceiverTasks包络含原V_S返回等待。
- Acquire原pending分支发MTE3_MTE2 Wait，由MTE2流水消费；空Acquire不称等待。
- payload WaitLoad发MTE2_MTE3 Wait，由MTE3流水消费。
- OutputDense仅包原hidden/scales双CopyOut循环；不调用BeginOutput/V_MTE3，无identity Vector计算。
- Record、Finish及所有原业务IO/事件不变。上述Scalar包络不等于目标流水实际stall或DMA完成，
  小ticks不能排除下游长等待。

`DEEPEP_LL_REFERENCE_PROFILE=ON`私有包中，`DEEPEP_EP16_RECEIVER_DIAGNOSTIC=counts`不增加
逐调用Clock；`timed`对flag/Acquire/WaitLoad/OutputDense各读两次Clock。两模式均保留原32阶段，
sender另增加4次固定Clock。模式flag进入JIT身份，后续分别使用独立cache和输出。
计数本身也有Scalar/寄存器扰动，timed可能改变ready分布；归一化ticks/task不是纯per-token成本。

## v3身份与容量

counts tag=`0x45503136524333`，timed tag=`0x45503136525433`；format=`ep16-source-first-envelopes-v3`，
schema3、production_parent586。原native schema4及[56,80,8]不变。新增word40..43只写sender点，
receiver保持0；word4..7 traffic、8..39 receiver、96..127原点保留。Finish仍发布0..127，末字节1023，
无逐token GM日志，无新增业务同步，不覆盖64..95的Finish send字段或128后的packet区。

独立parser验证所有核统一tag、原计数/包络不变量和新的sender顺序；公开P0/v1/v2 parser拒绝v3。
ReferenceTrace先分流v3，再保留全部历史parser。空输出的归一化分母仍为None。

## CPU及设备边界

本次聚焦回归56 PASS，`git diff --check`通过。未运行CCE/设备。

CPU测试覆盖实际Source/Relay/Send编排及source/relay空任务、BS32..256、活packet保护、共享IO/cache；
真实IO方法的MTE2_MTE3通知、8ID上限、0/1/7/8/9/17任务及slot复用；counts/timed调用、Clock次数、
逐字节输出、parser拒错/reference保存及实际DeviceProfile::Finish发布范围。
这些证据不证明CCE编译、实际DMA并行或硬件边界。当前不新启动设备。

后续获准并完成只读review后，才独立ON build/JIT，counts正确性/不变量先通过再timed，
各16rank×3capture，核对已有同输入route hash；与P2a530/589及TileXR12288 tasks逐核比较。
首个编译、正确性或不变量异常停止，不作为正式性能复测。对称堆及路由复制保留，IPC暂停、guard后置。

## v3 selfsource路由兼容修复

586沿用P2b的selfsource路由直读：receiver source为`(core-24)%16`，当source==rank，
ReadLocalRoute直接CopyRouteIn，不执行WaitLocalRoute。因此core`24+rank`和`40+rank`的
route_flag_wait_begin/end必须全0，不能制造假wait；其他54核仍必须具备完整两点。
仅v3私有解析链启用该约束，公开P0/v1/v2仍按历史P2a严格要求wait，不放宽旧协议。
缺点/假点错误带rank、core及具体point名称。route_read边界仍要求，合法selfsource不导出wait时长。

原CPU fixture曾为所有receiver填入wait点，漏掉真实selfsource缺点；现按所有16rank构造合法raw，
并拒绝selfsource假wait、其余核缺任一点或缺整对wait。聚焦回归99 PASS、diff-check通过。
这一源码缺陷与de508设备日志`Missing required EP16 stage point`一致，但失败raw未落盘，
不宣称已由该次raw确认具体缺点。没有重跑counts/timed，也不将修复称为设备画像通过。
本修复不增加失败raw保存接口；其证据落盘若需要，另行review，不修改正式586/19包。
