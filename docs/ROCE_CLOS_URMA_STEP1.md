# 原生 PUT1 Combine 接入 Clos URMA：Step 1 核验

日期2026-12-09。状态：Step1核验完成；首版Host/设备接入已实现，CPU四项检查与CANN五个单元、wheel/import已通过；BS256/512设备正确性证据见末尾，尚无新路径时延。
分支codex/ubx-ep16-roce-clos-urma，基于a58af67c438e689ee9de3e3348a3c2e519513834。
目标基准是`.84`全MEM117.4721/216.84745μs，P3不动。

## 基线与出口

测量117/217的Combine源为a58af67，不能用b9eaad1当前同名文件替代；
两者csrc/ubx/kernels有8文件89增222删的差异。需要保留a58的M4/M5/PushMembers。
b9的clockv2/compact11准入可以择需接入，但不能整体覆盖baseline内核。

确有两个SendReturnPacket调用：combine_server_dedup_kernel.h的Direct出口和
combine_server_dedup_partial.h的Partial出口。a58使用SendReturnPacket<SplitLocal>；
LocalOnly=true直接MTE写peerMems，原ReturnBatch在SplitLocal下并未Init/Flush。
因此新adapter必须拦截这个模板分支，并显式初始化独立stage/owner状态，
只改非LocalOnly的RDMA分支不会改变EP16单机路径。

## 包格式与接收安全

H3584 BF16有7168B有效数据；15*(480B数据+32Bflag)=7680B。
最后flag偏移7648。保持M5 Probe/ClearFlags格式可行，要求接收最后flag在SO之前仍为0。
推荐RO发送前7648B（包括前14块flag和最后数据/填充），SO发送末32B的1.0f flag。
禁止RO7680B后再SO覆写末flag：RO可能提前让15个flag全部可见。
SO源从stage末32B读取，保持至owner Quiet；不能借用会被M4/M5覆写的UB标记。

URMA WRITE全部使用公开aclshmemx_udma_qp_put_nbi，不重新引入手写WQE：
payload RO/defer与末flag SO/submit共享state/PE/QP/UB基址/syncID；
小批次聚合需要保证每个packet的SO位于其payload之后，submit必须提供CQE。
后续实测不能假定7–10ns/WQE已在本环境成立。

## 动态slot和容量

原返回地址由(source rank,token,topk)决定，不是固定同位置rank路由。
M4/Direct在生产rank上都可能返回到多个远端source rank。
3*BS*7680的估算没有覆盖所有允许的动态路由，不能作安全容量。
保守无路由Host prepare上界可按world*BS*K槽：BS512最多65536槽，
每槽7680B，即480MiB/bank；32B描述符再需2MiB/bank。
该上界偏保守，后续可用原始Direct/Partial选择规则证明更小上界后收缩，不能靠平均路由缩减。

建议slot=(peer*capacity+token)*K+topk，capacity固定512以支持动态BS；
每slot唯一生产者来自现有Direct/Partial任务分区。Owner从peer远端组序号和
稳定token/topk lane选择，不能假定peer%4相同。
描述符32B候选：remoteOffset64、readyEpoch64、bytes32、peer32、producer32、reserved32。
包槽地址由slot推导，无需在ready描述符里重复存source指针。
生产者先完成UB→stageGM，再写readyEpoch；owner只消费自身lane。
原MTE3_V输出槽退役事件须覆盖本地stage写结束；单贡献保持原raw/packed输出字节。

## 四GiB bank隔离

kEpServerDedupPeerBytes=8GiB，magic选择两段4GiBwindow。
每window末4MiB由runtime保留，不可把新stage直接贴到4GiB末尾。
Combine已有占用上界为2MiB+BS*K*packet+world*BS*K*packet；
BS512/H3584/K8时为512MiB。
限定H3584/K8/E384/capacity512后，Dispatch最大1808MiB。
新增payload实际从每window的3GiB开始，后续依次是480MiB包槽、
2MiB描述符、14MiB生产者队列和控制区，结束位置低于末尾4MiB runtime保留区。
必须同时检查原PUT1 Dispatch布局上界与session尾部RDMA/flags区，
不能只用Combine上界证明无交叠；baseline Dispatch现有布局校验需要扩展到新保留区。
magic只有bank位，不是单调epoch。LocalReady/producerDone还需要独立单调launch epoch，
不得用0/1 bank值与旧ready记录比较来假装无界Graph重放安全。

## 核映射建议与M5边界

首版建议21FM+6Clos owner+29M4/M5共56核，但属于新的任务分区。
原baseline EpCombineRecvCoreCount(56)=28、senders28、FM21；
原7个Clos Direct sender中也有M5参与者，M5总participants为35。
不能把28改29却不更新M5 participant公式，否则可能漏token或重复归约。
保持M5类/算术/Probe/ClearFlags不动的含义是复用实现，
调用处participant/participants及输出槽事件继承仍需按新角色统一更新。

初版先让6owner专职发送，不增加发送后加入M5的角色切换；
29计算核分配全部M4与M5任务，原Direct出口仍由原sender或重新分配的生产者执行，
两处生产者均遵守同一slot唯一写入规则。FM21核只保留原组内MTE工作。
这将改变Direct生产与M5负载，不能承诺零性能代价或直接继承117μs。

## Owner退出与复用

Owner不能仅凭“当前没有ready”退出；需要全部相关生产者的Done(epoch)。
Done要在最后stage payload/ready写完成后发布；空任务生产者也发布Done。
Owner扫描ready与producerDone交替推进，所有已生产包发出后Quiet自身SQ。
producerDone不能错误地要求M5先结束才允许owner发送未就绪包。

本地stage跨launch复用：本rank全部owner Quiet后，下一本地kernel顺序保护源；
但远端final inbox旧flag清理/消费与下一次同bank写之间仍需跨rank安全证明。
magic轮换+本地ClearFlags不自动保证远端rank推进一致。
首版建议延续已验收的bank级Credit，LocalConsumerDone覆盖生产者/owner/M5，
owner入口等复用Credit，core0收齐后发15peerCredit并排空；运行中仍无Wave join。
若目标要求完全无尾部Credit，需独立证明baseline启动协议已覆盖该依赖，
不得在实现中悄悄删去或用CPU barrier代替。

## Session/Dispatch准入

a58无P3 Wave/compact11接口，需要单独接入稀疏QP配置和physical inspection。
b9中low_latency.cpp的Wavehandle拒绝是handle格式防混用，不是通用compact11禁令。
require_legacy_ht实际位于旧HT dispatch/combine/notify路径；LL需要单独显式mode。
建议Session构造时选择原生PUT1+clos_urma实验mode，不能复用Wavehandle或改变默认路径。
零Host route prepare可实现为直接消费现有动态PUT1metadata；
Session初始化时的固定workspace/inspection/通信准备仍必要，且须在Graph capture外。
必须确认ll_rdma/backend参数不会把FM误切到RoCE或让旧56QP发送路径残留。

6活跃SQ以所有实际peer、qp、SQ/CQ地址检查OneOwner；allocated可能仍为11。
物理上只活跃6个不等于只分配6个。现有Wave检查器需要角色映射，不能原样套core0..5。

## Step2前收口

采用：a58内核底座；RO7648+SO32；保守slot上界；明确bank尾保留；
M5算法不改但调用分区更新；独立producerDone与launch epoch；bank Credit保留。
不做：Host路由prepare、Wave计划、重写M4/M5算术、延迟Doorbell、跳过Quiet。
之后CPU契约需验证slot唯一写入/覆盖界限、owner完成、包末flag发布顺序、
新旧核分区所有token覆盖、稀疏动态路由、跨rank迟到与多轮bank复用。
再进行CANN编译、`.84`16rank EXACT_PASS/InspectJettys/无中间rankbarrier连续signed重放，
通过后测BS256/512 kernel-only，同机复用原baseline和P3，目标收益不作保证。

## 首版接入与验证状态

显式开关`DEEPEP_UBX_ROCE_CLOS_URMA=1`，配合原`DEEPEP_LL_BACKEND=rdma`。
Session使用MTE+UDMA、8个逻辑QP和稀疏mask；不切换PUT1 Dispatch或启用旧HT路径。
Graph外调用`low_latency_clos_urma_inspect`后才允许实验Combine；要求6个活跃物理SQ/CQ、
全部逻辑peer映射满足One-Owner，分配物理Jetty不超过11。

核映射为0–20原FM、21–26 URMA owner、27跨组Direct生产与M5、28–55原M4与M5。
M4仍28参与者，M5改为29参与者；M5类及数学实现不变。
所有新URMA写均为公开SDK显式QP RO/defer+SO/submit，不手写SQ或延迟Doorbell。
每owner归属于三个远端组中的一个lane；同lane动态peer共享一个物理SQ，由同一核串行写入。

CPU布局、核覆盖与API形状检查不能替代CANN编译和16-rank精确验收。
新路径尚无性能数据，不将117/217μs直接当成新路径成绩，也不承诺一定快于Wave。

## c10a407 设备验收记录

`.84` BS256/512各16rank精确校验通过，各连续6次正负Graph重放通过；
物理检查均分配11、活跃6。BS256外层监控因计数初始化异常退出，
随后只读确认原进程退出且16份正确性文件齐全；该次没有完整进程归属采样，
不宣称全程独占。BS512单独补跑exit0，5次进程采样无未归类/无法识别设备。

按用户约束，Graph仅执行check-only，禁止Graph与profiler组合。
后续时延仅在独立`--eager-profile`进程中采集，完全不构造Graph；
baseline与Clos实验使用相同wheel、相同harness和时钟门禁，仅切换显式实验开关。
历史117/217μs为旧Graph采集口径，不能直接替代新的eager同机对照。
