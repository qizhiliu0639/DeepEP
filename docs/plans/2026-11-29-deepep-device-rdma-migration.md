# DeepEP 设备侧 RDMA / SGL 与 UBX Dispatch 迁移计划

日期：2026-11-29。版本：V3，结合 Choasp eec8f333 与后续评审更新。状态：迁移计划已刷新；Choasp 已有代码与本产品线已完成验证分别记录，尚未执行本次产品接入。

## 目标与范围

SHMEM 保留 Host 初始化、建链、QP/CQ/MR 创建、对称堆和生命周期管理。DeepEP 仓库复用并适配 Choasp 已有的 HNS_1825 设备侧 RDMA 接口，负责 WQE 编码、发布、Doorbell、CQ 回收和完成状态。先验证连续源 WRITE，再补齐 SGL 验证，最后接入产品接口下的 EP32 Dual Landing UBX Dispatch-only。

新路径不通过包装 aclshmemx_roce_qp_put_nbi/quiet 实现发送和完成等待。不引入 TileXR Host Runtime，不修改原产品默认 Dispatch/Combine，不扩展 EP64。既有 P3 Local SEND/Relay 优化保持暂停；本计划不自动恢复它。

## 基线与证据

- 产品基线：433ecd2a25a34c82fd4f77668c4f722dace03cfe。
- 初始 UBX：fa10cd2 Python / 09d9943a native；产品输出 oracle 已通过。
- P1：4cc3c0e2395e8955c17d26bd85c5bb6c23d1bd4f，分布式 Count / Vector Prefix。BS32、BS31 完整 oracle 通过。
- P2：f9771b49b594058dc7bc813cfba16405629f1ac8，批量 Flag 检查、去 Flag 搬入、连续 Hidden Copyout。BS32/H3584、BS31/H3584、BS32/H4096 均通过32 rank完整 oracle；每配置每 rank 4轮变路由加恢复原路由，共160份输出。BS32性能Mean/P95为284.13/293.50 us，max-rank-tail-mean为284.39 us。
- 历史 BS32 Mean/P95（us）：产品39.80/51.43；初始UBX1419.54/1428.58；P1实测321.72/331.48；P2实测284.13/293.50。相同产品 profiler 统计方法，但属于各自独立运行。
- P2性能证据：两端 /root/deepep-test-validation/productp2-perf-f9771b4-e5053082-bs32；每rank100有效样本，取末50，共1600样本。clock-align关闭，未报告跨rank逐轮最大值。
- SHMEM源码基线：b41a8fa560b03ddfd9001052cd6002c6a28de809。实际安装SDK必须逐端核验，不以gitlink替代二进制/头文件身份。
- SGL参考：TileXR双落点本地固定源码f8ef0e5fa7850c74fa206a7a3e531d1451743a0c的 dispatch/dispatch-release/include/ubx/compact_wqe.h、register_wqe.h，以及发布目录锁定的运行库0797410。此处提取数据面协议，不迁移该版本的路由拓扑改动。
- Choasp 最新已审查提交：eec8f3339a85aba2f4004ac31aafc0bdc7144321，分支 feat/ubx-ep32-native-dispatch。迁移锁定此 SHA，不随远端 HEAD 自动变化。其 compact encoder 与上述4/8 SGE版本不同，不能混用布局常量或性能报告。

产品代码入口：deep_ep/include/deep_ep/comm/transport.hpp、csrc/runtime/session.cpp、csrc/kernels/ep/dispatch_ubx.hpp、deep_ep/include/deep_ep/impls/ep/ubx/dispatch.hpp、tests/elastic/test_ep_low_latency.py。

SHMEM审查入口（相对其源码根）：src/device/gm2gm/engine/shmemi_device_rdma.h、shmem_device_rdma.hpp，以及同目录rdma_backends/rdma_device_backend_hns_1825.hpp。

## Choasp 已有能力与复用边界

固定源码：https://github.com/Choasp/DeepEP/tree/eec8f3339a85aba2f4004ac31aafc0bdc7144321 。

| 文件/模块 | 已有实现 | 本次处理 |
|---|---|---|
| deep_ep/include/deep_ep/comm/rdma_wire.hpp | 单源/SGL编码、变长WQE、批量发布、SQ/WR/CQ分离计数、Pending映射、CQ解析 | 直接移入并审核，保留来源与许可证；按实际SDK差异修改 |
| deep_ep/include/deep_ep/comm/rdma.hpp | SHMEM内部QP/MR绑定、Device IO、Doorbell、post_send/post_send_sgl/poll_completion/quiet | 作为产品设备接口基础，不重复实现 |
| experiments/ubx_dispatch/tests/test_shmem_rdma.cpp | CPU NIC模型、混合WQE、回绕边界、错误完成等 | 保留并补齐8 SGE及产品契约测试 |
| experiments/ubx_dispatch/tests/hardware/rdma_hardware.cpp | SHMEM创建资源的两卡探针；1/4 SGE、32次WRITE、跨launch状态 | 改造成产品可复现的独立探针，补齐8 SGE和持续回绕 |
| experiments/ubx_dispatch/include/ubx/deepep_rdma.h | EP32适配层、Vector编码后PostPrepared、新完成接口 | 参考编码/提交衔接；去除对native DeviceView和资源布局的依赖 |
| native Host资源及独立round barrier | EP32仍通过native Runtime创建QP/MR，并有独立native同步路径 | 不移入产品；使用Session与产品Bank生命周期 |

证据分级：本次在精确 eec8f333 源码上使用 g++ -std=c++14 -Wall -Wextra -Werror -UNDEBUG 编译运行 test_shmem_rdma，退出码均为0。该结果仅证明CPU模型测试通过。两卡探针代码存在不等于已取得实机通过回执。仓库 VALIDATION.md 的 EP32 记录对应较早的6863d3b，不能用作最新Device API实机验收。

## 阶段及验证顺序

编号对照：P4（旧R0）、P5（旧R1）、P6（旧R2）、P7（旧D0）、P8（旧R3）、P9（旧R4）。原P1/P2为已验证算子优化，原P3保持暂停。历史提交、文件名、设备task/run ID不改名、不重跑；编号用于工作包标识，P7可提前准备，设备验证仍串行。

| 阶段 | 工作 | 进入下一阶段的条件 |
|---|---|---|
| P4 | 固定Choasp代码、实际SDK资源契约和QP预算 | 字段、地址、队列所有权明确 |
| P5 | 移入已有接口，先验证单SGE | 两卡逐字节、连续运行及回绕通过 |
| P6 | 按实际QP能力验证SGL与批量完成 | 必测1 SGE，支持时必测4 SGE；8 SGE独立扩展，明确未支持范围 |
| P7（R3前） | P2同核阶段计时，建立接口替换前对照 | 完整oracle、计时开销对照、阶段区间及未插桩BS32性能 |
| P8 | 新接口接入P2，暂不改变Wire格式 | EP32 BS32完整oracle及同口径性能 |
| P9 | 接入Dispatch SGL与紧凑远端格式 | 数据前后一致、真实WR减少、报告BS32效果 |
| 后续优化评估 | 根据结果决定后续算子流水优化 | 单独确定优先级；原P3仍暂停 |

P4→P5→P6→P8→R4顺序执行；D0须在R3前完成，可在底层验证等待期间准备代码，设备测试仍串行。不以80 us或其他未证实的性能阈值阻断R3。P5/R2是底层微基准阶段，不伪造EP32性能结果；从R3开始，每个改变算子行为的阶段都运行EP32 BS32。保持P2分支和产物作为回退对照，新接入使用从f9771b49创建的独立工作分支，禁止混入旧native或SHMEM扩展试验。

## 接口及所有权约定

优先保留 Choasp 的 deep_ep/include/deep_ep/comm/rdma.hpp、rdma_wire.hpp 及 deep_ep::rdma 命名，使用 bind_queue、post_send、post_send_sgl、post_send_batch、poll_completion、quiet。产品 Transport Adapter 按邻近代码风格提供薄封装，不为改名复制第二套实现。下文PostWrite/Commit等表示语义，不要求新增同名API。

- Init绑定TransportView、peer、qp、持久队列状态及独占UB scratch。
- PostWrite登记连续源WRITE；PostWriteSgl登记多源拼接到连续远端目标的WRITE。源仅来自确认已注册的区域，第一版使用堆内偏移，lkey由上下文取得。
- Choasp post_send/post_send_sgl当前直接发布，post_send_batch负责批量发布；不假定它们仅登记未提交请求。R1先逐条提交，R2验证多WR一次提交；若另加延迟Commit，必须独立定义和验证其状态机。
- PollCompletion返回当前完成进度、not-ready或明确错误；Quiet等待调用时此前提交的目标完成，；未发布请求不计入完成目标。
- 返回的完成标识必须能够区分WR序号和SQ WQEBB结束位置，不能用CQ Consumer冒充已完成SQ位置。
- 每个peer/QP只有一个Device owner。Choasp SHMEM绑定保留QP0给SDK控制，QP1及以上交给新接口；Quiet后也不能交回旧接口。必须检查产品当前AIV→QP映射及56 QP上限，不能简单将56个AIV全部加1。按实际跨机Payload、RouteSync和ACK并发worker建立映射，核验最大索引和资源预算；不改变全局AIV配置来掩盖QP不足。
- 生产者、消费者、CQ owner、WR映射在Session中持久保存。新旧实现切换使用新Session；QP一旦出现错误不重新当作干净队列运行。
- Payload、RouteSync、ACK全部纳入新接口的QP所有权；原产品基线使用独立Session。
- Completion证明源数据可复用，不证明远端消费者结束；Bank消费确认与RDMA完成是不同协议。
- 远端地址计算沿用实际注册MR映射，保留产品heap内偏移；不得把已经转换的peer VA再次当成本地对称指针进行转换。

## P4：固定资源与协议契约

目标：确认可以复用哪些资源以及每个字段的硬件语义，避免用源码假设替代实际SDK行为。

工作：先核对Choasp新接口与产品Session的资源契约，特别是SGID显式输入、QP0保留、Pending容量、持久状态内存和不可变MR描述符的装载。核对每端工作SDK的头文件、构建宏、二进制身份；核实aclshmemi_qp_info_fetch、SQ/CQ结构、mem_ptr表、Doorbell模式及字段、CQE owner/type/counter/syndrome、缓存刷新和事件顺序；对照TileXR的WR与WQEBB计数。核实SQ/CQ深度、回绕发布规则；明确实际QP创建请求及返回的 max_send_sge（例如qp_init_attr.cap.max_send_sge或该SDK等价字段），保留两端证据。设备理论能力、API默认参数和实际QP能力不能互相替代。无法读取该值时记录未确认，禁止按猜测启动多SGE测试。

产物：固定版本的字段/状态映射、资源所有权和地址转换说明。保留已有CPU wire/ledger原型作为参考，但不得当作设备验证已完成，也不得修改其所在旧工作树的暂存文件。

验收：新接口每个资源字段均能追溯到实际工作SDK；未确认的Doorbell和回绕规则列为阻塞项，不能靠猜测开始大规模Dispatch实验。

## P5：复用已有接口，验证连续源发送和完成管理

依赖R0。修改范围为新设备通信模块、必要的Session状态分配、独立测试入口；不接入UBX业务路径。

移入Choasp两个RDMA头及必要测试，使用其SHMEM绑定入口而非native Queue归一化入口。单SGE WRITE从SHMEM获取SQ/CQ/MR，复用已有编码、WQE可见性、Doorbell、CQ解析、tail更新、背压、PollCompletion和Quiet。第一版每条请求产生完成记录，避免同时引入选择性完成复杂度。保留timeout/error CQE原始信息，不再只得到共享trap地址。

验证：

1. CPU编码/状态测试及CANN离线编译。
2. 两台server各一卡，先官方工作基线对照，再新接口逐字节测试；相同已注册内存和通信量。
3. 多条异步请求后一次Quiet、空Quiet、连续轮次、1/2/4/8 QP配置及两个Peer映射按资源条件递进。
4. 实际累计发送覆盖SQ/CQ环回绕，并单独覆盖16-bit完成计数回绕。错误不能释放未完成源缓冲。

验收：远端数据、目标完成序号和源缓冲复用均正确；成功路径不依赖旧SHMEM公开Put/Quiet。CPU模型通过不能替代实机。

## P6：补齐多SGE和批量提交验证

依赖R1。扩展同一接口，不引入第二套队列所有者。

审核并复用已有SGL、变长WQE、WR到SQ结束位置映射、SQ与CQ容量检查；按实际QP能力补齐混合WRITE与产品资源约束。1 SGE及批量完成必测；确认max_send_sge>=4后4 SGE必测，>=8后可单独验证8 SGE。8 SGE未支持不阻断已通过的1/4 SGE路径进入R3，但必须记录限制，不能宣称完整SGL验收。若仅支持1 SGE，R3仍可验证连续源路径，R4多SGE路径保持未实现/未验证。API声明支持最多16 SGE不等于实际QP已按该能力创建，应以实际能力为准。先每WR完成，再验证批量Commit和尾WR signaled回收。4/8 SGE参考格式占2/3个64B WQEBB，不能仍按head++或CQE数释放SQ。物理回绕需要经过协议核实和设备验证，不允许直接复制参考实现的“拒绝回绕”限制。

源SGL先使用同一注册堆中的离散区；Key不由调用者随意传入。普通Tensor直接发送需要独立的MR注册能力证据，当前不承诺零拷贝。

验证：实际支持的离散源拼接、SGE数混合、不同长度、MT1/MT2、跨SQ物理边界、CQ owner变化、容量背压、只等待批尾、错误CQE以及长期多轮。统计WR数、WQEBB数、Doorbell数，确认单条多SGE WRITE没有被拆成多条WRITE。

验收：数据与连续源参考一致；计数和生命周期正确。再比较逐条和批量发布成本，不把合包/有效字节数差异当作接口收益。

## P7：提前建立P2阶段耗时对照

以P2已验证逻辑为对照，添加默认关闭的同核诊断打点；不修改任务规划、通信或Bank协议。范围为UBX Kernel、JIT配置及结果解析。profile参数当前未使用，先核查产品分配容量与ABI，再定义独立的每核记录，不能直接覆盖既有profile布局。影响编译的开关进入JIT cache key。

至少记录WaitReusable、PrepareOwnRoute、源Count发布/Prefix等待、Relay/Recv、FinishRank（join与ACK分开），并区分各角色及核复用前后阶段。每段使用同一核的起止计数；只在最终写出记录，不在热路径打印或额外同步。缺席阶段明确标记，不记成零耗时通过。并行核区间不能相加成Kernel总耗时，也不能跨核直接相减推断依赖时长。

验收：EP32 BS32/M128相同输入/路由与完整六项oracle；比较插桩开/关Kernel duration，报告观测开销。常规性能仍取关闭插桩的数据。结果用于定位下一项优化，不能用P2与产品的总差值断言各阶段微秒占比。独立提交观测代码，R3保留同一观测方式以比较接口替换前后。

源码已确认的候选包括每核ACK遍历、单核轮末ACK、源元数据逐Token同步、按expert拆分Receiver、容量尺寸Route和Relay逐片检查；优先级由阶段数据决定。不会自动恢复原P3、合并Receiver目录、改Route格式或删除同步。

## P8：接入当前产品UBX，先固定Wire格式

依赖R2已支持路径及D0对照；以P2已验证快照为产品契约参考，在独立分支实施。接入对象是EP32 Dual Landing Dispatch-only，含Remote SEND、Local SEND、Relay、Receiver、RouteSync、Count/Prefix和产品输出，不是Combine、默认产品Dispatch或独立AOT程序。

先保持现有512B分片Wire和固定槽位，用新PostWrite/Quiet替换所有跨机Payload、RouteSync、ACK。MTE及原产品Tensor接口不变，所有相关QP完整归属新数据面。此阶段证明的是新通信栈接入，不宣称已取得SGL零拷贝收益。

验收：新Session/独立JIT cache，EP32 BS32/M128 E384 K8 H3584 FP8 int32 scale Sync0 MT2双复用routed，四轮变路由加恢复原路由，32rank完整六项oracle；覆盖关闭复用/MT1与多轮Bank复用。测同口径BS32性能，保留独立回退点。

## P9：启用Dispatch SGL及紧凑远端格式

依赖R3。范围为Remote Sender、Remote Layout、Relay解包和对应Ready协议；Local Recv格式及产品输出保持原契约。

先明确最终字节布局与Token合包方式，再选择encoder。首先比较同一注册区中的连续Staging单SGE与字段连续布局4 SGE；仅在实际QP支持且有收益依据时启用单Token4 SGE、双Token8 SGE布局，传输Hidden、padded Scale、Weights、Flag；不能直接把Choasp现有双Token4 SGE encoder当作同一协议。若采用其字段连续存放的4 SGE方案，必须给出等价Payload证明、源区布局及搬运成本，并同步修改Relay地址/包尾重建。原始Tensor先按字段搬到产品已注册源区，并明确统计这次准备开销；不把其称为Tensor零拷贝。可复用的源区覆盖各Peer读取生命周期，不能按每次Put后立即覆盖。

紧凑远端槽按参数推导，基准配置为3776B/Token；旧4096B分片协议与紧凑格式不得混用。Relay转换为产品机内分片Payload。单独核实包尾Flag可见性：测试通过不能代替协议保证；若缺少保证，需要明确有序的完成/发布机制，并报告其通信和等待成本，不能悄悄改为尾Flag单独判定。

验收：连续/非连续Token、双落点重复发送、两个来源隔离、奇数包尾、真实Route的Full Send过滤、不同Hidden及BS/M；全部输出oracle正确。统计真实WR/Bytes/Doorbell、输入准备、提交、完成等待成本；分别报告端到端与通信阶段收益；其他阶段占主导不能当作SGL无效的证据。只有在相同任务和完成语义下确认准备/提交成本抵消收益，才选择保留R3路径，不强行宣布优化成功。

## 后续优化评估：按证据决定算子流水优化

不自动恢复旧P3。使用D0提前取得的同核阶段耗时，决定Route/源元数据准备、规划/Prefix、搬运/Copyout和轮末ACK的优化顺序。未做跨设备绝对时钟同步时，只比较同核区间/独立Kernel duration，不把不同核时间戳直接相减为因果链。

恢复优化时，Count和命中任务目录应按完整数据流设计，避免再次扫描Route；核复用与UB/Event生命周期一并保留。同步优化前明确生产者/消费者，不删除Bank安全依赖。是否恢复及优先顺序依据前述阶段数据与用户方向。保留当前ACK；4-bank本身不能证明远端消费者完成。任何删除ACK的方案必须先给出覆盖零命中、慢Rank、不同BS与核复用的轮次上界及源/目标缓冲生命周期证明，再做多轮验证。当前FinishRank遍历32个rank，只有16个走跨机RDMA，不能称为32个跨机发送。

## 统一验收及交付

每阶段独立提交和精确SHA验证；记录Choasp来源SHA及本阶段修改差异，保留版权/许可证。设备测试串行，不与性能采样同时进行高负载构建。发生真实首错停止后续配置，保留两端日志、SDK/产物身份和原始错误，不reset或盲目重跑。

微基准先验证通信语义，随后才运行EP32。Dispatch性能沿用产品test_ep_low_latency.py：warmup10、100次采样、每rank末50次Kernel duration，32rank共1600样本，报告Mean/P95/max-rank-tail-mean；clock-align关闭。有效Payload、路由、M、dtype、计时和profiling配置必须一致。后续可以追加同输入/路由的clock-align graph实验，但先独立验证校准正确性；与关闭校准数据分表报告，不把QP0隔离当作校准已通过，不设60 us触发门槛。接口阶段不承诺每步一定加速，但必须报告阶段代价；不能未经验证宣称消除全部差距或优于产品基线。

本计划保留在docs/plans，随第一阶段实现提交；不为计划单独创建实现完成声明。P1/P2已发布分支及设备产物保持原样可追溯。
