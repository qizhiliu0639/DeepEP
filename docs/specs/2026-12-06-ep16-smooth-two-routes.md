# Per-Expert Smooth 两条独立路线

用户已给出两条架构并明确要求先完成两版代码；本规格记录实现所需的布局与调度决定。基于 bb0abb09（parent468f7ad），不改共享 Smooth、FP8、EP32。不发绿区任务；CPU证据不替代CANN/设备证据。范围仍EP16/56AIV/BS32,64,128/H3584/E384/K8，保留24Sender+32Receiver，核配比不与首次架构改动叠加。

## 共用 BF16 wire

8192B=16*(480payload+32epoch)。前7168逻辑字节是BF16，weights32B位于逻辑7168/物理7616，36B头位于逻辑7200/物理7680，尾部其余字节零。完整16片epoch匹配后才接受packet；Scalar头读取和Vector量化各自建立MTE2依赖。8槽复用保护源packet，BF16 FirstHop每token最多一份。
镜像按token编号，容量BS*8192。两个Bank均独立；每次调用仍通过16源count参与继承n+2退休约束。Count512B不扩容，原配对relayTokenMask[96..112)不变。头只含有效专家、上限8项，不依赖到达顺序。

## 路线1：Receiver-resident Smooth + rank dedup BF16

recv物理槽改为(source,token)，16*BS*8192，避免同目标Rank多个expert重复写GM。头字段为count+8个稳定q descriptor（原ZeroDescriptor编码）；每个BF16packet包含本token全部有效目标descriptor，Direct按Rank去重，Relay同样按Rank去重。
Count帧[128..144)新增该目的Rank的token bitmap，空mask照常发布。每个Receiver本地读原8KiB count并算prefix/SmallReceiveTasks384。仅对本核输出范围涉及的source，按目的tokenbitmap扫描16片flags与64B头，将本核范围内descriptor的输出row映射到BF16物理槽；拒重复/缺失映射，再按原有连续输出行处理，专家切换才读smooth。该映射是rank去重所需的显式开销，不伪称目录完全消失。
每核连续行段可能切开专家，因而每卡smooth读取上界为24+31行（非固定24行）；只扫描相关source，绝不将32核重复检查的头与Flag流量算成零。没有核间Barrier。现有ST normal强制每token 8个不同Rank，该输入无rank去重流量收益；去重有效性另以同Rank多expert的CPU用例验证，不改正式normal输入。

## 路线2：Expert-major source/relay + INT8 recv

recv保留Zero紧凑(expert,source,q)*4096，mirror改为BS*8192。独立token owner先发唯一BF16 FirstHop，头count+global expert IDs；不预先分配q，不需要SeedZeroSenderVector。Sender按expert%24独占全局专家：Direct专家本核按token/k顺序扫描原routes，q从0递增，读一次smooth后逐token量化并发INT8。
Relay按同一expert%24规则，使用配对Count里的tokenbitmap等候已发布mirror，读取头并在本核构建仅属于自身的(token,expert)元数据。按expert聚集后读一次smooth，按token升序分配q，量化BF16后转发INT8。元数据最坏BS*K=1024项，显式UB容量，不假设均匀负载。
专家分核会重复读取BF16 token并重复做BF16→FP32，FirstHop owner和专家owner是两个职责；不能同时声称保留每token只转换一次。热expert可能集中到单核，正确性覆盖集中路由，性能与核配比待设备。

## 接口与交付

两个独立分支使用相同公开smooth=[E,H]接口，默认PerExpert分别进入各自route，shared继续原sender量化路径。JIT名字、device入口及缓存source文本分别区分receiver/expert-major。不做未经测量的按BS自动切换。ST仍用原test_ep_low_latency.py与既有clock-align，沿用同一Smooth数值oracle。每版先CPU正确性/包与映射/槽回绕/双Bank/极端路由/旧路径回归及独立审查，再固定pin推送。CANN/JIT和实机待绿区恢复。

## 路线2候选实现与CPU证据（本分支）

PerExpert JIT 名为 `dispatch_smooth_expert_major`，普通及 SK 入口为
`dispatch_smooth_expert_major_jit`；shared 仍生成原 `dispatch_smooth_jit`。
实现为独立 `ubx_dispatch_ep16_smooth_expert_major{,_send}.hpp`，不运行
`SeedZeroSenderVector`。Receiver 将原 Smooth receiver 的 Memory 参数模板化，接受
BF16-mirror bank 布局；接收槽、prefix、输出顺序和短 scale 写法均不变。

FirstHop 的八个8192B槽位于 UB [8192,73728)，独立 IO Finish 消费并释放全部
输出事件后才复用为 poll/目录/INT8包和量化scratch。量化阶段使用：

| 区域 | 起始字节 | 字节数 |
|---|---:|---:|
| route | 0 | 最多4096 |
| relay header临时 | 4096 | 64 |
| relay token bitmap | 6144 | 32 |
| flags poll | 8192 | 1536 |
| relay目录 | 10240 | 4096（1024项） |
| INT8包8槽 | 25600 | 32768 |
| BF16 compact | 58368 | 7680 |
| FP32 token | 66048 | 14336 |
| Smooth row | 80384 | 14336 |
| FP32/INT32 work | 94720 | 14336 |
| FP16 | 109056 | 7168 |
| INT8 | 116224 | 3584 |
| scalar | 119808 | 32 |

总工作区120KiB，epoch另288B。目录项编码`token*384+expert`，按token递增建表，
每个expert遍历目录并按该顺序分配q；目录满时拒绝，未假定负载均匀。每个被使用
的expert在direct阶段或relay阶段各加载一次Smooth行。BF16 token可能被多个
expert owner重复读取/转换，这是本路线的明确成本。

`test_ep16_smooth_expert_major.py`执行真实FirstHop、expert-major source/relay
和IO事件函数，以延迟DMA/量化值模型核对16rank、BS32/64/128、空/invalid/mixed、
全部8条路由集中到同一expert owner的1024任务、两Bank/多个epoch值、完整INT8
hidden与scale/weights/epoch/padding及槽位回绕。串行CPU调度先执行双方真实
FirstHop以满足分布式等待，再执行完整kernel sender；该调度不是设备并发证明。
BF16 wire搬运原语在共用独立CPU测试中验证；本测试对它们使用相同字节协议的
延迟搬运模型。量化数学仍由独立实际helper测试覆盖。尚无CANN编译、设备正确性
或性能数据，不预测收益，也不将ST的distinct-rank路由解释为必然有rank去重收益。
