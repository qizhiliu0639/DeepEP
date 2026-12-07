# C pair2_strict profiling 实测

`.81`、CANN9.3.0、seed1、clock-align graph50轮，GetSystemCycle取最后10轮。源码ca1d9ca7d3e8e05d74b5063d1f6c369d9b0da4be；只加打点，C控制/数据逻辑不变。每个plain/diag及三BS均通过有序BF16参考与44800条clock records，测试前后健康idle16，未杀进程。

## 观察扰动

|最慢卡Mean(us)|BS32|BS64|BS128|
|---|---:|---:|---:|
|plain|42.43|69.27|125.40|
|diag|44.25|71.36|126.90|
|diag - plain|1.82|2.09|1.50|
|diag cycle envelope最后10轮|41.945|68.875|124.622|

diag最后10轮Level1总时长44.11/71.34/127.61。End不含导出及部分prologue，envelope不应被视为完整kernel时长；详细阶段为打点版观测值。

## 关键阶段

下表为diag最慢卡内对应role的核心中位数，每核先取最后10轮均值。BS32/64/128的diag最慢rank分别13/7/6。单位us；时间区间存在嵌套且不同核并发，禁止相加作kernel总时长。

|指标|BS32|BS64|BS128|
|---|---:|---:|---:|
|Publisher 控制发布|11.191|21.179|42.557|
|每publisher控制帧数|4|8|16|
|FM Send（控制发布后）|11.236|27.643|65.561|
|FM Finish drain|6.873|20.433|29.963|
|Clos Send|6.236|8.796|14.071|
|Partial总时长（含metadata）|22.157|50.772|95.840|
|Partial metadata|1.123|3.459|7.664|
|Control调用累计（含成功body读/校验）|12.816|27.804|51.563|
|Control未ready调用子区间|2.205|4.191|5.987|
|Control body读子区间|4.216|9.069|17.362|
|另读权重子区间|.578|.836|1.777|
|Member probe|4.475|11.227|19.986|
|Member空probe子区间|2.386|7.012|12.659|
|Partial处理（含校验/权重/归约或转发）|2.180|3.887|7.731|
|singleton Forward子区间|.192|.328|.443|
|Final总时长|4.099|5.961|13.736|
|Final probe|2.736|4.188|10.528|
|Final归约|1.104|1.861|2.780|

BS128每Partial核中位Control调用68.40次、body读取50.95次、处理非空FM任务14次。每核静态控制候选数为ceil/floor(6*128/28)，约27–28个，其中F0任务也须读控制后退出。成功控制信息在等Member期间未缓存，下一次轮询再次读取flags/body；body中的权重在实际归约前又以32B Read读取。这些是实际调用行为及嵌套计时，不是51.563+17.362的可加开销。

## 代码与实测一致的原因

1. 控制发布是长前缀：核0..5分别逐8token填512B帧，执行两次同步Read和一次同步Write/drain。BS128每publisher16帧，42.557/16约2.66us/帧。它在该核RunSend之前执行，延迟了这6个FM核的Member发送；不是一条假定耗时<.3us的posted通知。网络控制字节量只有48KiB/rank，不能用此时长反推链路带宽。
2. 控制查询重复同步：每次Control先同步读32B flags，再同步读480B body并校验。Member未齐时任务保留，但控制信息未缓存，因此同一token会重读。即使控制已ready，仍付出本地GM小读和Scalar往返。
3. 数据等待与控制前缀并存：BS128 Member空probe12.659us；FM最终结束107.744us，晚于Clos直达23.706us。控制发布推迟部分Member发送，与该现象一致，但本轮未作移除前缀消融，不能声称全部FM等待都由控制引起。

BS128各role最晚结束的同迭代公共原点均值：FM107.744、Clos23.706、Partial117.077、Final123.083us。Final确实等到Partial链路尾部；Final纯归约核心中位仅2.780us，不能把总kernel差距归结为Vector计算。

## PipeUtilization

|plain最慢卡，比例%|BS32|BS64|BS128|
|---|---:|---:|---:|
|Vec|11.63|12.30|12.78|
|Scalar|25.99|27.23|27.55|
|MTE2|57.40|54.76|51.45|
|MTE3|24.64|27.64|30.91|

旧C原验收run对应最慢卡Vec/Scalar/MTE2/MTE3分别为10.71/27.11/56.83/24.45、12.22/27.19/53.75/28.71、12.72/27.60/51.34/31.02%。新plain与旧数据相符。管线比例重叠，不能相加，也不能单凭MTE2比例证明HBM饱和；结合打点，它支持优先减少控制小读与同步，而非先调Vector。

## 后续优先顺序（建议，尚未实施）

- 控制帧就绪后在本核缓存mask及所需权重，任务状态推进到等Member阶段；不再每次重读control。保留所有8word generation与bank复用保护，不跳过无本地行任务。
- 控制发布先批量读masks/weights、批量构造，采用有完成保护的多槽posted写，减少逐帧Read/Write全排空并让FM发送更早推进。仍需证明控制body/ready可见性，不能删除必要完成依赖。
- 做上述两项独立消融，再观察FM drain/Member wait；当前125us包含协议原型成本，尚不能据此确定rank^2路由的性能上限。

## 产物

远端根 `/root/deepep-build-validation/ubx-ep16-pair2-strict-profile-ca1d9ca-host81-v1`，run `pair2-strict-profile-1796629498986424603`。wheel SHA256 d6c61b072a9650990ceef20b0a898bcbd847937b1f669e7de6f538ceec00f383。

receipt.json为精简汇总，full-stages.json和profile.json保留全部16rank、role min/median/max及原始样本。traces/{plain,diag}_bs*/rank_*/保存clock-records.json、rank-samples.json、rank-stages.json、Level1 kernel_details.csv；diag另有stage-cube.pt。业务模型精度仍UNASSESSED。
