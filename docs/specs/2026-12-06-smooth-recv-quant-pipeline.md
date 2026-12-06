# Receiver量化融合与raw双槽候选

用户按画像提出两独立候选，均直接父00c508b0af8eadf915a0bfab2f079c47d905ca83，非bf98诊断；不叠对方未测包。EP16/24SEND+32RECV/BS32..128/原A SDK、紧凑8192BF16 wire/count/Epoch/Bank/外部分离Tensor ABI/Shared/FP8不变。23us是明显劣化门槛、目标21us，当前166测量32.595仅父链参考；00c未测Mean。估计25–27us不是承诺。严格INT8与FP32bits不放松，任何CPP模型不替代targetCCE或性能。先.79独立构建→BS32noprof→BS32perf，结果回报再扩shape；不自动新设备/改clock/EP32。

只改PerExpert Compact receiver/helpers；共享smooth_quant.hpp的原Shared/Sender调用行为保留，用专用新quant helper避免未测影响。前半段把BF16→FP32、Smooth乘法和max融合一个VF并保留FP32乘积work，后半段一个VF按原FP32乘alpha→INT32 RINT→FP16→INT8链；FP32 alpha=127/max与dequant=1/alpha仍Scalar原顺序，不能替换为reciprocal乘法，max<=0零语义不变。精确目标9.3 RegCast舍入/part/lane语义先核，不仅凭数学声称bit100%等价。
raw[2]利用原FP32区，7680/slot；loadReady MTE2_V按slot通知；下一ready包prefetch与当前量化可重叠，已复用raw必须证明旧VF读取完成。两个q/scale输出由Vector统一产生（scale用Vector Duplicate，避免Scalar store），因此可用两slot MTE3_V复用通知并把等待放在真正覆盖q/scale前；如scale仍Scalar store则必须保留MTE3_S，不得仅MTE3_V。轮末一次MTE3_S完成全部输出后才释放事件并epoch退休，非逐token排空。输出等待下移，front/reduce不碰q/scale。
只改raw读取的S_MTE2在无Scalar raw写入时移除；不能删旧raw复用依赖，改双slot生命周期。Check/Resident/全局Pending策略保持父版（独立Probe包才改），除非与新raw生命周期有必要机械接口调整。硬件event每方向独立容量核验，不能拿第9号与Sync FetchEventID冲突。
CPU实际量化helper精确RINT tie/zero/负Smooth/全expert/多seed与FP32bits，目标API有限输入溢出域沿旧版不扩大；实际receiver双raw/load与Vector消费/两个output延期DMA、empty/8slotwrap/partialready/coeff切换/metadata发布模型；前后VF新Cast必须targetJIT验证。No新增profile/无ABI改动。

## 已实现的流水接口（CPU候选，未设备验证）

独立`SmoothQuantPipelineIo`继承旧Compact IO，只复用Check、Resident、TaskSlot和Pending操作。
旧Compact IO/engine和共享量化helper不改。新engine在每个原8task探测批内收集已ready任务，
先提交raw当前槽和下一槽，逐个消费；不会为了下一包等待未ready任务，也不跨expert预取。
原任务ID决定输出row，原pending/next轮末交换顺序保留。

raw0=24576、raw1=32768，各实际搬入7680B，均在coeff47104之前；空出的原FP32区不再存
中间FP32 token。每raw各占MTE2_V loadReady和V_MTE2 consumed事件；前半helper完成V_S
并返回max后立即Set consumed，下次覆盖该raw前Wait。只Wait当前loadReady，不全局排空
下一MTE2。两组事件每方向仅2个，Check/Resident动态Sync仍有余量。

输出q/scale继续原两槽偏移。Scalar直接计算`127/max`和`1/alpha`，随后才消费本输出槽
MTE3_V receipt；zero分支也执行同一复用等待。后半helper写q，Vector Duplicate写整块32B
scale，V_MTE3后提交3584B+4B两次输出，再Set receipt。前半reduction不碰输出scale。
Finish拒绝未消费loadReady；消费rawConsumed后MTE2_S汇合，消费output receipt后V_S汇合，
最后释放6个事件。entry原轮末MTE3_S与epoch退休保持，不加逐token全局输出排空。

`test_ep16_smooth_quant_pipeline_receiver.py`执行实际新IO和engine，使用独立base规划/ready
值模型与明确数学stub。延迟MTE2按Set时的前缀完成；raw状态验证Load→前半消费→通知等待→
复用，输出模型验证覆写前MTE3完成及当前max先于复用等待。覆盖BS32/64/128、0/1/3/9/65/512
任务、短批、跨轮partial-ready、两专家切换、零值及非零值q/scale、UB末尾guard、事件全部消费
并释放。实际新数学helper的舍入、CCE Cast语义和设备吞吐由另外验证承担；此模型不证明硬件
异步队列或真实数值精度。counts/prefix/metadata初始化复制父版，仅IO类型和engine调用替换。


## 已核实的 target 数值与 lane 合同

冻结 CANN9.3 dav3510 vconv356..389 的 calCount 普通路径，BF16→float、float→int32 RINT、half→int8 TRUNC 都是 ZERO/SAT/ZEROING 与各自round mode；BF16先UNPACK_B16，按float64lane mask转换。INT32→half宏原样保留：以binary_continuous_impl.h26的精确 `s322floatCastTrait`（UNKNOWN/SAT/ZEROING/RINT）转float，依次乘2^-17、固定half1转float、2^17，再以vconv224的 `f322F16CastTrait`（ZERO/NO_SAT/ZEROING/RINT）转half。本专用helper不使用容易混淆的s322F32 NO_SAT，也不从未初始化全局DEQSCALE读取；原调用固定half1由本helper显式常数实现，不支持其它scale配置。

float→half寄存器是每32bit低half的稀疏布局。使用已存在Pack<uint16,uint32>取各32bit低16以复现原PACK_B32 UB存储→denseHalf加载，再按half有效mask做TRUNC，最终DIST_PACK_B16输出。不能默认dense INT8 store，也不把第一次float mask直接用于half→INT8稀疏链。真实lane/store/round仍需要目标JIT/strict oracle，CPU仅按该合同建模。

两VF之间保留PIPE_V依赖；Maximum内V_S读max必留。q/scale均Vector产生，alpha/dequant仍Scalar两次直接FP32除法，scale8float Duplicate持有独立32B槽，MTE3只发其中4B。不存在需要S_V发布的Scalar UB写，输出所有权由MTE3_V保护。轮末消费rawConsumed后MTE2_S、消费outputConsumed后V_S再释放事件，原entry最终MTE3_S保持；不存在‘仅MTE3_S就提前释放Vector Wait’。

CPU数学验证实际VF及wrappers，6,954组包含全部384专家×3seed、0/1/63/64/65/3584长度、tie/negative/zero/极有限BF16/subnormal与guard；故意poison稀疏洞位，验证max/product/alpha/dequant bits和INT8，Narrow不做任何中间UB写回。事件模型独立执行actualIO/engine的18场景并保留现有计数前缀/输出内容约束。
