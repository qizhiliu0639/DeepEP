# P4-R2a：仅receiver Flag采样显式禁用cache

直接父版a747f90，与R1接收读取流水独立，不叠未测候选。
只在ReceiverDeviceIo::Sample的GlobalTensor.SetGlobalBuffer后调用
SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)，随后原DataCopyPad不变。
8片Flag地址/长度、epoch匹配、Vector及MTE同步全部保持；sender、route、Payload读写不变。

目标为CANN9.3/dav3510。目标header证据确认SetL2CacheHint经地址tag提取，将DISABLE编码4
独立传给DataCopyPad底层intrinsic；无标签地址默认NORMAL编码0。
此处不传枚举数值给intrinsic，不猜测Ascend原生NOTALLOC_CLEAN与该hint严格等价。
源地址可能携带既有标签，本候选的含义是显式请求DISABLE，不假定所有原地址都无标签。
头文件链不证明实际指令/cache行为或性能，须独立CCE/JIT和设备验证。

既有Host实际IO模型添加cacheMode存储，检查仅Flag采样使用DISABLE、Payload读仍为默认模式，
同时保留内容、事件通知、槽覆盖及输出保护校验。11项Host检查通过。

先等R1测试和失败归类结束再独立构建；原ST BS32完整graph参数/affinity沿a747，REF OFF，独立wheel/cache。
对照a747，性能计时无并行构建。若编译/正确性失败即停，P0-4不恢复。
