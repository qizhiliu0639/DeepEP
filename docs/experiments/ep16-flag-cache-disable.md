# P4：基于A的独立Flag Cache Hint候选

直接父版A b1d6ceb；独立于Relay融合3bcc45d和Sender单遍8bf8c58，不叠候选。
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

Relay融合3bcc45d和Sender单遍8bf8c58设备任务均已收口。按最新继续指令，将本候选提为下一项独立构建/JIT及BS32；原ST完整graph参数/affinity沿A，REF OFF，独立wheel/cache。
比较基线为A b1d6ceb，性能计时无并行构建。若编译/正确性失败即停，P0-4不恢复。
本候选尚无目标CCE/JIT或设备结果，不沿用旧95bb9fa的pin或队列身份。

本轮冻结A原SDK。不更换底层copy API、Flag批量或epoch判断，不称NOTALLOC_CLEAN等价。
