# C 控制协议 P1/P2 消融

用户批准先闭环C，再推进A6交付。基线ca1d9ca只加过profiling，业务内核与11f0249相同。

- `CONTROL_MASK=0`旧实现；1=P1批量发布；2=P2缓存；3=两者。默认0，独立分支，不修改其他路径。
- P1复用RunSend前空闲wire：frames最大8192B、masks偏移8192最大3072B、weights偏移12288最大4096B。两笔MTE2批量读与Vector清零可并发，Scalar填帧前取得两个完成；逐512B posted Store，最后一次MTE3_S后才能由RunSend复写wire。
- P2复用owners前28word，UINT_MAX未就绪；完成原8word generation/header/mask验证后缓存控制word，合并任务将ControlFrame内8个权重bitwise复制到私有ownerWeights。Member未齐时只重试Member，禁止重复Control或归约前再读GM权重。空任务和无本地行仍可完成。
- control/body/whole-bank信用协议保持原样。仅减少重复工作与完成往返，不将posted提交视为传输已完成。

CPU测试覆盖实际异步DMA源寿命、四mask、空任务、旧handle、BS混切、flags/header/torn generation。`.81`单机串行执行：mask3先4smoke+27full，再seed1三BS50轮的mask0/1/2/3消融；按需采集mask0/3 plain/diag核内计数。所有性能预测待实测，不能预设发布<5us或Control调用必为28（未ready仍可能重试）。占卡只读等待，不杀进程。
