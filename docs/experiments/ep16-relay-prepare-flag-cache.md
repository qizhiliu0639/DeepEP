# Relay preparation + Receiver Flag Cache Hint

直接父版3bcc45d9a1601d7e46a472120f4a5128f084d2b8。
只叠加726e67b的ReceiverDeviceIo::Sample显式CACHE_MODE_DISABLE及对应actual IO测试；不叠Sender单遍或Source预取。
Relay融合版单批26.53686750/28.07917/27.09124µs，Hint独立A版26.81978000/28.50114/27.51088µs。
组合的主要对照为Relay融合3bcc45d，不将独立单批收益相加。

代码改动分别在sender preparation与receiver flag read，无直接共享UB/事件状态；但两者可通过访存资源竞争相互影响，必须以组合设备结果判断保留。
仅hint参数传递已有目标header证据；不宣称NOTALLOC_CLEAN严格等价或硬件cache行为已证明。
原8片采样、Epoch/事件链、Payload、对称堆、路由协议和EP32保持原样。

验证：实际sender循环、one-shot route read/owned event、early prepare callback、receiver hint及layout CPU测试；独立review。
随后原A SDK独立wheel/JIT、原test_ep_low_latency.py完整clock-align graph BS32，采样期间无并行构建。
三指标分化时不称组合收益；CPU通过不替代目标CCE/JIT、设备正确性或硬件性能。
