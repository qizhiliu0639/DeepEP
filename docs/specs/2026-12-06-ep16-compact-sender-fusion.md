# Compact 发送融合候选

直接父版1663d730；保留其紧凑BF16数据面、收端驻留量化和双输出槽。用户明确继续融合Sender优化，BS32目标21us；32.59481625us是当前有效PerExpert结果，不以旧base39.957的改善替代目标。

本包仅修改Compact Sender：
1. 初始化本核Source可能使用的min(segment.count,8)个8KiB槽，不再无条件清8槽；Relay完整8192B读回自带当轮flag/header，不需要目的UB槽的预初始化。
2. BF16 Source在初始化后只有Scalar header与MTE2写包，不再每Token进行Vector-ready事件往返。初始化统一V_MTE3，header每次S_MTE3；MTE2_MTE3保留。独立IO只分配8个load-ready和8个reuse事件，不影响Shared IO。
3. Source两级预取：提交当前包MTE2并Set其load receipt；提交下一包后才Wait当前receipt并Direct/FirstHop融合发送。LoadSubmitted/WaitLoad拆开，只消费对应槽之前的MTE2依赖；当前包发出时下一包可在途。Record在当前全部MTE3之后；槽重用仍Wait MTE3_S再S_MTE2。源段<=6Token(BS128)但Relay接续可能回绕8槽，全部保留保护。
4. Relay沿用本核段bitmap和完整16片轮询，不预等下一镜像，避免未Ready的下一token阻塞当前已Ready转发；只有本轮镜像load receipt就绪后才读header并发送。

不改布局、count、header、epoch/双Bank、量化数学、Receiver、Shared/FP8、56核或clock参数。CPU检查必须覆盖预取Set/Wait事件前缀、next输入仍在途时当前MTE3可提交、UB复用及完整源/Relay包字节，空段/invalid/8目标集中/BS32..128/多轮Bank。review后独立推pin，.79先build→Expert32noprof→Expert32perf；BS32以MXFP8约18.362us为参照、目标21us（23us为用户提出的明显回退界限）；无论比Compact改善多少都如实报告是否达标，先回BS32再决定扩展，采集或clock失败不当性能值。
