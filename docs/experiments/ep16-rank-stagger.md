# 实验C：按Rank错峰融合发送

直接父版a747f90，不叠实验B。偶数Rank保持同Token FirstHop→Direct，奇数Rank使用Direct→FirstHop。
两种策略均为一次Packet装载、一次事件链、一次Record；全部source发送后才规划Relay。
rank^2配对Rank同策略，每个连续4P有两Rank使用各策略；该规则固定，不按样本临时切换。

通过独立模板策略选择发送顺序；两处mirror输出条件互斥，tokenBegin保留Direct循环前的起点。
分核、对称堆、路由协议、Packet与输出ABI不变。

Host实际issue loop覆盖全部16rank、BS32/64/128/256、纯/混合/invalid、marker晚于Direct及>8槽回绕，
逐token核真实写地址顺序并验证内容、次数、事件；实际Send编排模型覆盖16rank及空source/relay。
11项Host检查及独立review通过，仍需目标编译与实机验证。

排在B之后，.79独立build/wheel/cache，原ST BS32完整graph clock，
复用原clock drift校准→统一reference target→各rank local deadline→graph wait流程，
保留100outputs/800tails与clock全部验收。无并行build影响采样，不自动合入或开启其它诊断。
与a747及实验A比较，判断错峰策略是否优于统一顺序；单批不宣称稳定收益。
