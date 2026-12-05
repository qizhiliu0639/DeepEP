# P4：融合发送后的单 Token 预取

父版 a747f90，保持其每 Token 的 FirstHop→Direct 顺序，不引入 relay 预取。
当前 Packet 的 WaitLoad 消费完成后，先给下一个有效 Token 预留下一个环形槽，
提交其 Load 和 TokenLoaded，然后发送当前 Packet。下一次循环只消费该预取通知，
不重复装载或设置通知。每个有效 Token 仍只有一轮事件，所有预取均在退出 source phase 前消费。

此处为融合后的单 source phase，没有跨 FirstHop/Direct 的缓存查找和阶段切换。
同一预取机制此前在a747 FirstHop优先版形成1e7af44，未见整体收益；本轮只验证A的Direct优先流水，不能沿用旧结果。
最多一个未消费预取；连续槽号确保在8槽配置中不与当前 Packet 别名。
回绕覆盖仍经原 Acquire，原 loadReady/reuse 事件编号、最终 drain、对称堆和路由复制保持。

Host 实际 issue-loop 模型覆盖16rank、BS32/64/128/256、空/invalid、混合路由及超过8槽回绕；
核对 Packet bytes和写次数，source phase 结束无残留 load-ready，并观察到下个通知尚未消费时
当前输出已提交。这证明模型内的提交顺序，不证明设备DMA重叠或性能收益。

独立构建后先跑原 tests/elastic/test_ep_low_latency.py 的 BS32 完整正确性和 graph clock。
与a747单批数据比较，不恢复P0-4，不自动采纳，不用已取消的诊断runner。

本轮冻结A原SDK，使用独立wheel/JIT cache。两套SDK源提交相同，A切上游SDK单批27.00588375us未改善，
因此不把SDK切换与本预取改动合并。
“当前/下一双Buffer”保留8槽总容量，最多1个pending loadReady；不是把槽缩为2，也不增加预取深度。
本候选仅实验1，后续实验2/4从A独立派生，实验3仅继承实验2。
