# 独立Receiver Pending swap-with-last

直接parent 3bcc45d9a1601d7e46a472120f4a5128f084d2b8；不叠C-1、A/B、Hint或Fragment状态。
LL无identity且slotsPerGroup=1路径按Pending后缀小批探测，小批内从尾向前处理采样结果。
Ready项加入原Ready表并缩短live，再将当时尾项替换至该位置（自身为尾时不写）；未Ready项原位保留、没有全量写回。
本轮扫描上界remaining固定，下一轮才更新为live，不交换Pending表。generic identity路径保持原两表流程。

处理位置p时live>=p+1；移除后尾项位置live>=p。该尾项来自已检查后缀，替换不会覆盖尚未处理的prefix或本批更小位置。
CheckReceiverTasks先完整采样本小批，再倒序解码各位置的原flags；未处理位置尚未被替换，所以flags仍与该task匹配。
已检查但未Ready的尾项移到当前已处理位置，下一轮再检查；每个Ready任务只移除/输出一次。
顺序可改变，Dense输出用原task的expert/relative行计算，结果不依赖Ready输出顺序。

CPU执行实际loop、延迟DMA及输出模型：BS32..256、partial-ready多轮、empty/短尾/33tasks、反序输出行、两epoch。
统计LL pending写入次数<=Ready移除次数，all-ready倒序删除无需写Pending；nextPending完全不写，区别于waiting++全量抄写。
原Flag采样8-block、完整epoch判断、Load/WaitLoad/Output/Record、8槽和UB布局不改，EP32不改。
额外Scalar分支、逆序遍历/到达检测顺序的性能影响须目标BS32证据，不预设收益。

设备优先级：当前3bcc P0→独立C-1→本候选。原A SDK/原ST完整clock-align graph，主对照3bcc，无并行构建。
