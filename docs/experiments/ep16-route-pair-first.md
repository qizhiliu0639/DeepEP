# Route-Pair-First 独立候选

直接父版3bcc45d9a1601d7e46a472120f4a5128f084d2b8。
仅PublishLocalRoute将CopyRouteOut(pairedTarget)提前到localTarget之前。
原receiver owner=24+(rank^2)不改，仍单核构造一份含完整当轮epoch flags的fragmented route，两写同一不可变UB，最后同一MTE3_S排空后才允许复用。
不拆两核、不新增writer或同步，不改变路由/Flag/对称内存/启动ABI，EP32不改。

真实Publish helper CPU测试核BS32/64/128/256、多epoch，断言paired→local提交顺序、两份精确payload/尾零/8word flags、同一最终drain和立即UB复用。
原sender/route probe/early relay和layout回归。CPU不证明硬件跨AB发布更快，次序可能延后local读与GlobalReady，性能需测。

当前3bcc fresh BS32/64/128矩阵完成后，第一波独立测试再启动；主要对照.79本机新BS32，原A SDK/完整clock-align graph，无同机并行build。
若收益通过Gate1才纳入B1，不能将其它host单版数字直接与.79组合排名。
