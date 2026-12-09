# P3 Ready16 与 Wave 粒度实验

基于 P3 b9eaad1，使用16份独立WaveReady槽、公共SDK显式QP批处理（32请求），发布完成Fence关闭。P3原分支保持不动。

仅放开4×4、BS256的wave_tokens=16；BS512仍限32/64，最大波数仍为16。没有扩展ABI或改变BF16归约树、Jetty数、双bank Credit和尾部Quiet。

## 验证入口

- `tests/ubx/test_combine.py --eager-profile`：只测eager kernel，不创建Graph，配合`--require-clock-alignment`拒收未对齐数据。
- `tests/ubx/test_combine_graph.py --check-only`：只验Graph正确性，连续6次正负重放、中间无rank barrier，不启用profiler。

两者均通过torchrun启动16个rank，沿用实际Dispatch handle。标准实验形状H3584、K8、E384、capacity512、FM=URMA、Clos owner6；eager阶段预热5次、测量20次。切波实验只改`--wave-tokens`，不同时调整其他参数。

## 已知前序结果与限制

`.84`的Ready16手写WQE版本已通过BS256/512精确校验和6次Graph重放，同轮eager结果124.2084/206.9219μs，对应全MEM117.64985/216.0045μs。

Ready16+公共SDK版本f2268d9在w32下eager结果125.0876/207.90015μs，与同轮手写版本124.4473/206.57035μs接近，没有明显净收益。

这些是前序版本的成绩，不能当成本分支w16的测量结果。w16需重新CANN编译、精确校验和同机对照后评估；若筛选有收益，再单独补Graph验收。
