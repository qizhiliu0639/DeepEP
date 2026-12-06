# Direct Combine scalar stage profiling

Based on `2a81d1f`, diagnostic-only branch. Dispatch device files and communication protocol remain unchanged.

A handle may carry `_ubx_direct_profile`, an aligned NPU int64 tensor `[64,56,64]`. Only the private Direct launch reads it. A null diagnostic tensor compiles without timestamp calls or additional UB. Instrumentation adds 512B per core. Each core exports one record after its business state write; the ring is indexed by its generation modulo 64. Communication lifetime remains owned by the existing stream and retained tensor resources.

Records contain absolute GetSystemCycle timestamps for entry, preparation, send, help, receive, state completion; accumulated wall intervals for credit checks, metadata bucketing, wave flush, sender drain, probe (including empty), reduce (including clear), clear/drain, helper request/reply and receiver initialization. Intervals nest/overlap and are not pipe busy time. No additional business-path synchronization is introduced. Export fences only guard the diagnostic store after business completion.

Run seed=1, 24 Send + 32 Recv, BS32/64/128, plain then instrumented. Both variants must pass exact output and official clock wait validation. Collect 50 graph iterations and report raw 50 samples plus final iterations 40–49. Preserve all per-rank records and PipeUtilization CSVs remotely. Convert system counter ticks using the existing 1GHz clock contract and cross-check the observed core envelope against independent Level1 kernel Task Duration; do not fit the scale to force agreement. Quantify instrumentation overhead before interpreting stage intervals.

Candidate CPU checks: 12 Direct host/sender/receiver/protocol tests passed. These validate the existing production paths with diagnostics off; actual diagnostic compilation, timing and synchronization remain subject to target JIT and NPU validation.
