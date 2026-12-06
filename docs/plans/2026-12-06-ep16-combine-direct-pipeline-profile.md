# Current Direct pipeline stage diagnostics

Parent a474ffc passed46 CPU checks and21 one-seed hardware cases. Clean host188 / CANN9.2.T101 clock-align graph kernel Mean32.28 / 52.78 / 94.30 us, P99 35.02 / 55.81 / 98.32, seed1, 24 Send +32 Recv, BS32 /64 /128. Artifact `clock-pipeline-1796577339625052346` under its private build root. These are Combine-only measurements; .81 / CANN9.3 original baseline comparison remains pending.

Diagnostic-only branch adds the optional `_ubx_direct_profile` tensor [64,56,64]int64 and a 512B dedicated UB record after BOTH the business scratch and the immutable bank-release stamp. Plain JIT contains no system-cycle instrumentation; instrumented JIT has a separate compiler flag/cache key. No additional business data-path fence is introduced. Record export is local, after state write/drain.

Existing entry/send/help/receive/state timestamps and accumulated credit, metadata, probe/empty, reduce, clear, mailbox and drain wall intervals are retained. New fields34..41 are first send, last send, Queue wall time, wire-slot wait, Sender Init, input-ready wait, first nonzero raw flag observed, last full raw ready. These intervals nest and overlap; do not sum them as pipe utilization.

Capture plain and diagnostic in the same seed1 clock-align graph harness, exact golden output and wait records,50 iterations. Read the final10 generations and cross-check the core envelope against Level1 Task Duration. Report instrumentation overhead. A positive partial flag observation is not full-packet readiness; the business path still requires all valid-slot flag words.

Targeted12 CPU tests passed with diagnostics disabled, including delayed MTE2/Vector/MTE3 and bank release lifetime. Hardware diagnostic compilation and timing remain pending. This branch does not change the accepted production candidate or Dispatch.
