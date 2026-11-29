# Receiver planning before Prefix wait

Candidate base: P7 `62cd402`. This experiment moves the first owned source's expert/token directory construction after all owned Counts have been published and before BuildPrefix/WaitPrefix. It preserves expert/source/token/topk output order, product transport, global Prefix readiness and the Count publication protocol.

Default 32 receiver workers own one source each. A worker with multiple sources publishes every Count first, reloads its first route and plans that source before waiting; subsequent sources are planned when consumed. Zero-source workers still participate in the existing Prefix protocol. The directory contains at most MaxBS*TopK indices and ExpertsPerRank+1 offsets, in separate UB storage outside Raw, Prefix and receiver queues. The default configuration adds 4160 UB bytes; Host admission and device traits both account for it. Receiver Task reads the directory directly.

This does not eliminate CountReady waiting or move Counts ahead of RemoteSend. It tests whether useful receiver planning can overlap the existing control dependency. BuildPrefix's owner also plans before constructing Prefix, so improvement is not assumed.

Local validation: real device body with CPU transport/vector doubles, 32 ranks and four changing-route rounds; H3584 FP8 with MT1/MT2, reuse off/on and full_send; H128 MaxBS256 with alternate core split. Payload, scales, row identity, counts, prefix and metadata are checked by the existing harness. These tests do not validate CANN compilation, device ordering or latency.

Hardware acceptance: exact candidate CANN compile, EP32 BS32 M128 H3584 E384 K8 FP8/int32 Sync0 MT2 both reuse routed, five output checks and six oracles. Profile off for latency, ten warmups/100 iterations and last50 samples per rank. Compare against P7 off 285.402 us mean /295.367 us P95; preferably rerun the exact P7 baseline under the same resource conditions. Profile-on is optional diagnostics and must be measured separately. Stage receive_payload now excludes the first source directory construction, so it is not directly comparable to the previous inclusive stage. No SGL/P8 transport changes in this candidate.
