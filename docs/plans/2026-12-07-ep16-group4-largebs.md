# A6 native BS256/512 extension

User explicitly selected real Dispatch→Combine integration, not prepared-metadata microbenchmarks. Start at537dbc9, isolated branch codex/ubx-ep16-combine-group4-largebs. Keep original production default capacity128 and A6 FM21/plan3/tight1/output6/Dmask0. No host splitting. Native kernels process full BS256/512; CPU preparation outside timing may only provide the normal test input/oracle.

## Contract

Opt-in DEEPEP_UBX_EP16_GROUP4_FAST_MAX_BS=512 (default128) fixes one Session layout including BS32/64/128 in that Session. Session rejects capacity-mode changes. Other Combine paths and EP32 retain old admissions/layouts. Dispatch packet route remains2x8. Eight-slot sender ring must acquire before reinitializing or overwriting any slot; never allocate more than eight events per direction.

Keep512B count frames and16x8192B snapshot stride. Large mode extends bitmap to64B and publishes512B pair-mask sideband per source before corresponding count-frame epoch; sideband Store completes before frame publish. Receiver copies only after frame acquisition. Local routes16KiB/seen/bitmap/control scratch must not alias. Group4 source plans cover all tokens using16-producer strided8-token blocks.

Receiver max2048 tasks/64KiB row metadata privately expands UB below reported192KiB. Group4 max220/224 per-core tasks privately resizes records, sourceplans/weights and reduces metadata batch to128. Large sender uses compact8B records and unchanged16-wire paired pipeline. Token fields carry9bits; task/28 vector reciprocal exact through6143. Large Group4 state1280MiB/data1536MiB avoid Dispatch512 end770.042MiB and all retained path regions. Raw/member/credit below4GiB window; two banks within8GiB.

## Ownership and sequence

Main: Host/Python admission, JIT macro, Session pinning, integration, CZS gate/harness, final review and Git. direct_host: ZeroSender/Control/ZeroBankLayout/bitmap and focused CPU tests. direct_protocol: ZeroReceiver layout/planning/receive plus tests. direct_sender: Group4 kernel/layout/planner/sender/receiver plus tests. No agent commits or devices; disjoint writes.

CPU checks must execute actual production helpers/kernels with fixtures: default128 regression, BS256/512 hot spots/empty/signed/local-only, last token and reciprocal boundaries,8slot delayed reuse, count/sideband generation ordering, per-source task capacities, all-source prefix and stable row identities, shared-memory nonoverlap and UB assertions. Then independent cross-component review.

On .81/CANN9.3.0/frozen-A only, read-only wait for healthy idle16, never signal occupants. Before any new run resolve prior C2 uncertain worker/receipt. Seed1, real metadata oracle + ordered BF16 torch.equal, repeat/mixedBS/oldhandle/graph checks; separately benchmark Dispatch and pure Combine, clock-align graph50, lead2m/interval1000us, report slowMean/medianRankMean/P99/tail10 and all44800 wait records. First BS128 bridge comparison validates expanded-layout overhead; then256/512. Preserve default128 baseline and label new revision results; model accuracy remainsUNASSESSED. On failure stop dependent phases and inspect saved first failure, no blind replays.

## Blue validation before hardware

44 integrated CPU checks passed in93.78s (private512 Sender/Control/Receiver/Combine and default128 regression). Subsequent Host snapshot/admission corrections refreshed11 Host checks (2.55s); independent review refreshed7 Host checks (1.09s). Python compilation and git diff checks passed. Review corrected the official ST's prior hard256 guard, non-None Native bundle admission, and capacity snapshots across GIL release. Large Combine UB191648B including state stamp; Dispatch Receiver131072B plus epoch. No CANN/NPU execution is claimed here.

MAX_BS is parsed once at Native entry, checked against Python's Dispatch/Handle snapshot, pinned in Session and passed explicitly to JIT launchers. No later environment reread may select another memory layout. Hardware gate must resolve prior C2 worker state and wait for healthy idle16; preserve incomplete receipts on any failure. CPU tests do not establish device-DMA ordering or performance.
