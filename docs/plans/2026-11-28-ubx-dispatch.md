# UBX Dispatch migration

## Contract and pinned sources

User-supplied adaptation design is the scope: independent TileXR UBX Dispatch,
DeepEP transport/Session/DeepJIT, configurable EP32 (2x16), no Combine kernel.
Target base: `433ecd2a25a34c82fd4f77668c4f722dace03cfe` (`feat/roce-support`).
Algorithm: LingquLab/TileXR `cdeffb1ded6f98ed9eff46f6c66259ba8e9e1ad6`
(`UBX-dispatch-overlap-local-relay`), `dispatch/dispatch-release`.
Source checkout: `/users/lzq/workspace/TileXR-ubx-deepep-source`.
Target branch: `personal/l00826879`.

## Execution order

1. Configuration/layout: `layout/ep/ubx` owns parameter validation, role mapping,
   token fields, 64-bit sparse addresses, and per-role UB admission. Preserve the
   first 2 MiB of each product bank. Test B independently of M and layout bounds.
2. Planning: `impls/ep/ubx/planning` owns aggregation before worker partition,
   route masks and dense expert/source/token/topk output. Source tasks must not
   assume sixteen receive cores. Verify against scalar routing examples.
3. Transport: `impls/ep/ubx/transport_adapter.hpp` uses product Put/Quiet/MTE;
   variable-size contiguous packets own stage and scratch until Quiet. Verify
   SDK scratch lifetime, WR reduction, and data-as-flag visibility on hardware.
4. Port TileXR vector planning and local/remote/relay/receiver pipelines using
   those layouts. Replace WQE/runtime completely. Implement independent route
   publication, epoch progression and safe bank reuse (consumer completion).
5. Integrate a distinct DeepJIT source including every static configuration axis
   in the cache input. Wire the native launcher and Session layout pinning.
   Preserve default dispatch. Reject UBX Combine before collective execution.
6. Validate the product dispatch-only entry, default FP8 configuration, CPU sync
   on/off and repeated bank reuse; then run the user parameter/core matrix and
   V0–V6 performance comparison. Report WRs and bytes as well as latency.

## Acceptance boundaries

A selectable stub or a wrapper around default Dispatch is not UBX migration.
Until the independent kernel is integrated, selecting UBX must fail before a
collective rather than silently execute the baseline. CPU planning/layout tests
are not device compilation or distributed correctness evidence.

No CANN installation is present at `/usr/local/Ascend` on the development host.
Target compilation needs the product's CANN/SHMEM/DeepJIT build environment;
EP32 correctness and performance need two servers with sixteen ranks each.
The source VALIDATION.md explicitly leaves its newest reuse path unvalidated on
hardware. Historical timings must not be attributed to this adaptation.

## Current checkpoint: initial independent Kernel implementation

The initial independent Kernel, route/epoch protocol, multislots role engines,
fragmented token codec, product tensor copyout, actual DeepJIT launcher, Session
pinning and Python/native Combine guards are implemented. The explicit
unavailable stub has been replaced by the independent launch. Product profiler
name mapping includes dispatch_ubx_jit.

The final focused CPU suite has 71 passing tests. Tests use synchronous
peer-memory/SIMD doubles, not the real SDK or compiler. Run:

```bash
python3 -m pytest tests/ubx/test_dispatch_*.py \
  tests/runtime/test_ubx_dispatch_layout.py \
  tests/elastic/test_ubx_dispatch_selection.py \
  tests/elastic/test_low_latency_host.py tests/elastic/test_ll_st_contract.py -q
```

Remaining requirements before acceptance:

1. CANN/SHMEM/DeepJIT target compilation and error correction.
2. Target EP32 default correctness, CPU Sync off/on, long multi-round bank reuse.
3. Full optimized TileXR Vector planning and replicated group landing. Current
   deterministic mirror landing and scalar compaction are initial algorithms.
4. Remove per-row Copyout synchronization after hardware ordering validation;
   preserve the tested slot/epoch lifetime contract.
5. Hardware WR/byte and role timestamp instrumentation, legal shape/core matrix,
   same-input V0–V6 latency/WR/bandwidth comparison.

The conservative source-rank GM slots and fragmented remote ABI consume extra
space/bandwidth relative to TileXR compact remote slots. These changes prioritize
an explicit data/epoch visibility contract while using a single-source Put.
No hardware performance benefit is asserted.

User-facing configuration and limitations: ../ubx-dispatch.md.

## Superseded algorithm source

The V2 increment uses the new Dual Landing branch; see
[2026-11-29 plan](2026-11-29-ubx-dual-landing.md). Statements above describe
the initial c93fc3b checkpoint, not the V2 implementation.
