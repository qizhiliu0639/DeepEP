# EP16 Combine build

Base: qizhiliu0639/DeepEP codex/ep16-s2b-zero-polish-validated,
468f7adcc4b51b3183830ff9824d810820cc5d9e.
Task branch: codex/ep16-combine-build.

Implement the supplied V0.1 contract with direct JIT launch: EP16 on one server,
56 AIV, E384/K8/H3584, uniform BS32/64/128, FP8 Dispatch and BF16 Combine.
Public signatures and EP32/HT/POD behavior stay intact. Default Combine mode V0.
V1/V2 candidate paths remain explicit experimental modes pending hardware proof.

1. Import same-base candidate M1/M2 commits e6f0c01 and 7c4b0cc, then review them.
2. Correct JIT include closure, exact-row input bounds, and V0 Host admission.
3. Publish payload-only fragments, drain MTE3, then publish all epoch flags.
   Complete local-core drain and two-bank rank completion; bound missing-peer polls.
4. Validate production metadata helpers, wire ABI, schedule, adapter rejection,
   and original Dispatch regression tests. Add a real-device E2E test.
5. Build with the target CANN SDK and run EP16 correctness before performance.

Completion: each core drains pipelines, publishes its persistent epoch; core 0
acquires all 56 stamps, writes rank completion to every peer, then acquires all
16 rank stamps in the selected bank. g+2 cannot overwrite g completion before
all ranks complete g+1, which requires all ranks to have left g. Serialized
Session stream and no generation wrap are required. A device protocol error or
poll-budget exhaustion traps; the distributed job must terminate/rebuild, with
an external watchdog for a missing/device-failed process. No in-session recovery.

Validation boundary: this workstation has no discovered CANN compiler/NPU.
CPU arithmetic and adapter tests cannot establish MTE remote visibility or API
compatibility. Record those as outstanding, never as passing hardware checks.

## Validation on this workstation

2026-12-06: focused Combine, original EP16 Dispatch/layout, and LL Host tests:
28 passed, 3 skipped. The device E2E test is skipped without explicit NPU opt-in;
two Host tests require Torch, which is absent here. Python syntax and
`git diff --check` pass. Independent read-only device review found no additional
confirmed defect, with target-SDK compile and hardware visibility still open.

CMake configuration was attempted in `/tmp/ep16-combine-cmake` and stopped at
`find_package(Python ... Development.Module)`: Python development headers are
unavailable. No CANN toolkit/compiler or NPU status tool was discovered either.
No wheel or device binary was built and no NPU correctness/performance result
is claimed. The real-device E2E command is documented in
`tests/elastic/test_ep16_ubx_combine_device.py`.

## Green hardware follow-up

Host81 built production 79daabf and passed the real 16-rank E2E with fixture
fc18925. See `docs/ubx-ep16-ep32.md` for exact identities, wheel/log SHA256,
coverage and the saved-output audit. All ranks passed, none skipped/failed,
exit zero and post-run 16/16 idle. The original summary parser failure is
retained alongside an audited result; no duplicate device run was used to
recover that evidence.

A later Python-only closed-buffer finalizer fix (014d02e) resolves the observed
shutdown helper lookup; 12 focused CPU checks passed and 3 checks skipped
locally (Torch/device unavailable). That Python fix has CPU regression proof;
it was not part of the earlier hardware wheel. Performance, V2 and EP32 remain
outside the evidence obtained in this run.
