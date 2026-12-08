# CPU implementation evidence — 2026-12-08

The common base implements the four routing trees through one packed-plan ABI and one Wave transport/scheduler. Topology branches add a fixed-topology opt-in entry; they inherit the common protocol implementation instead of copying concurrent transport code.

Final integrated CPU run before branch extraction: **58 passed in 75.14s**. Command:

```bash
PYTHONPATH=tests/elastic /tmp/ep16-combine-venv/bin/python -m pytest -q \
  tests/elastic/test_ep16_largebs_base_cpu.py \
  tests/elastic/test_ep16_largebs_prepare_cpu.py \
  tests/elastic/test_ep16_direct_wave_cpu.py \
  tests/elastic/test_ep16_4x4_wave_cpu.py \
  tests/elastic/test_ep16_reduce8_wave_cpu.py \
  tests/elastic/test_ep16_pairfold_wave_cpu.py \
  tests/elastic/test_ep16_wave_*.py \
  tests/runtime/test_ep16_wave_*.py tests/elastic/test_low_latency_host.py
```

Coverage: original Dispatch rows and exact initialized prefix, complete 65536-row domain, independent numerical oracles, packed-plan randomized nonblocking scheduling across sixteen ranks, ten epochs with fixed capacity and changing BS, empty waves and all owner lanes, bank consumer joins, shared-SQ RO/SO completion, credit/wrap, C++ ABI/layout/admission, and default-path Host regression.

The later zero-row Host admission correction was checked with a compiled production launcher against JIT stubs, and the ops headers were rechecked with real pybind11 headers; see host-binding-validation.md. Neither check executes an Ascend device.

## Required device gates

1. Build the complete native extension and JIT kernels with target CANN and the matching SHMEM SDK.
2. Validate allocate_registered_expert_view(rows) on the target NPU, including from_blob dtype/device, GEMM output writes and alias lifetime. External-GM registration remains unsupported.
3. Verify physical allocated/active Jettys and shared-queue ownership with Inspect.
4. Verify all four trees on real Dispatch→expert output→Combine, including empty ranks, hotspots, bank reuse and Graph replay.
5. Add and validate multi-slot reduction prefetch/output overlap before claiming the performance engine described in the designs is complete.
6. Only then collect device-clock-aligned performance. Wait for occupied devices; never kill or signal other jobs.

CPU results do not establish CANN compilation, remote memory ordering, NPU numerical equality, or latency.

P0 review patch: **59 passed in 72.86s** on the same full command, including the new registered-source bounds/lease test. Host ops syntax passed with real pybind/Python headers and stub Torch/NPU/ACL/Session/JIT declarations; no native/CANN/device build is claimed. See p0-review-fixes.md.

Actual CANN/native builds subsequently passed on all three requested hosts at `b638b01`; see [the compiler evidence](cann-compile-validation.md). These are compilation results, separate from the CPU/stub evidence above. No device execution has occurred.
