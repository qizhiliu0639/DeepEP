# Prepared-plan Host binding validation

2026-12-08: `csrc/ops/ep16_wave.hpp` and `csrc/ops/ep16_wave_inspect.hpp` passed a C++17 syntax-only translation unit that calls both binding registration functions.

- Compiler: GCC 12.2.0; flags `-std=c++17 -Wall -Wextra -Werror -fvisibility=hidden -fsyntax-only`.
- Real binding headers: pybind11 3.1.0, installed in `/tmp/ep16-wave-pybind-check`.
- Real Python headers: Debian `libpython3.11-dev` 3.11.2-6+deb12u9, downloaded and extracted under `/tmp/ep16-wave-host-stubs/python-dev` without installing system packages.
- ACL, Session, and host JIT launch declarations were minimal stubs under `/tmp/ep16-wave-host-stubs`. Production plan-layout and inspection validation headers were compiled unchanged.
- One `-Wmisleading-indentation` issue in the QP-owner assignment was corrected; the repeated syntax check passed.

This establishes the pybind object casts, tensor attribute calls, class registration, and function signatures compile with real pybind headers. It does not validate ACL linkage, CANN device compilation, actual Session integration, graph replay, or transport correctness.

Separately, the CPU C++17 tests `test_ep16_wave_admission.py`, `test_ep16_wave_inspection.py`, and `test_ep16_wave_plan_validation.py` passed. The latter checks 192 production plans across four topologies, MEM/URMA, group4 MEM-UB, both supported strides, and fixed/arbitrary reducer layouts, plus malformed ABI/range/task rejection.

Empty-rank follow-up: the production launch wrapper now accepts `expert == 0`; a C++17 executable using the production wrapper and a minimal JIT stub passed a zero-expert-pointer launch. The native binding permits a contiguous BF16 `[0,3584]` tensor when the plan has no local rows; its overlap predicate was corrected so a zero-length interval never overlaps a workspace, even if its pointer lies inside that workspace. Plans with actual local rows still require the expert shape to cover the maximum row index. Both ops headers passed the real-pybind syntax check again after this correction. No CANN or NPU execution was performed.

P0 registered-view patch: repeated syntax-only check passed with additional stub Torch/NPU from_blob declarations. This does not validate the actual Torch tensor caster or from_blob ABI. The workspace bounds and lease code was separately compiled/executed in test_ep16_wave_expert_view.py.
