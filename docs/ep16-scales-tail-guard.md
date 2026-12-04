# Independent Scales tail guard

This test-only branch derives from Scales `92a2ad824c3b2b6e08cd44f595cf5f13b1ab31db`.
No kernel or production Python adapter is changed. Reuse that exact wheel and
private installation. Set `DEEPEP_LL_TEST_REVISION` to the fixed guard commit.
Run the branch's `tests/elastic/test_ep_low_latency.py`
with the usual EP16 BS32 M256 H3584 K8 E384 FP8/int32 parameters, plus
`--dispatch-only --do-cpu-sync 0 --skip-perf-test --scales-tail-guard`.
Only normal routes are supported. Do not enable graph clocks, profiling or
skip-check. No performance is measured.

The test intercepts the actual `native.dispatch_low_latency` tensor dictionary.
It replaces only its `output_scales` with a contiguous view on a byte-poisoned
allocation of capacity*112+16 bytes. Both backing and visible tensors are held
until stream synchronization and recorded on the dispatch stream. The actual
forwarded native destination pointer and returned Scales pointer must equal the
backing pointer. The whole H2D poison is checked before native launch.

Two poison patterns0xA5/0x5A each run seeds0/1/2 and a separate all-negative-route
empty-output case, on the same Buffer without resets. The test retains the
existing effective hidden/scales bit-exact verifier. Native inclusive counts
must be monotonic, match all24 expected expert counts, and locate the dense last
valid row. Its following16 bytes, all unused capacity, and the additional16 bytes
must remain poisoned. Empty output is checked separately and is never counted
as evidence of a nonempty tail. Any content or guard failure stops subsequent
calls through the existing cross-rank agree_check. Each round agrees on route
prechecks and index allocation before any rank enters dispatch. After
synchronization, guard evidence is saved before effective-row content assertions.

Installed production header hashes must match this pinned test branch. The
unchanged sender calls ReadLocalToken with rightPadding16 and padValue0; both
direct and first-hop paths send the4096-byte packet and the relay copies it
unchanged. Receiver loads compact480-byte fragments, preserving the zero pad at
logical bytes3696..3711. Identity writes start at3744 and do not overwrite it.
Thus a wrong128-byte output burst would copy16 zero bytes after the112 valid
Scales bytes; both sentinels differ in every byte. This is a source-path proof,
not a runtime UB dump or an adversarial replacement of the kernel instruction.
The test does not guarantee every possible overstore implementation is exposed.

Each rank writes `scales_tail_guard/rank_NNN.json`, including pointers, capacity,
actual native prefixes/counts, guard offset, before/after16 bytes, routes, poison,
source hashes and test/native identities. Evidence is saved before forwarding the
native call and before the guard assertions so failure records remain useful.
Poison/copyout/checks are outside any formal performance path. A standard Scales
performance PASS is independent of this guard result. Target compilation and
hardware guard validation are pending; CPU tests do not establish device PASS.
