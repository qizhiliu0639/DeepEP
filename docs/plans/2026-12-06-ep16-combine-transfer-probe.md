# Matched group-local push/pull probe

Diagnostic-only child of 9cd42fb. Ordinary Direct behavior remains available with probe env unset. This branch is not the production default and is not a reduction implementation.

DEEPEP_UBX_EP16_DIRECT_TRANSFER_PROBE: 1 initializes immutable local inputs and zero local outputs; 2 reads local input and pushes remote output; 3 pulls remote input and writes local output; 4 verifies every local output float against the expected peer/chunk tag. XOR is explicitly 1,2,3 within the software 4-rank group, with6 as a comparison. Mode0/unset runs ordinary Direct.

All ranks use the same shape/mode/delta and 24 active copy cores, two32KiB slots. Bytes per rank are exactly BS*8*7168, without flags/header/reduction. Input720MiB and output736MiB are disjoint from live Dispatch/Direct/Pair data; each chunk has one writer. Initialize and synchronize ALL rank streams before copy. After copy, synchronize ALL ranks before full-byte validation. Do not enable probe mode on an application session.

Measure copies only with the same clock-aligned graph50 iteration profiler setup as Direct. Initialization, verification, cross-rank Host barriers remain outside timing. Both directions drain owned DMA before return. Preserve source tags and per-core result records. Persistent immutable inputs allow final coverage validation, not a proof that every repeated epoch independently transported fresh data.

Independent code review found no concrete range/unique-writer/event-lifetime defect. Target CANN compilation and hardware results are pending. Report this as effective completed kernel throughput, not intrinsic physical-port bandwidth.
