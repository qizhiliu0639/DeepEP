# Native UBX Dispatch: registered four-SGE transport

Base: SilentEmotion/DeepEP 2cc9e6f9269a38a510eec3a398047d87522ea140.
Device queue implementation: DeepEP P6 4d8ceea6aed24f2d754bb14e4ccfe28076ba5d83.
TileXR algorithm, dense receiver, route replication, output layout and bank protocol remain from the base. Existing source attribution is retained.

## Data and queue ownership

Ordinary input tensors are not assumed to be registered. Each payload core packs H, padded scales, weights and epoch into four independent bands in its SHMEM registered 128 KiB staging region. One four-SGE WRITE gathers the bands in wire order. One/two tokens occupy 3776/7520 remote bytes; the unused gaps in a short source slot are not transmitted. This is SGL staging, not zero-copy tensor RDMA.

Two WRs share one doorbell and only their last WR requests a CQE; an odd final WR requests its own CQE. WR/SQ/CQ accounting is independent. Staging slots survive until Quiet after local receive. The current implementation still waits for each packet's MTE3 completion before reusing packet UB; ping-pong and larger batches are not part of this candidate.

Payload uses QP1–8 per peer, with one physical writer per QP. Route uses QP9 and the same own single-SGE/completion API. QP0 is reserved. SHMEM owns resource creation and destruction only on these queues. Queue state and pending entries persist in a separate appended 2 MiB registered control area, outside both payload banks and staging. Combine on this RDMA Session is rejected.

Set `DEEPEP_UBX_RDMA_GID_INDEX` to the actual source GID before Session initialization (current test hosts: .83=2, .86=1). It is stored in registered control memory and read at runtime; no host-specific GID JIT constant is introduced by this path. The resource owner must still validate NIC/IP/GID correspondence.

`DEEPEP_RDMA_MAX_SGE` defaults to16; the P6 encoder supports configured maxima1–16 with its320-byte encoding scratch. This adapter binds a four-SGE limit. Two-card P6 evidence established four-SGE and tail-CQE wrap handling; it does not establish EP32 multi-QP correctness.

## Validation and limitations

Local: production bank/staging layout tests plus the imported P6 CPU wire/queue model. These do not replace CANN compilation or NIC validation.

Initial hardware gate: EP32 BS32/MaxBS32 H3584 E384 K8 FP8, Dispatch-only, fixed route, clock-align off. Build the exact candidate, check outputs/counts, then collect10 warmups and100 profiler iterations with the last50 per rank (1600 samples). Compare with the unmodified native base using identical configuration and routing; record SDK and loaded artifact identities. Do not compare this limited output test with the older complete metadata oracle.

Inherited limitations: variable routes/packet shapes can alias stale payload bytes with packet-tail flags; extra banks or epoch hashing alone do not prove correctness. Combine metadata is not emitted. No full variable-route or Combine acceptance is claimed. Device compilation and EP32 measurements remain pending at this commit.

## Count publication scheduling experiment

The next candidate defers `EmitLlCounts` until the owner's `GlobalReady` write has
completed MTE3. Group prefixes and bases retain their original publication order.
Other receiver cores can consume their dense plans and move payload while core40
converts the same GM count/prefix tables to product outputs. The owner performs
this conversion before its own payload IO starts; the existing conversion
scratch and live receiver directory retain their previous lifetimes. No queue,
wire, packet-tail, arithmetic or output-format changes are included.

Host scheduling regression checks execute the production `ReceiverDeviceIo::Write`
method against an IO recorder: no conversion at the descriptor or unrelated ready
writes, one conversion after GlobalReady, and repeated calls do not duplicate it.
Device MTE visibility, actual output equivalence and performance still require
EP32 verification. Compare to2609f15 with the same fixed inputs and graph clock
configuration; do not infer a gain from host tests.

## O4 four-WR payload submission experiment

This candidate starts directly at O1 `807f934`, independently of O3/O5 and the
contiguous single-SGE experiment. Each native sender core owns one peer/QP;
there is no SIMT Peer Visit loop to merge in this path. The payload sender now
submits at most four four-SGE WRs per Doorbell rather than two, with only the
last WR signaled. The final partial batch submits immediately. Route submission,
scalar WQE encoding, O1 ready scheduling and final Quiet are unchanged.

Each four-SGE WQE is 128 bytes (two SQ blocks). A four-WR batch needs 512 bytes
at scratch offset 512, separate from the existing CQE/doorbell/control scratch
below 512. Total sender RDMA scratch grows from 512 to 1024 bytes; its global
UB start remains 14176, giving an end of 15200. The existing static assertion
checks this against the smallest supported receiver UB workspace, so allocated
per-core UB does not grow. Registered per-packet staging remains distinct and
alive through the original Quiet after local receive. SQ/WR/CQE accounting,
ring wrap, stop marker and queue capacity checks retain their original rules.

The CPU NIC model verifies production batch constants, partial batches, exact
four-SGE received bytes, a four-WR batch crossing the SQ ring, one CQE and one
Doorbell per batch, and refusal to consume an entire SQ without a stop slot.
For N packets, payload Doorbells become ceil(N/4) instead of ceil(N/2); at BS32
many sender cores may own at most two packets and therefore see no reduction.
No hardware correctness or performance improvement is claimed before CANN 9.3
build/JIT and same-round EP32 B32/M32 testing against O1.
